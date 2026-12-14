// The controller for the KytyPS5 web proof of concept: KytyPS5's src/libs/controller.cpp, padVr.cpp
// and libPad.cpp (the Pad, Mouse and Keyboard libraries), fed by the page.
//
// Each of the four players has a standard and a special port, opened with the player's user id
// (1000, then 0x100 apart) as KytyPS5 numbers them, with its handles (1 to 4 and 5 to 8), checks
// and error codes. The page's keyboard and gamepads are player 1, connected from the start, as
// KytyPS5's keyboard is; the other players and the special ports stay disconnected. Input comes
// in samples, as in KytyPS5: scePadRead returns the ones not read yet (up to 64) and
// scePadReadState the latest state, and the trigger effect states follow the triggers. What
// differs:
//
// - The page sends the whole controller once a frame, so one sample holds a frame's changes.
// - There is no motion sensor or touch pad: the sensors report a controller lying still. Light
//   bar colours and vibration are kept but not shown, and no effect pushes back on a trigger.
// - The virtual headset is off, as KytyPS5 runs by default, so the Sense controller ports don't
//   open. The mouse and keyboard libraries report no input, as KytyPS5's do.
// - scePadRead for fewer than 1 or more than 64 samples fails with INVALID_ARG; KytyPS5 stops.

#include "hle_internal.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace WebHle {
namespace {

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

Action Ret(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}
int32_t I32(uint64_t v) {
	return static_cast<int32_t>(v);
}
bool Bool(uint64_t v) { // a C++ bool argument: only its low byte is set
	return (v & 0xff) != 0;
}

constexpr uint64_t kOk = 0;
// src/libs/controller.h
constexpr uint64_t kErrInvalidArg         = 0x80920001u;
constexpr uint64_t kErrInvalidHandle      = 0x80920003u;
constexpr uint64_t kErrAlreadyOpened      = 0x80920004u;
constexpr uint64_t kErrNotInitialized     = 0x80920005u;
constexpr uint64_t kErrDeviceNotConnected = 0x80920007u;
constexpr uint64_t kErrNoHandle           = 0x80920008u;
// libPad.cpp
constexpr uint64_t kErrMouseInvalidArg       = 0x80DF0001u;
constexpr uint64_t kErrMouseInvalidHandle    = 0x80DF0003u;
constexpr uint64_t kErrKeyboardInvalidArg    = 0x80DA0001u;
constexpr uint64_t kErrKeyboardInvalidHandle = 0x80DA0003u;

constexpr int     kMaxPlayers       = 4;    // Config::MAX_PLAYERS
constexpr int32_t kUserId           = 1000; // Config::DEFAULT_USER_ID: player 1, as UserService has it
constexpr int32_t kPlayerUserIdStep = 0x100;
constexpr int     kPortStandard     = 0;
constexpr int     kPortSpecial      = 2;
constexpr int     kPortVrLeft       = 3; // the right Sense controller is 4
constexpr int     kHandle           = 1;
constexpr int     kHandleSpecial    = kHandle + kMaxPlayers;
constexpr int     kHandleVrLeft     = 0x10; // the right Sense controller follows it
constexpr int     kStatesMax        = 64;
constexpr bool    kVrEnabled        = false; // Config::VrEnabled(): no virtual headset here

constexpr uint32_t kButtonL3 = 0x2, kButtonR3 = 0x4, kButtonOptions = 0x8, kButtonL2 = 0x100,
                   kButtonR2 = 0x200, kButtonL1 = 0x400, kButtonR1 = 0x800, kButtonTriangle = 0x1000,
                   kButtonCircle = 0x2000, kButtonCross = 0x4000, kButtonSquare = 0x8000;
// The buttons of each Sense controller (padVr.cpp).
constexpr std::array<uint32_t, 2> kHandButtons = {
    kButtonL1 | kButtonL2 | kButtonL3 | kButtonTriangle | kButtonSquare,
    kButtonR1 | kButtonR2 | kButtonR3 | kButtonCircle | kButtonCross | kButtonOptions};
// PAD_STICK_DEAD_ZONE: controller_get_axis(-32768, 32767, 8000) - 128.
constexpr uint8_t kStickDeadZone = 30;

enum Axis { kLeftX, kLeftY, kRightX, kRightY, kTriggerLeft, kTriggerRight, kAxes };

struct State { // ControllerState, without touches
	uint64_t                 time    = 0;
	uint32_t                 buttons = 0;
	std::array<int, kAxes>   axes    = {128, 128, 128, 128, 0, 0};
	std::array<float, 3>     accel   = {0.0f, 1.0f, 0.0f};
	std::array<float, 3>     gyro    = {};
	std::array<float, 4>     orientation = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct TriggerCommand { // PadTriggerEffectCommand
	uint32_t mode;
	uint8_t  reserve[4];
	uint8_t  data[48];
};
struct TriggerParam { // PadTriggerEffectParam
	uint8_t        trigger_mask;
	uint8_t        reserve[7];
	TriggerCommand command[2];
};
static_assert(sizeof(TriggerCommand) == 56 && sizeof(TriggerParam) == 120);

enum TriggerState : int32_t {
	kTriggerOff              = 0,
	kTriggerFeedbackStandby  = 1,
	kTriggerFeedbackActive   = 2,
	kTriggerWeaponStandby    = 3,
	kTriggerWeaponPulling    = 4,
	kTriggerWeaponFired      = 5,
	kTriggerVibrationStandby = 6,
	kTriggerVibrationActive  = 7,
};

enum class PortState { Uninitialized, Closed, Open };

struct Controller { // GameController
	int       player          = 0;
	int       type            = kPortStandard;
	PortState port            = PortState::Uninitialized;
	bool      connected       = false;
	int       connected_count = 0;
	bool      motion_enabled  = true;
	State     state;
	// The samples: a ring of the latest kStatesMax, each read once by scePadRead.
	std::array<State, kStatesMax> states {};
	std::array<bool, kStatesMax>  obtained {};
	uint32_t                      states_num  = 0;
	uint32_t                      first_state = 0;
	std::array<uint8_t, 2>        vibration {};
	std::array<uint8_t, 3>        light_bar {};
	TriggerParam                  trigger_effect {};
	std::array<int32_t, 2>        trigger_state {};

	[[nodiscard]] int Handle() const {
		return (type == kPortSpecial ? kHandleSpecial : kHandle) + player;
	}
};

std::array<Controller, kMaxPlayers> g_players;
std::array<Controller, kMaxPlayers> g_special_ports;
std::array<bool, 2>                 g_vr_open {};

// Input that changes no button updates the newest unread sample, so a burst of stick changes
// between two reads can't push unread button changes out (GameController::AddState).
void AddState(Controller* c) {
	if (c->states_num != 0) {
		const uint32_t newest = (c->first_state + c->states_num - 1) % kStatesMax;
		if (!c->obtained[newest] && c->states[newest].buttons == c->state.buttons) {
			c->states[newest] = c->state;
			return;
		}
	}
	if (c->states_num >= kStatesMax) {
		c->states_num  = kStatesMax - 1;
		c->first_state = (c->first_state + 1) % kStatesMax;
	}
	const uint32_t index = (c->first_state + c->states_num) % kStatesMax;
	c->states[index]     = c->state;
	c->obtained[index]   = false;
	c->states_num++;
}

int ReadStates(Controller* c, State* out, int num) {
	int n = 0;
	if (c->connected) {
		for (uint32_t i = 0; i < c->states_num && n < num; i++) {
			const uint32_t index = (c->first_state + i) % kStatesMax;
			if (!c->obtained[index]) {
				c->obtained[index] = true;
				out[n++]           = c->states[index];
			}
		}
	}
	return n;
}

// --- Trigger effects (trigger_effect_to_dualsense and TriggerEffectState) ---

constexpr uint8_t kDualSenseTriggerOff = 0x05;

// The DualSense effect of resistance zones, at full intensity.
bool TriggerZones(uint8_t* effect, const uint8_t* strengths, uint8_t type, uint8_t frequency = 0) {
	uint16_t active = 0;
	uint32_t packed = 0;
	for (int i = 0; i < 10; i++) {
		if (strengths[i] > 8) {
			return false;
		}
		if (strengths[i] != 0) {
			active = static_cast<uint16_t>(active | (1u << i));
			packed |= static_cast<uint32_t>(strengths[i] - 1u) << (3 * i);
		}
	}
	effect[0] = active != 0 && (type != 0x26 || frequency != 0) ? type : kDualSenseTriggerOff;
	effect[1] = static_cast<uint8_t>(active);
	effect[2] = static_cast<uint8_t>(active >> 8u);
	for (int i = 0; i < 4; i++) {
		effect[3 + i] = static_cast<uint8_t>(packed >> (8 * i));
	}
	effect[9] = frequency;
	return true;
}

// The 11-byte DualSense effect of a trigger effect command; false if the command isn't valid.
bool TriggerEffectToDualSense(const TriggerCommand& command, uint8_t* effect) {
	std::memset(effect, 0, 11);
	effect[0]              = kDualSenseTriggerOff;
	const uint8_t* data    = command.data;
	uint8_t strengths[10] = {};
	switch (command.mode) {
		case 0: return true;
		case 1: // feedback: resistance from position data[0], strength data[1]
			if (data[0] > 9 || data[1] > 8) {
				return false;
			}
			std::fill(strengths + data[0], strengths + 10, data[1]);
			return TriggerZones(effect, strengths, 0x21);
		case 2: { // weapon: resistance from data[0], released at data[1], strength data[2]
			const uint8_t start = data[0], end = data[1], strength = data[2];
			if (start < 2 || start > 7 || end <= start || end > 8 || strength > 8) {
				return false;
			}
			if (strength == 0) {
				return true;
			}
			const auto zones = static_cast<uint16_t>((1u << start) | (1u << end));
			effect[0]        = 0x25;
			effect[1]        = static_cast<uint8_t>(zones);
			effect[2]        = static_cast<uint8_t>(zones >> 8u);
			effect[3]        = static_cast<uint8_t>(strength - 1u);
			return true;
		}
		case 3: // vibration from position data[0], amplitude data[1], frequency data[2]
			if (data[0] > 9 || data[1] > 8) {
				return false;
			}
			std::fill(strengths + data[0], strengths + 10, data[1]);
			return TriggerZones(effect, strengths, 0x26, data[2]);
		case 4: return TriggerZones(effect, data, 0x21); // strength per position
		case 5: { // slope from data[0] to data[1], strengths data[2] to data[3]
			const int start = data[0], end = data[1], start_strength = data[2], end_strength = data[3];
			if (start > 8 || end <= start || end > 9 || start_strength < 1 || start_strength > 8 ||
			    end_strength < 1 || end_strength > 8) {
				return false;
			}
			for (int i = start; i < 10; i++) {
				const int delta  = (end_strength - start_strength) * (i - start);
				const int length = end - start;
				strengths[i]     = static_cast<uint8_t>(
                    i >= end ? end_strength
				                 : start_strength + (delta + (delta < 0 ? -length / 2 : length / 2)) / length);
			}
			return TriggerZones(effect, strengths, 0x21);
		}
		case 6: return TriggerZones(effect, data + 1, 0x26, data[0]); // frequency, amplitude per position
		default: return false;
	}
}

int32_t TriggerEffectState(const TriggerCommand& command, int value, int32_t previous) {
	uint8_t effect[11];
	(void)TriggerEffectToDualSense(command, effect);
	if (effect[0] == kDualSenseTriggerOff) {
		return kTriggerOff;
	}
	// Trigger positions use nonuniform travel ranges, with endpoints at 0 and 255.
	const int      pos  = value == 0 ? 0 : value == 255 ? 9 : 1 + value / 32;
	const uint8_t* data = command.data;
	switch (command.mode) {
		case 1: return pos >= data[0] ? kTriggerFeedbackActive : kTriggerFeedbackStandby;
		case 2:
			if (value < data[0] * 32) {
				return kTriggerWeaponStandby;
			}
			return previous == kTriggerWeaponFired || value >= std::min(data[1] * 32, 254)
			           ? kTriggerWeaponFired
			           : kTriggerWeaponPulling;
		case 3: return pos >= data[0] ? kTriggerVibrationActive : kTriggerVibrationStandby;
		case 4: return data[pos] != 0 ? kTriggerFeedbackActive : kTriggerFeedbackStandby;
		case 5:
			return pos >= data[0] && pos < data[1] ? kTriggerFeedbackActive : kTriggerFeedbackStandby;
		case 6: return data[1 + pos] != 0 ? kTriggerVibrationActive : kTriggerVibrationStandby;
		default: return kTriggerOff;
	}
}

void UpdateTriggerEffectState(Controller* c) {
	for (int i = 0; i < 2; i++) {
		c->trigger_state[i] = TriggerEffectState(c->trigger_effect.command[i],
		                                         c->state.axes[kTriggerLeft + i], c->trigger_state[i]);
	}
}

// --- Ports and handles ---

int PlayerUserId(int player) {
	return kUserId + player * kPlayerUserIdStep;
}
int PlayerFromUserId(int32_t user_id) {
	for (int player = 0; player < kMaxPlayers; player++) {
		if (user_id == PlayerUserId(player)) {
			return player;
		}
	}
	return -1;
}
// 0 for the left and 1 for the right Sense controller handle, -1 for any other handle.
int VrHand(int handle) {
	return handle == kHandleVrLeft || handle == kHandleVrLeft + 1 ? handle - kHandleVrLeft : -1;
}
// Hand of a Sense controller port type, -1 for other types or without the virtual headset.
int VrPortHand(int type) {
	const bool vr = type == kPortVrLeft || type == kPortVrLeft + 1;
	return vr && kVrEnabled ? type - kPortVrLeft : -1;
}

Controller* PlayerForHandle(int handle) {
	if (handle >= kHandle && handle < kHandleSpecial) {
		return &g_players[handle - kHandle];
	}
	if (handle >= kHandleSpecial && handle < kHandleSpecial + kMaxPlayers) {
		return &g_special_ports[handle - kHandleSpecial];
	}
	return VrHand(handle) >= 0 ? &g_players[0] : nullptr; // the Sense controllers are player 1's
}
// Unsupported port types reach the standard port, which rejects them.
Controller* PortForType(int player, int type) {
	return &(type == kPortSpecial ? g_special_ports : g_players)[player];
}
bool OpenArgsAreValid(const Controller& c, int32_t user_id, int type, int index) {
	return user_id == PlayerUserId(c.player) && type == c.type && index == 0;
}
uint64_t CheckPortHandle(const Controller& c, int handle) {
	if (c.port == PortState::Uninitialized) {
		return kErrNotInitialized;
	}
	return c.port == PortState::Open && handle == c.Handle() ? kOk : kErrInvalidHandle;
}
uint64_t VrCheckHandle(int handle) {
	const int hand = VrHand(handle);
	return hand >= 0 && g_vr_open[hand] ? kOk : kErrInvalidHandle;
}
uint64_t PadCheckHandle(int handle) {
	if (VrHand(handle) >= 0) {
		return VrCheckHandle(handle);
	}
	const Controller* c = PlayerForHandle(handle);
	return c != nullptr ? CheckPortHandle(*c, handle) : kErrInvalidHandle;
}
// Whether scePadInit has run.
bool PadInitialized() {
	return g_players[0].port != PortState::Uninitialized;
}

// scePadOpen (open) or scePadGetHandle for a Sense controller port.
uint64_t VrPort(int32_t user_id, int hand, int index, bool open) {
	if (!PadInitialized()) {
		return kErrNotInitialized;
	}
	const int handle = kHandleVrLeft + hand;
	if (user_id != kUserId || index != 0) {
		return open ? kErrInvalidArg : kErrNoHandle;
	}
	if (!open) {
		return g_vr_open[hand] ? handle : kErrNoHandle;
	}
	if (g_vr_open[hand]) {
		return kErrAlreadyOpened;
	}
	g_vr_open[hand] = true;
	return handle;
}

// --- Pad (controller.cpp) ---

// ScePadData, 120 bytes (src/libs/padData.h).
void FillData(uint8_t* d, const State& s, bool connected, int connected_count) {
	std::memset(d, 0, 120);
	std::memcpy(d, &s.buttons, 4);
	for (int i = 0; i < kAxes; i++) {
		d[4 + i] = static_cast<uint8_t>(s.axes[i]); // sticks, then l2 and r2
	}
	std::memcpy(d + 12, s.orientation.data(), 16);
	std::memcpy(d + 28, s.accel.data(), 12);
	std::memcpy(d + 40, s.gyro.data(), 12);
	d[76] = connected ? 1 : 0;
	std::memcpy(d + 80, &s.time, 8);
	d[104] = static_cast<uint8_t>(std::min(connected_count, 255));
	// device_unique_data_len (107) stays 0.
}

HLE(PadInit) {
	for (int i = 0; i < kMaxPlayers; i++) {
		for (Controller* c: {&g_players[i], &g_special_ports[i]}) {
			if (c->port == PortState::Uninitialized) {
				c->port = PortState::Closed;
			}
		}
	}
	return Ret(r, kOk);
}

HLE(PadOpen) { // (user_id, type, index, param) -> handle
	const int32_t user_id = I32(a[0]);
	const int     type = I32(a[1]), index = I32(a[2]);
	if (const int hand = VrPortHand(type); hand >= 0) {
		return Ret(r, VrPort(user_id, hand, index, true));
	}
	const int player = PlayerFromUserId(user_id);
	if (player < 0) {
		return Ret(r, kErrInvalidArg);
	}
	Controller* c = PortForType(player, type);
	if (c->port == PortState::Uninitialized) {
		return Ret(r, kErrNotInitialized);
	}
	if (!OpenArgsAreValid(*c, user_id, type, index)) {
		return Ret(r, kErrInvalidArg);
	}
	if (c->port == PortState::Open) {
		return Ret(r, kErrAlreadyOpened);
	}
	c->port = PortState::Open;
	return Ret(r, static_cast<uint64_t>(c->Handle()));
}

// A third-party controller chosen by vendor and product; none is ever connected.
HLE(PadOpenExt) {
	return Ret(r, kErrDeviceNotConnected);
}

HLE(PadGetHandle) { // (user_id, type, index) -> handle
	const int32_t user_id = I32(a[0]);
	const int     type = I32(a[1]), index = I32(a[2]);
	if (const int hand = VrPortHand(type); hand >= 0) {
		return Ret(r, VrPort(user_id, hand, index, false));
	}
	const int player = PlayerFromUserId(user_id);
	if (player < 0) {
		return Ret(r, kErrNoHandle);
	}
	const Controller* c = PortForType(player, type);
	if (c->port == PortState::Uninitialized) {
		return Ret(r, kErrNotInitialized);
	}
	return Ret(r, c->port == PortState::Open && OpenArgsAreValid(*c, user_id, type, index)
	                  ? static_cast<uint64_t>(c->Handle())
	                  : kErrNoHandle);
}

HLE(PadClose) { // (handle)
	const int handle = I32(a[0]);
	if (const int hand = VrHand(handle); hand >= 0) {
		const bool was_open = g_vr_open[hand];
		g_vr_open[hand]     = false;
		return Ret(r, was_open ? kOk : kErrInvalidHandle);
	}
	Controller* c = PlayerForHandle(handle);
	if (c == nullptr) {
		return Ret(r, kErrInvalidHandle);
	}
	if (const uint64_t error = CheckPortHandle(*c, handle); error != kOk) {
		return Ret(r, error);
	}
	c->port = PortState::Closed;
	return Ret(r, kOk);
}

// The handle check of most functions: the port's controller, or null with the error in *r.
Controller* Checked(uint64_t handle, uint64_t* r) {
	const int h = I32(handle);
	*r          = PadCheckHandle(h);
	return *r == kOk ? PlayerForHandle(h) : nullptr;
}

HLE(PadSetMotionSensorState) { // (handle, bool enable)
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	if (c->motion_enabled != Bool(a[1])) {
		c->motion_enabled = Bool(a[1]);
		c->state.accel    = {0.0f, 1.0f, 0.0f};
		c->state.gyro     = {};
		c->state.time     = ElapsedUs();
		AddState(c);
	}
	return Ret(r, kOk);
}

HLE(PadResetOrientation) { // (handle)
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	c->state.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
	c->state.time        = ElapsedUs();
	AddState(c);
	return Ret(r, kOk);
}

// Functions that only check the handle: SetAngularVelocityDeadbandState, ResetLightBar and, from
// libPad.cpp, SetVibrationMode, SetTiltCorrectionState and GetExtControllerInformationStub.
HLE(PadCheckOnly) {
	(void)Checked(a[0], r);
	return Action::Return;
}

HLE(PadGetControllerInformation) { // (handle, PadControllerInformation*)
	const Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	if (a[1] == 0) {
		return Ret(r, kErrInvalidArg);
	}
	uint8_t     info[28]          = {};
	const float density           = 44.86f;
	const uint16_t resolution[2] = {1920, 943};
	std::memcpy(info, &density, 4);
	std::memcpy(info + 4, resolution, 4);
	info[8]  = kStickDeadZone; // left
	info[9]  = kStickDeadZone; // right
	info[10] = 0;              // connection_type
	info[11] = static_cast<uint8_t>(std::min(c->connected_count, 255));
	info[12] = c->connected ? 1 : 0;
	// device_class (16) is 0, standard.
	return Ret(r, WriteBytes(a[1], info, sizeof(info)) ? kOk : kErrInvalidArg);
}

HLE(PadIsRemoteController) { // (handle, bool*)
	if (Checked(a[0], r) == nullptr) {
		return Action::Return;
	}
	const uint8_t is_remote = 0;
	return Ret(r, a[1] != 0 && WriteBytes(a[1], &is_remote, 1) ? kOk : kErrInvalidArg);
}

HLE(PadReadState) { // (handle, ScePadData*)
	const Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	uint8_t data[120];
	FillData(data, c->state, c->connected, c->connected_count);
	return Ret(r, a[1] != 0 && WriteBytes(a[1], data, sizeof(data)) ? kOk : kErrInvalidArg);
}

HLE(PadRead) { // (handle, ScePadData*, num) -> samples read
	const int num = I32(a[2]);
	if (num < 1 || num > kStatesMax) {
		return Ret(r, kErrInvalidArg);
	}
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	if (a[1] == 0) {
		return Ret(r, kErrInvalidArg);
	}
	std::array<State, kStatesMax> states {};
	int n = ReadStates(c, states.data(), num);
	if (!c->connected || n == 0) {
		if (c->connected) {
			states[0] = c->state;
		}
		n = 1;
	}
	std::vector<uint8_t> data(static_cast<size_t>(num) * 120, 0);
	for (int i = 0; i < n; i++) {
		FillData(data.data() + static_cast<size_t>(i) * 120, states[i], c->connected, c->connected_count);
	}
	return Ret(r, WriteBytes(a[1], data.data(), data.size()) ? static_cast<uint64_t>(n) : kErrInvalidArg);
}

HLE(PadSetVibration) { // (handle, {uint8 large_motor, small_motor}*)
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	std::array<uint8_t, 2> v {};
	if (!ReadStruct(a[1], &v)) {
		return Ret(r, kErrInvalidArg);
	}
	c->vibration = v;
	return Ret(r, kOk);
}

HLE(PadSetLightBar) { // (handle, {uint8 r, g, b, reserve}*)
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	std::array<uint8_t, 3> rgb {};
	if (!ReadStruct(a[1], &rgb)) {
		return Ret(r, kErrInvalidArg);
	}
	c->light_bar = rgb;
	return Ret(r, kOk);
}

HLE(PadSetTriggerEffect) { // (handle, PadTriggerEffectParam*)
	Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	TriggerParam param {};
	if (!ReadStruct(a[1], &param) || (param.trigger_mask & ~0x03u) != 0) {
		return Ret(r, kErrInvalidArg);
	}
	for (int i = 0; i < 2; i++) {
		uint8_t effect[11];
		if ((param.trigger_mask & (1u << i)) != 0 && !TriggerEffectToDualSense(param.command[i], effect)) {
			return Ret(r, kErrInvalidArg);
		}
	}
	for (int i = 0; i < 2; i++) {
		if ((param.trigger_mask & (1u << i)) != 0) {
			c->trigger_effect.trigger_mask = static_cast<uint8_t>(c->trigger_effect.trigger_mask | (1u << i));
			c->trigger_effect.command[i]   = param.command[i];
		}
	}
	UpdateTriggerEffectState(c);
	return Ret(r, kOk);
}

HLE(PadGetTriggerEffectState) { // (handle, int32 state[2]*)
	const Controller* c = Checked(a[0], r);
	if (c == nullptr) {
		return Action::Return;
	}
	return Ret(r, a[1] != 0 && WriteStruct(a[1], c->trigger_state) ? kOk : kErrInvalidArg);
}

// --- Pad (libPad.cpp) ---

HLE(PadSetVibrationTriggerEffectWeakWhileEmbeddedMicInUse) { // (bool enabled)
	return Ret(r, kOk);
}

HLE(PadDeviceClassGetExtendedInformation) { // (handle, {int32 device_class, reserved[4], class_data[12]}*)
	if (Checked(a[0], r) == nullptr) {
		return Action::Return;
	}
	const uint8_t info[20] = {};
	return Ret(r, a[1] != 0 && WriteBytes(a[1], info, sizeof(info)) ? kOk : kErrInvalidArg);
}

HLE(PadDeviceClassParseData) { // (handle, const ScePadData*, PadDeviceClassData* (24 bytes))
	if (Checked(a[0], r) == nullptr) {
		return Action::Return;
	}
	uint8_t data[120];
	if (a[1] == 0 || a[2] == 0 || !ReadStruct(a[1], &data)) {
		return Ret(r, kErrInvalidArg);
	}
	uint8_t class_data[24] = {}; // device_class 0, standard
	class_data[4]          = data[76]; // data_valid = connected
	if (const uint8_t len = data[107]; len > 0) { // device_unique_data_len
		const uint8_t n = std::min<uint8_t>(len, 12);
		const int32_t invalid = -1; // a device payload this doesn't know
		std::memcpy(class_data, &invalid, 4);
		class_data[8] = n; // others.data_len
		std::memcpy(class_data + 12, data + 108, n);
	}
	return Ret(r, WriteBytes(a[2], class_data, sizeof(class_data)) ? kOk : kErrInvalidArg);
}

HLE(PadUnknownN3kSX62fgNo) { // (buffer, ?, ?, size, ?, ?): clears the buffer
	if (a[0] >= 0x10000 && a[3] > 0 && a[3] <= 0x1000) {
		const std::vector<uint8_t> zeros(a[3], 0);
		(void)WriteBytes(a[0], zeros.data(), zeros.size());
	}
	return Ret(r, kOk);
}

// --- Sense controllers (padVr.cpp); their ports open only with the virtual headset ---

// PadVrControllerData, 104 bytes, from the first player's controller: this hand's buttons, stick
// and trigger.
uint64_t VrReadState(int handle, uint8_t* out) {
	const int hand = VrHand(handle);
	if (hand < 0) {
		return kErrInvalidHandle;
	}
	if (const uint64_t error = PadCheckHandle(handle); error != kOk) {
		return error;
	}
	const Controller& c = g_players[0];
	const State&      s = c.state;
	std::memset(out, 0, 104);
	const uint32_t buttons = s.buttons & kHandButtons[hand];
	std::memcpy(out, &buttons, 4);
	out[4] = static_cast<uint8_t>(s.axes[hand == 0 ? kLeftX : kRightX]);
	out[5] = static_cast<uint8_t>(s.axes[hand == 0 ? kLeftY : kRightY]);
	out[8 + hand] = static_cast<uint8_t>(s.axes[kTriggerLeft + hand]);
	std::memcpy(out + 20, s.accel.data(), 12);
	std::memcpy(out + 32, s.gyro.data(), 12);
	std::memcpy(out + 44, s.orientation.data(), 16);
	out[64] = c.connected ? 1 : 0;
	out[65] = static_cast<uint8_t>(std::min(c.connected_count, 255));
	std::memcpy(out + 72, &s.time, 8);
	return kOk;
}

HLE(PadVrControllerReadState) { // (handle, PadVrControllerData*)
	if (VrHand(I32(a[0])) < 0) {
		return Ret(r, kErrInvalidHandle);
	}
	if (a[1] == 0) {
		return Ret(r, kErrInvalidArg);
	}
	uint8_t data[104];
	if (const uint64_t error = VrReadState(I32(a[0]), data); error != kOk) {
		return Ret(r, error);
	}
	return Ret(r, WriteBytes(a[1], data, sizeof(data)) ? kOk : kErrInvalidArg);
}

HLE(PadVrControllerGetDeviceInformation) { // (handle, PadVrControllerDeviceInformation* (32 bytes))
	if (!PadInitialized()) {
		return Ret(r, kErrNotInitialized);
	}
	if (a[1] == 0) {
		return Ret(r, kErrInvalidArg);
	}
	uint8_t data[104];
	if (const uint64_t error = VrReadState(I32(a[0]), data); error != kOk) {
		return Ret(r, error);
	}
	uint8_t info[32] = {};
	info[6]          = data[65]; // connected_count
	if (data[64] != 0) {
		const uint32_t hand_type = static_cast<uint32_t>(VrHand(I32(a[0])) + 1);
		std::memcpy(info, &hand_type, 4);
		info[4] = kStickDeadZone;
		info[7] = 1; // connected
	}
	return Ret(r, WriteBytes(a[1], info, sizeof(info)) ? kOk : kErrInvalidArg);
}

HLE(PadVrControllerSetVibrationMode) { // (handle, mode)
	if (!PadInitialized()) {
		return Ret(r, kErrNotInitialized);
	}
	const int mode = I32(a[1]); // 1 (advanced) to 5 (advanced and compatible2)
	if (mode < 1 || mode > 5) {
		return Ret(r, kErrInvalidArg);
	}
	return Ret(r, VrCheckHandle(I32(a[0])));
}

// True when both handles are open and name the left and the right Sense controller, in order.
bool VrHandlePair(uint64_t left, uint64_t right) {
	return I32(left) == kHandleVrLeft && I32(right) == kHandleVrLeft + 1 && g_vr_open[0] && g_vr_open[1];
}

HLE(PadVrControllerSetTriggerEffects) { // (left_handle, right_handle, PadTriggerEffectParam*)
	if (!VrHandlePair(a[0], a[1])) {
		return Ret(r, kErrInvalidHandle);
	}
	return Ret(r, a[2] != 0 ? kOk : kErrInvalidArg);
}

HLE(PadVrControllerGetTriggerEffectStates) { // (left_handle, right_handle, int32 state[2]*)
	if (!PadInitialized()) {
		return Ret(r, kErrNotInitialized);
	}
	if (a[2] == 0) {
		return Ret(r, kErrInvalidArg);
	}
	if (!VrHandlePair(a[0], a[1])) {
		return Ret(r, kErrInvalidHandle);
	}
	const std::array<int32_t, 2> off {}; // no effect is applied, so both triggers are off
	return Ret(r, WriteStruct(a[2], off) ? kOk : kErrInvalidArg);
}

// --- Mouse and Keyboard (libPad.cpp): ports that never report input ---

constexpr uint64_t kMouseDataSize    = 40; // MouseData
constexpr uint64_t kKeyboardDataSize = 96; // KeyboardData
constexpr uint64_t kKeyboardCharSize = 20; // KeyboardCharData
constexpr int      kKeyboardMaxData  = 16;

// Clears `num` entries of `size` bytes.
bool Clear(uint64_t addr, uint64_t size, int num) {
	const std::vector<uint8_t> zeros(size, 0);
	for (int i = 0; i < num; i++) {
		if (!WriteBytes(addr + static_cast<uint64_t>(i) * size, zeros.data(), size)) {
			return false;
		}
	}
	return true;
}

HLE(MouseInit) {
	return Ret(r, kOk);
}
HLE(MouseOpen) { // (user_id, type, index, param) -> handle
	const int type = I32(a[1]), index = I32(a[2]);
	return Ret(r, type != 0 || index < 0 || index >= 2 ? kErrMouseInvalidArg : 1);
}
HLE(MouseClose) { // (handle)
	return Ret(r, I32(a[0]) <= 0 ? kErrMouseInvalidHandle : kOk);
}
HLE(MouseRead) { // (handle, MouseData*, num) -> 0 samples
	if (I32(a[0]) <= 0) {
		return Ret(r, kErrMouseInvalidHandle);
	}
	const int num = I32(a[2]);
	if (a[1] == 0 || num <= 0) {
		return Ret(r, kErrMouseInvalidArg);
	}
	return Ret(r, Clear(a[1], kMouseDataSize, num) ? 0 : kErrMouseInvalidArg);
}

HLE(KeyboardInit) {
	return Ret(r, kOk);
}
HLE(KeyboardOpen) { // (user_id, type, index, param) -> handle
	const int type = I32(a[1]), index = I32(a[2]);
	return Ret(r, type != 0 || index < 0 || index >= 2 ? kErrKeyboardInvalidArg : 1);
}
HLE(KeyboardClose) { // (handle)
	return Ret(r, I32(a[0]) <= 0 ? kErrKeyboardInvalidHandle : kOk);
}
HLE(KeyboardRead) { // (handle, KeyboardData*, num) -> 0 samples
	if (I32(a[0]) <= 0) {
		return Ret(r, kErrKeyboardInvalidHandle);
	}
	const int num = I32(a[2]);
	if (a[1] == 0 || num <= 0 || num > kKeyboardMaxData) {
		return Ret(r, kErrKeyboardInvalidArg);
	}
	return Ret(r, Clear(a[1], kKeyboardDataSize, num) ? 0 : kErrKeyboardInvalidArg);
}
HLE(KeyboardReadState) { // (handle, KeyboardData*)
	if (I32(a[0]) <= 0) {
		return Ret(r, kErrKeyboardInvalidHandle);
	}
	return Ret(r, a[1] != 0 && Clear(a[1], kKeyboardDataSize, 1) ? kOk : kErrKeyboardInvalidArg);
}
// (handle, arrange (0 for the 101-key and 1 for the 106-key mapping), led, modifier_key, key_code,
// KeyboardCharData*)
HLE(KeyboardGetKey2Char) {
	if (I32(a[0]) <= 0) {
		return Ret(r, kErrKeyboardInvalidHandle);
	}
	const int arrange = I32(a[1]);
	if (a[5] == 0 || (arrange != 0 && arrange != 1)) {
		return Ret(r, kErrKeyboardInvalidArg);
	}
	return Ret(r, Clear(a[5], kKeyboardCharSize, 1) ? kOk : kErrKeyboardInvalidArg);
}

const HandlerTable kTable = {
    // Pad
    {"hv1luiJrqQM", PadInit},
    {"xk0AcarP3V4", PadOpen},
    {"WFIiSfXGUq8", PadOpenExt},
    {"u1GRHp+oWoY", PadGetHandle},
    {"AcslpN1jHR8", PadDeviceClassGetExtendedInformation},
    {"IHPqcbc0zCA", PadDeviceClassParseData},
    {"clVvL4ZDntw", PadSetMotionSensorState},
    {"r44mAxdSG+U", PadCheckOnly}, // scePadSetAngularVelocityDeadbandState
    {"rIZnR6eSpvk", PadResetOrientation},
    {"vDLMoJLde8I", PadCheckOnly}, // scePadSetTiltCorrectionState
    {"gjP9-KQzoUk", PadGetControllerInformation},
    {"fCWdlnmB1Ks", PadIsRemoteController},
    {"hGbf2QTBmqc", PadCheckOnly}, // scePadGetExtControllerInformation
    {"2JgFB2n9oUM", PadSetTriggerEffect},
    {"YndgXqQVV7c", PadReadState},
    {"q1cHNfGycLI", PadRead},
    {"yFVnOdGxvZY", PadSetVibration},
    {"W2G-yoyMF5U", PadCheckOnly}, // scePadSetVibrationMode
    {"Yq0zOH7YNOM", PadSetVibrationTriggerEffectWeakWhileEmbeddedMicInUse},
    {"znaWI0gpuo8", PadGetTriggerEffectState},
    {"DscD1i9HX1w", PadCheckOnly}, // scePadResetLightBar
    {"RR4novUEENY", PadSetLightBar},
    {"6ncge5+l5Qs", PadClose},
    {"n3kSX62fgNo", PadUnknownN3kSX62fgNo},
    {"iA-DdobUen8", PadVrControllerReadState},
    {"mbJHDdjhVeY", PadVrControllerGetDeviceInformation},
    {"Wf6-PNCyY20", PadVrControllerSetVibrationMode},
    {"v8P+9PRqg10", PadVrControllerSetTriggerEffects},
    {"AVr6AKXGc0M", PadVrControllerGetTriggerEffectStates},
    {"OL2CJ2idmhk", PadVrControllerGetTriggerEffectStates},
    // Mouse
    {"Qs0wWulgl7U", MouseInit},
    {"RaqxZIf6DvE", MouseOpen},
    {"cAnT0Rw-IwU", MouseClose},
    {"x8qnXqh-tiM", MouseRead},
    // Keyboard
    {"wadT3QBCGY0", KeyboardInit},
    {"HJ+KnEHcaxI", KeyboardOpen},
    {"0LWei+c7RNc", KeyboardClose},
    {"6HpE68bzX6M", KeyboardReadState},
    {"xybbGMCr738", KeyboardRead},
    {"yO9JwdRhtSA", KeyboardGetKey2Char},
};

} // namespace

const HandlerTable& PadTable() {
	return kTable;
}

void ResetPad() {
	for (int i = 0; i < kMaxPlayers; i++) {
		g_players[i]              = {};
		g_players[i].player       = i;
		g_special_ports[i]        = {};
		g_special_ports[i].player = i;
		g_special_ports[i].type   = kPortSpecial;
	}
	g_vr_open = {};
	// The page's keyboard and gamepads: KytyPS5's keyboard player, player 1.
	g_players[0].connected       = true;
	g_players[0].connected_count = 1;
}

void SetPad(const PadState& s) {
	Controller& c = g_players[0];
	State       next = c.state;
	next.axes        = {s.lx, s.ly, s.rx, s.ry, s.l2, s.r2};
	// As in KytyPS5, a trigger pressed at all also presses its button.
	next.buttons = s.buttons | (s.l2 > 0 ? kButtonL2 : 0u) | (s.r2 > 0 ? kButtonR2 : 0u);
	if (next.buttons == c.state.buttons && next.axes == c.state.axes) {
		return;
	}
	const bool triggers = next.axes[kTriggerLeft] != c.state.axes[kTriggerLeft] ||
	                      next.axes[kTriggerRight] != c.state.axes[kTriggerRight];
	next.time = ElapsedUs();
	c.state   = next;
	if (triggers) {
		UpdateTriggerEffectState(&c);
	}
	AddState(&c);
}

} // namespace WebHle
