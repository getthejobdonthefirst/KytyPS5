// VideoOut for the KytyPS5 web proof of concept: KytyPS5's src/graphics/presentation/videoOut.cpp
// and src/libs/libVideoOutVrrStatus.cpp on the browser's event queues and canvas.
//
// Ports (main, overlay, sub and headset), buffer sets and their attributes, the flip and vblank
// status, the four kinds of events (flip, vblank, pre-vblank and output mode), flip masters and
// output modes work as KytyPS5's do, with its checks and error codes. What differs:
//
// - KytyPS5 presents flips from a queue at a vblank. Here a flip is shown as soon as the draws
//   submitted before it are drawn (QueueFlip in hle_kernel.cpp), so flipPendingNum only counts
//   flips waiting for their draws and the queue doesn't fill; flip rates don't hold flips back.
// - Vblanks follow the page's clock at 60 Hz (KytyPS5's default rate). They run when the program
//   waits on an event queue or asks for the vblank status, catching up on the ones it missed.
// - The page shows the buffers flipped on the main port, read from guest memory. There is no
//   Hmd2 library here, so the headset port can't register its reprojection buffers.
// - Any user id may open a port, and KytyPS5's fatal checks on buffer attributes are left out.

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
uint32_t U32(uint64_t v) {
	return static_cast<uint32_t>(v);
}
int32_t I32(uint64_t v) {
	return static_cast<int32_t>(v);
}
// The n-th integer argument (from 0) of the call being served; 6 and up are on the stack.
uint64_t StackArg(int n) {
	return Read64(kyty_cpu_get_sp() + 8ull * static_cast<uint64_t>(n - 5));
}

constexpr uint64_t kOk = 0;
// src/libs/errno.h
constexpr uint64_t kErrInvalidValue          = 0x80290001u;
constexpr uint64_t kErrInvalidAddress        = 0x80290002u;
constexpr uint64_t kErrInvalidFlipMode       = 0x80290006u;
constexpr uint64_t kErrResourceBusy          = 0x80290009u;
constexpr uint64_t kErrInvalidIndex          = 0x8029000Au;
constexpr uint64_t kErrInvalidHandle         = 0x8029000Bu;
constexpr uint64_t kErrInvalidEventQueue     = 0x8029000Cu;
constexpr uint64_t kErrInvalidEvent          = 0x8029000Du;
constexpr uint64_t kErrSlotOccupied          = 0x80290010u;
constexpr uint64_t kErrFlipQueueFull         = 0x80290012u;
constexpr uint64_t kErrUnsupportedOutputMode = 0x80290016u;
constexpr uint64_t kErrUnavailableOutputMode = 0x80290019u;
constexpr uint64_t kErrInvalidOption         = 0x8029001Au;
constexpr uint64_t kErrUnsupportedOperation  = 0x8029001Cu;
constexpr uint64_t kErrInvalidCategory       = 0x8029001Du;

constexpr int16_t  kEvfiltVideoOut = -13;
constexpr int      kBusMain        = 0;
constexpr int      kBusHeadset     = 32; // VIDEO_OUT_BUS_TYPE_HMD2_MAIN
// The port handles are the positions of their buses here, from 1.
constexpr std::array<int, 4> kBuses = {kBusMain, 1 /* overlay */, 2 /* sub */, kBusHeadset};
constexpr int      kNumPorts       = static_cast<int>(kBuses.size()) + 1;
constexpr int      kBufferNumMax   = 16;
constexpr int      kAttributeNumMax = 4;
constexpr int      kFlipQueueCapacity = 16;
constexpr int      kBufferIndexBlack = -2;
constexpr int      kBufferIndexBlank = -1;
constexpr int      kFlipModeVsync      = 1;
constexpr int      kFlipModeVsyncMulti = 4;
constexpr int      kFlipModeSlave      = 8;
constexpr int      kFlipModeMaster     = 9;
constexpr uint64_t kOutputModeDefault     = 0x1;
constexpr uint64_t kOutputMode119_88Hz    = 0xF;
constexpr uint64_t kHmd2OutputMode89_91Hz = 0x2000c; // src/libs/hmd2.h
constexpr uint64_t kHmd2OutputMode119_88Hz = 0x2000f;
constexpr uint64_t kRefreshRate59_94Hz    = 3;
constexpr int      kCategoryUncompressed  = 0;
constexpr int      kCategoryCompressed    = 1;
constexpr int      kCategoryHmd2          = 0x10;
constexpr double   kVblankMs              = 1000.0 / 60.0; // Config::GetVblankFrequency

// The event kinds (their idents) and where a port keeps the queues registered for each.
enum Slot { kSlotFlip, kSlotVblank, kSlotPreVblank, kSlotOutputMode, kNumSlots };
constexpr std::array<uint64_t, kNumSlots> kEventIdent = {0 /* flip */, 1 /* vblank */, 2 /* pre-vblank start */,
                                                         8 /* set mode */};

// The guest's structures (PS5 layouts, as in videoOut.cpp).
struct BufferAttribute2 {
	uint32_t reserved0;
	uint32_t tiling_mode;
	uint32_t aspect_ratio;
	uint32_t width;
	uint32_t height;
	uint32_t pitch_in_pixel;
	uint64_t option;
	uint64_t pixel_format;
	uint64_t dcc_cb_register_clear_color;
	uint32_t dcc_control;
	uint32_t pad0;
	uint64_t reserved1[3];
};
static_assert(sizeof(BufferAttribute2) == 80);
struct FlipStatus {
	uint64_t count                    = 0;
	uint64_t process_time             = 0;
	uint64_t reserved0                = 0;
	int64_t  flip_arg                 = -1;
	uint64_t reserved1                = 0;
	uint64_t process_time_counter     = 0;
	int32_t  gc_queue_num             = 0;
	int32_t  flip_pending_num         = 0;
	int32_t  current_buffer           = -1;
	uint32_t reserved2                = 0;
	uint64_t submit_process_time_counter = 0;
	uint64_t reserved3[7]             = {};
};
static_assert(sizeof(FlipStatus) == 128);
struct VblankStatus {
	uint64_t count                = 0;
	uint64_t process_time         = 0;
	uint64_t tsc                  = 0;
	uint64_t process_time_counter = 0;
	uint8_t  flags                = 0;
	uint8_t  phase                = 0;
	uint8_t  pad[6]               = {};
};
static_assert(sizeof(VblankStatus) == 40);
struct OutputStatus {
	uint32_t resolution    = 0;
	uint32_t dynamic_range = 0;
	uint64_t refresh_rate  = 0;
	uint64_t flags         = 0;
	uint64_t reserved[3]   = {};
};
static_assert(sizeof(OutputStatus) == 0x30);

struct Buffer {
	int      group    = -1; // the buffer set (attribute group) it belongs to; -1 when free
	uint64_t data     = 0;
	uint64_t metadata = 0;
};
struct Group {
	BufferAttribute2 attribute {};
	int              category = kCategoryUncompressed;
	bool             occupied = false;
};
struct Port {
	bool         opened      = false;
	int          bus         = 0;
	uint64_t     generation  = 0; // bumped on every open and close: flips queued before are dropped
	int          master      = 0; // the handle of the port this one flips with (SetFlipMaster)
	uint32_t     slave_count = 0;
	int          flip_rate   = 0;
	uint64_t     output_mode = kOutputModeDefault;
	uint64_t     pre_vblanks = 0;
	FlipStatus   flip;
	VblankStatus vblank;
	std::array<Buffer, kBufferNumMax>   buffers;
	std::array<Group, kAttributeNumMax> groups;
	uint64_t     labels = 0; // 16 uint64_t in guest memory for Agc's flip packets, made once
	std::array<std::vector<uint64_t>, kNumSlots> queues; // the event queues registered per kind
};

std::array<Port, kNumPorts> g_ports;
double g_next_vblank_ms = 0;
Frame  g_frame;
bool   g_frame_pending = false;

Port* Get(uint64_t handle) {
	const int32_t h = I32(handle);
	return h > 0 && h < kNumPorts && g_ports[h].opened ? &g_ports[h] : nullptr;
}

uint64_t NowCounter() { // sceKernelGetProcessTimeCounter and sceKernelReadTsc: nanoseconds here
	return ElapsedUs() * 1000ull;
}

void Trigger(Port& p, Slot slot, uint64_t payload) {
	for (const uint64_t eq: p.queues[slot]) {
		TriggerVideoOutEvent(eq, kEventIdent[slot], payload); // a queue or event gone since is fine
	}
}

// --- Vblanks (VideoOutDriver::Impl::VblankBegin, VblankEnd) ---

void RunVblank(bool events) {
	for (auto& p: g_ports) {
		if (p.opened) {
			++p.pre_vblanks;
			if (events) Trigger(p, kSlotPreVblank, p.pre_vblanks);
		}
	}
	const uint64_t us = ElapsedUs();
	for (auto& p: g_ports) {
		if (p.opened) {
			p.vblank.count++;
			p.vblank.process_time         = us;
			p.vblank.tsc                  = us * 1000ull;
			p.vblank.process_time_counter = us * 1000ull;
			if (events) Trigger(p, kSlotVblank, p.vblank.count);
		}
	}
}

// --- Events (RegisterVideoOutEvent, DeleteVideoOutEvent) ---

uint64_t RegisterEvent(uint64_t handle, uint64_t eq, Slot slot, uint64_t udata) {
	Port* p = Get(handle);
	if (p == nullptr) return kErrInvalidHandle;
	if (eq == 0) return kErrInvalidEventQueue;
	// An output-mode event comes triggered with the current mode.
	const bool initially = slot == kSlotOutputMode;
	if (AddVideoOutEvent(eq, kEventIdent[slot], udata, initially, p->output_mode) != 0) {
		return kErrInvalidEventQueue;
	}
	auto& queues = p->queues[slot];
	if (std::find(queues.begin(), queues.end(), eq) == queues.end()) queues.push_back(eq);
	return kOk;
}
uint64_t DeleteEvent(uint64_t handle, uint64_t eq, Slot slot) {
	if (Get(handle) == nullptr) return kErrInvalidHandle;
	const int result = DeleteKernelEvent(eq, kEvfiltVideoOut, kEventIdent[slot]);
	if (result == -1) return kErrInvalidEventQueue;
	if (result == 0) { // the queue no longer gets these events from any port
		for (auto& p: g_ports) std::erase(p.queues[slot], eq);
	}
	return kOk; // an event that wasn't there is fine too
}

HLE(VideoOutAddFlipEvent) { // (eq, handle, udata)
	return Ret(r, RegisterEvent(a[1], a[0], kSlotFlip, a[2]));
}
HLE(VideoOutAddVblankEvent) {
	return Ret(r, RegisterEvent(a[1], a[0], kSlotVblank, a[2]));
}
HLE(VideoOutAddPreVblankStartEvent) {
	return Ret(r, RegisterEvent(a[1], a[0], kSlotPreVblank, a[2]));
}
HLE(VideoOutAddOutputModeEvent) {
	return Ret(r, RegisterEvent(a[1], a[0], kSlotOutputMode, a[2]));
}
HLE(VideoOutDeleteFlipEvent) { // (eq, handle)
	return Ret(r, DeleteEvent(a[1], a[0], kSlotFlip));
}
HLE(VideoOutDeleteVblankEvent) {
	return Ret(r, DeleteEvent(a[1], a[0], kSlotVblank));
}
HLE(VideoOutDeletePreVblankStartEvent) {
	return Ret(r, DeleteEvent(a[1], a[0], kSlotPreVblank));
}

// KernelEvent: ident at 0, filter (int16) at 8, fflags at 12, data at 16.
bool IsVideoOutEvent(uint64_t ev) {
	return static_cast<int16_t>(Read32(ev + 8) & 0xffffu) == kEvfiltVideoOut;
}
HLE(VideoOutGetEventId) { // (const KernelEvent*)
	if (a[0] == 0) return Ret(r, kErrInvalidAddress);
	if (!IsVideoOutEvent(a[0])) return Ret(r, kErrInvalidEvent);
	const uint64_t ident = Read64(a[0]);
	return Ret(r, ident == 0 || ident == 1 || ident == 2 || ident == 8 ? ident : kErrInvalidEvent);
}
HLE(VideoOutGetEventData) { // (const KernelEvent*, int64_t* data)
	if (a[0] == 0 || a[1] == 0) return Ret(r, kErrInvalidAddress);
	if (!IsVideoOutEvent(a[0])) return Ret(r, kErrInvalidEvent);
	const uint64_t raw  = Read64(a[0] + 16);
	uint64_t       data = raw >> 16u;
	if (Read64(a[0]) == kEventIdent[kSlotFlip] && (raw & 0x8000000000000000ull) != 0) {
		data |= 0xffff000000000000ull; // a negative flip argument
	}
	return Ret(r, Write64(a[1], data) ? kOk : kErrInvalidAddress);
}
HLE(VideoOutGetEventCount) { // (const KernelEvent*): how many times it fired before delivery
	if (a[0] == 0) return Ret(r, kErrInvalidAddress);
	if (!IsVideoOutEvent(a[0])) return Ret(r, kErrInvalidEvent);
	return Ret(r, (Read64(a[0] + 16) >> 12u) & 0xfu);
}

// --- Ports ---

HLE(VideoOutOpen) { // (user_id, bus_type, index, param)
	const auto bus = std::find(kBuses.begin(), kBuses.end(), I32(a[1]));
	if (bus == kBuses.end() || I32(a[2]) != 0) return Ret(r, kErrInvalidValue); // only index 0, as on KytyPS5
	const int handle = static_cast<int>(bus - kBuses.begin()) + 1;
	Port&     p      = g_ports[static_cast<size_t>(handle)];
	if (p.opened) return Ret(r, kErrResourceBusy);
	const uint64_t labels = p.labels, generation = p.generation;
	p            = Port {};
	p.labels     = labels;
	p.generation = generation + 1;
	p.opened     = true;
	p.bus        = *bus;
	return Ret(r, static_cast<uint64_t>(handle));
}
HLE(VideoOutClose) { // (handle)
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	for (auto& other: g_ports) { // KytyPS5 requires its slaves closed first; here they let go
		if (&other != p && other.master == I32(a[0])) other.master = 0;
	}
	if (p->master != 0) g_ports[static_cast<size_t>(p->master)].slave_count--;
	for (int s = 0; s < kNumSlots; s++) {
		for (const uint64_t eq: p->queues[static_cast<size_t>(s)]) DeleteKernelEvent(eq, kEvfiltVideoOut, kEventIdent[static_cast<size_t>(s)]);
	}
	const uint64_t labels = p->labels, generation = p->generation;
	*p            = Port {};
	p->labels     = labels;
	p->generation = generation + 1;
	return Ret(r, kOk);
}
HLE(VideoOutSetFlipMaster) { // (slave_handle, master_handle)
	Port* slave  = Get(a[0]);
	Port* master = Get(a[1]);
	if (slave == nullptr || master == nullptr) return Ret(r, kErrInvalidHandle);
	if (slave == master || slave->master != 0 || slave->slave_count != 0 || master->master != 0) {
		return Ret(r, kErrUnsupportedOperation);
	}
	if (slave->flip.flip_pending_num != 0 || master->flip.flip_pending_num != 0) return Ret(r, kErrResourceBusy);
	slave->master = I32(a[1]);
	master->slave_count++;
	return Ret(r, kOk);
}
HLE(VideoOutSetFlipRate) { // (handle, rate)
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	if (I32(a[1]) < 0 || I32(a[1]) > 2) return Ret(r, kErrInvalidValue);
	p->flip_rate = I32(a[1]);
	return Ret(r, kOk);
}

// --- Buffers ---

// (attribute*, pixel_format, tiling_mode, width, height, option, dcc_control, dcc_clear_color)
HLE(VideoOutSetBufferAttribute2) {
	BufferAttribute2 attr {};
	attr.tiling_mode                 = U32(a[2]);
	attr.width                       = U32(a[3]);
	attr.height                      = U32(a[4]);
	attr.option                      = a[5];
	attr.pixel_format                = a[1];
	attr.dcc_control                 = U32(StackArg(6));
	attr.dcc_cb_register_clear_color = StackArg(7);
	WriteStruct(a[0], attr);
	return Ret(r, 0);
}
HLE(VideoOutAddBufferAttributeOption) { // (attribute*, option)
	if (a[0] != 0) Write64(a[0] + 24, Read64(a[0] + 24) | a[1]);
	return Ret(r, 0);
}
// (handle, set_index, buffer_index_start, const VideoOutBuffers*, buffer_num, attribute*, category, option)
HLE(VideoOutRegisterBuffers2) {
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	if (a[3] == 0) return Ret(r, kErrInvalidAddress);
	if (a[5] == 0) return Ret(r, kErrInvalidOption);
	const int32_t set = I32(a[1]), start = I32(a[2]), num = I32(a[4]);
	if (set < 0 || set >= kAttributeNumMax || start < 0 || start >= kBufferNumMax || num < 1 || num > kBufferNumMax ||
	    start + num > kBufferNumMax) {
		return Ret(r, kErrInvalidValue);
	}
	const int32_t category = I32(StackArg(6));
	if (StackArg(7) != 0) return Ret(r, kErrInvalidOption);
	const bool headset = p->bus == kBusHeadset;
	if (headset != (category == kCategoryHmd2)) return Ret(r, kErrInvalidCategory);
	if (headset) return Ret(r, kErrInvalidValue); // no reprojection surfaces without Hmd2
	if (category != kCategoryUncompressed && category != kCategoryCompressed) return Ret(r, kErrInvalidCategory);
	Group group;
	if (!ReadStruct(a[5], &group.attribute)) return Ret(r, kErrInvalidOption);
	group.category = category;
	group.occupied = true;
	std::vector<Buffer> buffers(static_cast<size_t>(num));
	for (int32_t i = 0; i < num; i++) {
		uint64_t b[4] = {}; // data, metadata, reserved[2]
		if (kyty_cpu_read(a[3] + 32ull * static_cast<uint64_t>(i), b, sizeof(b)) != 0) return Ret(r, kErrInvalidAddress);
		buffers[static_cast<size_t>(i)] = {set, b[0], b[1]};
	}
	if (p->groups[static_cast<size_t>(set)].occupied) return Ret(r, kErrInvalidIndex);
	for (int32_t i = 0; i < num; i++) {
		if (p->buffers[static_cast<size_t>(start + i)].group >= 0) return Ret(r, kErrSlotOccupied);
	}
	p->groups[static_cast<size_t>(set)] = group;
	for (int32_t i = 0; i < num; i++) p->buffers[static_cast<size_t>(start + i)] = buffers[static_cast<size_t>(i)];
	return Ret(r, kOk);
}
HLE(VideoOutSubmitChangeBufferAttribute2) { // (handle, set_index, attribute*, option)
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	if (a[2] == 0) return Ret(r, kErrInvalidOption);
	const int32_t set = I32(a[1]);
	if (set < 0 || set >= kAttributeNumMax) return Ret(r, kErrInvalidIndex);
	if (a[3] != 0) return Ret(r, kErrInvalidOption);
	Group& group = p->groups[static_cast<size_t>(set)];
	if (!group.occupied) return Ret(r, kErrInvalidIndex);
	BufferAttribute2 attr {};
	if (!ReadStruct(a[2], &attr)) return Ret(r, kErrInvalidOption);
	group.attribute = attr;
	return Ret(r, kOk);
}
HLE(VideoOutUnregisterBuffers) { // (handle, set_index)
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	const int32_t set = I32(a[1]);
	if (set < 0 || set >= kAttributeNumMax || !p->groups[static_cast<size_t>(set)].occupied) return Ret(r, kErrInvalidIndex);
	p->groups[static_cast<size_t>(set)] = Group {};
	for (auto& b: p->buffers) {
		if (b.group == set) b = Buffer {};
	}
	return Ret(r, kOk);
}

// --- Flips ---

bool IsValidFlipMode(int mode) {
	return (mode >= kFlipModeVsync && mode <= kFlipModeVsyncMulti) || mode == kFlipModeSlave || mode == kFlipModeMaster;
}

// ReserveFlipRequest: a flip counts as pending until it is shown.
uint64_t ReserveFlip(uint64_t handle, int index, int mode, bool gpu) {
	Port* p = Get(handle);
	if (p == nullptr) return kErrInvalidHandle;
	if (!IsValidFlipMode(mode)) return kErrInvalidFlipMode;
	if (index < kBufferIndexBlack || index >= kBufferNumMax) return kErrInvalidIndex;
	if ((p->master != 0) != (mode == kFlipModeSlave) || (p->slave_count != 0) != (mode == kFlipModeMaster)) {
		return kErrInvalidFlipMode;
	}
	const bool special = index == kBufferIndexBlank || index == kBufferIndexBlack;
	if (!special && p->buffers[static_cast<size_t>(index)].group < 0 && p->bus != kBusHeadset) return kErrInvalidIndex;
	if (p->flip.flip_pending_num >= kFlipQueueCapacity) return kErrFlipQueueFull;
	p->flip.flip_pending_num++;
	p->flip.submit_process_time_counter = NowCounter();
	if (gpu) p->flip.gc_queue_num++;
	return kOk;
}

HLE(VideoOutSubmitFlip) { // (handle, index, flip_mode, flip_arg)
	const int      index  = I32(a[1]);
	const uint64_t result = ReserveFlip(a[0], index, I32(a[2]), false);
	if (result != kOk) return Ret(r, result);
	QueueFlip(I32(a[0]), index, static_cast<int64_t>(a[3]), g_ports[static_cast<size_t>(I32(a[0]))].generation, false);
	return Ret(r, kOk);
}
HLE(VideoOutGetFlipStatus) { // (handle, VideoOutFlipStatus*)
	if (a[1] == 0) return Ret(r, kErrInvalidAddress);
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	return Ret(r, WriteStruct(a[1], p->flip) ? kOk : kErrInvalidAddress);
}
HLE(VideoOutIsFlipPending) { // (handle): the number of flips not shown yet
	Port* p = Get(a[0]);
	return Ret(r, p == nullptr ? kErrInvalidHandle : static_cast<uint64_t>(p->flip.flip_pending_num));
}

// --- Vblanks ---

HLE(VideoOutGetVblankStatus) { // (handle, VideoOutVblankStatus*)
	if (a[1] == 0) return Ret(r, kErrInvalidAddress);
	VideoOutTick();
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	return Ret(r, WriteStruct(a[1], p->vblank) ? kOk : kErrInvalidAddress);
}
HLE(VideoOutWaitVblank) { // (handle): returns after the next vblank
	if (Get(a[0]) == nullptr) return Ret(r, kErrInvalidHandle);
	VideoOutTick();
	SleepUntilUs(static_cast<uint64_t>(g_next_vblank_ms * 1000.0) + 1);
	*r = kOk;
	return Action::Yield;
}

// --- Output (VideoOutGetOutputStatus, ValidateOutputConfig, ...) ---

HLE(VideoOutGetOutputStatus) { // (handle, VideoOutOutputStatus*)
	if (a[1] == 0) return Ret(r, kErrInvalidAddress);
	Port* p = Get(a[0]);
	if (p == nullptr) return Ret(r, kErrInvalidHandle);
	// The output is 1920x1080 without HDR: the title's resolution detection (param.json
	// attribute3 bit 2) makes it report 1080p, else 4K, as KytyPS5 does at that size.
	const int32_t attribute3 = TitleParamInt("attribute3", 0);
	OutputStatus  st;
	st.resolution    = (attribute3 & 4) != 0 ? 1u : 2u;
	st.dynamic_range = 1;
	st.refresh_rate  = kRefreshRate59_94Hz;
	return Ret(r, WriteStruct(a[1], st) ? kOk : kErrInvalidAddress);
}
uint64_t ValidateOutputConfig(uint64_t handle, uint64_t mode, uint64_t options, uint64_t reserved_ptr, uint64_t reserved) {
	if (Get(handle) == nullptr) return kErrInvalidHandle;
	if (reserved_ptr != 0 || reserved != 0) return kErrInvalidValue;
	if (options != 0) {
		uint32_t internal[16] = {};
		ReadStruct(options, &internal);
		for (const uint32_t v: internal) {
			if (v != 0) return kErrInvalidOption;
		}
	}
	if (mode != kOutputModeDefault && mode != kOutputMode119_88Hz && mode != kHmd2OutputMode89_91Hz && mode != kHmd2OutputMode119_88Hz) {
		return kErrUnsupportedOutputMode;
	}
	return kOk;
}
HLE(VideoOutInitializeOutputOptions) { // (VideoOutOutputOptions*): 64 zero bytes
	if (a[0] == 0) return Ret(r, kErrInvalidAddress);
	const uint8_t zero[64] = {};
	return Ret(r, WriteBytes(a[0], zero, sizeof(zero)) ? kOk : kErrInvalidAddress);
}
// (handle, mode, options*, reserved_ptr, reserved): 1 if it can, 0 if not. 120 Hz needs a 120 Hz
// display, which this 60 Hz page isn't.
uint64_t IsOutputSupported(const uint64_t* a) {
	const uint64_t result = ValidateOutputConfig(a[0], a[1], a[2], a[3], a[4]);
	if (result != kOk) return result;
	return a[1] == kOutputMode119_88Hz ? 0 : 1;
}
HLE(VideoOutIsOutputSupported) {
	return Ret(r, IsOutputSupported(a));
}
HLE(VideoOutConfigureOutput) { // (handle, mode, options*, reserved_ptr, reserved)
	const uint64_t result = IsOutputSupported(a);
	if (result == 0) return Ret(r, kErrUnavailableOutputMode);
	if (result != 1) return Ret(r, result);
	Port* p        = Get(a[0]);
	p->output_mode = a[1];
	Trigger(*p, kSlotOutputMode, p->output_mode);
	return Ret(r, kOk);
}
HLE(VideoOutPortOnly) { // the functions that only check the port: they have nothing to do here
	return Ret(r, Get(a[0]) != nullptr ? kOk : kErrInvalidHandle);
}
HLE(VideoOutReturnOk) { // VRR pegging: a fixed refresh rate is all there is
	return Ret(r, kOk);
}
HLE(VideoOutColorSettingsSetGamma) { // (VideoOutColorSettings*, float gamma)
	if (a[0] == 0) return Ret(r, kErrInvalidAddress);
	KytyCpuContext ctx {};
	kyty_cpu_save(&ctx);
	float gamma = 0;
	std::memcpy(&gamma, ctx.xmm[0], sizeof(gamma));
	if (!(gamma >= 0.1f && gamma <= 2.0f)) return Ret(r, kErrInvalidValue);
	uint32_t bits = 0;
	std::memcpy(&bits, &gamma, sizeof(bits));
	Write32(a[0], bits);
	return Ret(r, kOk);
}
HLE(VideoOutAdjustColor) { // (handle, const VideoOutColorSettings*)
	if (a[1] == 0) return Ret(r, kErrInvalidAddress);
	return Ret(r, Get(a[0]) != nullptr ? kOk : kErrInvalidHandle);
}

// --- VideoOutVrrStatus (src/libs/libVideoOutVrrStatus.cpp) ---

HLE(VideoOutVrrStatusGet) { // gWT7X8H0bYs (handle, status*): the output status and an empty VRR range
	if (a[1] == 0) return Ret(r, kErrInvalidAddress);
	if (VideoOutGetOutputStatus(a, r) != Action::Return || *r != kOk) return Action::Return;
	const uint8_t zero[8] = {};
	WriteBytes(a[1] + 0x30, zero, sizeof(zero));
	return Ret(r, kOk);
}

const HandlerTable kTable = {
    {"Up36PTk687E", VideoOutOpen},
    {"uquVH4-Du78", VideoOutClose},
    {"WkYtyOg30do", VideoOutSetFlipMaster},
    {"MBlv8YWoyOk", VideoOutAddBufferAttributeOption},
    {"PjS5uASwcV8", VideoOutSetBufferAttribute2},
    {"rKBUtgRrtbk", VideoOutRegisterBuffers2},
    {"HuViW4HnrOw", VideoOutSubmitChangeBufferAttribute2},
    {"N5KDtkIjjJ4", VideoOutUnregisterBuffers},
    {"CBiu4mCE1DA", VideoOutSetFlipRate},
    {"HXzjK9yI30k", VideoOutAddFlipEvent},
    {"Xru92wHJRmg", VideoOutAddVblankEvent},
    {"keipklF0pMY", VideoOutAddPreVblankStartEvent},
    {"-Ozn0F1AFRg", VideoOutDeleteFlipEvent},
    {"oNOQn3knW6s", VideoOutDeleteVblankEvent},
    {"elWQ9vERF-Q", VideoOutDeletePreVblankStartEvent},
    {"U46NwOiJpys", VideoOutSubmitFlip},
    {"SbU3dwp80lQ", VideoOutGetFlipStatus},
    {"zgXifHT9ErY", VideoOutIsFlipPending},
    {"1FZBKy8HeNU", VideoOutGetVblankStatus},
    {"MTxxrOCeSig", VideoOutPortOnly},          // SetWindowModeMargins
    {"kmSe30JTs+E", VideoOutAddOutputModeEvent},
    {"U2JJtSqNKZI", VideoOutGetEventId},
    {"rWUTcKdkUzQ", VideoOutGetEventData},
    {"Mt4QHHkxkOc", VideoOutGetEventCount},
    {"j6RaAUlaLv0", VideoOutWaitVblank},
    {"utPrVdxio-8", VideoOutGetOutputStatus},
    {"5tRaBjtdTzY", VideoOutReturnOk},          // VrrPegToFixedRate
    {"T4ucGB8CsnM", VideoOutReturnOk},          // VrrUnpegFromFixedRate
    {"+I4K03i3EL0", VideoOutInitializeOutputOptions},
    {"Nv8c-Kb+DUM", VideoOutIsOutputSupported},
    {"w0hLuNarQxY", VideoOutConfigureOutput},
    {"eb-gvTYQcoY", VideoOutPortOnly},          // LatencyControlWaitBeforeInput
    {"MCJ8SkzsQxY", VideoOutPortOnly},          // LatencyMeasureSetStartPoint
    {"DYhhWbJSeRg", VideoOutColorSettingsSetGamma},
    {"pv9CI5VC+R0", VideoOutAdjustColor},
    {"w7Ipp9Xl7hg", VideoOutPortOnly},          // AllowOutputResolutionWqhdDetection
    // VideoOutVrrStatus
    {"kP2L8t3j-aM", VideoOutReturnOk},
    {"LibwuIonIBw", VideoOutReturnOk},          // (eq, handle, udata): no VRR changes to signal
    {"-q-vbO859Tw", VideoOutReturnOk},          // (eq, handle)
    {"gWT7X8H0bYs", VideoOutVrrStatusGet},
};

} // namespace

const HandlerTable& VideoOutTable() {
	return kTable;
}

void ResetVideoOut() {
	g_ports          = {};
	g_next_vblank_ms = 0;
	g_frame          = {};
	g_frame_pending  = false;
}

void VideoOutTick() {
	const double now = static_cast<double>(ElapsedUs()) / 1000.0;
	if (g_next_vblank_ms == 0) g_next_vblank_ms = now + kVblankMs;
	// Each vblank fires its events; past 16 missed ones (the most an event counts) the rest only count.
	for (int n = 0; now >= g_next_vblank_ms; n++) {
		RunVblank(n < 16);
		g_next_vblank_ms += kVblankMs;
	}
}

void VideoOutFlipFromGpu(int handle, int index, int flip_mode, int64_t arg) {
	// SubmitFlipFromGpu: a flip that can't be reserved is dropped.
	if (ReserveFlip(static_cast<uint64_t>(static_cast<uint32_t>(handle)), index, flip_mode, true) == kOk) {
		QueueFlip(handle, index, arg, g_ports[static_cast<size_t>(handle)].generation, true);
	}
}

void VideoOutShowFlip(int handle, int index, int64_t arg, uint64_t generation, bool gpu) {
	if (handle <= 0 || handle >= kNumPorts) return;
	Port& p = g_ports[static_cast<size_t>(handle)];
	if (!p.opened || p.generation != generation) return; // closed (and maybe opened again) since
	const uint64_t us = ElapsedUs();
	p.flip.count++;
	p.flip.process_time         = us;
	p.flip.process_time_counter = us * 1000ull;
	p.flip.flip_arg             = arg;
	p.flip.current_buffer       = index;
	p.flip.flip_pending_num     = std::max(p.flip.flip_pending_num - 1, 0);
	if (gpu) p.flip.gc_queue_num = std::max(p.flip.gc_queue_num - 1, 0);
	if (p.bus == kBusMain && index >= 0 && index < kBufferNumMax) {
		const Buffer& b = p.buffers[static_cast<size_t>(index)];
		if (b.group >= 0) {
			const auto& attr = p.groups[static_cast<size_t>(b.group)].attribute;
			g_frame          = {b.data, attr.width, attr.height, attr.pitch_in_pixel, attr.pixel_format, attr.tiling_mode};
			g_frame_pending  = b.data != 0;
		}
	}
	Trigger(p, kSlotFlip, static_cast<uint64_t>(arg));
}

uint64_t VideoOutLabels(int handle, int* bus) {
	Port* p = Get(static_cast<uint64_t>(static_cast<uint32_t>(handle)));
	if (p == nullptr) return 0;
	if (p->labels == 0) p->labels = AllocObject(8ull * kBufferNumMax);
	if (bus != nullptr) *bus = p->bus;
	return p->labels;
}

bool TakeFrame(Frame* out) {
	if (!g_frame_pending) return false;
	g_frame_pending = false;
	*out            = g_frame;
	return true;
}

} // namespace WebHle
