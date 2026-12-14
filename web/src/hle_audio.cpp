// AudioOut2 and Ajm (src/libs/libAudio2.cpp, src/libs/audioSpeakerArray.cpp, src/libs/ajm.cpp),
// then Audiodec, Voice, Acm and AudioIn (libAudio.cpp, libVoice.cpp, acm.cpp, audio.cpp).
//
// AudioOut2 is the PS5's grain-based audio output. A game makes a context with a queue of grains
// (usually 256 or 512 samples at 48 kHz), creates channel ports and object ports on it, gives each
// port its PCM for the next grain, reserves a grain with Advance and hands it on with Push. As in
// KytyPS5 the queue drains in real time. Here each channel port plays through a browser audio port
// as stereo, and object ports are panned into one stereo port of their context (KytyPS5 renders
// them with OpenAL). A blocking push on a full queue sleeps the thread until a grain has played.
//
// Ajm is the audio decoder. A game appends jobs to a batch and starts it; as in KytyPS5, each job
// runs as it is appended. ATRAC9 is decoded with LibAtrac9 through KytyPS5's AjmAt9Decoder. MP3,
// AAC and Opus need FFmpeg on the desktop, so here their frames are found as KytyPS5 finds them and
// decoded to silence of the right length.
//
// Audiodec decodes as KytyPS5's does (AAC through Ajm's decoder, ATRAC9 and MP3 to silence), Voice
// keeps its ports without any voice going in or out, Acm computes nothing, as in KytyPS5, and
// AudioIn has no microphone: its ports give silence.

#include "hle_internal.h"

#include "libs/ajm/atrac9_decoder.h"
#include "libs/ajm/decoder.h"
#include "libs/ajm/resampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace WebHle {
namespace {

namespace Ajm = Libs::Audio::Ajm;

constexpr uint64_t kOk = 0;

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

// An int result, as the guest reads it from eax.
Action Ret(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}
Action Ret64(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}

// The 7th and later integer arguments (n counts from 0), on the stack above the return address.
uint64_t StackArg(int n) {
	return Read64(kyty_cpu_get_sp() + 8 * static_cast<uint64_t>(n - 5));
}
// A float argument: lane `lane` of xmm`reg`.
float XmmFloat(int reg, int lane = 0) {
	KytyCpuContext ctx {};
	kyty_cpu_save(&ctx);
	float v = 0;
	std::memcpy(&v, ctx.xmm[reg] + 4 * lane, sizeof(v));
	return v;
}
bool ZeroGuest(uint64_t addr, uint64_t size) {
	const std::vector<uint8_t> zeros(size);
	return WriteBytes(addr, zeros.data(), size);
}
// A guest buffer copied in, at most `max` bytes. Empty for a null or unmapped address.
std::vector<uint8_t> ReadGuest(uint64_t addr, uint64_t size, uint64_t max = 16u << 20) {
	std::vector<uint8_t> data(addr != 0 ? std::min(size, max) : 0);
	if (!data.empty() && kyty_cpu_read(addr, data.data(), data.size()) != 0) {
		data.clear();
	}
	return data;
}
uint32_t CompiledSdkVersion() {
	const uint64_t p = HleContext().proc_param;
	return p != 0 && Read64(p) >= 0x18 ? Read32(p + 0x14) : 0;
}

// --- AudioOut2 (src/libs/libAudio2.cpp) ---

constexpr uint64_t kA2InvalidParam             = 0x80268001u;
constexpr uint64_t kA2OutOfResource            = 0x80268002u;
constexpr uint64_t kA2Busy                     = 0x80268007u;
constexpr uint64_t kA2NotReady                 = 0x80268008u;
constexpr uint64_t kA2InvalidPort              = 0x80268009u;
constexpr uint64_t kA2InvalidPointer           = 0x8026800Cu;
constexpr uint64_t kA2InvalidUser              = 0x80268010u;
constexpr uint64_t kA2PortFull                 = 0x80268012u;
constexpr uint64_t kA2MasteringInvalidApiParam = 0x80268201u;
constexpr uint64_t kA2MasteringInvalidStatesId = 0x80268204u;

constexpr uint32_t kChannelPortsMax = 32;
constexpr uint32_t kObjectPortsMax  = 512;
constexpr uint32_t kPortSlotBits    = 10;
constexpr uint32_t kContextSlotBits = 4;

constexpr uint32_t kAttrPcm        = 0;
constexpr uint32_t kAttrGain       = 1;
constexpr uint32_t kAttrPosition   = 3;
constexpr uint32_t kAttrSpread     = 4;
constexpr uint32_t kAttrAmbisonics = 8;

struct ContextParam {
	uint32_t max_ports;
	uint32_t max_object_ports;
	uint32_t guarantee_object_ports;
	uint32_t queue_depth;
	uint32_t num_grains;
	uint32_t flags;
	uint32_t reserved[10];
};
struct PortParam {
	uint16_t port_type;
	uint16_t pad;
	uint32_t data_format;
	uint32_t sampling_freq;
	uint32_t flags;
	uint64_t user_handle;
	uint32_t reserved[10];
};
struct Attribute {
	uint32_t id;
	int32_t  reserved;
	uint64_t value;
	uint64_t value_size;
};
static_assert(sizeof(ContextParam) == 64 && sizeof(PortParam) == 64 && sizeof(Attribute) == 24);

// SpatialAttributes (src/libs/spatialRenderer.cpp): x to the right, y up, z to the front.
struct Spatial {
	float    x = 0, y = 0, z = 0;
	float    spread     = 0;
	uint32_t ambisonics = UINT32_MAX;
};

struct Port {
	bool                  used        = false;
	uint64_t              handle      = 0;
	uint64_t              context     = 0;
	uint64_t              user        = 0;
	uint16_t              port_type   = 0;
	uint32_t              data_format = 0;
	uint32_t              freq        = 48000;
	uint32_t              samples     = 512;
	bool                  playable    = false; // a data format AudioOut takes
	uint64_t              audio       = 0;     // the browser port a channel port plays through
	std::array<float, 16> gains {};
	Spatial               spatial;
	bool                  attributes_locked = false;
	std::vector<uint8_t>  pcm; // one grain, played by the next push
};

struct A2Context {
	bool              used        = false;
	uint64_t          handle      = 0;
	uint32_t          depth       = 4;
	uint32_t          queued      = 0;
	uint32_t          reserved    = 0;
	uint32_t          grains      = 512;
	uint64_t          last_update = 0;
	uint32_t          max_ports   = 0; // channel slots come first, then object slots
	uint64_t          objects_out = 0; // the browser port the object ports are mixed into
	std::vector<Port> ports;
};

std::array<A2Context, 16> g_contexts;
uint64_t                  g_next_context = 1;
uint64_t                  g_next_port    = 1;
uint64_t                  g_next_user    = 1;
std::vector<uint64_t>     g_users;

struct Latency {
	bool     used       = false;
	uint32_t user_id    = 0;
	uint32_t output     = 0;
	uint32_t latency_us = 0;
};
std::array<Latency, 16> g_latencies;

// Ticks of a sixth of a microsecond: one 48 kHz sample lasts exactly 125 of them.
uint64_t A2Clock() {
	return ElapsedUs() * 6;
}

uint32_t FormatChannels(uint32_t format) {
	const uint32_t channels = (format >> 8u) & 0xffu;
	return channels == 0 ? 2 : std::min(channels, 16u);
}
bool FormatIsS16(uint32_t format) {
	return (format & 0x7fu) == 1;
}
// audioout2_data_format_to_audio_format: float or S16, mono, stereo or 8 channels; float 7.1.4.
bool FormatPlayable(uint32_t format) {
	const uint32_t channels = FormatChannels(format);
	const bool     is_std   = (format & 0x80u) != 0;
	switch (format & 0x7fu) {
		case 0: return channels == 1 || channels == 2 || channels == 8 || (channels == 12 && !is_std);
		case 1: return channels == 1 || channels == 2 || channels == 8;
		default: return false;
	}
}
// The sceAudioOut port type for an AudioOut2 port type.
int AudioOutType(uint16_t port_type) {
	switch (port_type & 0xffu) {
		case 1: return 1;   // BGM
		case 2: return 2;   // voice
		case 3: return 4;   // pad speaker
		case 4: return 3;   // personal
		case 5: return 127; // aux
		case 6: return 10;  // vibration
		default: return 0;  // main
	}
}
bool IsObjectPort(uint16_t port_type) {
	return (port_type & 0xff00u) == 0x0100u;
}
size_t PcmSize(const Port& p) {
	return static_cast<size_t>(p.samples) * FormatChannels(p.data_format) * (FormatIsS16(p.data_format) ? 2 : 4);
}

A2Context* FindContext(uint64_t ctx) {
	for (auto& c: g_contexts) {
		if (c.used && c.handle == ctx) {
			return &c;
		}
	}
	return nullptr;
}
Port* FindPort(uint64_t port) {
	const auto context_slot = (port >> kPortSlotBits) & ((1u << kContextSlotBits) - 1u);
	const auto port_slot    = port & ((1u << kPortSlotBits) - 1u);
	auto&      c            = g_contexts[context_slot];
	if (c.used && port_slot < c.ports.size() && c.ports[port_slot].used && c.ports[port_slot].handle == port) {
		return &c.ports[port_slot];
	}
	return nullptr;
}

// audioout2_update_context_locked: queued grains leave as they would have played.
void UpdateContext(A2Context& c) {
	const uint64_t now = A2Clock();
	if (c.last_update == 0 || c.queued == 0) {
		c.last_update = now;
		return;
	}
	if (now <= c.last_update) {
		return;
	}
	const uint64_t grain   = uint64_t {c.grains} * 125;
	const uint64_t drained = std::min<uint64_t>(c.queued, (now - c.last_update) / grain);
	if (drained == 0) {
		return;
	}
	c.queued -= static_cast<uint32_t>(drained);
	c.last_update += drained * grain;
	if (c.queued == 0) {
		c.last_update = now;
	}
}

float PcmSample(const Port& p, size_t i) {
	if (FormatIsS16(p.data_format)) {
		int16_t v = 0;
		std::memcpy(&v, p.pcm.data() + 2 * i, 2);
		return static_cast<float>(v) / 32768.0f;
	}
	float v = 0;
	std::memcpy(&v, p.pcm.data() + 4 * i, 4);
	return v;
}

// A channel port's grain as stereo with the port's gains: mono on both sides, 7.1 and 7.1.4
// folded down with the LFE left out. Side, back and top speakers come in left, right pairs in
// both the STD and the other layouts.
void PlayChannelPort(const Port& p) {
	const uint32_t     channels = FormatChannels(p.data_format);
	constexpr float    k        = 0.7071f;
	std::vector<float> out(2 * static_cast<size_t>(p.samples));
	for (uint32_t f = 0; f < p.samples; f++) {
		float s[16] = {};
		for (uint32_t ch = 0; ch < channels; ch++) {
			s[ch] = PcmSample(p, static_cast<size_t>(f) * channels + ch) * p.gains[ch];
		}
		if (channels == 1) {
			out[2 * f] = out[2 * f + 1] = s[0];
		} else if (channels == 2) {
			out[2 * f]     = s[0];
			out[2 * f + 1] = s[1];
		} else {
			out[2 * f]     = s[0] + k * (s[2] + s[4] + s[6] + s[8] + s[10]);
			out[2 * f + 1] = s[1] + k * (s[2] + s[5] + s[7] + s[9] + s[11]);
		}
	}
	QueueStereoAudio(p.audio, out.data(), p.samples);
}

// An object's gains on the left and right speakers. A positioned object is panned at constant
// power by its direction, toward the middle as its spread widens. An ambisonic component is
// decoded to two virtual cardioids facing left and right: only W and Y reach them.
void ObjectGains(const Spatial& s, float* left, float* right) {
	if (s.ambisonics != UINT32_MAX) {
		const uint32_t c = s.ambisonics; // FuMa W X Y Z ... from 0, ACN W Y Z X ... from 64
		if (c == 0) {
			*left = *right = 0.7071f; // FuMa W is 3 dB down
		} else if (c == 64) {
			*left = *right = 0.5f;
		} else if (c == 2 || c == 65) {
			*left  = 0.5f;
			*right = -0.5f;
		} else {
			*left = *right = 0;
		}
		return;
	}
	const float length = std::sqrt(s.x * s.x + s.y * s.y + s.z * s.z);
	float       pan    = length > 1e-6f ? std::clamp(s.x / length, -1.0f, 1.0f) : 0.0f;
	pan *= 1.0f - std::min(s.spread / (2 * std::numbers::pi_v<float>), 1.0f);
	const float angle = (pan + 1) * std::numbers::pi_v<float> / 4;
	*left             = std::cos(angle);
	*right            = std::sin(angle);
}

// audioout2_queue_context_audio: a push plays each port's PCM once, so a port the game stops
// feeding falls silent.
void PlayContext(A2Context& c) {
	std::vector<float> mix;
	for (size_t i = 0; i < c.ports.size(); i++) {
		Port& p = c.ports[i];
		if (p.used && !p.pcm.empty()) {
			if (i >= c.max_ports) {
				if (mix.empty()) {
					mix.assign(2 * static_cast<size_t>(c.grains), 0.0f);
				}
				float left = 0, right = 0;
				ObjectGains(p.spatial, &left, &right);
				left *= p.gains[0];
				right *= p.gains[0];
				for (uint32_t f = 0; f < p.samples && f < c.grains; f++) {
					const float v = PcmSample(p, f);
					mix[2 * f] += v * left;
					mix[2 * f + 1] += v * right;
				}
			} else if (p.audio != 0) {
				PlayChannelPort(p);
			}
		}
		p.pcm.clear();
	}
	if (!mix.empty() && c.objects_out != 0) {
		QueueStereoAudio(c.objects_out, mix.data(), c.grains);
	}
}

HLE(A2Initialize) {
	return Ret(r, kOk);
}
HLE(A2ContextResetParam) { // (SceAudioOut2ContextParam*)
	ContextParam p {};
	p.max_ports   = 8;
	p.queue_depth = 1;
	p.num_grains  = 256;
	return Ret(r, WriteStruct(a[0], p) ? kOk : kA2InvalidParam);
}
bool ValidCapacity(const ContextParam& p) {
	return p.max_ports <= kChannelPortsMax && p.max_object_ports <= kObjectPortsMax &&
	       p.guarantee_object_ports <= p.max_object_ports;
}
HLE(A2ContextQueryMemory) { // (const SceAudioOut2ContextParam*, size_t* size)
	ContextParam p {};
	if (!ReadStruct(a[0], &p) || a[1] == 0 || !ValidCapacity(p)) {
		return Ret(r, kA2InvalidParam);
	}
	const uint64_t depth = p.queue_depth == 0 ? 4 : p.queue_depth;
	return Ret(r, Write64(a[1], 0x10000 + depth * 0x590) ? kOk : kA2InvalidParam);
}
HLE(A2ContextCreate) { // (const SceAudioOut2ContextParam*, void* buffer, size_t size, handle*)
	ContextParam p {};
	if (!ReadStruct(a[0], &p) || a[3] == 0 || !ValidCapacity(p)) {
		return Ret(r, kA2InvalidParam);
	}
	const uint32_t grains = p.num_grains == 0 ? 512 : p.num_grains;
	auto it = std::find_if(g_contexts.begin(), g_contexts.end(), [](const A2Context& c) { return !c.used; });
	if (it == g_contexts.end()) {
		return Ret(r, kA2OutOfResource);
	}
	uint64_t objects_out = 0;
	if (p.max_object_ports != 0) {
		objects_out = OpenStereoAudioPort(0, grains, 48000);
		if (objects_out == 0) {
			return Ret(r, kA2OutOfResource);
		}
	}
	A2Context& c  = *it;
	c             = {};
	c.used        = true;
	c.handle      = g_next_context++;
	c.depth       = p.queue_depth == 0 ? 4 : p.queue_depth;
	c.grains      = grains;
	c.last_update = A2Clock();
	c.max_ports   = p.max_ports;
	c.objects_out = objects_out;
	c.ports.resize(static_cast<size_t>(p.max_ports) + p.max_object_ports);
	Write64(a[3], c.handle);
	std::printf("AudioOut2: context %llu, a queue of %u grains of %u samples, %u channel and %u object ports\n",
	            static_cast<unsigned long long>(c.handle), c.depth, grains, p.max_ports, p.max_object_ports);
	return Ret(r, kOk);
}
HLE(A2ContextDestroy) { // (ctx)
	if (A2Context* c = FindContext(a[0]); c != nullptr) {
		for (const Port& p: c->ports) {
			if (p.used && p.audio != 0) {
				CloseAudioPort(p.audio);
			}
		}
		if (c->objects_out != 0) {
			CloseAudioPort(c->objects_out);
		}
		*c = {};
	}
	return Ret(r, kOk);
}
HLE(A2ContextSetAttributes) { // (ctx, const SceAudioOut2Attribute*, num)
	return Ret(r, a[2] != 0 && a[1] == 0 ? kA2InvalidParam : kOk);
}
// Advance reserves a grain. A full queue changes nothing and keeps the port attributes locked.
HLE(A2ContextAdvance) { // (ctx)
	A2Context* c = FindContext(a[0]);
	if (c == nullptr) {
		return Ret(r, kA2InvalidParam);
	}
	UpdateContext(*c);
	if (c->queued + c->reserved >= c->depth) {
		return Ret(r, kA2NotReady);
	}
	c->reserved++;
	for (auto& p: c->ports) {
		p.attributes_locked = false;
	}
	return Ret(r, kOk);
}
// A push commits the reserved grains with the ports' PCM; without a reservation the PCM waits for
// the next grain. A blocking push returns once a queue entry is free: where KytyPS5 sleeps a
// grain at a time, the thread here sleeps until the oldest grain has played.
HLE(A2ContextPush) { // (ctx, blocking)
	const auto blocking = static_cast<uint32_t>(a[1]);
	if (blocking > 1) {
		return Ret(r, kA2InvalidParam);
	}
	A2Context* c = FindContext(a[0]);
	if (c == nullptr) {
		return Ret(r, kA2InvalidParam);
	}
	UpdateContext(*c);
	const uint32_t reserved = std::exchange(c->reserved, 0u);
	if (reserved != 0) {
		c->queued = std::min(c->queued + reserved, c->depth);
		PlayContext(*c);
	}
	*r = kOk;
	if (blocking != 0 && c->queued >= c->depth) {
		const uint64_t grain = uint64_t {c->grains} * 125;
		SleepUntilUs((c->last_update + grain + 5) / 6);
		return Action::Yield;
	}
	return Action::Return;
}
HLE(A2ContextGetQueueLevel) { // (ctx, uint32_t* level, uint32_t* available)
	if (a[1] == 0 && a[2] == 0) {
		return Ret(r, kA2InvalidParam);
	}
	A2Context* c = FindContext(a[0]);
	if (c == nullptr) {
		return Ret(r, kA2InvalidParam);
	}
	UpdateContext(*c);
	const uint32_t level = c->queued + c->reserved;
	if (a[1] != 0) {
		Write32(a[1], level);
	}
	if (a[2] != 0) {
		Write32(a[2], c->depth - level);
	}
	return Ret(r, level < c->depth ? kOk : kA2NotReady);
}
HLE(A2PortCreate) { // (ctx, const SceAudioOut2PortParam*, SceAudioOut2PortHandle*)
	PortParam param {};
	if (!ReadStruct(a[1], &param) || a[2] == 0) {
		return Ret(r, kA2InvalidParam);
	}
	const bool playable  = FormatPlayable(param.data_format);
	const bool is_object = IsObjectPort(param.port_type);
	A2Context* c         = FindContext(a[0]);
	if (c == nullptr) {
		return Ret(r, kA2InvalidParam);
	}
	if (is_object && (param.port_type != 0x100 || param.sampling_freq != 48000 || !playable ||
	                  FormatChannels(param.data_format) != 1)) {
		return Ret(r, kA2InvalidParam);
	}
	if (std::find(g_users.begin(), g_users.end(), param.user_handle) == g_users.end()) {
		return Ret(r, kA2InvalidParam);
	}
	const size_t first = is_object ? c->max_ports : 0;
	const size_t last  = is_object ? c->ports.size() : c->max_ports;
	size_t       slot  = first;
	while (slot < last && c->ports[slot].used) {
		slot++;
	}
	if (slot >= last) {
		return Ret(r, kA2PortFull);
	}
	const uint64_t serial       = g_next_port++;
	const uint64_t context_slot = static_cast<uint64_t>(c - g_contexts.data());
	Port&          p            = c->ports[slot];
	p                           = {};
	p.used                      = true;
	p.handle      = (serial << (kPortSlotBits + kContextSlotBits)) | (context_slot << kPortSlotBits) | slot;
	p.context     = c->handle;
	p.user        = param.user_handle;
	p.port_type   = param.port_type;
	p.data_format = param.data_format;
	p.freq        = param.sampling_freq;
	p.samples     = c->grains;
	p.playable    = playable;
	p.gains.fill(1.0f);
	if (playable && !is_object) {
		p.audio = OpenStereoAudioPort(AudioOutType(param.port_type), p.samples, p.freq);
	}
	Write64(a[2], p.handle);
	if (serial <= 16) {
		std::printf("AudioOut2: port 0x%llx, type 0x%x, format 0x%x, %u Hz\n", static_cast<unsigned long long>(p.handle),
		            param.port_type, param.data_format, param.sampling_freq);
	}
	return Ret(r, kOk);
}
HLE(A2PortDestroy) { // (port)
	if (Port* p = FindPort(a[0]); p != nullptr) {
		if (p->audio != 0) {
			CloseAudioPort(p->audio);
		}
		*p = {};
	}
	return Ret(r, kOk);
}
HLE(A2PortSetAttributes) { // (port, const SceAudioOut2Attribute*, num)
	const auto num = static_cast<uint32_t>(a[2]);
	if (num != 0 && a[1] == 0) {
		return Ret(r, kA2InvalidParam);
	}
	Port* p = FindPort(a[0]);
	if (p == nullptr) {
		return Ret(r, kA2InvalidPort);
	}
	uint64_t pcm_data = 0;
	auto     gains    = p->gains;
	auto     spatial  = p->spatial;
	uint32_t seen     = 0;
	for (uint32_t i = 0; i < num; i++) {
		Attribute attr {};
		if (!ReadStruct(a[1] + sizeof(Attribute) * i, &attr)) {
			return Ret(r, kA2InvalidParam);
		}
		const uint32_t id = attr.id;
		if (id != kAttrPcm && id != kAttrGain && id != kAttrPosition && id != kAttrSpread && id != kAttrAmbisonics) {
			continue;
		}
		if ((seen & (1u << id)) != 0) {
			return Ret(r, kA2InvalidParam);
		}
		seen |= 1u << id;
		if (id != kAttrPcm && p->attributes_locked) {
			continue;
		}
		if (id != kAttrPcm && id != kAttrGain && !IsObjectPort(p->port_type)) {
			return Ret(r, kA2InvalidParam);
		}
		if (attr.value == 0) {
			return Ret(r, kA2InvalidParam);
		}
		switch (id) {
			case kAttrPcm:
				if (attr.value_size < 8) {
					return Ret(r, kA2InvalidParam);
				}
				pcm_data = Read64(attr.value);
				break;
			case kAttrGain: {
				const uint32_t channels = FormatChannels(p->data_format);
				if (attr.value_size != channels * sizeof(float) ||
				    kyty_cpu_read(attr.value, gains.data(), attr.value_size) != 0) {
					return Ret(r, kA2InvalidParam);
				}
				for (uint32_t ch = 0; ch < channels; ch++) {
					if (!std::isfinite(gains[ch]) || gains[ch] < 0.0f) {
						return Ret(r, kA2InvalidParam);
					}
				}
				break;
			}
			case kAttrPosition: {
				float xyz[3] = {};
				if (attr.value_size != sizeof(xyz) || kyty_cpu_read(attr.value, xyz, sizeof(xyz)) != 0 ||
				    !std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) {
					return Ret(r, kA2InvalidParam);
				}
				spatial.x = xyz[0];
				spatial.y = xyz[1];
				spatial.z = xyz[2];
				break;
			}
			case kAttrSpread: {
				float angle = 0;
				if (attr.value_size != sizeof(angle) || kyty_cpu_read(attr.value, &angle, sizeof(angle)) != 0 ||
				    !std::isfinite(angle) || angle < 0) {
					return Ret(r, kA2InvalidParam);
				}
				spatial.spread = std::min(angle, 2 * std::numbers::pi_v<float>);
				break;
			}
			case kAttrAmbisonics: {
				uint32_t v = 0;
				if (attr.value_size != sizeof(v) || kyty_cpu_read(attr.value, &v, sizeof(v)) != 0 ||
				    !(v == UINT32_MAX || v < 16 || (v >= 64 && v < 100))) {
					return Ret(r, kA2InvalidParam);
				}
				spatial.ambisonics = v;
				break;
			}
			default: break;
		}
	}
	p->gains   = gains;
	p->spatial = spatial;
	if ((seen & (1u << kAttrPcm)) != 0) {
		p->pcm.clear();
		if (pcm_data != 0 && p->playable) {
			p->pcm.resize(PcmSize(*p));
			if (kyty_cpu_read(pcm_data, p->pcm.data(), p->pcm.size()) != 0) {
				p->pcm.clear();
			}
		}
		p->attributes_locked = IsObjectPort(p->port_type);
	}
	return Ret(r, kOk);
}
HLE(A2PortGetState) { // (port, SceAudioOut2PortState*)
	if (a[1] == 0) {
		return Ret(r, kA2InvalidPointer);
	}
	// GetPortOutput for KytyPS5's default output (TV speakers, stereo, no 3D audio).
	uint16_t output = 1, route_channels = 2;
	int16_t  volume   = -1;
	uint8_t  channels = 2;
	if (const Port* p = FindPort(a[0]); p != nullptr) {
		const int type = AudioOutType(p->port_type);
		if (type == 3) {
			output = route_channels = 0;
		} else if (type == 4) {
			output = 4, route_channels = 1, volume = 127;
		} else if (type == 10) {
			output = 4;
		}
		channels = static_cast<uint8_t>(IsObjectPort(p->port_type)
		                                    ? route_channels
		                                    : std::min<uint32_t>(FormatChannels(p->data_format), route_channels));
	}
	uint8_t state[64] = {}; // output u16, channels u8, pad, volume s16, reroute counter u16, flags u32
	std::memcpy(state, &output, 2);
	state[2] = channels;
	std::memcpy(state + 4, &volume, 2);
	return Ret(r, WriteBytes(a[1], state, sizeof(state)) ? kOk : kA2InvalidPointer);
}
HLE(A2GetSystemState) { // (SceAudioOut2SystemState*)
	const float loudness = -70.0f; // AUDIO_OUT_STATE_LOUDNESS_MIN
	return Ret(r, WriteBytes(a[0], &loudness, sizeof(loudness)) ? kOk : kA2InvalidParam);
}
HLE(A2UserCreate) { // (user id, SceAudioOut2UserHandle*)
	if (a[1] == 0) {
		return Ret(r, kA2InvalidParam);
	}
	const uint64_t handle = g_next_user++;
	g_users.push_back(handle);
	Write64(a[1], handle);
	return Ret(r, kOk);
}
HLE(A2UserDestroy) { // (handle)
	auto it = std::find(g_users.begin(), g_users.end(), a[0]);
	if (it == g_users.end()) {
		return Ret(r, kA2InvalidParam);
	}
	for (const auto& c: g_contexts) {
		for (const Port& p: c.ports) {
			if (p.used && p.user == a[0]) {
				return Ret(r, kA2Busy);
			}
		}
	}
	g_users.erase(it);
	return Ret(r, kOk);
}
HLE(A2UserGetSupportedAttributes) { // (handle, uint32_t* context attributes, uint32_t* port attributes)
	if (a[1] == 0 && a[2] == 0) {
		return Ret(r, kA2InvalidParam);
	}
	// Games built before SDK 9.00 lack the later debug, height and proximity attributes.
	const bool sdk_9 = CompiledSdkVersion() >= 0x09000000;
	if (std::find(g_users.begin(), g_users.end(), a[0]) == g_users.end()) {
		return Ret(r, kA2InvalidUser);
	}
	if (a[1] != 0) {
		Write32(a[1], sdk_9 ? 0x13 : 0x3);
	}
	if (a[2] != 0) {
		Write32(a[2], sdk_9 ? 0xe53 : 0xe53 & 0x7ff);
	}
	return Ret(r, kOk);
}
HLE(A2GetSpeakerInfo) { // (SceAudioOut2SpeakerInfo*, flags)
	if (a[0] == 0) {
		return Ret(r, kA2InvalidPointer);
	}
	if (static_cast<uint32_t>(a[1]) > 1) {
		return Ret(r, kA2InvalidParam);
	}
	// KytyPS5's default: TV speakers in stereo. Angles are counterclockwise; -360 means none.
	uint8_t        info[80] = {};
	const uint32_t bits     = 3;
	std::memcpy(info + 4, &bits, 4);
	for (int i = 0; i < 16; i++) {
		const int16_t angle[2] = {static_cast<int16_t>(i == 0 ? 30 : i == 1 ? -30 : -360),
		                          static_cast<int16_t>(i < 2 ? 0 : -360)};
		std::memcpy(info + 16 + 4 * i, angle, 4);
	}
	return Ret(r, WriteBytes(a[0], info, sizeof(info)) ? kOk : kA2InvalidPointer);
}
HLE(A2Set3DLatency) { // (user id, output, latency in us)
	const auto user_id = static_cast<uint32_t>(a[0]);
	const auto output  = static_cast<uint32_t>(a[1]);
	if (output > 2) { // AUDIO_OUT2_MASTERING_OUTPUT_RECORDING
		return Ret(r, kA2InvalidParam);
	}
	Latency* free_slot = nullptr;
	for (auto& l: g_latencies) {
		if (l.used && l.user_id == user_id && l.output == output) {
			l.latency_us = static_cast<uint32_t>(a[2]);
			return Ret(r, kOk);
		}
		if (!l.used && free_slot == nullptr) {
			free_slot = &l;
		}
	}
	if (free_slot == nullptr) {
		return Ret(r, kA2PortFull);
	}
	*free_slot = {true, user_id, output, static_cast<uint32_t>(a[2])};
	return Ret(r, kOk);
}
HLE(A2MasteringGetState) { // (SceAudioOut2MasteringStatesHeader*, output, user)
	if (a[0] == 0) {
		return Ret(r, kA2MasteringInvalidApiParam);
	}
	// The states: header, compressor states, limiter states; each part starts with {id, size}.
	const uint32_t states_id = Read32(a[0]);
	uint32_t       total = 0, compressor_id = 0, compressor_size = 0;
	if (states_id == 1) {
		total = 336, compressor_id = 0x01010001, compressor_size = 208;
	} else if (states_id == 2) {
		total = 400, compressor_id = 0x01020001, compressor_size = 272;
	} else {
		return Ret(r, kA2MasteringInvalidStatesId);
	}
	std::vector<uint8_t> states(total);
	const uint32_t       limiter[2]    = {0x01010003, 112};
	const uint32_t       compressor[2] = {compressor_id, compressor_size};
	std::memcpy(states.data(), &states_id, 4);
	std::memcpy(states.data() + 16, compressor, 8);
	std::memcpy(states.data() + 16 + compressor_size, limiter, 8);
	return Ret(r, WriteBytes(a[0], states.data(), states.size()) ? kOk : kA2MasteringInvalidApiParam);
}

// --- Speaker arrays (src/libs/audioSpeakerArray.cpp): panning gains (VBAP) and ambisonic
// decoding for a layout of speakers the game describes ---

constexpr double   kPi          = std::numbers::pi;
constexpr float    kEps         = 1e-5f;
constexpr unsigned kMaxSpeakers = 32;
using Gains                     = std::array<float, kMaxSpeakers>;

struct Position {
	float x = 0, y = 0, z = 0;

	[[nodiscard]] bool     IsFinite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
	[[nodiscard]] double   Length() const { return std::hypot(double(x), double(y), double(z)); }
	[[nodiscard]] Position operator/(double d) const { return {float(x / d), float(y / d), float(z / d)}; }
};
float Dot(Position a, Position b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}
Position Cross(Position a, Position b) {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct Triangle {
	std::array<unsigned, 3> speakers;
	std::array<Position, 3> inverse;
};

struct SpeakerArray {
	struct Azimuth {
		double   angle;
		unsigned speaker;
	};
	std::vector<Position> speakers;
	std::vector<Azimuth>  ring;
	std::vector<Triangle> hull;
	float                 correction    = 0;
	uint32_t              first_channel = 0;
	std::vector<Gains>    decoder;

	bool SetLayout(std::span<const Position> positions, bool is_3d, uint32_t correction_type, float correction_gain);
	void BuildHull();
	void Pan(Position direction, float diffuse, bool height_aware, std::span<float> gains) const;
	void BuildDecoder(bool fuma, bool height_aware);
};

bool SpeakerArray::SetLayout(std::span<const Position> positions, bool is_3d, uint32_t correction_type,
                             float correction_gain) {
	if (positions.size() < (is_3d ? 4u : 2u) || positions.size() > kMaxSpeakers || correction_type > 1) {
		return false;
	}
	if (correction_type == 1) {
		if (!std::isfinite(correction_gain) || correction_gain < 0) {
			return false;
		}
		correction = correction_gain;
	}
	const float max_dot = positions.size() == 2 ? float(std::cos(5 * kPi / 180)) : 1 - kEps;
	for (auto p: positions) {
		if (!p.IsFinite()) {
			return false;
		}
		if (!is_3d) {
			p.y = 0;
		}
		const double length = p.Length();
		if (length == 0) {
			return false;
		}
		p = p / length;
		if (std::ranges::any_of(speakers, [&](Position s) { return Dot(p, s) > max_dot; })) {
			return false;
		}
		speakers.push_back(p);
	}
	if (is_3d) {
		BuildHull();
		if (hull.empty()) {
			return false;
		}
	} else {
		const auto [left, right] = std::ranges::minmax(speakers, {}, &Position::x);
		if (left.x > 0 || right.x < 0) {
			return false;
		}
	}
	// The lowest tier also handles directions below an open 3D array.
	const auto bottom = std::ranges::min(speakers, {}, &Position::y).y;
	for (unsigned i = 0; i < speakers.size(); ++i) {
		const auto p = speakers[i];
		if (p.y <= bottom + kEps) {
			ring.push_back({std::atan2(p.x, p.z), i});
		}
	}
	std::ranges::sort(ring, {}, &Azimuth::angle);
	return true;
}

void SpeakerArray::BuildHull() {
	// A supporting face has a plane n.p = 1 with every speaker on or behind it. Flat polygonal
	// faces are triangulated as a fan about their first vertex.
	for (unsigned i = 0; i < speakers.size(); ++i) {
		for (unsigned j = i + 1; j < speakers.size(); ++j) {
			for (unsigned k = j + 1; k < speakers.size(); ++k) {
				const auto  a   = speakers[i], b = speakers[j], c = speakers[k];
				const auto  bc  = Cross(b, c);
				const float det = Dot(a, bc);
				if (std::abs(det) < kEps) {
					continue;
				}
				const Triangle face {{i, j, k}, {bc / det, Cross(c, a) / det, Cross(a, b) / det}};
				bool           behind = false, valid = true;
				for (unsigned v = 0; v < speakers.size(); ++v) {
					if (v == i || v == j || v == k) {
						continue;
					}
					const auto  p    = speakers[v];
					const float w    = Dot(face.inverse[0], p);
					const float side = w + Dot(face.inverse[1], p) + Dot(face.inverse[2], p) - 1;
					if (side > kEps || (side >= -kEps && (v < i || w < -kEps))) {
						valid = false;
						break;
					}
					behind |= side < -kEps;
				}
				if (valid && behind) {
					hull.push_back(face);
				}
			}
		}
	}
}

void SpeakerArray::Pan(Position dir, float diffuse, bool height_aware, std::span<float> gains) const {
	std::ranges::fill(gains, 0);
	bool in_hull = false;
	for (const auto& face: hull) {
		const std::array w {Dot(dir, face.inverse[0]), Dot(dir, face.inverse[1]), Dot(dir, face.inverse[2])};
		if (std::ranges::min(w) < -kEps) {
			continue;
		}
		for (size_t j = 0; j < 3; ++j) {
			gains[face.speakers[j]] = std::max(0.f, w[j]);
		}
		in_hull = true;
		break;
	}
	if (!in_hull) {
		const auto angle = std::atan2(double(dir.x), double(dir.z));
		auto       right = std::ranges::upper_bound(ring, angle, {}, &Azimuth::angle);
		auto       left  = right == ring.begin() ? ring.end() - 1 : right - 1;
		if (right == ring.end()) {
			right = ring.begin();
		}
		const auto gap    = right->angle - left->angle + (right <= left ? 2 * kPi : 0);
		const auto offset = angle - left->angle + (angle < left->angle ? 2 * kPi : 0);
		// Across a gap of half a circle or more the two vectors have no positive basis:
		// interpolate at constant power along that uncovered arc.
		if (gap >= kPi - kEps) {
			gains[left->speaker] = float(std::cos(kPi / 2 * offset / gap));
			gains[right->speaker] += float(std::sin(kPi / 2 * offset / gap));
		} else {
			gains[left->speaker]  = float(std::sin(gap - offset));
			gains[right->speaker] = float(std::sin(offset));
		}
		if (height_aware && correction > 0 && !hull.empty()) {
			// Fold the virtual bottom speaker onto the lowest tier.
			const float horizontal = std::hypot(dir.x, dir.z);
			const float bottom     = correction * std::max(0.f, -dir.y) / std::sqrt(float(ring.size()));
			for (const auto& s: ring) {
				gains[s.speaker] = horizontal * gains[s.speaker] + bottom;
			}
		}
	}
	double power = 0;
	for (float g: gains) {
		power += double(g) * g;
	}
	const double direct  = power > 0 ? (1 - diffuse) / power : 0;
	const float  ambient = diffuse / float(gains.size());
	for (auto& gain: gains) {
		gain = static_cast<float>(std::sqrt(direct * gain * gain + ambient));
	}
}

// Real SN3D spherical harmonics, without the Condon-Shortley phase. The factor 2n+1 converts the
// encoding basis to its dual for spherical integration.
std::array<double, 36> DecodeBasis(double azimuth, double y) {
	std::array<double, 36> basis {};
	double                 diagonal = 1;
	for (int m = 0; m <= 5; ++m) {
		double prev = 0, p = diagonal;
		for (int n = m; n <= 5; ++n) {
			const double scale =
			    (2 * n + 1) * std::sqrt((m ? 2. : 1.) * std::tgamma(n - m + 1) / std::tgamma(n + m + 1));
			const int center  = n * (n + 1);
			basis[center + m] = scale * p * std::cos(m * azimuth);
			if (m) {
				basis[center - m] = scale * p * std::sin(m * azimuth);
			}
			const double next = ((2 * n + 1) * y * p - (n + m) * prev) / (n - m + 1);
			prev              = p;
			p                 = next;
		}
		diagonal *= (2 * m + 1) * std::sqrt(1 - y * y);
	}
	return basis;
}

void SpeakerArray::BuildDecoder(bool fuma, bool height_aware) {
	// Project this layout's VBAP gains onto the harmonics once at creation. Sampling uniformly in
	// sin(elevation) gives every cell equal solid angle.
	constexpr int rings = 24, slices = 48;
	first_channel       = fuma ? 0 : 64;
	decoder.resize(fuma ? 16 : 36);
	constexpr int fuma_to_acn[] = {0, 3, 1, 2, 6, 7, 5, 8, 4, 12, 13, 11, 14, 10, 15, 9};
	// MaxN to SN3D scale for W and the second and third order FuMa components.
	const double fuma_scale[] = {std::sqrt(2.),       1, 1, 1, 1, std::sqrt(.75), std::sqrt(.75), std::sqrt(.75),
	                             std::sqrt(.75),      1, std::sqrt(32. / 45),     std::sqrt(32. / 45),
	                             std::sqrt(5.) / 3,   std::sqrt(5.) / 3,          std::sqrt(5. / 8),
	                             std::sqrt(5. / 8)};
	for (int r = 0; r < rings; ++r) {
		const double y = (2 * r + 1.) / rings - 1;
		const double h = std::sqrt(1 - y * y);
		for (int s = 0; s < slices; ++s) {
			const double az    = (s + .5) * 2 * kPi / slices;
			const auto   basis = DecodeBasis(az, y);
			Gains        gains {};
			Pan({float(-h * std::sin(az)), float(y), float(h * std::cos(az))}, 0, height_aware,
			    std::span(gains).first(speakers.size()));
			for (size_t ch = 0; ch < decoder.size(); ++ch) {
				const double weight = fuma ? basis[fuma_to_acn[ch]] * fuma_scale[ch] : basis[ch];
				for (size_t i = 0; i < speakers.size(); ++i) {
					decoder[ch][i] += float(weight / (rings * slices) * gains[i]);
				}
			}
		}
	}
}

std::unordered_map<uint64_t, SpeakerArray> g_speaker_arrays; // by the guest buffer it lives in

uint64_t SpeakerArrayMemorySize(uint32_t count, bool is_3d, bool is_ambisonics) {
	return 0x400 + uint64_t {std::clamp(count, 1u, kMaxSpeakers)} * (is_ambisonics ? 0x100 : 0x40) +
	       (is_3d ? 0x200 : 0);
}
HLE(A2GetSpeakerArrayMemorySize) { // (count, is_3d, is_ambisonics)
	return Ret64(r, SpeakerArrayMemorySize(static_cast<uint32_t>(a[0]), (a[1] & 0xff) != 0, (a[2] & 0xff) != 0));
}
HLE(A2SpeakerArrayCreate) { // (handle*, const SceAudioOut2SpeakerArrayParam*, const AmbisonicsDecodeParam*)
	struct {
		uint64_t positions;
		uint32_t count;
		uint8_t  is_3d;
		uint8_t  pad[3];
		uint64_t buffer;
		uint64_t size;
		uint32_t correction_type;
		float    correction_gain;
		uint32_t reserved[6];
	} p {};
	struct {
		uint32_t ordering;
		uint8_t  height_aware;
		uint8_t  pad[3];
		uint32_t reserved[6];
	} ambi {};
	static_assert(sizeof(p) == 64 && sizeof(ambi) == 32);
	const bool has_ambi = a[2] != 0;
	if (a[0] == 0 || !ReadStruct(a[1], &p) || p.buffer == 0 || (has_ambi && (!ReadStruct(a[2], &ambi) || ambi.ordering > 1)) ||
	    p.size < SpeakerArrayMemorySize(p.count, p.is_3d != 0, has_ambi) || p.positions == 0 || p.count > kMaxSpeakers) {
		return Ret(r, kA2InvalidParam);
	}
	std::vector<Position> positions(p.count);
	if (p.count != 0 && kyty_cpu_read(p.positions, positions.data(), sizeof(Position) * p.count) != 0) {
		return Ret(r, kA2InvalidParam);
	}
	SpeakerArray array;
	if (!array.SetLayout(positions, p.is_3d != 0, p.correction_type, p.correction_gain)) {
		return Ret(r, kA2InvalidParam);
	}
	if (has_ambi) {
		array.BuildDecoder(ambi.ordering == 1, ambi.height_aware != 0);
	}
	if (!g_speaker_arrays.try_emplace(p.buffer, std::move(array)).second) {
		return Ret(r, kA2InvalidParam);
	}
	Write64(a[0], p.buffer);
	return Ret(r, kOk);
}
HLE(A2SpeakerArrayDestroy) { // (handle)
	return Ret(r, g_speaker_arrays.erase(a[0]) != 0 ? kOk : kA2InvalidParam);
}
// (handle, SceAudioOut2Position pos in xmm0 and xmm1, float spread in xmm2, float* gains, count,
// bool height_aware, float radius in xmm3)
HLE(A2GetSpeakerArrayCoefficients) {
	const Position pos {XmmFloat(0, 0), XmmFloat(0, 1), XmmFloat(1, 0)};
	const float    spread = XmmFloat(2), radius = XmmFloat(3);
	const auto     count  = static_cast<uint32_t>(a[2]);
	auto           it     = g_speaker_arrays.find(a[0]);
	if (it == g_speaker_arrays.end() || a[1] == 0 || count != it->second.speakers.size() || !pos.IsFinite() ||
	    !std::isfinite(spread) || spread < 0 || !(radius >= .1f && radius <= 2)) {
		return Ret(r, kA2InvalidParam);
	}
	const double distance = pos.Length();
	const float  diffuse  = std::clamp(std::max(spread / float(2 * kPi), float(1 - distance / radius)), 0.f, 1.f);
	Gains        gains {};
	it->second.Pan(distance != 0 ? pos / distance : Position {}, diffuse, (a[3] & 0xff) != 0,
	               std::span(gains).first(count));
	return Ret(r, WriteBytes(a[1], gains.data(), sizeof(float) * count) ? kOk : kA2InvalidParam);
}
HLE(A2GetSpeakerArrayAmbisonicsCoefficients) { // (handle, channel, float* gains, count)
	const auto count = static_cast<uint32_t>(a[3]);
	auto       it    = g_speaker_arrays.find(a[0]);
	if (it == g_speaker_arrays.end() || a[2] == 0 || count != it->second.speakers.size()) {
		return Ret(r, kA2InvalidParam);
	}
	const uint32_t row = static_cast<uint32_t>(a[1]) - it->second.first_channel;
	if (row >= it->second.decoder.size()) {
		return Ret(r, kA2InvalidParam);
	}
	return Ret(r, WriteBytes(a[2], it->second.decoder[row].data(), sizeof(float) * count) ? kOk : kA2InvalidParam);
}

// --- Ajm (src/libs/ajm.cpp) ---

constexpr uint64_t kAjmInvalidContext    = 0x80930002u;
constexpr uint64_t kAjmInvalidParameter  = 0x80930005u;
constexpr uint64_t kAjmCodecNotSupported = 0x80930008u;
constexpr uint64_t kAjmJobCreation       = 0x80930012u;

constexpr uint32_t kCodecMp3    = 0;
constexpr uint32_t kCodecAt9    = 1;
constexpr uint32_t kCodecAac    = 2;
constexpr uint32_t kCodecNewAbi = 14;
constexpr uint32_t kCodecOpus   = 24;

constexpr uint64_t kJobControlSize     = 48;
constexpr uint64_t kJobRunSize         = 64;
constexpr uint64_t kJobStatisticsSize  = 4 + 12 + 8 + kJobRunSize;
constexpr uint64_t kJobSetResampleSize = 8 + 4 + 12 + kJobControlSize;

constexpr uint64_t kRunGetCodecInfo      = 1ull << 11u;
constexpr uint64_t kRunMultipleFrames    = 1ull << 12u;
constexpr uint64_t kControlReset         = 1ull << 13u;
constexpr uint64_t kControlInitialize    = 1ull << 14u;
constexpr uint64_t kControlResample      = 1ull << 15u;
constexpr uint64_t kControlResampleEx    = 1ull << 16u;
constexpr uint64_t kSidebandResampleInfo = 1ull << 44u;
constexpr uint64_t kSidebandGapless      = 1ull << 45u;
constexpr uint64_t kSidebandFormat       = 1ull << 46u;
constexpr uint64_t kSidebandStream       = 1ull << 47u;

constexpr size_t kResultSize       = 8;  // AjmSidebandResult
constexpr size_t kStreamSize       = 16; // AjmSidebandStream
constexpr size_t kMFrameSize       = 8;  // AjmSidebandMFrame
constexpr size_t kFormatSize       = sizeof(Ajm::AjmSidebandFormat);
constexpr size_t kGaplessSize      = sizeof(Ajm::AjmSidebandGaplessDecode);
constexpr size_t kResampleInfoSize = sizeof(Ajm::AjmSidebandResampleInfo);
constexpr size_t kMaxSideband      = 1u << 20;

const char* CodecName(uint32_t codec) {
	switch (codec) {
		case kCodecMp3: return "MP3 decoder";
		case kCodecAt9: return "ATRAC9 decoder";
		case kCodecAac: return "MPEG4-AAC decoder";
		case 3: return "CELP8 decoder";
		case 4: return "CELP8 encoder";
		case 12: return "CELP16 decoder";
		case 13: return "CELP16 encoder";
		case 22: return "HE-VAG decoder";
		case 23: return "LPCM decoder";
		case kCodecOpus: return "Opus decoder";
		default: return "unknown codec";
	}
}
bool CodecIsValid(uint32_t codec) {
	switch (codec) {
		case kCodecMp3:
		case kCodecAt9:
		case kCodecAac:
		case 3:
		case 4:
		case 12:
		case 13:
		case kCodecNewAbi:
		case 22:
		case 23:
		case kCodecOpus: return true;
		default: return false;
	}
}
bool CodecIsSupported(uint32_t codec) {
	return codec == kCodecMp3 || codec == kCodecAt9 || codec == kCodecAac || codec == kCodecOpus ||
	       codec == kCodecNewAbi;
}

// The MP3 frame header (AjmParseMp3Header in src/libs/ajm/mp3_decoder.h).
struct Mp3Header {
	uint32_t header = 0, frame_size = 0, channels = 0, samples = 0, bitrate = 0, sample_rate = 0;
	uint8_t  crc = 0, mode = 0, mode_extension = 0, copyright = 0, original = 0, emphasis = 0;
};
bool ParseMp3Header(const uint8_t* data, size_t size, Mp3Header* out) {
	if (data == nullptr || size < 4) {
		return false;
	}
	const uint32_t header = (uint32_t {data[0]} << 24u) | (uint32_t {data[1]} << 16u) | (uint32_t {data[2]} << 8u) | data[3];
	if ((header & 0xffe00000u) != 0xffe00000u) {
		return false;
	}
	const uint32_t version_id    = (header >> 19u) & 3u;
	const uint32_t layer_id      = (header >> 17u) & 3u;
	const uint32_t bitrate_index = (header >> 12u) & 0xfu;
	const uint32_t sample_index  = (header >> 10u) & 3u;
	if (version_id == 1 || layer_id != 1 || sample_index == 3 || bitrate_index == 0 || bitrate_index == 15) {
		return false;
	}
	static constexpr uint32_t kRates[4][3]       = {{11025, 12000, 8000}, {0, 0, 0}, {22050, 24000, 16000}, {44100, 48000, 32000}};
	static constexpr uint32_t kBitratesMpeg1[16] = {0,      32000,  40000,  48000,  56000,  64000,  80000,  96000,
	                                                112000, 128000, 160000, 192000, 224000, 256000, 320000, 0};
	static constexpr uint32_t kBitratesMpeg2[16] = {0,     8000,  16000, 24000,  32000,  40000,  48000,  56000,
	                                                64000, 80000, 96000, 112000, 128000, 144000, 160000, 0};
	const bool     mpeg1       = version_id == 3;
	const uint32_t sample_rate = kRates[version_id][sample_index];
	const uint32_t bitrate     = mpeg1 ? kBitratesMpeg1[bitrate_index] : kBitratesMpeg2[bitrate_index];
	if (sample_rate == 0 || bitrate == 0) {
		return false;
	}
	out->header         = header;
	out->frame_size     = (mpeg1 ? 144u * bitrate / sample_rate : 72u * bitrate / sample_rate) + ((header >> 9u) & 1u);
	out->channels       = ((header >> 6u) & 3u) == 3 ? 1 : 2;
	out->samples        = mpeg1 ? 1152 : 576;
	out->bitrate        = bitrate;
	out->sample_rate    = sample_rate;
	out->crc            = static_cast<uint8_t>((header >> 16u) & 1u);
	out->mode           = static_cast<uint8_t>((header >> 6u) & 3u);
	out->mode_extension = static_cast<uint8_t>((header >> 4u) & 3u);
	out->copyright      = static_cast<uint8_t>((header >> 3u) & 1u);
	out->original       = static_cast<uint8_t>((header >> 2u) & 1u);
	out->emphasis       = static_cast<uint8_t>(header & 3u);
	return true;
}

// MP3, AAC and Opus. KytyPS5 decodes them with FFmpeg, which the web build doesn't have. Here each
// frame is found as KytyPS5 finds it (MP3 and ADTS headers, Opus packets with their 16-bit sizes)
// and decoded to silence of its length, so a game paces its streams as it would with sound.
class SilentDecoder final: public Ajm::AjmDecoder {
public:
	SilentDecoder(uint32_t codec, uint32_t channels, Ajm::AjmSampleEncoding encoding, uint64_t flags)
	    : AjmDecoder(codec == kCodecMp3 ? channels : 0, 48000, encoding), m_codec(codec),
	      m_max_channels(channels), m_flags(flags) {}

	Ajm::AjmDecodeResult Initialize(const void* params, size_t size) override {
		auto result = MakeResult();
		if (m_codec == kCodecAac) { // AjmDecM4aacInitializeParameters {config number, sampling frequency index}
			uint32_t p[2] = {};
			if (params == nullptr || size < sizeof(p)) {
				result.result = Ajm::AJM_RESULT_INVALID_PARAMETER;
				return result;
			}
			std::memcpy(p, params, sizeof(p));
			if (p[0] < 1 || p[0] > 3 || (p[0] == 2 && p[1] > 11)) {
				result.result = Ajm::AJM_RESULT_INVALID_PARAMETER;
				return result;
			}
			m_aac_config     = p[0];
			m_aac_freq_index = p[1];
			m_initialized    = true;
			Reset();
			return MakeResult();
		}
		if (m_codec == kCodecOpus) { // AjmDecOpusInitializeParameters {channels, sample rate, mapping family}
			uint32_t p[3] = {};
			if (params == nullptr || size < sizeof(p)) {
				result.result = Ajm::AJM_RESULT_INVALID_PARAMETER | Ajm::AJM_RESULT_FATAL;
				return result;
			}
			std::memcpy(p, params, sizeof(p));
			Reset();
			const uint32_t channels_max = p[2] == 1 ? 8 : 2;
			if (p[0] == 0 || p[0] > channels_max || p[1] != 48000 || (p[2] > 1 && p[2] != 255)) {
				result.result = Ajm::AJM_RESULT_INVALID_PARAMETER | Ajm::AJM_RESULT_FATAL;
				return result;
			}
			if (p[0] > m_max_channels) {
				result.result = Ajm::AJM_RESULT_TOO_MANY_CHANNELS | Ajm::AJM_RESULT_FATAL;
				return result;
			}
			m_initialized = true;
			SetFormat(p[0], p[1], m_sample_encoding);
			return MakeResult();
		}
		return result;
	}

	void Reset() override {
		m_total_decoded_samples = 0;
		m_bitrate               = 0;
		m_have_header           = false;
		m_frames_per_packet     = 0;
		if (m_codec == kCodecAac) {
			m_skip_frames = (m_flags & (1ull << 33u)) != 0 ? 0 : 2; // ENABLE_NONDELAY_OUTPUT
			m_channels    = 0;
			if (m_aac_config == 2) {
				m_sample_rate = AacRate(m_aac_freq_index);
			}
		}
	}

	Ajm::AjmDecodeResult Decode(const void* input, size_t input_size, void* output, size_t output_size,
	                            bool multiple_frames, Ajm::AjmGaplessState* gapless) override {
		auto result = MakeResult();
		if (m_codec != kCodecMp3 && !m_initialized) {
			result.result = Ajm::AJM_RESULT_NOT_INITIALIZED;
			return result;
		}
		if (input == nullptr || input_size == 0) {
			result.result = Ajm::AJM_RESULT_PARTIAL_INPUT;
			return result;
		}
		const auto* in = static_cast<const uint8_t*>(input);
		auto*       out = static_cast<uint8_t*>(output);
		switch (m_codec) {
			case kCodecMp3: DecodeMp3(in, input_size, out, output_size, multiple_frames, gapless, &result); break;
			case kCodecAac: DecodeAac(in, input_size, out, output_size, gapless, &result); break;
			default: DecodeOpus(in, input_size, out, output_size, multiple_frames, gapless, &result); break;
		}
		result.total_decoded_samples = m_total_decoded_samples;
		result.format                = GetFormat();
		return result;
	}

	void WriteCodecInfo(void* output, size_t size, const Ajm::AjmDecodeResult& /*result*/) const override {
		if (output == nullptr || size < CodecInfoSize()) {
			return;
		}
		auto* info = static_cast<uint8_t*>(output);
		if (m_codec == kCodecMp3) { // AjmSidebandDecMp3CodecInfo
			if (!m_have_header) {
				return;
			}
			std::memset(info, 0, 16);
			std::memcpy(info, &m_mp3.header, 4);
			const uint8_t bits[6] = {m_mp3.crc,      m_mp3.mode,     m_mp3.mode_extension,
			                         m_mp3.copyright, m_mp3.original, m_mp3.emphasis};
			std::memcpy(info + 4, bits, sizeof(bits));
		} else if (m_codec == kCodecAac) { // AjmSidebandDecM4aacCodecInfo {heaac, reserved}
			const uint32_t v[2] = {(m_flags & (1ull << 32u)) != 0 ? 1u : 0u, 0};
			std::memcpy(info, v, sizeof(v));
		} else { // AjmSidebandDecOpusCodecInfo {frames per packet}
			std::memcpy(info, &m_frames_per_packet, 4);
		}
	}
	[[nodiscard]] size_t CodecInfoSize() const override { return m_codec == kCodecMp3 ? 16 : m_codec == kCodecAac ? 8 : 4; }

	[[nodiscard]] Ajm::AjmSidebandFormat GetFormat() const override {
		auto format = Ajm::AjmMakeFormat(m_channels, m_sample_rate, m_sample_encoding);
		if (m_codec != kCodecOpus) {
			format.bitrate = m_bitrate;
		}
		return format;
	}

private:
	static uint32_t AacRate(uint32_t index) {
		static constexpr uint32_t kRates[13] = {96000, 88200, 64000, 48000, 44100, 32000, 24000,
		                                        22050, 16000, 12000, 11025, 8000,  7350};
		return index < 13 ? kRates[index] : 48000;
	}

	// One frame of silence: `samples` per channel, less what the gapless state skips or cuts off.
	// False, with NOT_ENOUGH_ROOM, when it doesn't fit in what is left of the output.
	bool Emit(uint32_t samples, uint8_t* output, size_t output_size, Ajm::AjmGaplessState* gapless,
	          Ajm::AjmDecodeResult* result) {
		uint32_t skip = 0, write = samples;
		if (gapless != nullptr) {
			skip  = std::min<uint32_t>(samples, gapless->current.skip_samples);
			write = samples - skip;
			if (gapless->HasSampleLimit()) {
				write = std::min(write, gapless->current.total_samples);
			}
		}
		const size_t bytes = size_t {write} * m_channels * Ajm::AjmBytesPerSample(m_sample_encoding);
		if (bytes != 0 && (output == nullptr || output_size - result->output_written < bytes)) {
			result->result |= Ajm::AJM_RESULT_NOT_ENOUGH_ROOM;
			return false;
		}
		if (bytes != 0) {
			std::memset(output + result->output_written, 0, bytes);
		}
		result->output_written += bytes;
		if (gapless != nullptr) {
			gapless->current.skip_samples = static_cast<uint16_t>(gapless->current.skip_samples - skip);
			gapless->current.skipped_samples = static_cast<uint16_t>(std::min<uint32_t>(
			    std::numeric_limits<uint16_t>::max(), uint32_t {gapless->current.skipped_samples} + samples - write));
			if (gapless->HasSampleLimit()) {
				gapless->current.total_samples -= write;
			}
		}
		m_total_decoded_samples += write;
		return true;
	}

	void DecodeMp3(const uint8_t* in, size_t size, uint8_t* out, size_t out_size, bool multiple,
	               Ajm::AjmGaplessState* gapless, Ajm::AjmDecodeResult* result) {
		size_t offset = 0;
		while (offset < size && (gapless == nullptr || !gapless->IsEnd())) {
			Mp3Header h;
			if (!ParseMp3Header(in + offset, size - offset, &h)) {
				offset++; // not a frame: look for the next sync word
				continue;
			}
			if (h.frame_size > size - offset) {
				break; // the frame ends in the next job's input
			}
			m_mp3         = h;
			m_have_header = true;
			m_bitrate     = h.bitrate;
			SetFormat(h.channels, h.sample_rate, m_sample_encoding);
			if (!Emit(h.samples, out, out_size, gapless, result)) {
				break;
			}
			offset += h.frame_size;
			result->frames++;
			if (!multiple) {
				break;
			}
		}
		if (result->frames == 0 && result->result == OK) {
			result->result = Ajm::AJM_RESULT_PARTIAL_INPUT;
		}
		result->input_consumed = offset;
	}

	// KytyPS5 hands the whole input to FFmpeg as one packet and counts it consumed.
	void DecodeAac(const uint8_t* in, size_t size, uint8_t* out, size_t out_size, Ajm::AjmGaplessState* gapless,
	               Ajm::AjmDecodeResult* result) {
		const bool     sbr     = (m_flags & (1ull << 32u)) != 0; // ENABLE_SBR_DECODE: HE-AAC at twice the rate
		const uint32_t samples = sbr ? 2048 : 1024;
		auto           frame   = [&](uint32_t blocks) {
            if (m_skip_frames != 0) { // the decoder's delay
                m_skip_frames--;
                result->frames++;
                return true;
            }
            if (!Emit(samples * blocks, out, out_size, gapless, result)) {
                return false;
            }
            result->frames++;
            return true;
		};
		if (m_aac_config == 1) { // ADTS
			size_t offset = 0;
			while (offset + 7 <= size) {
				const uint8_t* h = in + offset;
				if (h[0] != 0xff || (h[1] & 0xf6u) != 0xf0u) {
					offset++;
					continue;
				}
				const uint32_t length = ((h[3] & 3u) << 11u) | (uint32_t {h[4]} << 3u) | (h[5] >> 5u);
				if (length < 7 || length > size - offset) {
					break;
				}
				const uint32_t ch_config = ((h[2] & 1u) << 2u) | (h[3] >> 6u);
				m_channels               = std::min(ch_config == 7 ? 8u : ch_config == 0 ? 2u : ch_config,
				                                    std::max(m_max_channels, 1u));
				m_sample_rate            = AacRate((h[2] >> 2u) & 0xfu) * (sbr ? 2 : 1);
				if (!frame((h[6] & 3u) + 1)) {
					break;
				}
				offset += length;
			}
		} else { // one raw frame
			if (m_channels == 0) {
				m_channels = std::min(m_max_channels, 2u);
			}
			frame(1);
		}
		if (result->frames == 0 && result->result == OK) {
			result->result = Ajm::AJM_RESULT_PARTIAL_INPUT;
		}
		result->input_consumed = size;
	}

	// AjmOpusDecoder::Decode: each packet comes with its size as 16 bits, little endian.
	void DecodeOpus(const uint8_t* in, size_t size, uint8_t* out, size_t out_size, bool multiple,
	                Ajm::AjmGaplessState* gapless, Ajm::AjmDecodeResult* result) {
		while (gapless == nullptr || !gapless->IsEnd()) {
			const uint8_t* data      = in + result->input_consumed;
			const size_t   remaining = size - result->input_consumed;
			if (remaining < 2) {
				result->result = Ajm::AJM_RESULT_PARTIAL_INPUT;
				break;
			}
			const uint32_t packet_size = uint32_t {data[0]} | (uint32_t {data[1]} << 8u);
			if (packet_size > remaining - 2) {
				result->result = Ajm::AJM_RESULT_PARTIAL_INPUT;
				break;
			}
			data += 2;
			if (packet_size == 0 || ((data[0] & 3u) == 3 && packet_size < 2)) {
				result->result          = Ajm::AJM_RESULT_CODEC_ERROR | Ajm::AJM_RESULT_INVALID_DATA;
				result->internal_result = 0x1043;
				break;
			}
			const uint32_t config        = data[0] >> 3u;
			const uint32_t frames        = (data[0] & 3u) == 0 ? 1 : (data[0] & 3u) == 3 ? data[1] & 0x3fu : 2;
			const uint32_t frame_samples = config >= 16         ? 120u << (config & 3u)
			                               : config >= 12       ? 480u << (config & 1u)
			                               : (config & 3u) == 3 ? 2880u
			                                                    : 480u << (config & 3u);
			if (frames == 0 || frames > 6 || frame_samples > 960) {
				result->result          = Ajm::AJM_RESULT_CODEC_ERROR | Ajm::AJM_RESULT_INVALID_DATA;
				result->internal_result = static_cast<int32_t>(0xffff8800u);
				break;
			}
			const uint32_t frames_before = result->frames;
			if (!Emit(frame_samples * frames, out, out_size, gapless, result)) {
				result->result = Ajm::AJM_RESULT_NOT_ENOUGH_ROOM;
				break;
			}
			result->input_consumed += packet_size + 2;
			result->frames      = frames_before + frames;
			m_frames_per_packet = frames;
			if (!multiple) {
				break;
			}
		}
		result->frames_per_packet = m_frames_per_packet;
	}

	uint32_t  m_codec          = 0;
	uint32_t  m_max_channels   = 2;
	uint64_t  m_flags          = 0;
	bool      m_initialized    = false;
	uint32_t  m_bitrate        = 0;
	bool      m_have_header    = false;
	Mp3Header m_mp3;
	uint32_t  m_aac_config     = 1;
	uint32_t  m_aac_freq_index = 0;
	uint32_t  m_skip_frames    = 0;
	uint32_t  m_frames_per_packet = 0;
};

struct AjmInstance {
	uint32_t                         codec = 0;
	uint64_t                         flags = 0;
	Ajm::AjmGaplessState             gapless;
	std::unique_ptr<Ajm::AjmDecoder> decoder;
	Ajm::AjmResampler                resampler;
};
std::unordered_map<uint32_t, AjmInstance> g_instances;
uint32_t                                  g_next_instance = 1;
uint32_t                                  g_next_batch    = 1;
uint64_t                                  g_ajm_string    = 0; // what AjmStrError returns
int                                       g_ajm_logged    = 0;
bool                                      g_silent_logged = false;

Ajm::AjmSampleEncoding FlagEncoding(uint64_t flags) {
	const auto encoding = static_cast<uint32_t>((flags >> 7u) & 7u);
	return encoding <= 2 ? static_cast<Ajm::AjmSampleEncoding>(encoding) : Ajm::AjmSampleEncoding::S16;
}
std::unique_ptr<Ajm::AjmDecoder> CreateDecoder(uint32_t codec, uint64_t flags) {
	uint32_t channels = static_cast<uint32_t>(flags & 0x7fu);
	if (channels == 0) {
		channels = 2;
	}
	const auto encoding = FlagEncoding(flags);
	switch (codec) {
		case kCodecAt9: return std::make_unique<Ajm::AjmAt9Decoder>(channels, 48000, encoding, flags);
		case kCodecMp3:
		case kCodecAac:
		case kCodecOpus:
			if (!g_silent_logged) {
				g_silent_logged = true;
				std::printf("Ajm: %s streams play as silence here (KytyPS5 decodes MP3, AAC and Opus with FFmpeg)\n",
				            CodecName(codec));
			}
			return std::make_unique<SilentDecoder>(codec, channels, encoding, flags);
		default: return {};
	}
}

AjmInstance* FindInstance(uint32_t instance) {
	auto it = g_instances.find(instance);
	return it != g_instances.end() && it->second.decoder != nullptr ? &it->second : nullptr;
}
Ajm::AjmDecodeResult InvalidInstance() {
	Ajm::AjmDecodeResult result {};
	result.result = Ajm::AJM_RESULT_INVALID_PARAMETER;
	return result;
}

// AjmDecodeInstance on host copies of the guest's buffers.
Ajm::AjmDecodeResult DecodeHost(uint32_t instance, const uint8_t* in, size_t in_size, uint8_t* out, size_t out_size,
                                bool multiple) {
	AjmInstance* s = FindInstance(instance);
	if (s == nullptr) {
		return InvalidInstance();
	}
	// The resampler takes one complete packet per decoder call.
	if (s->codec == kCodecOpus && (s->flags & Ajm::AJM_INSTANCE_FLAG_RESAMPLE) != 0) {
		return s->resampler.Decode(*s->decoder, s->flags, in, in_size, out, out_size, multiple, &s->gapless);
	}
	return s->decoder->Decode(in, in_size, out, out_size, multiple, &s->gapless);
}
Ajm::AjmDecodeResult DecodeGuest(uint32_t instance, uint64_t in, uint64_t in_size, uint64_t out, uint64_t out_size,
                                 bool multiple) {
	const auto           input = ReadGuest(in, in_size);
	std::vector<uint8_t> output(out != 0 ? std::min<uint64_t>(out_size, 16u << 20) : 0);
	auto result = DecodeHost(instance, in != 0 ? input.data() : nullptr, input.size(), out != 0 ? output.data() : nullptr,
	                         output.size(), multiple);
	if (out != 0 && result.output_written != 0) {
		WriteBytes(out, output.data(), std::min(result.output_written, output.size()));
	}
	return result;
}
// AjmDecodeSplitInstance: the input buffers joined, the output spread over the output buffers.
Ajm::AjmDecodeResult DecodeSplitGuest(uint32_t instance, uint64_t in_bufs, uint64_t in_num, uint64_t out_bufs,
                                      uint64_t out_num, bool multiple) {
	struct Buffer {
		uint64_t addr, size;
	};
	auto read_list = [](uint64_t list, uint64_t num) {
		std::vector<Buffer> bufs(list != 0 ? std::min<uint64_t>(num, 4096) : 0);
		if (!bufs.empty() && kyty_cpu_read(list, bufs.data(), sizeof(Buffer) * bufs.size()) != 0) {
			bufs.clear();
		}
		return bufs;
	};
	const auto           inputs  = read_list(in_bufs, in_num);
	const auto           outputs = read_list(out_bufs, out_num);
	std::vector<uint8_t> input;
	for (const auto& b: inputs) {
		auto part = ReadGuest(b.addr, b.size);
		part.resize(std::min<uint64_t>(b.size, 16u << 20));
		input.insert(input.end(), part.begin(), part.end());
	}
	uint64_t out_size = 0;
	for (const auto& b: outputs) {
		out_size += b.size;
	}
	std::vector<uint8_t> output(std::min<uint64_t>(out_size, 16u << 20));
	auto result = DecodeHost(instance, input.data(), input.size(), output.data(), output.size(), multiple);
	size_t offset = 0;
	for (const auto& b: outputs) {
		const size_t bytes = std::min<size_t>(b.size, result.output_written > offset ? result.output_written - offset : 0);
		if (b.addr != 0 && bytes != 0) {
			WriteBytes(b.addr, output.data() + offset, bytes);
		}
		offset += b.size;
	}
	return result;
}

// AjmControlInstance: gapless and resampling settings, a reset and an initialization, in that order.
Ajm::AjmDecodeResult Control(uint32_t instance, uint64_t flags, const uint8_t* sb_in, size_t sb_in_size) {
	AjmInstance* s = FindInstance(instance);
	if (s == nullptr) {
		return InvalidInstance();
	}
	auto* decoder = s->decoder.get();
	auto  result  = decoder->MakeResult();
	if ((flags & kSidebandGapless) != 0) {
		if (sb_in == nullptr || sb_in_size < kGaplessSize) {
			result.result = Ajm::AJM_RESULT_INVALID_PARAMETER;
			return result;
		}
		Ajm::AjmSidebandGaplessDecode gapless {};
		std::memcpy(&gapless, sb_in, kGaplessSize);
		s->gapless.Set(gapless, (flags & kControlReset) != 0);
		sb_in += kGaplessSize;
		sb_in_size -= kGaplessSize;
	}
	for (const uint64_t flag: {kControlResample, kControlResampleEx}) {
		if ((flags & flag) == 0) {
			continue;
		}
		const bool   extended = flag == kControlResampleEx;
		const size_t size     = extended ? 12 : 8;
		if (sb_in == nullptr || sb_in_size < size || (s->flags & Ajm::AJM_INSTANCE_FLAG_RESAMPLE) == 0) {
			result.result = Ajm::AJM_RESULT_INVALID_PARAMETER;
			return result;
		}
		float    ratio = 0, change = 0;
		uint32_t resample_flags = 0;
		std::memcpy(&ratio, sb_in, 4);
		if (extended) {
			std::memcpy(&change, sb_in + 4, 4);
		}
		std::memcpy(&resample_flags, sb_in + size - 4, 4);
		result.result = s->resampler.SetParameters(ratio, change, resample_flags);
		if (result.result != OK) {
			return result;
		}
		sb_in += size;
		sb_in_size -= size;
	}
	if ((flags & kControlReset) != 0) {
		s->gapless.Reset();
		decoder->Reset();
		result = decoder->MakeResult();
	}
	if ((flags & kControlInitialize) != 0) {
		s->gapless.Reset();
		result = decoder->Initialize(sb_in, sb_in_size);
	}
	result.resample_info = s->resampler.GetInfo();
	return result;
}

// AjmGetInstanceFormat: the instance's result (with its format and resampling) for the info jobs.
Ajm::AjmDecodeResult InstanceResult(uint32_t instance) {
	AjmInstance* s = FindInstance(instance);
	if (s == nullptr) {
		auto result   = InvalidInstance();
		result.format = Ajm::AjmMakeFormat(2, 48000, Ajm::AjmSampleEncoding::S16);
		return result;
	}
	auto result          = s->decoder->MakeResult();
	result.format        = s->decoder->GetFormat();
	result.resample_info = s->resampler.GetInfo();
	return result;
}

// The sideband writers of ajm.cpp, on a host copy that then goes to the guest whole.
void PutResult(std::vector<uint8_t>& buf, const Ajm::AjmDecodeResult& res) {
	if (buf.size() >= kResultSize) {
		const int32_t v[2] = {res.result, res.internal_result};
		std::memcpy(buf.data(), v, sizeof(v));
	}
}
void PutStream(std::vector<uint8_t>& buf, size_t offset, const Ajm::AjmDecodeResult& res) {
	const int32_t sizes[2] = {static_cast<int32_t>(std::min<size_t>(res.input_consumed, INT32_MAX)),
	                          static_cast<int32_t>(std::min<size_t>(res.output_written, INT32_MAX))};
	std::memcpy(buf.data() + offset, sizes, sizeof(sizes));
	std::memcpy(buf.data() + offset + 8, &res.total_decoded_samples, 8);
}
void WriteResult(uint64_t addr, size_t size, const Ajm::AjmDecodeResult& res = {}) {
	if (addr == 0 || size == 0) {
		return;
	}
	std::vector<uint8_t> buf(std::min(size, kMaxSideband));
	PutResult(buf, res);
	WriteBytes(addr, buf.data(), buf.size());
}
void WriteStreamResult(uint64_t addr, size_t size, const Ajm::AjmDecodeResult& res, bool multiple_frames) {
	if (addr == 0) {
		return;
	}
	std::vector<uint8_t> buf(size);
	PutResult(buf, res);
	if (size >= kResultSize + kStreamSize) {
		PutStream(buf, kResultSize, res);
	}
	if (multiple_frames && size >= kResultSize + kStreamSize + kMFrameSize) {
		std::memcpy(buf.data() + kResultSize + kStreamSize, &res.frames, 4);
	}
	WriteBytes(addr, buf.data(), buf.size());
}
void WriteSideband(uint64_t flags, uint64_t addr, size_t size, uint32_t instance, const Ajm::AjmDecodeResult& res) {
	if (addr == 0 || size == 0) {
		return;
	}
	std::vector<uint8_t> buf(std::min(size, kMaxSideband));
	PutResult(buf, res);
	size_t       offset = kResultSize;
	AjmInstance* s      = FindInstance(instance);
	if ((flags & kRunGetCodecInfo) != 0 && s != nullptr) {
		const size_t info_size = s->decoder->CodecInfoSize();
		if (offset + info_size <= buf.size()) {
			s->decoder->WriteCodecInfo(buf.data() + offset, buf.size() - offset, res);
			offset += info_size;
		}
	}
	if ((flags & kSidebandResampleInfo) != 0 && offset + kResampleInfoSize <= buf.size()) {
		std::memcpy(buf.data() + offset, &res.resample_info, kResampleInfoSize);
		offset += kResampleInfoSize;
	}
	if ((flags & kSidebandGapless) != 0 && offset + kGaplessSize <= buf.size()) {
		if (s != nullptr) {
			std::memcpy(buf.data() + offset, &s->gapless.current, kGaplessSize);
		}
		offset += kGaplessSize;
	}
	if ((flags & kSidebandFormat) != 0 && offset + kFormatSize <= buf.size()) {
		std::memcpy(buf.data() + offset, &res.format, kFormatSize);
		offset += kFormatSize;
	}
	if ((flags & kSidebandStream) != 0 && offset + kStreamSize <= buf.size()) {
		PutStream(buf, offset, res);
		offset += kStreamSize;
	}
	if ((flags & kRunMultipleFrames) != 0 && offset + kMFrameSize <= buf.size()) {
		std::memcpy(buf.data() + offset, &res.frames, 4);
	}
	WriteBytes(addr, buf.data(), buf.size());
}

// AjmReserveJob: room for the job in the batch buffer, cleared, recorded as the last good job.
uint64_t AppendJob(uint64_t info, uint64_t job_size) {
	struct {
		uint64_t buffer, offset, size, last_good_job, last_good_job_ra;
	} batch {};
	if (!ReadStruct(info, &batch)) {
		return kAjmInvalidParameter;
	}
	if (batch.offset + job_size > batch.size) {
		return kAjmJobCreation;
	}
	const uint64_t job     = batch.buffer + batch.offset;
	batch.last_good_job    = job;
	batch.last_good_job_ra = 0;
	batch.offset += job_size;
	WriteStruct(info, batch);
	ZeroGuest(job, job_size);
	return kOk;
}

HLE(AjmInitialize) { // (reserved, uint32_t* context)
	return Ret(r, Write32(a[1], 1) ? kOk : kAjmInvalidParameter);
}
HLE(AjmReturnOk) {
	return Ret(r, kOk);
}
HLE(AjmModuleRegister) { // (context, codec, reserved)
	const auto codec = static_cast<uint32_t>(a[1]);
	const bool valid = CodecIsValid(codec);
	if (static_cast<uint32_t>(a[0]) != 1) {
		return Ret(r, kAjmInvalidContext);
	}
	if (!valid) {
		return Ret(r, kAjmInvalidParameter);
	}
	if (!CodecIsSupported(codec)) {
		std::printf("Ajm: the %s (codec %u) isn't supported\n", CodecName(codec), codec);
		return Ret(r, kAjmCodecNotSupported);
	}
	return Ret(r, kOk);
}
HLE(AjmInstanceCreate) { // (context, codec, flags, uint32_t* instance)
	const auto codec = static_cast<uint32_t>(a[1]);
	if (a[3] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const uint32_t instance = (codec << 14u) | (g_next_instance++ & 0x3fffu);
	AjmInstance    state;
	state.codec   = codec;
	state.flags   = a[2];
	state.decoder = CodecIsSupported(codec) ? CreateDecoder(codec, a[2]) : nullptr;
	g_instances[instance] = std::move(state);
	Write32(a[3], instance);
	if (g_ajm_logged++ < 8) {
		std::printf("Ajm: instance 0x%x, %s, flags 0x%llx\n", instance, CodecName(codec),
		            static_cast<unsigned long long>(a[2]));
	}
	return Ret(r, kOk);
}
HLE(AjmInstanceDestroy) { // (context, instance)
	g_instances.erase(static_cast<uint32_t>(a[1]));
	return Ret(r, kOk);
}
HLE(AjmBatchInitialize) { // (void* buffer, size_t size, AjmBatchInfo* info)
	if (a[0] == 0 || a[2] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const uint64_t info[5] = {a[0], 0, a[1], 0, 0};
	return Ret(r, WriteBytes(a[2], info, sizeof(info)) ? kOk : kAjmInvalidParameter);
}
HLE(AjmBatchStart) { // (context, const AjmBatchInfo*, priority, AjmBatchError*, uint32_t* batch)
	if (a[1] == 0 || a[4] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	if (a[3] != 0) {
		ZeroGuest(a[3], 32);
	}
	Write32(a[4], g_next_batch++);
	return Ret(r, kOk);
}
HLE(AjmBatchWait) { // (context, batch, timeout, AjmBatchError*): the jobs ran when appended
	if (a[3] != 0) {
		ZeroGuest(a[3], 32);
	}
	return Ret(r, kOk);
}
HLE(AjmBatchErrorDump) { // (const AjmBatchInfo*, AjmBatchError*)
	if (a[1] != 0) {
		ZeroGuest(a[1], 32);
	}
	return Ret(r, kOk);
}
HLE(AjmStrError) { // (error) -> const char*
	if (g_ajm_string == 0 && (g_ajm_string = AllocObject(8)) != 0) {
		WriteBytes(g_ajm_string, "AJM", 4);
	}
	return Ret64(r, g_ajm_string);
}

HLE(AjmBatchJobInitialize) { // (info, instance, const void* params, size_t params_size, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	Ajm::AjmDecodeResult res = InvalidInstance();
	if (AjmInstance* s = FindInstance(static_cast<uint32_t>(a[1])); s != nullptr) {
		const auto params = ReadGuest(a[2], a[3], 4096);
		s->gapless.Reset();
		res = s->decoder->Initialize(a[2] != 0 ? params.data() : nullptr, params.size());
	}
	WriteResult(a[4], kResultSize, res);
	return Ret(r, AppendJob(a[0], kJobControlSize));
}
HLE(AjmBatchJobClearContext) { // (info, instance, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	WriteResult(a[2], kResultSize, Control(static_cast<uint32_t>(a[1]), kControlReset, nullptr, 0));
	return Ret(r, AppendJob(a[0], kJobControlSize));
}
HLE(AjmBatchJobDecode) { // (info, instance, in, in_size, out, out_size, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = DecodeGuest(static_cast<uint32_t>(a[1]), a[2], a[3], a[4], a[5], true);
	WriteStreamResult(StackArg(6), kResultSize + kStreamSize + kMFrameSize, res, true);
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobDecodeSingle) { // (info, instance, in, in_size, out, out_size, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = DecodeGuest(static_cast<uint32_t>(a[1]), a[2], a[3], a[4], a[5], false);
	WriteStreamResult(StackArg(6), kResultSize + kStreamSize, res, false);
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobDecodeSplit) { // (info, instance, in buffers, in count, out buffers, out count, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = DecodeSplitGuest(static_cast<uint32_t>(a[1]), a[2], a[3], a[4], a[5], true);
	WriteStreamResult(StackArg(6), kResultSize + kStreamSize + kMFrameSize, res, true);
	return Ret(r, AppendJob(a[0], 16 * (a[3] + a[5]) + 32));
}
HLE(AjmBatchJobEncode) { // (info, instance, pcm, pcm_size, out, out_size, void* result): an empty bitstream
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	Ajm::AjmDecodeResult res {};
	res.input_consumed        = a[3];
	res.output_written        = a[5];
	res.frames                = a[3] != 0 || a[5] != 0 ? 1 : 0;
	res.total_decoded_samples = a[5];
	if (a[4] != 0 && a[5] != 0) {
		ZeroGuest(a[4], std::min<uint64_t>(a[5], 16u << 20));
	}
	WriteStreamResult(StackArg(6), kResultSize + kStreamSize + kMFrameSize, res, true);
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobGetInfo) { // (info, instance, void* result): the result, then the format
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = InstanceResult(static_cast<uint32_t>(a[1]));
	if (a[2] != 0) {
		std::vector<uint8_t> buf(kResultSize + kFormatSize);
		PutResult(buf, res);
		std::memcpy(buf.data() + kResultSize, &res.format, kFormatSize);
		WriteBytes(a[2], buf.data(), buf.size());
	}
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobGetCodecInfo) { // (info, instance, void* result, size_t result_size)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = InstanceResult(static_cast<uint32_t>(a[1]));
	if (a[2] != 0 && a[3] != 0) {
		std::vector<uint8_t> buf(std::min<uint64_t>(a[3], kMaxSideband));
		PutResult(buf, res);
		if (AjmInstance* s = FindInstance(static_cast<uint32_t>(a[1])); s != nullptr && buf.size() > kResultSize) {
			s->decoder->WriteCodecInfo(buf.data() + kResultSize, buf.size() - kResultSize, res);
		}
		WriteBytes(a[2], buf.data(), buf.size());
	}
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobSetGaplessDecode) { // (info, instance, const AjmSidebandGaplessDecode*, reset, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto gapless = ReadGuest(a[2], kGaplessSize);
	const auto res     = Control(static_cast<uint32_t>(a[1]), kSidebandGapless | (static_cast<int32_t>(a[3]) != 0 ? kControlReset : 0),
	                             gapless.size() == kGaplessSize ? gapless.data() : nullptr, gapless.size());
	WriteResult(a[4], kResultSize, res);
	return Ret(r, AppendJob(a[0], kJobControlSize));
}
HLE(AjmBatchJobGetGaplessDecode) { // (info, instance, void* result): the result, then the gapless state
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const AjmInstance* s   = FindInstance(static_cast<uint32_t>(a[1]));
	const auto         res = s != nullptr ? s->decoder->MakeResult() : InvalidInstance();
	if (a[2] != 0) {
		std::vector<uint8_t> buf(kResultSize + kGaplessSize);
		PutResult(buf, res);
		if (s != nullptr) {
			std::memcpy(buf.data() + kResultSize, &s->gapless.current, kGaplessSize);
		}
		WriteBytes(a[2], buf.data(), buf.size());
	}
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobSetResampleParameters) { // (info, instance, float ratio in xmm0, flags, void* result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const float    ratio     = XmmFloat(0);
	const uint32_t flags     = static_cast<uint32_t>(a[2]);
	uint8_t        params[8] = {};
	std::memcpy(params, &ratio, 4);
	std::memcpy(params + 4, &flags, 4);
	WriteResult(a[3], kResultSize, Control(static_cast<uint32_t>(a[1]), kControlResample, params, sizeof(params)));
	return Ret(r, AppendJob(a[0], kJobSetResampleSize));
}
HLE(AjmBatchJobSetResampleParametersEx) { // (info, instance, float start in xmm0, float change in xmm1, flags, result)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const float    start = XmmFloat(0), change = XmmFloat(1);
	const uint32_t flags      = static_cast<uint32_t>(a[2]);
	uint8_t        params[12] = {};
	std::memcpy(params, &start, 4);
	std::memcpy(params + 4, &change, 4);
	std::memcpy(params + 8, &flags, 4);
	WriteResult(a[3], kResultSize, Control(static_cast<uint32_t>(a[1]), kControlResampleEx, params, sizeof(params)));
	return Ret(r, AppendJob(a[0], kJobSetResampleSize));
}
HLE(AjmBatchJobGetResampleInfo) { // (info, instance, void* result): the result, then the resampling
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto res = InstanceResult(static_cast<uint32_t>(a[1]));
	if (a[2] != 0) {
		std::vector<uint8_t> buf(kResultSize + kResampleInfoSize);
		PutResult(buf, res);
		std::memcpy(buf.data() + kResultSize, &res.resample_info, kResampleInfoSize);
		WriteBytes(a[2], buf.data(), buf.size());
	}
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobGetStatistics) { // (info, float interval in xmm0, void* result): all zero
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	WriteResult(a[1], 48); // AjmGetStatisticsResult
	return Ret(r, AppendJob(a[0], kJobStatisticsSize));
}
HLE(AjmBatchJobControl) { // (info, instance, flags, sideband in, in size, sideband out, out size)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto instance = static_cast<uint32_t>(a[1]);
	const auto sb_in    = ReadGuest(a[3], a[4], 4096);
	const auto res      = Control(instance, a[2], a[3] != 0 ? sb_in.data() : nullptr, sb_in.size());
	WriteSideband(a[2], a[5], StackArg(6), instance, res);
	return Ret(r, AppendJob(a[0], kJobControlSize));
}
HLE(AjmBatchJobRun) { // (info, instance, flags, in, in_size, out, out_size, sideband out, sideband size)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto instance = static_cast<uint32_t>(a[1]);
	const auto res      = DecodeGuest(instance, a[3], a[4], a[5], StackArg(6), (a[2] & kRunMultipleFrames) != 0);
	WriteSideband(a[2], StackArg(7), StackArg(8), instance, res);
	return Ret(r, AppendJob(a[0], kJobRunSize));
}
HLE(AjmBatchJobRunSplit) { // (info, instance, flags, in buffers, in count, out buffers, out count, sideband out, size)
	if (a[0] == 0) {
		return Ret(r, kAjmInvalidParameter);
	}
	const auto     instance = static_cast<uint32_t>(a[1]);
	const uint64_t out_num  = StackArg(6);
	const auto     res = DecodeSplitGuest(instance, a[3], a[4], a[5], out_num, (a[2] & kRunMultipleFrames) != 0);
	WriteSideband(a[2], StackArg(7), StackArg(8), instance, res);
	return Ret(r, AppendJob(a[0], 16 * (a[4] + out_num) + 32));
}
HLE(AjmDecAt9ParseConfigData) { // (const uint8_t config[4], AjmDecAt9ConfigDataInfo*)
	uint8_t         config[4] = {};
	Atrac9CodecInfo info {};
	if (a[1] == 0 || kyty_cpu_read(a[0], config, sizeof(config)) != 0 || !Ajm::AjmAt9GetCodecInfo(config, info)) {
		return Ret(r, kAjmInvalidParameter);
	}
	const uint32_t out[5] = {static_cast<uint32_t>(info.channels), static_cast<uint32_t>(info.samplingRate),
	                         static_cast<uint32_t>(info.frameSamples),
	                         static_cast<uint32_t>(info.frameSamples * info.framesInSuperframe),
	                         static_cast<uint32_t>(info.superframeSize)};
	return Ret(r, WriteBytes(a[1], out, sizeof(out)) ? kOk : kAjmInvalidParameter);
}
HLE(AjmDecMp3ParseFrame) { // (const void* bitstream, size_t size, int parse_ofl, AjmDecMp3ParseFrameInfo*)
	const auto data = ReadGuest(a[0], std::min<uint64_t>(a[1], 4));
	Mp3Header  h;
	if (a[3] == 0 || !ParseMp3Header(data.data(), data.size(), &h)) {
		return Ret(r, kAjmInvalidParameter);
	}
	uint8_t        info[40]   = {}; // size_t frame size, then channels, samples, bitrate, sample rate, ...
	const uint64_t frame_size = h.frame_size;
	const uint32_t rest[4]    = {h.channels, h.samples, h.bitrate, h.sample_rate};
	std::memcpy(info, &frame_size, 8);
	std::memcpy(info + 8, rest, sizeof(rest));
	return Ret(r, WriteBytes(a[3], info, sizeof(info)) ? kOk : kAjmInvalidParameter);
}


// --- Audiodec (the Audiodec part of src/libs/libAudio.cpp) ---
//
// As in KytyPS5, ATRAC9 and MP3 decode to silence of a frame's length; AAC goes through the
// decoder Ajm uses for it, which here finds the frames and makes silence (see SilentDecoder).

constexpr uint64_t kAdecApiFail             = 0x807F0000u;
constexpr uint64_t kAdecInvalidType         = 0x807F0001u;
constexpr uint64_t kAdecArg                 = 0x807F0002u;
constexpr uint64_t kAdecInvalidParamSize    = 0x807F0004u;
constexpr uint64_t kAdecInvalidBsiInfoSize  = 0x807F0005u;
constexpr uint64_t kAdecInvalidAuInfoSize   = 0x807F0006u;
constexpr uint64_t kAdecInvalidPcmItemSize  = 0x807F0007u;
constexpr uint64_t kAdecInvalidCtrlPointer  = 0x807F0008u;
constexpr uint64_t kAdecInvalidParamPointer = 0x807F0009u;
constexpr uint64_t kAdecInvalidBsiPointer   = 0x807F000Au;
constexpr uint64_t kAdecInvalidAuInfoPtr    = 0x807F000Bu;
constexpr uint64_t kAdecInvalidPcmItemPtr   = 0x807F000Cu;
constexpr uint64_t kAdecInvalidAuPointer    = 0x807F000Du;
constexpr uint64_t kAdecInvalidPcmPointer   = 0x807F000Eu;
constexpr uint64_t kAdecInvalidHandle       = 0x807F000Fu;
constexpr uint64_t kAdecInvalidWordLength   = 0x807F0010u;
constexpr uint64_t kAdecInvalidAuSize       = 0x807F0011u;
constexpr uint64_t kAdecInvalidPcmSize      = 0x807F0012u;

constexpr uint32_t kAdecAt9   = 1;
constexpr uint32_t kAdecMp3   = 2;
constexpr uint32_t kAdecM4aac = 3;

constexpr int32_t kAdecWord24 = 0, kAdecWord16 = 1, kAdecWordFloat = 2;

constexpr uint32_t kAdecAt9FrameSize    = 2048;
constexpr uint32_t kAdecAt9FrameSamples = 256;
constexpr uint32_t kAdecMp3FrameSize    = 1441;
constexpr uint32_t kAdecMp3FrameSamples = 1152;

constexpr int32_t kAdecM4aacDecodeError      = -4;
constexpr int32_t kAdecM4aacInsufficientData = -5;

// The guest structs: AudiodecAuInfo and AudiodecPcmItem are {uint32_t size; void* addr; uint32_t
// bytes} (24 bytes); the parameter and BSI structs start with their size.
constexpr uint32_t kAdecItemSize       = 24;
constexpr uint32_t kAdecParamAt9Size   = 12;
constexpr uint32_t kAdecAt9InfoSize    = 36;
constexpr uint32_t kAdecParamMp3Size   = 8;
constexpr uint32_t kAdecMp3InfoSize    = 20;
constexpr uint32_t kAdecParamM4aacSize = 24; // 28 with uiEnableNondelayOutput
constexpr uint32_t kAdecM4aacInfoSize  = 20;

struct AdecCtrl { // AudiodecCtrl
	uint64_t param, bsi_info, au_info, pcm_item;
};
struct AdecItem { // AudiodecAuInfo, AudiodecPcmItem
	uint32_t size;
	uint32_t pad;
	uint64_t addr;
	uint32_t bytes;
	uint32_t pad2;
};
static_assert(sizeof(AdecItem) == kAdecItemSize);

struct AdecDecoder {
	bool                         used          = false;
	uint32_t                     codec_type    = 0;
	int32_t                      word_size     = kAdecWord16;
	uint32_t                     channels      = 2;
	uint32_t                     sample_rate   = 48000;
	uint32_t                     frame_bytes   = kAdecMp3FrameSize;
	uint32_t                     frame_samples = kAdecMp3FrameSamples;
	std::unique_ptr<SilentDecoder> aac;
};
std::array<uint32_t, 4>     g_adec_init_count {};
std::array<AdecDecoder, 64> g_adec_decoders {};

bool AdecValidType(uint32_t type) {
	return type == kAdecAt9 || type == kAdecMp3 || type == kAdecM4aac;
}
uint32_t AdecWordBytes(int32_t word_size) {
	switch (word_size) {
		case kAdecWord24: return 4;
		case kAdecWord16: return 2;
		case kAdecWordFloat: return 4;
		default: return 0;
	}
}

// audiodec_validate_ctrl. `au` and `pcm` get the access unit and PCM items when decoding.
uint64_t AdecValidate(uint64_t ctrl_addr, uint32_t type, bool decode, AdecCtrl* ctrl, AdecItem* au, AdecItem* pcm) {
	if (ctrl_addr == 0 || !ReadStruct(ctrl_addr, ctrl)) {
		return kAdecInvalidCtrlPointer;
	}
	if (ctrl->param == 0) {
		return kAdecInvalidParamPointer;
	}
	if (ctrl->bsi_info == 0) {
		return kAdecInvalidBsiPointer;
	}
	if (decode) {
		if (ctrl->au_info == 0) {
			return kAdecInvalidAuInfoPtr;
		}
		if (ctrl->pcm_item == 0) {
			return kAdecInvalidPcmItemPtr;
		}
		ReadStruct(ctrl->au_info, au);
		ReadStruct(ctrl->pcm_item, pcm);
		if (au->size != kAdecItemSize) {
			return kAdecInvalidAuInfoSize;
		}
		if (pcm->size != kAdecItemSize) {
			return kAdecInvalidPcmItemSize;
		}
		if (au->addr == 0) {
			return kAdecInvalidAuPointer;
		}
		if (pcm->addr == 0) {
			return kAdecInvalidPcmPointer;
		}
	}
	const uint32_t param_size = Read32(ctrl->param);
	const uint32_t info_size  = Read32(ctrl->bsi_info);
	const auto     word_size  = static_cast<int32_t>(Read32(ctrl->param + 4));
	switch (type) {
		case kAdecAt9:
			if (param_size != kAdecParamAt9Size) {
				return kAdecInvalidParamSize;
			}
			if (info_size != kAdecAt9InfoSize) {
				return kAdecInvalidBsiInfoSize;
			}
			break;
		case kAdecMp3:
			if (param_size != kAdecParamMp3Size) {
				return kAdecInvalidParamSize;
			}
			if (info_size != kAdecMp3InfoSize) {
				return kAdecInvalidBsiInfoSize;
			}
			break;
		case kAdecM4aac:
			if (param_size < kAdecParamM4aacSize) {
				return kAdecInvalidParamSize;
			}
			if (info_size != kAdecM4aacInfoSize) {
				return kAdecInvalidBsiInfoSize;
			}
			break;
		default: return kAdecInvalidType;
	}
	if (AdecWordBytes(word_size) == 0) {
		return kAdecInvalidWordLength;
	}
	if (decode && au->bytes == 0) {
		return kAdecInvalidAuSize;
	}
	if (decode && pcm->bytes == 0) {
		return kAdecInvalidPcmSize;
	}
	return kOk;
}

// audiodec_fill_info: the codec's BSI struct, less its iResult for AAC (the caller sets it).
void AdecFillInfo(uint64_t info, const AdecDecoder& d) {
	switch (d.codec_type) {
		case kAdecAt9: { // channels, bitrate, rate, superframe size, frames in it, next frame size, samples
			const uint32_t v[8] = {d.channels, 0, d.sample_rate, d.frame_bytes, 1, d.frame_bytes, d.frame_samples, 0};
			WriteBytes(info + 4, v, sizeof(v));
			break;
		}
		case kAdecMp3: { // header, then crc, mode, mode extension, copyright, original, emphasis
			uint8_t v[16] = {};
			v[5]          = d.channels == 1 ? 3 : 0;
			WriteBytes(info + 4, v, sizeof(v));
			break;
		}
		case kAdecM4aac: { // sampling frequency, channels, HE-AAC
			const auto     format = d.aac->GetFormat();
			const uint32_t v[3]   = {format.sampling_frequency, format.channel_num, 0};
			WriteBytes(info + 4, v, sizeof(v));
			Write32(info + 16, 0);
			break;
		}
		default: break;
	}
}

HLE(AudiodecInitLibrary) { // (uint32_t codec type)
	const auto type = static_cast<uint32_t>(a[0]);
	if (!AdecValidType(type)) {
		return Ret(r, kAdecInvalidType);
	}
	g_adec_init_count[type]++;
	return Ret(r, kOk);
}
HLE(AudiodecTermLibrary) { // (uint32_t codec type)
	const auto type = static_cast<uint32_t>(a[0]);
	if (!AdecValidType(type)) {
		return Ret(r, kAdecInvalidType);
	}
	if (g_adec_init_count[type] > 0) {
		g_adec_init_count[type]--;
	}
	return Ret(r, kOk);
}
HLE(AudiodecCreateDecoder) { // (AudiodecCtrl*, uint32_t codec type): a handle from 1, or an error
	const auto type = static_cast<uint32_t>(a[1]);
	if (!AdecValidType(type)) {
		return Ret(r, kAdecInvalidType);
	}
	AdecCtrl ctrl {};
	AdecItem au {}, pcm {};
	if (const uint64_t error = AdecValidate(a[0], type, false, &ctrl, &au, &pcm); error != kOk) {
		return Ret(r, error);
	}
	if (g_adec_init_count[type] == 0) {
		return Ret(r, kAdecArg);
	}
	for (uint32_t i = 0; i < g_adec_decoders.size(); i++) {
		auto& d = g_adec_decoders[i];
		if (d.used) {
			continue;
		}
		d             = {};
		d.used        = true;
		d.codec_type  = type;
		d.sample_rate = 48000;
		d.word_size   = static_cast<int32_t>(Read32(ctrl.param + 4));
		switch (type) {
			case kAdecAt9:
				d.channels      = 2;
				d.frame_bytes   = kAdecAt9FrameSize;
				d.frame_samples = kAdecAt9FrameSamples;
				break;
			case kAdecMp3:
				d.channels      = 2;
				d.frame_bytes   = kAdecMp3FrameSize;
				d.frame_samples = kAdecMp3FrameSamples;
				break;
			default: { // AudiodecParamM4aac: size, word size, config number, frequency index, max channels, HE-AAC, (non-delay)
				uint32_t p[7] = {};
				kyty_cpu_read(ctrl.param, p, Read32(ctrl.param) >= 28 ? 28 : 24);
				const uint32_t channels = std::min(p[4] == 0 ? 2u : p[4], 8u);
				const auto     encoding = d.word_size == kAdecWord16      ? Ajm::AjmSampleEncoding::S16
				                          : d.word_size == kAdecWordFloat ? Ajm::AjmSampleEncoding::Float
				                                                          : Ajm::AjmSampleEncoding::S32;
				uint64_t flags = p[5] != 0 ? 1ull << 32u : 0; // ENABLE_SBR_DECODE
				if (p[0] >= 28 && p[6] != 0) {
					flags |= 1ull << 33u; // ENABLE_NONDELAY_OUTPUT
				}
				d.aac                 = std::make_unique<SilentDecoder>(kCodecAac, channels, encoding, flags);
				const uint32_t init[2] = {p[2], p[3]};
				if (d.aac->Initialize(init, sizeof(init)).result != 0) {
					d = {};
					return Ret(r, kAdecApiFail);
				}
				break;
			}
		}
		AdecFillInfo(ctrl.bsi_info, d);
		return Ret(r, i + 1);
	}
	return Ret(r, kAdecArg);
}
AdecDecoder* AdecFind(uint64_t handle) {
	const auto h = static_cast<int32_t>(handle);
	if (h <= 0 || static_cast<uint32_t>(h) > g_adec_decoders.size()) {
		return nullptr;
	}
	auto& d = g_adec_decoders[static_cast<uint32_t>(h - 1)];
	return d.used ? &d : nullptr;
}
HLE(AudiodecDeleteDecoder) { // (int32_t handle)
	AdecDecoder* d = AdecFind(a[0]);
	if (d == nullptr) {
		return Ret(r, kAdecInvalidHandle);
	}
	*d = {};
	return Ret(r, kOk);
}
HLE(AudiodecDecode) { // (int32_t handle, AudiodecCtrl*)
	AdecDecoder* d = AdecFind(a[0]);
	if (d == nullptr) {
		return Ret(r, kAdecInvalidHandle);
	}
	AdecCtrl ctrl {};
	AdecItem au {}, pcm {};
	if (const uint64_t error = AdecValidate(a[1], d->codec_type, true, &ctrl, &au, &pcm); error != kOk) {
		return Ret(r, error);
	}
	if (d->aac) {
		const auto           input = ReadGuest(au.addr, au.bytes);
		std::vector<uint8_t> output(std::min<uint64_t>(pcm.bytes, 16u << 20));
		const auto           result = d->aac->Decode(input.data(), input.size(), output.data(), output.size(), false, nullptr);
		WriteBytes(pcm.addr, output.data(), result.output_written);
		Write32(ctrl.au_info + 16, static_cast<uint32_t>(result.input_consumed));
		Write32(ctrl.pcm_item + 16, static_cast<uint32_t>(result.output_written));
		AdecFillInfo(ctrl.bsi_info, *d);
		const int32_t status = (result.result & (Ajm::AJM_RESULT_CODEC_ERROR | Ajm::AJM_RESULT_TOO_MANY_CHANNELS)) != 0
		                           ? kAdecM4aacDecodeError
		                       : (result.result & Ajm::AJM_RESULT_PARTIAL_INPUT) != 0 ? kAdecM4aacInsufficientData
		                                                                              : 0;
		Write32(ctrl.bsi_info + 16, static_cast<uint32_t>(status));
		if ((result.result & Ajm::AJM_RESULT_INVALID_PARAMETER) != 0) {
			return Ret(r, kAdecArg);
		}
		if ((result.result & Ajm::AJM_RESULT_FATAL) != 0) {
			return Ret(r, kAdecApiFail);
		}
		return Ret(r, (result.result & Ajm::AJM_RESULT_NOT_ENOUGH_ROOM) != 0 ? kAdecInvalidPcmSize : kOk);
	}
	const uint32_t wanted   = d->frame_samples * d->channels * AdecWordBytes(d->word_size);
	const uint32_t produced = std::min(pcm.bytes, wanted);
	const uint32_t consumed = std::min(au.bytes, d->frame_bytes);
	ZeroGuest(pcm.addr, produced);
	Write32(ctrl.pcm_item + 16, produced);
	Write32(ctrl.au_info + 16, consumed);
	AdecFillInfo(ctrl.bsi_info, *d);
	return Ret(r, kOk);
}
HLE(AudiodecClearContext) { // (int32_t handle)
	AdecDecoder* d = AdecFind(a[0]);
	if (d == nullptr) {
		return Ret(r, kAdecInvalidHandle);
	}
	if (d->aac) {
		d->aac->Reset();
	}
	return Ret(r, kOk);
}

// --- Voice (src/libs/libVoice.cpp) ---
//
// As in KytyPS5, ports are kept with their type, bit rate, volume and connections, and no voice
// goes in or out: reading a port gives nothing and writing one drops the data.

constexpr uint64_t kVoiceNotInit     = 0x804E0801u;
constexpr uint64_t kVoiceInitialized = 0x804E0802u;
constexpr uint64_t kVoicePortInvalid = 0x804E0804u;
constexpr uint64_t kVoiceArgInvalid  = 0x804E0805u;
constexpr uint64_t kVoiceTopology    = 0x804E0807u;
constexpr uint64_t kVoiceNoResource  = 0x804E0808u;

constexpr uint32_t kVoicePortMax     = 128;
constexpr uint32_t kVoiceInvalidPort = 0xff;

struct VoicePort {
	bool     used       = false;
	int32_t  port_type  = -1;
	uint32_t bitrate    = 48000;
	uint16_t edge_count = 0;
	float    volume     = 1.0f;
};
std::array<VoicePort, kVoicePortMax> g_voice_ports;
uint32_t                             g_voice_next_port   = 0;
bool                                 g_voice_initialized = false;
bool                                 g_voice_started     = false;

VoicePort* VoiceFind(uint64_t port_id) {
	const auto id = static_cast<uint32_t>(port_id);
	return id < kVoicePortMax && g_voice_ports[id].used ? &g_voice_ports[id] : nullptr;
}

HLE(VoiceInit) { // (VoiceInitParam*, int32_t version)
	if (g_voice_initialized) {
		return Ret(r, kVoiceInitialized);
	}
	if (a[0] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	g_voice_initialized = true;
	return Ret(r, kOk);
}
HLE(VoiceReturnOk) { // VoiceSetThreadsParams
	return Ret(r, kOk);
}
HLE(VoiceCreatePort) { // (uint32_t* port id, const VoicePortParam*)
	if (!g_voice_initialized) {
		return Ret(r, kVoiceNotInit);
	}
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	struct { // VoicePortParam: type, threshold, mute, volume, then the voice port's bit rate
		int32_t  port_type;
		uint16_t threshold, mute;
		float    volume;
		int32_t  bitrate;
		uint32_t rest[2];
	} param {};
	static_assert(sizeof(param) == 24);
	ReadStruct(a[1], &param);
	for (uint32_t i = 0; i < kVoicePortMax; i++) {
		const uint32_t id = g_voice_next_port;
		g_voice_next_port = (id + 1) % kVoicePortMax;
		auto& port        = g_voice_ports[id];
		if (port.used) {
			continue;
		}
		port.used      = true;
		port.port_type = param.port_type;
		port.volume    = param.volume > 0.0f ? param.volume : 1.0f;
		if (param.port_type == 2 && param.bitrate > 0) {
			port.bitrate = static_cast<uint32_t>(param.bitrate);
		}
		Write32(a[0], id);
		return Ret(r, kOk);
	}
	return Ret(r, kVoiceNoResource);
}
HLE(VoiceConnectIPortToOPort) { // (uint32_t input port, uint32_t output port)
	for (int i = 0; i < 2; i++) {
		if (VoicePort* port = VoiceFind(a[i]); port != nullptr) {
			port->edge_count = 1;
		}
	}
	return Ret(r, kOk);
}
HLE(VoiceDisconnectIPortFromOPort) { // (uint32_t input port, uint32_t output port)
	for (int i = 0; i < 2; i++) {
		if (VoicePort* port = VoiceFind(a[i]); port != nullptr) {
			port->edge_count = 0;
		}
	}
	return Ret(r, kOk);
}
HLE(VoiceDeletePort) { // (uint32_t port id)
	if (!g_voice_initialized) {
		return Ret(r, kVoiceNotInit);
	}
	if (static_cast<uint32_t>(a[0]) >= kVoicePortMax) {
		return Ret(r, kVoicePortInvalid);
	}
	VoicePort* port = VoiceFind(a[0]);
	if (port == nullptr) {
		return Ret(r, kVoiceTopology);
	}
	*port = {};
	return Ret(r, kOk);
}
HLE(VoiceEnd) {
	if (!g_voice_initialized) {
		return Ret(r, kVoiceNotInit);
	}
	g_voice_ports       = {};
	g_voice_next_port   = 0;
	g_voice_initialized = false;
	g_voice_started     = false;
	return Ret(r, kOk);
}
HLE(VoiceStart) { // (const VoiceStartParam*): its memory container must be given
	if (!g_voice_initialized) {
		return Ret(r, kVoiceNotInit);
	}
	if (a[0] == 0 || Read64(a[0]) == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	g_voice_started = true;
	return Ret(r, kOk);
}
HLE(VoiceStop) {
	g_voice_started = false;
	return Ret(r, kOk);
}
HLE(VoiceReadFromOPort) { // (uint32_t output port, void* data, uint32_t* size): reads nothing
	if (a[2] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	if (const uint32_t size = Read32(a[2]); a[1] != 0 && size != 0) {
		ZeroGuest(a[1], size);
	}
	Write32(a[2], 0);
	return Ret(r, kOk);
}
HLE(VoiceWriteToIPort) { // (uint32_t input port, const void* data, uint32_t* size, int16_t frame gaps)
	return Ret(r, a[2] == 0 ? kVoiceArgInvalid : kOk);
}
HLE(VoiceGetPortInfo) { // (uint32_t port id, VoicePortInfo*): type, state, edge, byte count, frame size, edges
	if (a[1] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	const VoicePort* port = VoiceFind(a[0]);
	uint8_t          info[32] = {};
	kyty_cpu_read(a[1] + 8, info + 8, 8); // the edge pointer stays
	const int32_t  type       = port != nullptr ? port->port_type : -1;
	const int32_t  state      = g_voice_started ? 1 : 0;
	const uint32_t frame_size = 1;
	const uint16_t edges      = port != nullptr ? port->edge_count : 0;
	std::memcpy(info, &type, 4);
	std::memcpy(info + 4, &state, 4);
	std::memcpy(info + 20, &frame_size, 4);
	std::memcpy(info + 24, &edges, 2);
	return Ret(r, WriteBytes(a[1], info, sizeof(info)) ? kOk : kVoiceArgInvalid);
}
HLE(VoiceGetPortAttr) { // (uint32_t port id, int32_t attr, void* value, int32_t size)
	const auto size = static_cast<int32_t>(a[3]);
	if (a[2] == 0 || size <= 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	ZeroGuest(a[2], static_cast<uint64_t>(size));
	if (static_cast<int32_t>(a[1]) == 1001) { // a bool, true; 1003 is a uint16_t, 0
		const uint8_t yes = 1;
		WriteBytes(a[2], &yes, 1);
	}
	return Ret(r, kOk);
}
HLE(VoiceGetBitRate) { // (uint32_t port id, uint32_t* bitrate)
	if (!g_voice_initialized) {
		return Ret(r, kVoiceNotInit);
	}
	if (static_cast<uint32_t>(a[0]) >= kVoicePortMax) {
		return Ret(r, kVoicePortInvalid);
	}
	if (a[1] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	const VoicePort* port = VoiceFind(a[0]);
	if (port == nullptr) {
		return Ret(r, kVoiceTopology);
	}
	Write32(a[1], port->bitrate);
	return Ret(r, kOk);
}
HLE(VoiceSetVolume) { // (uint32_t port id, float volume)
	if (VoicePort* port = VoiceFind(a[0]); port != nullptr) {
		port->volume = XmmFloat(0);
	}
	return Ret(r, kOk);
}
HLE(VoiceGetVolume) { // (uint32_t port id, float* volume)
	if (a[1] == 0) {
		return Ret(r, kVoiceArgInvalid);
	}
	const VoicePort* port   = VoiceFind(a[0]);
	const float      volume = port != nullptr ? port->volume : 1.0f;
	WriteBytes(a[1], &volume, sizeof(volume));
	return Ret(r, kOk);
}

// --- Acm (src/libs/acm.cpp) ---
//
// The audio compute module (FFTs, convolution reverb, panners) computes nothing in KytyPS5 either:
// context and batch ids count up, each job moves its batch's write offset on by KytyPS5's sizes,
// and batches are finished at once. Where KytyPS5 stops on a null pointer for the new id, the call
// fails with EINVAL here.

constexpr uint64_t kAcmInvalidPointer = 0x80020016u;

struct AcmBatchInfo { // the guest's: where the next job goes in the batch buffer
	uint64_t buffer;
	uint64_t offset;
	uint64_t buffer_size;
};
static_assert(sizeof(AcmBatchInfo) == 24);

uint32_t g_acm_next_context = 1;
uint32_t g_acm_next_batch   = 1;

void AcmAdvanceBatch(uint64_t info_addr, uint64_t bytes) {
	AcmBatchInfo info {};
	if (!ReadStruct(info_addr, &info) || info.buffer == 0 || info.buffer_size == 0) {
		return;
	}
	Write64(info_addr + offsetof(AcmBatchInfo, offset), std::min(info.buffer_size, info.offset + bytes));
}
// Clears the batch error (eight reserved words) and gives the batch an id.
uint64_t AcmStartBatch(uint64_t error, uint64_t batch) {
	static constexpr uint8_t kZero[32] = {};
	WriteBytes(error, kZero, sizeof(kZero));
	Write32(batch, g_acm_next_batch++);
	return kOk;
}

HLE(AcmContextCreate) { // (uint32_t* context)
	if (a[0] == 0) {
		return Ret(r, kAcmInvalidPointer);
	}
	Write32(a[0], g_acm_next_context++);
	return Ret(r, kOk);
}
HLE(AcmReturnOk) { // ContextDestroy, BatchWait, BatchJobPriority
	return Ret(r, kOk);
}
HLE(AcmBatchStartBuffer) { // (context, commands, size, AcmBatchError*, uint32_t* batch)
	return Ret(r, a[4] == 0 ? kAcmInvalidPointer : AcmStartBatch(a[3], a[4]));
}
HLE(AcmBatchStartBuffers) { // (context, uint32_t count, const AcmBatchInfo* const infos[], error, batch)
	if ((static_cast<uint32_t>(a[1]) != 0 && a[2] == 0) || a[4] == 0) {
		return Ret(r, kAcmInvalidPointer);
	}
	return Ret(r, AcmStartBatch(a[3], a[4]));
}
// A job of `Bytes` in its batch: Notification, ConvReverbSharedInput and SharedIr, Fft, Ifft and
// Panner, each with the batch info first.
template <uint64_t Bytes>
Action AcmJob(const uint64_t* a, uint64_t* r) {
	AcmAdvanceBatch(a[0], Bytes);
	return Ret(r, kOk);
}

// --- AudioIn (the AudioIn part of src/libs/audio.cpp) ---
//
// The browser build has no microphone, like KytyPS5 with no input device set: ports open and
// report that there is no device, and each input is a block of silence, paced as in KytyPS5. A
// port opened with Open gives a block per block time (samples / rate), and one opened with HqOpen
// waits a block time for each input. A thread waiting in an input keeps the port busy.

constexpr uint64_t kAudioInInvalidHandle = 0x80260101u;
constexpr uint64_t kAudioInInvalidSize   = 0x80260102u;
constexpr uint64_t kAudioInInvalidFreq   = 0x80260103u;
constexpr uint64_t kAudioInInvalidType   = 0x80260104u;
constexpr uint64_t kAudioInInvalidParam  = 0x80260106u;
constexpr uint64_t kAudioInPortFull      = 0x80260107u;
constexpr uint64_t kAudioInBusy          = 0x8026010Au;
constexpr uint64_t kAudioInDeviceNone    = 1; // AUDIO_IN_SILENT_STATE_DEVICE_NONE

struct AudioInPort {
	bool     used            = false;
	bool     asynchronous    = false;
	uint32_t samples         = 0;
	uint32_t freq            = 0;
	uint32_t bytes_per_frame = 0;
	uint64_t last_input      = 0; // ElapsedUs when the last input with a buffer ended, else 0
	uint64_t busy_until      = 0; // a thread waits in an input until then
};

std::array<AudioInPort, 8> g_audio_in;

// The port of a handle (1 to 8), or null.
AudioInPort* AudioInFind(uint64_t handle) {
	const auto h = static_cast<int32_t>(handle);
	return h > 0 && h <= static_cast<int32_t>(g_audio_in.size()) && g_audio_in[h - 1].used ? &g_audio_in[h - 1] : nullptr;
}
uint64_t AudioInOpenPort(const uint64_t* a, bool asynchronous) { // (user, type, index, len, freq, param)
	const auto type  = static_cast<int32_t>(a[1]);
	const auto index = static_cast<int32_t>(a[2]);
	const auto len   = static_cast<uint32_t>(a[3]);
	const auto freq  = static_cast<uint32_t>(a[4]);
	if (type != 0 && type != 1) {
		return kAudioInInvalidType;
	}
	if (index != 0) {
		return kAudioInInvalidParam;
	}
	if (len != 128 && (asynchronous || len != 256)) {
		return kAudioInInvalidSize;
	}
	if (freq != 48000 && (asynchronous || freq != 16000)) {
		return kAudioInInvalidFreq;
	}
	uint32_t bytes_per_frame = 0;
	switch (static_cast<uint32_t>(a[5])) {
		case 1: bytes_per_frame = 2; break; // 16-bit mono
		case 2: bytes_per_frame = 4; break; // 16-bit stereo
		case 0x10:
		case 0x11: bytes_per_frame = 4; break; // float mono
		case 0x12: bytes_per_frame = 8; break; // float stereo
		default: return kAudioInInvalidParam;
	}
	for (size_t i = 0; i < g_audio_in.size(); i++) {
		if (!g_audio_in[i].used) {
			g_audio_in[i] = {true, asynchronous, len, freq, bytes_per_frame, 0, 0};
			return i + 1;
		}
	}
	return kAudioInPortFull;
}
HLE(AudioInOpen) {
	return Ret(r, AudioInOpenPort(a, false));
}
HLE(AudioInHqOpen) {
	return Ret(r, AudioInOpenPort(a, true));
}
HLE(AudioInClose) { // (handle)
	AudioInPort* port = AudioInFind(a[0]);
	if (port == nullptr) {
		return Ret(r, kAudioInInvalidHandle);
	}
	if (ElapsedUs() < port->busy_until) {
		return Ret(r, kAudioInBusy);
	}
	*port = {};
	return Ret(r, kOk);
}
HLE(AudioInGetSilentState) { // (handle)
	return Ret(r, AudioInFind(a[0]) != nullptr ? kAudioInDeviceNone : kAudioInInvalidHandle);
}
// The frames of silence written to `dest`, or 0 for a null `dest` (which, on a port opened with
// Open, starts the pacing over).
HLE(AudioInInput) { // (handle, void* dest)
	AudioInPort* port = AudioInFind(a[0]);
	if (port == nullptr) {
		return Ret(r, kAudioInInvalidHandle);
	}
	const uint64_t now = ElapsedUs();
	if (now < port->busy_until) {
		return Ret(r, kAudioInBusy);
	}
	const uint64_t block = 1000000ull * port->samples / port->freq;
	uint64_t       wait  = 0;
	if (port->asynchronous) {
		wait = a[1] != 0 ? block : 0;
	} else if (port->last_input != 0 && port->last_input + block > now) {
		wait = port->last_input + block - now;
	}
	if (a[1] != 0) {
		static const std::vector<uint8_t> kSilence(256 * 8);
		WriteBytes(a[1], kSilence.data(), uint64_t {port->samples} * port->bytes_per_frame);
	}
	const uint64_t end = now + wait;
	port->last_input   = a[1] != 0 ? end : 0;
	port->busy_until   = end;
	*r                 = a[1] != 0 ? port->samples : 0;
	if (wait == 0) {
		return Action::Return;
	}
	SleepUntilUs(end);
	return Action::Yield;
}

} // namespace

// The NIDs, as KytyPS5 registers them (src/libs/libAudio.cpp, libVoice.cpp, acm.cpp, audio.cpp).
const HandlerTable& AudioTable() {
	static const HandlerTable table = {
	    // AudioOut2
	    {"g2tViFIohHE", A2Initialize},
	    {"pDmme7Bgm6E", A2ContextQueryMemory},
	    {"t5YrizufpQc", A2ContextResetParam},
	    {"0x6o1VVAYSY", A2ContextCreate},
	    {"on6ZH7Abo10", A2ContextDestroy},
	    {"4dq2rblWlg0", A2ContextSetAttributes},
	    {"PE2zHMqLSHs", A2ContextAdvance},
	    {"aII9h5nli9U", A2ContextPush},
	    {"R7d0F1g2qsU", A2ContextGetQueueLevel},
	    {"JK2wamZPzwM", A2PortCreate},
	    {"cd+Rtw+D1x8", A2PortDestroy},
	    {"8XTArSPyWHk", A2PortSetAttributes},
	    {"gatEUKG+Ea4", A2PortGetState},
	    {"bkBN+CMLwRc", A2GetSystemState},
	    {"xywYcRB7nbQ", A2UserCreate},
	    {"IaZXJ9M79uo", A2UserDestroy},
	    {"iE8trxPKnAg", A2UserGetSupportedAttributes},
	    {"G1YOKDJYX2Y", A2GetSpeakerArrayMemorySize},
	    {"+k91hoTuoA8", A2SpeakerArrayCreate},
	    {"erCWQR5eKiQ", A2SpeakerArrayDestroy},
	    {"4BlZurolOAo", A2GetSpeakerArrayCoefficients},
	    {"28QqMnuuJ9Y", A2GetSpeakerArrayAmbisonicsCoefficients},
	    {"DImz2Ft9E2g", A2GetSpeakerInfo},
	    {"b1HWDUC8zaE", A2Initialize}, // SetSystemDebugState
	    {"TViD1EZXkNI", A2Set3DLatency},
	    {"XHl38ZNknbs", A2Initialize}, // MasteringInit
	    {"v8iOE+j8a5o", A2Initialize}, // MasteringSetParam
	    {"VZidxi2cYh0", A2MasteringGetState},
	    {"2bbBBOkH4CY", A2Initialize}, // MasteringTerm
	    // Ajm
	    {"dl+4eHSzUu4", AjmInitialize},
	    {"Q3dyFuwGn64", AjmModuleRegister},
	    {"Wi7DtlLV+KI", AjmReturnOk}, // ModuleUnregister
	    {"MHur6qCsUus", AjmReturnOk}, // Finalize
	    {"AxoDrINp4J8", AjmInstanceCreate},
	    {"RbLbuKv8zho", AjmInstanceDestroy},
	    {"bkRHEYG6lEM", AjmReturnOk}, // MemoryRegister
	    {"pIpGiaYkHkM", AjmReturnOk}, // MemoryUnregister
	    {"MmpF1XsQiHw", AjmBatchInitialize},
	    {"5tOfnaClcqM", AjmBatchStart},
	    {"-qLsfDAywIY", AjmBatchWait},
	    {"NVDXiUesSbA", AjmReturnOk}, // BatchCancel
	    {"WfAiBW8Wcek", AjmBatchErrorDump},
	    {"AxhcqVv5AYU", AjmStrError},
	    {"ezM2OhNxzck", AjmBatchJobInitialize},
	    {"uJ3m8INuikg", AjmBatchJobClearContext},
	    {"39WxhR-ePew", AjmBatchJobDecode},
	    {"5LLWbpP5xi8", AjmBatchJobDecodeSingle},
	    {"SJ3i0DXP8vg", AjmBatchJobDecodeSplit},
	    {"SlVIGK1Kl38", AjmBatchJobEncode},
	    {"TBWW4aPfWcA", AjmBatchJobGetInfo},
	    {"uSrXaxT+oPQ", AjmBatchJobGetCodecInfo},
	    {"SkEwpiu3tZg", AjmBatchJobSetGaplessDecode},
	    {"Esr9db8S1S0", AjmBatchJobGetGaplessDecode},
	    {"81HsnXFbWS4", AjmBatchJobSetResampleParameters},
	    {"5ldnD16rYZw", AjmBatchJobSetResampleParametersEx},
	    {"JkdNCocpu1M", AjmBatchJobGetResampleInfo},
	    {"3cAg7xN995U", AjmBatchJobGetStatistics},
	    {"7FZsbyVRM4U", AjmBatchJobControl},
	    {"jVCWcthifr8", AjmBatchJobRun},
	    {"Z9NVCesiP0Q", AjmBatchJobRunSplit},
	    {"1t3ixYNXyuc", AjmDecAt9ParseConfigData},
	    {"eDFeTyi+G3Y", AjmDecMp3ParseFrame},
	    // Audiodec
	    {"VjhsmxpcezI", AudiodecInitLibrary},
	    {"h5jSB2QIDV0", AudiodecTermLibrary},
	    {"O3f1sLMWRvs", AudiodecCreateDecoder},
	    {"Tp+ZEy69mLk", AudiodecDeleteDecoder},
	    {"KHXHMDLkILw", AudiodecDecode},
	    {"6Vf9WTLDoss", AudiodecClearContext},
	    // Voice (src/libs/libVoice.cpp)
	    {"9TrhuGzberQ", VoiceInit},
	    {"IPHvnM5+g04", VoiceInit},
	    {"clyKUyi3RYU", VoiceReturnOk}, // SetThreadsParams
	    {"nXpje5yNpaE", VoiceCreatePort},
	    {"oV9GAdJ23Gw", VoiceConnectIPortToOPort},
	    {"ajVj3QG2um4", VoiceDisconnectIPortFromOPort},
	    {"b7kJI+nx2hg", VoiceDeletePort},
	    {"Oo0S5PH7FIQ", VoiceEnd},
	    {"54phPH2LZls", VoiceStart},
	    {"Ao2YNSA7-Qo", VoiceStop},
	    {"cQ6DGsQEjV4", VoiceReadFromOPort},
	    {"YeJl6yDlhW0", VoiceWriteToIPort},
	    {"CrLqDwWLoXM", VoiceGetPortInfo},
	    {"elcxZTEfHZM", VoiceGetPortAttr},
	    {"cJLufzou6bc", VoiceGetBitRate},
	    {"QBFoAIjJoXQ", VoiceSetVolume},
	    {"jjkCjneOYSs", VoiceGetVolume},
	    // Acm (src/libs/acm.cpp)
	    {"ZIXln2K3XMk", AcmContextCreate},
	    {"jBgBjAj02R8", AcmReturnOk}, // ContextDestroy
	    {"tW9W+CAG4FE", AcmBatchStartBuffer},
	    {"8fe55ktlNVo", AcmBatchStartBuffers},
	    {"RLN3gRlXJLE", AcmReturnOk}, // BatchWait
	    {"r7z5YQFZo+U", AcmJob<2 * 16>}, // BatchJobNotification
	    {"GTfJ64qFCPw", AcmReturnOk},    // BatchJobPriority
	    {"u70oWo92SYQ", AcmJob<1024>},   // ConvReverbSharedInput
	    {"9nLbWmRDpa8", AcmJob<1024>},   // ConvReverbSharedIr
	    {"KovqaFbmtsM", AcmJob<256>},    // Fft
	    {"DR-ZCmvVR9Q", AcmJob<256>},    // Ifft
	    {"LA4RCNKnFjg", AcmJob<512>},    // Panner
	    // AudioIn (src/libs/audio.cpp)
	    {"5NE8Sjc7VC8", AudioInOpen},
	    {"nya-R5gDYhM", AudioInHqOpen},
	    {"Jh6WbHhnI68", AudioInClose},
	    {"LozEOU8+anM", AudioInInput},
	    {"BohEAQ7DlUE", AudioInGetSilentState},
	};
	return table;
}

void ResetAudio() {
	g_contexts       = {};
	g_next_context   = 1;
	g_next_port      = 1;
	g_next_user      = 1;
	g_users.clear();
	g_latencies = {};
	g_speaker_arrays.clear();
	g_instances.clear();
	g_next_instance = 1;
	g_next_batch    = 1;
	g_ajm_string    = 0;
	g_ajm_logged    = 0;
	g_silent_logged = false;
	g_adec_init_count = {};
	for (auto& d: g_adec_decoders) {
		d = {};
	}
	g_voice_ports       = {};
	g_voice_next_port   = 0;
	g_voice_initialized = false;
	g_voice_started     = false;
	g_acm_next_context  = 1;
	g_acm_next_batch    = 1;
	g_audio_in          = {};
}

} // namespace WebHle
