// AudioOut2 and Ajm test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the
// web build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks what
// they do: AudioOut2 users, contexts, channel and object ports, PCM and spatial attributes, the
// grain queue (a blocking push sleeps until a grain has played), port and speaker state, mastering
// states and speaker arrays (panning gains with float arguments in xmm registers); Ajm instances,
// batches and jobs: a real ATRAC9 superframe decoded by LibAtrac9, MP3 and Opus streams parsed
// into frames of silence, gapless decoding and sideband results.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs audio2_test.elf) and then checks
// the grains it played: (0.25, -0.5) from the channel port and (0, 0.5) from an object on the
// right. Every check prints a line only when it fails; the program ends with "N checks, F failed"
// and "done".


#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
	void* (*resolve)(const char* nid);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

void* memset(void* d, int c, unsigned long n) {
	u8* p = (u8*)d;
	while (n--) *p++ = (u8)c;
	return d;
}
void* memcpy(void* d, const void* s, unsigned long n) {
	u8*       p = (u8*)d;
	const u8* q = (const u8*)s;
	while (n--) *p++ = *q++;
	return d;
}

// --- Output ---

static char g_out[4096];
static int  g_len;
static void Put(const char* s) {
	while (*s && g_len < (int)sizeof(g_out) - 1) g_out[g_len++] = *s++;
	g_out[g_len] = 0;
}
static void PutHex(u64 v) {
	char b[17];
	for (int i = 15; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
	b[16] = 0;
	Put(b);
}
static void PutDec(u64 v) {
	char b[21];
	int  i = 20;
	b[i]   = 0;
	do {
		b[--i] = (char)('0' + v % 10);
		v /= 10;
	} while (v);
	Put(b + i);
}
static void Flush(void) {
	IMPORTS->print(g_out);
	g_len    = 0;
	g_out[0] = 0;
}

static int g_checks, g_failed;
static void Check(int ok, const char* name, u64 got) {
	g_checks++;
	if (!ok) {
		g_failed++;
		Put("FAIL ");
		Put(name);
		Put(": got 0x");
		PutHex(got);
		Put("\n");
		Flush();
	}
}
#define EXPECT(name, cond)          Check((cond) != 0, name, 0)
#define EXPECT_EQ(name, got, want)  do { u64 g_ = (u64)(got); Check(g_ == (u64)(want), name, g_); } while (0)
#define EXPECT_INT(name, got, want) do { int g_ = (int)(got); Check(g_ == (int)(want), name, (u32)g_); } while (0)

// --- Calling functions by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C0(nid)                         K(nid)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(nid, a)                      K(nid)((u64)(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(nid, a, b)                   K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0, 0, 0)
#define C3(nid, a, b, c)                K(nid)((u64)(a), (u64)(b), (u64)(c), 0, 0, 0, 0, 0)
#define C4(nid, a, b, c, d)             K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), 0, 0, 0, 0)
#define C5(nid, a, b, c, d, e)          K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), 0, 0, 0)
#define C6(nid, a, b, c, d, e, f)       K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), 0, 0)
#define C7(nid, a, b, c, d, e, f, g)    K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), 0)
#define C8(nid, a, b, c, d, e, f, g, h) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), (u64)(h))

typedef u64 (*Fn9)(u64, u64, u64, u64, u64, u64, u64, u64, u64);
#define C9(nid, a, b, c, d, e, f, g, h, i) \
	((Fn9)IMPORTS->resolve(nid))((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), (u64)(h), (u64)(i))

typedef struct {
	float x, y, z;
} Pos;
typedef u64 (*CoeffFn)(u64 handle, Pos pos, float spread, float* gains, u32 count, u8 height_aware, float radius);
typedef u64 (*ResampleFn)(void* info, u32 instance, float ratio, u32 flags, void* result);

static int Near(float a, float b) {
	float d = a - b;
	return d < 0.001f && d > -0.001f;
}

// --- AudioOut2 ---

#define PROCESS_TIME          "4J2sUJmuHZQ" // sceKernelGetProcessTime, in microseconds
#define A2_USER_CREATE        "xywYcRB7nbQ"
#define A2_USER_DESTROY       "IaZXJ9M79uo"
#define A2_USER_ATTRIBUTES    "iE8trxPKnAg"
#define A2_RESET_PARAM        "t5YrizufpQc"
#define A2_QUERY_MEMORY       "pDmme7Bgm6E"
#define A2_CONTEXT_CREATE     "0x6o1VVAYSY"
#define A2_CONTEXT_DESTROY    "on6ZH7Abo10"
#define A2_ADVANCE            "PE2zHMqLSHs"
#define A2_PUSH               "aII9h5nli9U"
#define A2_QUEUE_LEVEL        "R7d0F1g2qsU"
#define A2_PORT_CREATE        "JK2wamZPzwM"
#define A2_PORT_DESTROY       "cd+Rtw+D1x8"
#define A2_PORT_SET_ATTRS     "8XTArSPyWHk"
#define A2_PORT_GET_STATE     "gatEUKG+Ea4"
#define A2_SYSTEM_STATE       "bkBN+CMLwRc"
#define A2_SPEAKER_INFO       "DImz2Ft9E2g"
#define A2_MASTERING_STATE    "VZidxi2cYh0"
#define A2_ARRAY_MEMORY_SIZE  "G1YOKDJYX2Y"
#define A2_ARRAY_CREATE       "+k91hoTuoA8"
#define A2_ARRAY_DESTROY      "erCWQR5eKiQ"
#define A2_ARRAY_COEFFICIENTS "4BlZurolOAo"

struct ContextParam {
	u32 max_ports, max_object_ports, guarantee_object_ports, queue_depth, num_grains, flags, reserved[10];
};
struct PortParam {
	u16 port_type, pad;
	u32 data_format, sampling_freq, flags;
	u64 user;
	u32 reserved[10];
};
struct Attribute {
	u32         id;
	int         reserved;
	const void* value;
	u64         size;
};

#define GRAINS 4800 // 100 ms grains keep the queue checks clear of timing
static float g_stereo[GRAINS * 2];
static float g_mono[GRAINS];
static u8    g_context_memory[0x20000];

static void TestAudioOut2(void) {
	u64 user = 0;
	EXPECT_INT("UserCreate", C2(A2_USER_CREATE, 1000, &user), 0);
	EXPECT("user handle", user != 0);

	struct ContextParam p;
	memset(&p, 0xff, sizeof(p));
	EXPECT_INT("ContextResetParam", C1(A2_RESET_PARAM, &p), 0);
	EXPECT_EQ("default max ports", p.max_ports, 8);
	EXPECT_EQ("default object ports", p.max_object_ports, 0);
	EXPECT_EQ("default queue depth", p.queue_depth, 1);
	EXPECT_EQ("default grains", p.num_grains, 256);
	u64 size = 0;
	EXPECT_INT("ContextQueryMemory", C2(A2_QUERY_MEMORY, &p, &size), 0);
	EXPECT_EQ("context memory", size, 0x10590);
	p.max_object_ports = 600;
	EXPECT_INT("too many object ports", C2(A2_QUERY_MEMORY, &p, &size), 0x80268001);

	p.max_ports        = 2;
	p.max_object_ports = 4;
	p.queue_depth      = 2;
	p.num_grains       = GRAINS;
	u64 ctx            = 0;
	EXPECT_INT("ContextCreate", C4(A2_CONTEXT_CREATE, &p, g_context_memory, sizeof(g_context_memory), &ctx), 0);

	struct PortParam pp;
	memset(&pp, 0, sizeof(pp));
	pp.port_type     = 0;
	pp.data_format   = 0x200; // float, 2 channels
	pp.sampling_freq = 48000;
	pp.user          = user;
	u64 port = 0, object = 0, bad = 0;
	EXPECT_INT("PortCreate", C3(A2_PORT_CREATE, ctx, &pp, &port), 0);
	pp.user = 4242;
	EXPECT_INT("PortCreate for an unknown user", C3(A2_PORT_CREATE, ctx, &pp, &bad), 0x80268001);
	pp.user      = user;
	pp.port_type = 0x100;
	EXPECT_INT("object port in stereo", C3(A2_PORT_CREATE, ctx, &pp, &bad), 0x80268001);
	pp.data_format = 0x100; // float, mono
	EXPECT_INT("object PortCreate", C3(A2_PORT_CREATE, ctx, &pp, &object), 0);
	EXPECT("port handles differ", port != object && port != 0 && object != 0);

	u32 level = 99, available = 99;
	EXPECT_INT("GetQueueLevel", C3(A2_QUEUE_LEVEL, ctx, &level, &available), 0);
	EXPECT_EQ("empty queue", level, 0);
	EXPECT_EQ("free entries", available, 2);

	for (int i = 0; i < GRAINS; i++) {
		g_stereo[2 * i]     = 0.25f;
		g_stereo[2 * i + 1] = -0.5f;
		g_mono[i]           = 0.5f;
	}
	const void* stereo_pcm = g_stereo;
	const void* mono_pcm   = g_mono;
	const Pos   right      = {1, 0, 0};
	struct Attribute attrs[2];
	attrs[0].id       = 0; // PCM
	attrs[0].reserved = 0;
	attrs[0].value    = &stereo_pcm;
	attrs[0].size     = 8;
	attrs[1]          = attrs[0];
	EXPECT_INT("the same attribute twice", C3(A2_PORT_SET_ATTRS, port, attrs, 2), 0x80268001);
	attrs[1].id    = 3; // position
	attrs[1].value = &right;
	attrs[1].size  = sizeof(right);
	EXPECT_INT("a position on a channel port", C3(A2_PORT_SET_ATTRS, port, attrs, 2), 0x80268001);
	EXPECT_INT("Advance", C1(A2_ADVANCE, ctx), 0);
	EXPECT_INT("PCM on the channel port", C3(A2_PORT_SET_ATTRS, port, attrs, 1), 0);
	attrs[0].value = &mono_pcm;
	EXPECT_INT("PCM and position on the object", C3(A2_PORT_SET_ATTRS, object, attrs, 2), 0);
	EXPECT_INT("an unknown port", C3(A2_PORT_SET_ATTRS, 12345, attrs, 1), 0x80268009);
	EXPECT_INT("Push", C2(A2_PUSH, ctx, 0), 0);
	EXPECT_INT("GetQueueLevel after a push", C3(A2_QUEUE_LEVEL, ctx, &level, &available), 0);
	EXPECT_EQ("one grain queued", level, 1);

	// The queue is full after this push: a blocking push waits until the first grain has played.
	EXPECT_INT("Advance again", C1(A2_ADVANCE, ctx), 0);
	const u64 before = C0(PROCESS_TIME);
	EXPECT_INT("blocking Push", C2(A2_PUSH, ctx, 1), 0);
	const u64 waited = C0(PROCESS_TIME) - before;
	EXPECT("a blocking push on a full queue waits for a grain", waited >= 50000 && waited < 1000000);
	EXPECT_INT("GetQueueLevel after the wait", C3(A2_QUEUE_LEVEL, ctx, &level, &available), 0);
	EXPECT_EQ("a free entry", level, 1);
	EXPECT_INT("Advance into the free entry", C1(A2_ADVANCE, ctx), 0);
	EXPECT_INT("Advance on a full queue", C1(A2_ADVANCE, ctx), 0x80268008);
	EXPECT_INT("GetQueueLevel when full", C3(A2_QUEUE_LEVEL, ctx, &level, &available), 0x80268008);
	EXPECT_EQ("no free entries", available, 0);
	EXPECT_INT("Push the reserved grain", C2(A2_PUSH, ctx, 0), 0);
	EXPECT_INT("Push blocking > 1", C2(A2_PUSH, ctx, 2), 0x80268001);

	u8 state[64];
	memset(state, 0xee, sizeof(state));
	EXPECT_INT("PortGetState", C2(A2_PORT_GET_STATE, port, state), 0);
	EXPECT_EQ("port output", *(u16*)state, 1);
	EXPECT_EQ("port channels", state[2], 2);
	EXPECT_EQ("port volume", *(u16*)(state + 4), 0xffff);
	float loudness = 0;
	EXPECT_INT("GetSystemState", C1(A2_SYSTEM_STATE, &loudness), 0);
	EXPECT("loudness", Near(loudness, -70.0f));

	u8 info[80];
	EXPECT_INT("GetSpeakerInfo", C2(A2_SPEAKER_INFO, info, 0), 0);
	EXPECT_EQ("speaker bits", *(u32*)(info + 4), 3);
	EXPECT_EQ("front left angle", *(u16*)(info + 16), 30);
	EXPECT_EQ("front right angle", *(u16*)(info + 20), (u16)-30);
	EXPECT_EQ("no third speaker", *(u16*)(info + 24), (u16)-360);
	EXPECT_INT("GetSpeakerInfo flags", C2(A2_SPEAKER_INFO, info, 2), 0x80268001);

	u32 ctx_attrs = 0, port_attrs = 0;
	EXPECT_INT("UserGetSupportedAttributes", C3(A2_USER_ATTRIBUTES, user, &ctx_attrs, &port_attrs), 0);
	EXPECT_EQ("context attributes before SDK 9", ctx_attrs, 0x3);
	EXPECT_EQ("port attributes before SDK 9", port_attrs, 0x653);
	EXPECT_INT("UserGetSupportedAttributes of an unknown user", C3(A2_USER_ATTRIBUTES, 999, &ctx_attrs, 0), 0x80268010);
	EXPECT_INT("UserDestroy with ports", C1(A2_USER_DESTROY, user), 0x80268007);

	u8 mastering[400];
	memset(mastering, 0xcc, sizeof(mastering));
	*(u32*)mastering = 1;
	EXPECT_INT("MasteringGetState", C3(A2_MASTERING_STATE, mastering, 0, user), 0);
	EXPECT_EQ("compressor states id", *(u32*)(mastering + 16), 0x01010001);
	EXPECT_EQ("compressor states size", *(u32*)(mastering + 20), 208);
	EXPECT_EQ("limiter states id", *(u32*)(mastering + 224), 0x01010003);
	EXPECT_EQ("limiter states size", *(u32*)(mastering + 228), 112);
	EXPECT_EQ("states end", mastering[336], 0xcc);
	*(u32*)mastering = 3;
	EXPECT_INT("unknown mastering states", C3(A2_MASTERING_STATE, mastering, 0, user), 0x80268204);

	EXPECT_INT("PortDestroy", C1(A2_PORT_DESTROY, port), 0);
	EXPECT_INT("object PortDestroy", C1(A2_PORT_DESTROY, object), 0);
	EXPECT_INT("ContextDestroy", C1(A2_CONTEXT_DESTROY, ctx), 0);
	EXPECT_INT("Advance on a destroyed context", C1(A2_ADVANCE, ctx), 0x80268001);
	EXPECT_INT("UserDestroy", C1(A2_USER_DESTROY, user), 0);
	EXPECT_INT("UserDestroy twice", C1(A2_USER_DESTROY, user), 0x80268001);
}

static u8 g_array_memory[0x1000];

static void TestSpeakerArrays(void) {
	EXPECT_EQ("speaker array memory", C3(A2_ARRAY_MEMORY_SIZE, 2, 0, 0), 0x480);
	EXPECT_EQ("3D ambisonic speaker array memory", C3(A2_ARRAY_MEMORY_SIZE, 8, 1, 1), 0x400 + 8 * 0x100 + 0x200);
	const Pos positions[2] = {{-1, 0, 1}, {1, 0, 1}}; // front left, front right
	struct {
		const Pos* positions;
		u32        count;
		u8         is_3d, pad[3];
		void*      buffer;
		u64        size;
		u32        correction_type;
		float      correction_gain;
		u32        reserved[6];
	} param;
	memset(&param, 0, sizeof(param));
	param.positions = positions;
	param.count     = 2;
	param.buffer    = g_array_memory;
	param.size      = 0x400;
	u64 handle      = 0;
	EXPECT_INT("SpeakerArrayCreate with too little memory", C3(A2_ARRAY_CREATE, &handle, &param, 0), 0x80268001);
	param.size = 0x480;
	EXPECT_INT("SpeakerArrayCreate", C3(A2_ARRAY_CREATE, &handle, &param, 0), 0);
	EXPECT_EQ("speaker array handle", handle, (u64)g_array_memory);

	CoeffFn coefficients = (CoeffFn)IMPORTS->resolve(A2_ARRAY_COEFFICIENTS);
	float   gains[2]     = {-1, -1};
	const Pos front      = {0, 0, 1};
	EXPECT_INT("coefficients straight ahead", coefficients(handle, front, 0, gains, 2, 0, 1.0f), 0);
	EXPECT("ahead: equal gains", Near(gains[0], 0.7071f) && Near(gains[1], 0.7071f));
	const Pos front_right = {1, 0, 1};
	EXPECT_INT("coefficients front right", coefficients(handle, front_right, 0, gains, 2, 0, 1.0f), 0);
	EXPECT("front right: the right speaker", Near(gains[0], 0) && Near(gains[1], 1));
	EXPECT_INT("coefficients with a bad radius", coefficients(handle, front, 0, gains, 2, 0, 5.0f), 0x80268001);
	EXPECT_INT("coefficients for 3 speakers", coefficients(handle, front, 0, gains, 3, 0, 1.0f), 0x80268001);
	EXPECT_INT("SpeakerArrayDestroy", C1(A2_ARRAY_DESTROY, handle), 0);
	EXPECT_INT("SpeakerArrayDestroy twice", C1(A2_ARRAY_DESTROY, handle), 0x80268001);
}

// --- Ajm ---

#define AJM_INITIALIZE        "dl+4eHSzUu4"
#define AJM_MODULE_REGISTER   "Q3dyFuwGn64"
#define AJM_INSTANCE_CREATE   "AxoDrINp4J8"
#define AJM_INSTANCE_DESTROY  "RbLbuKv8zho"
#define AJM_BATCH_INITIALIZE  "MmpF1XsQiHw"
#define AJM_BATCH_START       "5tOfnaClcqM"
#define AJM_BATCH_WAIT        "-qLsfDAywIY"
#define AJM_JOB_INITIALIZE    "ezM2OhNxzck"
#define AJM_JOB_DECODE        "39WxhR-ePew"
#define AJM_JOB_GET_INFO      "TBWW4aPfWcA"
#define AJM_JOB_CODEC_INFO    "uSrXaxT+oPQ"
#define AJM_JOB_SET_GAPLESS   "SkEwpiu3tZg"
#define AJM_JOB_GET_GAPLESS   "Esr9db8S1S0"
#define AJM_JOB_SET_RESAMPLE  "81HsnXFbWS4"
#define AJM_JOB_RUN           "jVCWcthifr8"
#define AJM_AT9_PARSE_CONFIG  "1t3ixYNXyuc"
#define AJM_MP3_PARSE_FRAME   "eDFeTyi+G3Y"

#define RUN_MULTIPLE_FRAMES (1ull << 12)
#define SIDEBAND_FORMAT     (1ull << 46)
#define SIDEBAND_STREAM     (1ull << 47)

struct BatchInfo {
	void* buffer;
	u64   offset, size;
	void* last_good_job;
	void* last_good_job_ra;
};
struct StreamResult {
	int result, internal;
	int consumed, produced;
	u64 total_samples;
	u32 frames, reserved;
};

// One ATRAC9 superframe (48 kHz mono, four frames of 256 samples in 1536 bytes) made for this test
// and checked with LibAtrac9 on the desktop: its PCM hashes to 736093892.
static const u8 g_at9_config[8] = {0xfe, 0x70, 0x2f, 0xf0};
static const u8 g_at9_head[] = {
	0x00, 0x00, 0x00, 0x00, 0x04, 0x90, 0x4d, 0xe4, 0x12, 0xa1, 0xe1, 0xf5, 0xdb, 0xf9, 0x8e, 0x13,
	0x07, 0x53, 0xee, 0x05, 0xf6, 0x90, 0x43, 0xda, 0x0b, 0xb7, 0xe9, 0x1d, 0x55, 0xa4, 0x34, 0xc1,
	0xb6, 0xe5, 0xc0, 0x8b, 0xbd, 0xa0, 0x71, 0xd4, 0xe4, 0xbc, 0x46, 0xbc, 0x53, 0x91, 0x8a, 0xbd,
	0xb5, 0x30, 0x98, 0x9e, 0xad, 0x34, 0xbc, 0xe8, 0xfb, 0x34, 0xc5, 0xff, 0xec, 0x9b, 0xa1, 0xb0,
	0xe3, 0x5c, 0x4e, 0xfa, 0xc3, 0xfb, 0x1b, 0x61, 0x80, 0x00, 0x00, 0x00, 0x04, 0x90, 0x4d, 0xe4,
	0x12, 0xa1, 0xe1, 0xf5, 0xdb, 0xf9, 0x8e, 0x13, 0x07, 0x53, 0xee, 0x05, 0xf6, 0x90, 0x43, 0xda,
	0x0b, 0xb7, 0xe9, 0x1d, 0x55, 0xa4, 0x34, 0xc1, 0xb6, 0xe5, 0xc0, 0x8b, 0xbd, 0xa0, 0x71, 0xd4,
	0xe4, 0xbc, 0x46, 0xbc, 0x53, 0x91, 0x8a, 0xbd, 0xb5, 0x30, 0x98, 0x9e, 0xad, 0x34, 0xbc, 0xe8,
	0xfb, 0x34, 0xc5, 0xff, 0xec, 0x9b, 0xa1, 0xb0, 0xe3, 0x5c, 0x4e, 0xfa, 0xc3, 0xfb, 0x1b, 0x61,
	0x80, 0x00, 0x00, 0x00, 0x04, 0x90, 0x4d, 0xe4, 0x12, 0xa1, 0xe1, 0xf5, 0xdb, 0xf9, 0x8e, 0x13,
	0x07, 0x53, 0xee, 0x05, 0xf6, 0x90, 0x43, 0xda, 0x0b, 0xb7, 0xe9, 0x1d, 0x55, 0xa4, 0x34, 0xc1,
	0xb6, 0xe5, 0xc0, 0x8b, 0xbd, 0xa0, 0x71, 0xd4, 0xe4, 0xbc, 0x46, 0xbc, 0x53, 0x91, 0x8a, 0xbd,
	0xb5, 0x30, 0x98, 0x9e, 0xad, 0x34, 0xbc, 0xe8, 0xfb, 0x34, 0xc5, 0xff, 0xec, 0x9b, 0xa1, 0xb0,
	0xe3, 0x5c, 0x4e, 0xfa, 0xc3, 0xfb, 0x1b, 0x61, 0x80, 0x00, 0x00, 0x00, 0x04, 0x90, 0x4d, 0xe4,
	0x12, 0xa1, 0xe1, 0xf5, 0xdb, 0xf9, 0x8e, 0x13, 0x07, 0x53, 0xee, 0x05, 0xf6, 0x90, 0x43, 0xda,
	0x0b, 0xb7, 0xe9, 0x1d, 0x55, 0xa4, 0x34, 0xc1, 0xb6, 0xe5, 0xc0, 0x8b, 0xbd, 0xa0, 0x71, 0xd4,
	0xe4, 0xbc, 0x46, 0xbc, 0x53, 0x91, 0x8a, 0xbd, 0xb5, 0x30, 0x98, 0x9e, 0xad, 0x34, 0xbc, 0xe8,
	0xfb, 0x34, 0xc5, 0xff, 0xec, 0x9b, 0xa1, 0xb0, 0xe3, 0x5c, 0x4e, 0xfa, 0xc3, 0xfb, 0x1b, 0x61
};
static u8    g_at9[1536];
static short g_pcm[4096];
static u8    g_batch_memory[1024];
static u8    g_dec[16384];

static u32 PcmHash(int count) {
	u32 h = 0;
	for (int i = 0; i < count; i++) h = h * 31 + (u16)g_pcm[i];
	return h;
}

static void TestAjm(void) {
	u32 ctx = 0;
	EXPECT_INT("AjmInitialize", C2(AJM_INITIALIZE, 0, &ctx), 0);
	EXPECT_EQ("Ajm context", ctx, 1);
	EXPECT_INT("ModuleRegister ATRAC9", C3(AJM_MODULE_REGISTER, ctx, 1, 0), 0);
	EXPECT_INT("ModuleRegister with another context", C3(AJM_MODULE_REGISTER, 2, 1, 0), 0x80930002);
	EXPECT_INT("ModuleRegister of no codec", C3(AJM_MODULE_REGISTER, ctx, 99, 0), 0x80930005);
	EXPECT_INT("ModuleRegister CELP8", C3(AJM_MODULE_REGISTER, ctx, 3, 0), 0x80930008);

	u8 config_info[20];
	EXPECT_INT("AjmDecAt9ParseConfigData", C2(AJM_AT9_PARSE_CONFIG, g_at9_config, config_info), 0);
	EXPECT_EQ("AT9 channels", *(u32*)config_info, 1);
	EXPECT_EQ("AT9 rate", *(u32*)(config_info + 4), 48000);
	EXPECT_EQ("AT9 frame samples", *(u32*)(config_info + 8), 256);
	EXPECT_EQ("AT9 superframe samples", *(u32*)(config_info + 12), 1024);
	EXPECT_EQ("AT9 superframe size", *(u32*)(config_info + 16), 1536);

	u32 at9 = 0;
	EXPECT_INT("InstanceCreate ATRAC9", C4(AJM_INSTANCE_CREATE, ctx, 1, 1 /* mono, S16 */, &at9), 0);
	EXPECT_EQ("instance codec", at9 >> 14, 1);
	struct BatchInfo batch;
	EXPECT_INT("BatchInitialize", C3(AJM_BATCH_INITIALIZE, g_batch_memory, sizeof(g_batch_memory), &batch), 0);
	int result[2] = {-1, -1};
	EXPECT_INT("JobInitialize", C5(AJM_JOB_INITIALIZE, &batch, at9, g_at9_config, 8, result), 0);
	EXPECT_INT("initialize result", result[0], 0);
	u32 codec_info[6];
	memset(codec_info, 0xff, sizeof(codec_info));
	EXPECT_INT("JobGetCodecInfo", C4(AJM_JOB_CODEC_INFO, &batch, at9, codec_info, sizeof(codec_info)), 0);
	EXPECT_EQ("codec info result", codec_info[0], 0);
	EXPECT_EQ("superframe size", codec_info[2], 1536);
	EXPECT_EQ("frames in a superframe", codec_info[3], 4);
	EXPECT_EQ("next frame size", codec_info[4], 1536);
	EXPECT_EQ("frame samples", codec_info[5], 256);

	memcpy(g_at9, g_at9_head, sizeof(g_at9_head));
	struct StreamResult sr;
	memset(&sr, 0xff, sizeof(sr));
	EXPECT_INT("JobDecode ATRAC9", C7(AJM_JOB_DECODE, &batch, at9, g_at9, sizeof(g_at9), g_pcm, sizeof(g_pcm), &sr), 0);
	EXPECT_INT("decode result", sr.result, 0);
	EXPECT_INT("superframe consumed", sr.consumed, 1536);
	EXPECT_INT("PCM produced", sr.produced, 2048);
	EXPECT_EQ("samples decoded", sr.total_samples, 1024);
	EXPECT_EQ("frames decoded", sr.frames, 4);
	EXPECT_EQ("the PCM LibAtrac9 makes on the desktop", PcmHash(1024), 736093892u);
	u32 format[8];
	EXPECT_INT("JobGetInfo", C3(AJM_JOB_GET_INFO, &batch, at9, format), 0);
	EXPECT_EQ("format channels", format[2], 1);
	EXPECT_EQ("format channel mask", format[3], 0x4);
	EXPECT_EQ("format rate", format[4], 48000);
	EXPECT_EQ("format encoding", format[5], 0);
	EXPECT_EQ("jobs in the batch", batch.offset, 48 + 64 + 64 + 64);
	EXPECT_EQ("last good job", (u64)batch.last_good_job, (u64)(g_batch_memory + 176));
	u8  error[32];
	u32 id = 0;
	EXPECT_INT("BatchStart", C5(AJM_BATCH_START, ctx, &batch, 0, error, &id), 0);
	EXPECT_INT("BatchWait", C4(AJM_BATCH_WAIT, ctx, id, 0xffffffff, error), 0);

	struct BatchInfo small;
	EXPECT_INT("BatchInitialize small", C3(AJM_BATCH_INITIALIZE, g_batch_memory, 40, &small), 0);
	EXPECT_INT("a job that doesn't fit", C3(AJM_JOB_GET_INFO, &small, at9, format), 0x80930012);
	EXPECT_INT("BatchInitialize again", C3(AJM_BATCH_INITIALIZE, g_batch_memory, sizeof(g_batch_memory), &batch), 0);

	// MP3: two MPEG-1 layer III frames (128 kbps, 44.1 kHz, stereo, 417 bytes) and the start of a
	// third, with a little junk before them.
	u8 header[4] = {0xff, 0xfb, 0x90, 0x00};
	u8 mp3_info[40];
	EXPECT_INT("AjmDecMp3ParseFrame", C4(AJM_MP3_PARSE_FRAME, header, 4, 0, mp3_info), 0);
	EXPECT_EQ("MP3 frame size", *(u64*)mp3_info, 417);
	EXPECT_EQ("MP3 channels", *(u32*)(mp3_info + 8), 2);
	EXPECT_EQ("MP3 samples", *(u32*)(mp3_info + 12), 1152);
	EXPECT_EQ("MP3 bitrate", *(u32*)(mp3_info + 16), 128000);
	EXPECT_EQ("MP3 rate", *(u32*)(mp3_info + 20), 44100);
	static u8 mp3[3 + 417 * 2 + 10];
	memset(mp3, 0, sizeof(mp3));
	for (int f = 0; f < 3; f++) memcpy(mp3 + 3 + 417 * f, header, 4);
	u32 mp3_instance = 0;
	EXPECT_INT("InstanceCreate MP3", C4(AJM_INSTANCE_CREATE, ctx, 0, 2, &mp3_instance), 0);
	memset(g_dec, 0x55, sizeof(g_dec));
	struct {
		int result, internal;
		u32 format[6];
		int consumed, produced;
		u64 total_samples;
		u32 frames, reserved;
	} side;
	memset(&side, 0xff, sizeof(side));
	EXPECT_INT("JobRun MP3", C9(AJM_JOB_RUN, &batch, mp3_instance, RUN_MULTIPLE_FRAMES | SIDEBAND_FORMAT | SIDEBAND_STREAM,
	                            mp3, sizeof(mp3), g_dec, sizeof(g_dec), &side, sizeof(side)), 0);
	EXPECT_INT("MP3 result", side.result, 0);
	EXPECT_INT("MP3 consumed", side.consumed, 3 + 417 * 2);
	EXPECT_INT("MP3 produced", side.produced, 2 * 1152 * 2 * 2);
	EXPECT_EQ("MP3 frames", side.frames, 2);
	EXPECT_EQ("MP3 sideband channels", side.format[0], 2);
	EXPECT_EQ("MP3 sideband rate", side.format[2], 44100);
	EXPECT_EQ("MP3 sideband bitrate", side.format[4], 128000);
	EXPECT("MP3 silence", g_dec[0] == 0 && g_dec[9215] == 0 && g_dec[9216] == 0x55);

	// Gapless: skip 100 samples, stop after 1500.
	const u32 gapless[2] = {1500, 100};
	EXPECT_INT("JobSetGaplessDecode", C5(AJM_JOB_SET_GAPLESS, &batch, mp3_instance, gapless, 1, result), 0);
	EXPECT_INT("gapless result", result[0], 0);
	memset(&sr, 0xff, sizeof(sr));
	EXPECT_INT("JobDecode MP3 gapless", C7(AJM_JOB_DECODE, &batch, mp3_instance, mp3 + 3, 417 * 2, g_dec, sizeof(g_dec), &sr), 0);
	EXPECT_INT("gapless produced", sr.produced, 1500 * 2 * 2);
	u32 gapless_state[4];
	EXPECT_INT("JobGetGaplessDecode", C3(AJM_JOB_GET_GAPLESS, &batch, mp3_instance, gapless_state), 0);
	EXPECT_EQ("gapless samples left", gapless_state[2], 0);
	EXPECT_EQ("gapless skipped", gapless_state[3] >> 16, 100 + 1152 - 448);
	EXPECT_INT("InstanceDestroy", C2(AJM_INSTANCE_DESTROY, ctx, mp3_instance), 0);
	memset(&sr, 0, sizeof(sr));
	EXPECT_INT("JobDecode a destroyed instance", C7(AJM_JOB_DECODE, &batch, mp3_instance, mp3, 10, g_dec, 100, &sr), 0);
	EXPECT_INT("destroyed instance result", sr.result, 4); // AJM_RESULT_INVALID_PARAMETER

	// Opus: two 20 ms CELT packets, each with its 16-bit size.
	u32 opus = 0;
	EXPECT_INT("InstanceCreate Opus", C4(AJM_INSTANCE_CREATE, ctx, 24, 2, &opus), 0);
	u8 packets[24];
	memset(packets, 0, sizeof(packets));
	packets[0] = 10, packets[2] = 0xf8;
	packets[12] = 10, packets[14] = 0xf8;
	memset(&sr, 0xff, sizeof(sr));
	EXPECT_INT("JobDecode before initializing", C7(AJM_JOB_DECODE, &batch, opus, packets, 24, g_dec, sizeof(g_dec), &sr), 0);
	EXPECT_INT("not initialized", sr.result, 1);
	const u32 opus_params[3] = {2, 48000, 0};
	EXPECT_INT("JobInitialize Opus", C5(AJM_JOB_INITIALIZE, &batch, opus, opus_params, 12, result), 0);
	EXPECT_INT("Opus initialize result", result[0], 0);
	memset(&sr, 0xff, sizeof(sr));
	EXPECT_INT("JobDecode Opus", C7(AJM_JOB_DECODE, &batch, opus, packets, 24, g_dec, sizeof(g_dec), &sr), 0);
	EXPECT_INT("Opus result", sr.result, 8); // AJM_RESULT_PARTIAL_INPUT: nothing left after the two packets
	EXPECT_INT("Opus consumed", sr.consumed, 24);
	EXPECT_INT("Opus produced", sr.produced, 2 * 960 * 2 * 2);
	EXPECT_EQ("Opus frames", sr.frames, 2);
	ResampleFn set_resample = (ResampleFn)IMPORTS->resolve(AJM_JOB_SET_RESAMPLE);
	EXPECT_INT("JobSetResampleParameters", set_resample(&batch, opus, 1.5f, 0, result), 0);
	EXPECT_INT("resampling without the instance flag", result[0], 4);
}

static void RunAll(void) {
	TestAudioOut2();
	TestSpeakerArrays();
	TestAjm();
	PutDec((u64)g_checks);
	Put(" checks, ");
	PutDec((u64)g_failed);
	Put(" failed\ndone\n");
	Flush();
}

void _start(void) {
	RunAll();
	IMPORTS->exit(g_failed);
	for (;;) {
	}
}
