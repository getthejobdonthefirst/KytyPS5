// Controller test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks their
// results against KytyPS5's src/libs/controller.cpp, padVr.cpp and libPad.cpp: opening ports for
// each player and port type, controller information, samples read with scePadRead and
// scePadReadState, motion, vibration and light bar calls, trigger effects and the states they
// report as the triggers move, device classes, the Sense controller functions (no headset), and
// the Mouse and Keyboard libraries, with the error codes of each.
//
// Controller input comes from the test runner: printing "@pad buttons lx ly rx ry l2 r2" has
// tests/kernel_test.mjs pass that state to setPad, as the page does each frame.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs pad_test.elf). Every check prints
// a line only when it fails; the program ends with "N checks, F failed" and "done".

#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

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
#define A(x) ((u64)(x))
#define C0(n)                         K(n)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)                      K(n)(A(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)                   K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)                K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d)             K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0)
#define C6(n, a, b, c, d, e, f)       K(n)(A(a), A(b), A(c), A(d), A(e), A(f), 0, 0)

// Pad
#define PAD_INIT               "hv1luiJrqQM"
#define PAD_OPEN               "xk0AcarP3V4"
#define PAD_OPEN_EXT           "WFIiSfXGUq8"
#define PAD_GET_HANDLE         "u1GRHp+oWoY"
#define PAD_CLASS_EXT_INFO     "AcslpN1jHR8"
#define PAD_CLASS_PARSE        "IHPqcbc0zCA"
#define PAD_SET_MOTION         "clVvL4ZDntw"
#define PAD_SET_DEADBAND       "r44mAxdSG+U"
#define PAD_RESET_ORIENTATION  "rIZnR6eSpvk"
#define PAD_SET_TILT           "vDLMoJLde8I"
#define PAD_GET_INFO           "gjP9-KQzoUk"
#define PAD_IS_REMOTE          "fCWdlnmB1Ks"
#define PAD_EXT_INFO           "hGbf2QTBmqc"
#define PAD_SET_TRIGGER        "2JgFB2n9oUM"
#define PAD_READ_STATE         "YndgXqQVV7c"
#define PAD_READ               "q1cHNfGycLI"
#define PAD_SET_VIBRATION      "yFVnOdGxvZY"
#define PAD_SET_VIBRATION_MODE "W2G-yoyMF5U"
#define PAD_WEAK_MIC           "Yq0zOH7YNOM"
#define PAD_GET_TRIGGER_STATE  "znaWI0gpuo8"
#define PAD_RESET_LIGHT        "DscD1i9HX1w"
#define PAD_SET_LIGHT          "RR4novUEENY"
#define PAD_CLOSE              "6ncge5+l5Qs"
#define PAD_CLEAR              "n3kSX62fgNo"
#define VR_READ_STATE          "iA-DdobUen8"
#define VR_DEVICE_INFO         "mbJHDdjhVeY"
#define VR_SET_VIBRATION_MODE  "Wf6-PNCyY20"
#define VR_SET_TRIGGERS        "v8P+9PRqg10"
#define VR_GET_TRIGGER_STATES  "AVr6AKXGc0M"
#define VR_GET_TRIGGER_STATES2 "OL2CJ2idmhk"
// Mouse
#define MOUSE_INIT  "Qs0wWulgl7U"
#define MOUSE_OPEN  "RaqxZIf6DvE"
#define MOUSE_CLOSE "cAnT0Rw-IwU"
#define MOUSE_READ  "x8qnXqh-tiM"
// Keyboard
#define KEYBOARD_INIT       "wadT3QBCGY0"
#define KEYBOARD_OPEN       "HJ+KnEHcaxI"
#define KEYBOARD_CLOSE      "0LWei+c7RNc"
#define KEYBOARD_READ_STATE "6HpE68bzX6M"
#define KEYBOARD_READ       "xybbGMCr738"
#define KEYBOARD_KEY2CHAR   "yO9JwdRhtSA"

#define ERR_INVALID_ARG    0x80920001
#define ERR_INVALID_HANDLE 0x80920003
#define ERR_ALREADY_OPENED 0x80920004
#define ERR_NOT_INIT       0x80920005
#define ERR_NOT_CONNECTED  0x80920007
#define ERR_NO_HANDLE      0x80920008
#define ERR_MOUSE_ARG      0x80df0001
#define ERR_MOUSE_HANDLE   0x80df0003
#define ERR_KEYBOARD_ARG    0x80da0001
#define ERR_KEYBOARD_HANDLE 0x80da0003

#define USER     1000 // the initial user, player 1
#define FLOAT_1  0x3f800000u

#define L2       0x100u
#define R2       0x200u
#define TRIANGLE 0x1000u
#define CIRCLE   0x2000u
#define CROSS    0x4000u
#define SQUARE   0x8000u

struct PadData { // ScePadData; the floats as their bits
	u32 buttons;
	u8  lx, ly, rx, ry, l2, r2, padding[2];
	u32 orientation[4];
	u32 accel[3];
	u32 gyro[3];
	u8  touch[24];
	u8  connected;
	u8  padding2[3];
	u64 timestamp;
	u8  extension[16];
	u8  connected_count;
	u8  reserve[2];
	u8  unique_len;
	u8  unique[12];
};
typedef char PadDataIs120Bytes[sizeof(struct PadData) == 120 ? 1 : -1];

struct TriggerParam { // PadTriggerEffectParam
	u8 mask;
	u8 reserve[7];
	struct {
		u32 mode;
		u8  reserve[4];
		u8  data[48];
	} command[2];
};
typedef char TriggerParamIs120Bytes[sizeof(struct TriggerParam) == 120 ? 1 : -1];

static u32 Rd32(const u8* p) {
	return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}
static int AllBytes(const u8* p, int n, u8 v) {
	for (int i = 0; i < n; i++) {
		if (p[i] != v) return 0;
	}
	return 1;
}

static struct PadData     g_d[66];
static struct TriggerParam g_tp;

// The controller state the page would send.
static void Input(u32 buttons, int lx, int ly, int rx, int ry, int l2, int r2) {
	Put("@pad ");
	PutDec(buttons);
	const int v[6] = {lx, ly, rx, ry, l2, r2};
	for (int i = 0; i < 6; i++) {
		Put(" ");
		PutDec((u64)v[i]);
	}
	Flush();
}
static void Idle(void) {
	Input(0, 128, 128, 128, 128, 0, 0);
}
static void Drain(void) {
	while (C3(PAD_READ, 1, g_d, 64) > 1) {
	}
}
static int StateIsIdle(const struct PadData* d) {
	return d->buttons == 0 && d->lx == 128 && d->ly == 128 && d->rx == 128 && d->ry == 128 && d->l2 == 0 &&
	       d->r2 == 0 && d->orientation[0] == 0 && d->orientation[1] == 0 && d->orientation[2] == 0 &&
	       d->orientation[3] == FLOAT_1 && d->accel[0] == 0 && d->accel[1] == FLOAT_1 && d->accel[2] == 0 &&
	       d->gyro[0] == 0 && d->gyro[1] == 0 && d->gyro[2] == 0 && d->touch[0] == 0 && d->unique_len == 0;
}

static void TestBeforeInit(void) {
	int s[2];
	EXPECT_INT("open before init", C4(PAD_OPEN, USER, 0, 0, 0), ERR_NOT_INIT);
	EXPECT_INT("handle before init", C3(PAD_GET_HANDLE, USER, 0, 0), ERR_NOT_INIT);
	EXPECT_INT("read before init", C2(PAD_READ_STATE, 1, &g_d[0]), ERR_NOT_INIT);
	EXPECT_INT("close before init", C1(PAD_CLOSE, 1), ERR_NOT_INIT);
	EXPECT_INT("close, no port", C1(PAD_CLOSE, 99), ERR_INVALID_HANDLE);
	EXPECT_INT("other user before init", C4(PAD_OPEN, USER + 1, 0, 0, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense vibration before init", C2(VR_SET_VIBRATION_MODE, 0x10, 1), ERR_NOT_INIT);
	EXPECT_INT("sense triggers before init", C3(VR_GET_TRIGGER_STATES, 0x10, 0x11, s), ERR_NOT_INIT);
	EXPECT_INT("sense information before init", C2(VR_DEVICE_INFO, 0x10, g_d), ERR_NOT_INIT);
	EXPECT_INT("init", C0(PAD_INIT), 0);
	EXPECT_INT("init again", C0(PAD_INIT), 0);
}

static void TestPorts(void) {
	EXPECT_INT("other user", C4(PAD_OPEN, USER + 1, 0, 0, 0), ERR_INVALID_ARG);
	EXPECT_INT("index 1", C4(PAD_OPEN, USER, 0, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("unknown type", C4(PAD_OPEN, USER, 1, 0, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense port, no headset", C4(PAD_OPEN, USER, 3, 0, 0), ERR_INVALID_ARG);
	EXPECT_INT("no handle yet", C3(PAD_GET_HANDLE, USER, 0, 0), ERR_NO_HANDLE);
	EXPECT_INT("read, not open", C2(PAD_READ_STATE, 1, &g_d[0]), ERR_INVALID_HANDLE);
	EXPECT_INT("open", C4(PAD_OPEN, USER, 0, 0, 0), 1);
	EXPECT_INT("open again", C4(PAD_OPEN, USER, 0, 0, 0), ERR_ALREADY_OPENED);
	EXPECT_INT("handle", C3(PAD_GET_HANDLE, USER, 0, 0), 1);
	EXPECT_INT("handle, index 1", C3(PAD_GET_HANDLE, USER, 0, 1), ERR_NO_HANDLE);
	EXPECT_INT("handle, other user", C3(PAD_GET_HANDLE, USER + 1, 0, 0), ERR_NO_HANDLE);
	EXPECT_INT("handle, sense port", C3(PAD_GET_HANDLE, USER, 3, 0), ERR_NO_HANDLE);
	EXPECT_INT("player 2", C4(PAD_OPEN, USER + 0x100, 0, 0, 0), 2);
	EXPECT_INT("player 4", C4(PAD_OPEN, USER + 0x300, 0, 0, 0), 4);
	EXPECT_INT("player 1 special port", C4(PAD_OPEN, USER, 2, 0, 0), 5);
	EXPECT_INT("player 4 special port", C4(PAD_OPEN, USER + 0x300, 2, 0, 0), 8);
	EXPECT_INT("special port handle", C3(PAD_GET_HANDLE, USER, 2, 0), 5);
	EXPECT_INT("third-party controller", C4(PAD_OPEN_EXT, USER, 0, 0, 0), ERR_NOT_CONNECTED);
	EXPECT_INT("close player 4", C1(PAD_CLOSE, 4), 0);
	EXPECT_INT("close player 4 again", C1(PAD_CLOSE, 4), ERR_INVALID_HANDLE);
	EXPECT_INT("player 4 has no handle", C3(PAD_GET_HANDLE, USER + 0x300, 0, 0), ERR_NO_HANDLE);
	EXPECT_INT("close handle 0", C1(PAD_CLOSE, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("close a sense controller", C1(PAD_CLOSE, 0x10), ERR_INVALID_HANDLE);
}

static void TestInformation(void) {
	u8 info[28];
	memset(info, 0xee, sizeof(info));
	EXPECT_INT("information", C2(PAD_GET_INFO, 1, info), 0);
	EXPECT_EQ("touch pixel density", Rd32(info), 0x423370a4u); // 44.86f
	EXPECT_EQ("touch resolution", Rd32(info + 4), 943u << 16 | 1920u);
	EXPECT_EQ("dead zones, connection", Rd32(info + 8), 1u << 24 | 30u << 8 | 30u);
	EXPECT("connected", info[12] == 1);
	EXPECT_EQ("device class", Rd32(info + 16), 0);
	EXPECT("reserved", AllBytes(info + 20, 8, 0));
	EXPECT_INT("information, player 2", C2(PAD_GET_INFO, 2, info), 0);
	EXPECT("player 2 not connected", info[11] == 0 && info[12] == 0);
	EXPECT_INT("information, null", C2(PAD_GET_INFO, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("information, closed", C2(PAD_GET_INFO, 4, info), ERR_INVALID_HANDLE);
	EXPECT_INT("information, no port", C2(PAD_GET_INFO, 9, info), ERR_INVALID_HANDLE);
	u8 remote = 0xaa;
	EXPECT_INT("remote controller", C2(PAD_IS_REMOTE, 1, &remote), 0);
	EXPECT("not remote", remote == 0);
	EXPECT_INT("remote controller, null", C2(PAD_IS_REMOTE, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("remote controller, closed", C2(PAD_IS_REMOTE, 3, &remote), ERR_INVALID_HANDLE);
}

static void TestRead(void) {
	EXPECT_INT("state", C2(PAD_READ_STATE, 1, &g_d[0]), 0);
	EXPECT("idle, lying still", StateIsIdle(&g_d[0]));
	EXPECT("connected once, no input yet", g_d[0].connected == 1 && g_d[0].connected_count == 1 &&
	                                           g_d[0].timestamp == 0);
	memset(g_d, 0xee, sizeof(g_d));
	EXPECT_INT("read, nothing new", C3(PAD_READ, 1, g_d, 8), 1);
	EXPECT("the current state", StateIsIdle(&g_d[0]) && g_d[0].connected == 1);
	EXPECT("the rest cleared", AllBytes((const u8*)&g_d[1], 7 * 120, 0) && g_d[8].buttons == 0xeeeeeeee);

	Input(CROSS, 128, 128, 128, 128, 0, 0);
	EXPECT_INT("one sample", C3(PAD_READ, 1, g_d, 8), 1);
	EXPECT("cross", g_d[0].buttons == CROSS && g_d[0].timestamp != 0 && g_d[0].connected == 1);
	EXPECT_INT("no new sample", C3(PAD_READ, 1, g_d, 8), 1);
	EXPECT("still cross", g_d[0].buttons == CROSS);
	Input(CROSS | CIRCLE, 128, 128, 128, 128, 0, 0);
	Input(CIRCLE, 128, 128, 128, 128, 0, 0);
	EXPECT_INT("two samples", C3(PAD_READ, 1, g_d, 8), 2);
	EXPECT("in order", g_d[0].buttons == (CROSS | CIRCLE) && g_d[1].buttons == CIRCLE &&
	                       g_d[1].timestamp >= g_d[0].timestamp);
	Input(CIRCLE | TRIANGLE, 128, 128, 128, 128, 0, 0);
	Input(CIRCLE | TRIANGLE, 0, 128, 128, 128, 0, 0);
	Input(CIRCLE | TRIANGLE, 255, 64, 10, 20, 0, 0);
	EXPECT_INT("stick moves join the unread sample", C3(PAD_READ, 1, g_d, 8), 1);
	EXPECT("the latest sticks", g_d[0].buttons == (CIRCLE | TRIANGLE) && g_d[0].lx == 255 && g_d[0].ly == 64 &&
	                                g_d[0].rx == 10 && g_d[0].ry == 20);
	Input(0, 128, 128, 128, 128, 0, 0);
	Input(SQUARE, 128, 128, 128, 128, 0, 0);
	Input(0, 128, 128, 128, 128, 0, 0);
	EXPECT_INT("two of three", C3(PAD_READ, 1, g_d, 2), 2);
	EXPECT("the first two", g_d[0].buttons == 0 && g_d[1].buttons == SQUARE);
	EXPECT_INT("the third", C3(PAD_READ, 1, g_d, 2), 1);
	EXPECT("third, rest cleared", g_d[0].buttons == 0 && g_d[0].lx == 128 && g_d[1].timestamp == 0);

	Input(0, 128, 128, 128, 128, 200, 0);
	EXPECT_INT("trigger", C2(PAD_READ_STATE, 1, &g_d[0]), 0);
	EXPECT("a trigger presses its button", g_d[0].buttons == L2 && g_d[0].l2 == 200 && g_d[0].r2 == 0);
	Input(0, 128, 128, 128, 128, 0, 1);
	EXPECT_INT("other trigger", C2(PAD_READ_STATE, 1, &g_d[0]), 0);
	EXPECT("r2 pressed", g_d[0].buttons == R2 && g_d[0].l2 == 0 && g_d[0].r2 == 1);
	Idle();

	for (int i = 0; i < 70; i++) {
		Input((i & 1) ? CROSS : SQUARE, i, 128, 128, 128, 0, 0);
	}
	EXPECT_INT("the last 64 kept", C3(PAD_READ, 1, g_d, 64), 64);
	EXPECT("oldest to newest", g_d[0].lx == 6 && g_d[0].buttons == SQUARE && g_d[63].lx == 69 &&
	                               g_d[63].buttons == CROSS);
	Idle();
	Drain();

	EXPECT_INT("read 0", C3(PAD_READ, 1, g_d, 0), ERR_INVALID_ARG);
	EXPECT_INT("read 65", C3(PAD_READ, 1, g_d, 65), ERR_INVALID_ARG);
	EXPECT_INT("read, null", C3(PAD_READ, 1, 0, 1), ERR_INVALID_ARG);
	EXPECT_INT("read state, null", C2(PAD_READ_STATE, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("read, closed", C3(PAD_READ, 4, g_d, 1), ERR_INVALID_HANDLE);
	EXPECT_INT("read, sense controller", C2(PAD_READ_STATE, 0x10, g_d), ERR_INVALID_HANDLE);
	memset(g_d, 0xee, sizeof(g_d));
	EXPECT_INT("player 2", C3(PAD_READ, 2, g_d, 4), 1);
	EXPECT("player 2 not connected", StateIsIdle(&g_d[0]) && g_d[0].connected == 0 &&
	                                     g_d[0].connected_count == 0 && g_d[0].timestamp == 0 &&
	                                     g_d[1].buttons == 0);
	EXPECT_INT("special port", C2(PAD_READ_STATE, 5, &g_d[0]), 0);
	EXPECT("special port not connected", StateIsIdle(&g_d[0]) && g_d[0].connected == 0);
}

static void TestMotion(void) {
	Drain();
	EXPECT_INT("motion sensors off", C2(PAD_SET_MOTION, 1, 0), 0);
	Input(CROSS, 128, 128, 128, 128, 0, 0);
	EXPECT_INT("turning sensors off is a sample", C3(PAD_READ, 1, g_d, 8), 2);
	EXPECT("still lying still", g_d[0].buttons == 0 && g_d[0].accel[1] == FLOAT_1 && g_d[1].buttons == CROSS);
	EXPECT_INT("motion sensors off again", C2(PAD_SET_MOTION, 1, 0), 0);
	Idle();
	EXPECT_INT("no change, no sample", C3(PAD_READ, 1, g_d, 8), 1);
	EXPECT_INT("motion sensors on", C2(PAD_SET_MOTION, 1, 1), 0);
	EXPECT_INT("motion, no port", C2(PAD_SET_MOTION, 9, 1), ERR_INVALID_HANDLE);
	Drain();
	EXPECT_INT("reset orientation", C1(PAD_RESET_ORIENTATION, 1), 0);
	Input(CROSS, 128, 128, 128, 128, 0, 0);
	EXPECT_INT("resetting is a sample", C3(PAD_READ, 1, g_d, 8), 2);
	EXPECT("facing forward", g_d[0].orientation[3] == FLOAT_1 && g_d[0].orientation[0] == 0);
	Idle();
	Drain();
	EXPECT_INT("reset orientation, closed", C1(PAD_RESET_ORIENTATION, 4), ERR_INVALID_HANDLE);
	EXPECT_INT("deadband", C2(PAD_SET_DEADBAND, 1, 1), 0);
	EXPECT_INT("deadband, closed", C2(PAD_SET_DEADBAND, 3, 1), ERR_INVALID_HANDLE);
	EXPECT_INT("tilt correction", C2(PAD_SET_TILT, 1, 1), 0);
	EXPECT_INT("tilt correction, handle 0", C2(PAD_SET_TILT, 0, 1), ERR_INVALID_HANDLE);
}

static void TestOutput(void) {
	u8 vibration[2] = {200, 100};
	EXPECT_INT("vibration", C2(PAD_SET_VIBRATION, 1, vibration), 0);
	EXPECT_INT("vibration, null", C2(PAD_SET_VIBRATION, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("vibration, closed", C2(PAD_SET_VIBRATION, 4, vibration), ERR_INVALID_HANDLE);
	EXPECT_INT("vibration mode", C2(PAD_SET_VIBRATION_MODE, 1, 1), 0);
	EXPECT_INT("vibration mode, closed", C2(PAD_SET_VIBRATION_MODE, 3, 1), ERR_INVALID_HANDLE);
	u8 colour[4] = {255, 0, 0, 0};
	EXPECT_INT("light bar", C2(PAD_SET_LIGHT, 1, colour), 0);
	EXPECT_INT("light bar, null", C2(PAD_SET_LIGHT, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("light bar, closed", C2(PAD_SET_LIGHT, 4, colour), ERR_INVALID_HANDLE);
	EXPECT_INT("reset light bar", C1(PAD_RESET_LIGHT, 1), 0);
	EXPECT_INT("reset light bar, handle 0", C1(PAD_RESET_LIGHT, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("weak trigger effects with the mic on", C1(PAD_WEAK_MIC, 1), 0);
}

static void Command(u8 mask, int trigger, u32 mode, u8 d0, u8 d1, u8 d2, u8 d3) {
	memset(&g_tp, 0, sizeof(g_tp));
	g_tp.mask                     = mask;
	g_tp.command[trigger].mode    = mode;
	g_tp.command[trigger].data[0] = d0;
	g_tp.command[trigger].data[1] = d1;
	g_tp.command[trigger].data[2] = d2;
	g_tp.command[trigger].data[3] = d3;
}
static int g_s[2];
static int States(void) { // L2 * 10 + R2, or -1
	g_s[0] = g_s[1] = -1;
	return C2(PAD_GET_TRIGGER_STATE, 1, g_s) == 0 ? g_s[0] * 10 + g_s[1] : -1;
}
static void Triggers(int l2, int r2) {
	Input(0, 128, 128, 128, 128, l2, r2);
}

static void TestTriggerEffects(void) {
	EXPECT_INT("no effects", States(), 0);
	EXPECT_INT("states, null", C2(PAD_GET_TRIGGER_STATE, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("states, closed", C2(PAD_GET_TRIGGER_STATE, 4, g_s), ERR_INVALID_HANDLE);
	Command(1, 0, 1, 5, 8, 0, 0); // feedback on L2 from position 5
	EXPECT_INT("feedback", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("feedback standby", States(), 10);
	Triggers(255, 0);
	EXPECT_INT("feedback active", States(), 20);
	Triggers(100, 0); // position 4
	EXPECT_INT("feedback standby again", States(), 10);
	Triggers(0, 0);
	Command(2, 1, 2, 2, 5, 8, 0); // weapon on R2: resistance from 2, released at 5
	EXPECT_INT("weapon", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("weapon standby", States(), 13);
	Triggers(0, 100);
	EXPECT_INT("weapon pulling", States(), 14);
	Triggers(0, 200);
	EXPECT_INT("weapon fired", States(), 15);
	Triggers(0, 100);
	EXPECT_INT("stays fired", States(), 15);
	Triggers(0, 0);
	EXPECT_INT("weapon released", States(), 13);
	EXPECT_INT("other mask bits", (Command(4, 0, 1, 5, 8, 0, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("feedback past position 9", (Command(1, 0, 1, 10, 8, 0, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("feedback strength 9", (Command(1, 0, 1, 5, 9, 0, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("weapon from 1", (Command(2, 1, 2, 1, 5, 8, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("weapon to 9", (Command(2, 1, 2, 2, 9, 8, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("mode 7", (Command(1, 0, 7, 0, 0, 0, 0), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	EXPECT_INT("slope from strength 0", (Command(1, 0, 5, 2, 6, 0, 8), C2(PAD_SET_TRIGGER, 1, &g_tp)), ERR_INVALID_ARG);
	Command(1, 0, 4, 0, 0, 0, 9);
	EXPECT_INT("zone strength 9", C2(PAD_SET_TRIGGER, 1, &g_tp), ERR_INVALID_ARG);
	EXPECT_INT("effect, null", C2(PAD_SET_TRIGGER, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("effect, closed", C2(PAD_SET_TRIGGER, 4, &g_tp), ERR_INVALID_HANDLE);
	EXPECT_INT("rejected effects change nothing", States(), 13);
	Command(2, 1, 2, 2, 5, 0, 0);
	EXPECT_INT("weapon at strength 0", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("is off", States(), 10);
	Command(1, 0, 3, 0, 8, 10, 0); // vibration from position 0
	EXPECT_INT("vibration", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("vibration active", States(), 70);
	Command(1, 0, 3, 0, 8, 0, 0);
	EXPECT_INT("vibration at frequency 0", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("is off too", States(), 0);
	Command(1, 0, 5, 2, 6, 1, 8); // slope from 2 to 6
	EXPECT_INT("slope", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("slope standby", States(), 10);
	Triggers(100, 0);
	EXPECT_INT("slope active", States(), 20);
	Triggers(255, 0);
	EXPECT_INT("past the slope", States(), 10);
	Triggers(0, 0);
	Command(1, 0, 4, 0, 0, 0, 0); // strength per position: only at 9
	g_tp.command[0].data[9] = 3;
	EXPECT_INT("zones", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("zones standby", States(), 10);
	Triggers(255, 0);
	EXPECT_INT("zones active", States(), 20);
	Triggers(0, 0);
	Command(1, 0, 6, 5, 2, 0, 0); // vibration per position: frequency 5, only at 0
	EXPECT_INT("vibration zones", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("vibration zones active", States(), 70);
	Triggers(255, 0);
	EXPECT_INT("vibration zones standby", States(), 60);
	Triggers(0, 0);
	Command(3, 0, 0, 0, 0, 0, 0);
	EXPECT_INT("both off", C2(PAD_SET_TRIGGER, 1, &g_tp), 0);
	EXPECT_INT("off", States(), 0);
	Drain();
}

static void TestDeviceClass(void) {
	u8 info[20];
	memset(info, 0xff, sizeof(info));
	EXPECT_INT("extended information", C2(PAD_CLASS_EXT_INFO, 1, info), 0);
	EXPECT("none", AllBytes(info, 20, 0));
	EXPECT_INT("extended information, null", C2(PAD_CLASS_EXT_INFO, 1, 0), ERR_INVALID_ARG);
	EXPECT_INT("extended information, closed", C2(PAD_CLASS_EXT_INFO, 4, info), ERR_INVALID_HANDLE);
	struct PadData d;
	EXPECT_INT("a state to parse", C2(PAD_READ_STATE, 1, &d), 0);
	u8 cls[24];
	memset(cls, 0xff, sizeof(cls));
	EXPECT_INT("parse", C3(PAD_CLASS_PARSE, 1, &d, cls), 0);
	EXPECT("standard controller, valid", Rd32(cls) == 0 && cls[4] == 1 && AllBytes(cls + 5, 19, 0));
	d.unique_len = 14;
	for (int i = 0; i < 12; i++) d.unique[i] = (u8)(i + 1);
	EXPECT_INT("parse device data", C3(PAD_CLASS_PARSE, 1, &d, cls), 0);
	EXPECT("unknown device class", Rd32(cls) == 0xffffffffu && cls[4] == 1 && cls[8] == 12 && cls[12] == 1 &&
	                                   cls[23] == 12);
	d.unique_len = 0;
	d.connected  = 0;
	EXPECT_INT("parse, not connected", C3(PAD_CLASS_PARSE, 1, &d, cls), 0);
	EXPECT("not valid", Rd32(cls) == 0 && cls[4] == 0);
	EXPECT_INT("parse, no data", C3(PAD_CLASS_PARSE, 1, 0, cls), ERR_INVALID_ARG);
	EXPECT_INT("parse, no output", C3(PAD_CLASS_PARSE, 1, &d, 0), ERR_INVALID_ARG);
	EXPECT_INT("parse, no port", C3(PAD_CLASS_PARSE, 9, &d, cls), ERR_INVALID_HANDLE);
	EXPECT_INT("ext controller information", C2(PAD_EXT_INFO, 1, info), 0);
	EXPECT_INT("ext controller information, closed", C2(PAD_EXT_INFO, 7, info), ERR_INVALID_HANDLE);
	static u8 buffer[32];
	memset(buffer, 0x77, sizeof(buffer));
	EXPECT_INT("clear a buffer", C6(PAD_CLEAR, buffer, 0, 0, 16, 0, 0), 0);
	EXPECT("16 bytes cleared", AllBytes(buffer, 16, 0) && buffer[16] == 0x77);
	EXPECT_INT("clear too much", C6(PAD_CLEAR, buffer + 16, 0, 0, 0x2000, 0, 0), 0);
	EXPECT("left alone", AllBytes(buffer + 16, 16, 0x77));
}

static void TestSenseControllers(void) {
	u8 data[104];
	EXPECT_INT("sense state", C2(VR_READ_STATE, 0x10, data), ERR_INVALID_HANDLE);
	EXPECT_INT("sense state, pad handle", C2(VR_READ_STATE, 1, data), ERR_INVALID_HANDLE);
	EXPECT_INT("sense state, null", C2(VR_READ_STATE, 0x10, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense information", C2(VR_DEVICE_INFO, 0x11, data), ERR_INVALID_HANDLE);
	EXPECT_INT("sense information, null", C2(VR_DEVICE_INFO, 0x11, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense vibration mode 0", C2(VR_SET_VIBRATION_MODE, 0x10, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense vibration mode 6", C2(VR_SET_VIBRATION_MODE, 0x10, 6), ERR_INVALID_ARG);
	EXPECT_INT("sense vibration mode", C2(VR_SET_VIBRATION_MODE, 0x10, 1), ERR_INVALID_HANDLE);
	EXPECT_INT("sense trigger effects", C3(VR_SET_TRIGGERS, 0x10, 0x11, &g_tp), ERR_INVALID_HANDLE);
	EXPECT_INT("sense trigger states", C3(VR_GET_TRIGGER_STATES, 0x10, 0x11, g_s), ERR_INVALID_HANDLE);
	EXPECT_INT("sense trigger states, null", C3(VR_GET_TRIGGER_STATES2, 0x10, 0x11, 0), ERR_INVALID_ARG);
	EXPECT_INT("sense trigger states (2)", C3(VR_GET_TRIGGER_STATES2, 0x10, 0x11, g_s), ERR_INVALID_HANDLE);
}

static void TestClose(void) {
	struct PadData d;
	EXPECT_INT("close", C1(PAD_CLOSE, 1), 0);
	EXPECT_INT("close again", C1(PAD_CLOSE, 1), ERR_INVALID_HANDLE);
	EXPECT_INT("read, closed", C2(PAD_READ_STATE, 1, &d), ERR_INVALID_HANDLE);
	EXPECT_INT("no handle", C3(PAD_GET_HANDLE, USER, 0, 0), ERR_NO_HANDLE);
	EXPECT_INT("open again", C4(PAD_OPEN, USER, 0, 0, 0), 1);
	EXPECT_INT("read again", C2(PAD_READ_STATE, 1, &d), 0);
	EXPECT("still connected", d.connected == 1 && d.connected_count == 1);
	EXPECT_INT("close player 1", C1(PAD_CLOSE, 1), 0);
	EXPECT_INT("close player 2", C1(PAD_CLOSE, 2), 0);
	EXPECT_INT("close player 1 special port", C1(PAD_CLOSE, 5), 0);
	EXPECT_INT("close player 4 special port", C1(PAD_CLOSE, 8), 0);
}

static void TestMouseAndKeyboard(void) {
	static u8 buffer[2 * 96 + 8];
	EXPECT_INT("mouse init", C0(MOUSE_INIT), 0);
	EXPECT_INT("mouse", C4(MOUSE_OPEN, USER, 0, 0, 0), 1);
	EXPECT_INT("second mouse", C4(MOUSE_OPEN, USER, 0, 1, 0), 1);
	EXPECT_INT("mouse type 1", C4(MOUSE_OPEN, USER, 1, 0, 0), ERR_MOUSE_ARG);
	EXPECT_INT("third mouse", C4(MOUSE_OPEN, USER, 0, 2, 0), ERR_MOUSE_ARG);
	EXPECT_INT("mouse -1", C4(MOUSE_OPEN, USER, 0, -1, 0), ERR_MOUSE_ARG);
	memset(buffer, 0x55, sizeof(buffer));
	EXPECT_INT("mouse read", C3(MOUSE_READ, 1, buffer, 2), 0);
	EXPECT("two cleared", AllBytes(buffer, 80, 0) && buffer[80] == 0x55);
	EXPECT_INT("mouse read, handle 0", C3(MOUSE_READ, 0, buffer, 1), ERR_MOUSE_HANDLE);
	EXPECT_INT("mouse read, null", C3(MOUSE_READ, 1, 0, 1), ERR_MOUSE_ARG);
	EXPECT_INT("mouse read 0", C3(MOUSE_READ, 1, buffer, 0), ERR_MOUSE_ARG);
	EXPECT_INT("mouse close", C1(MOUSE_CLOSE, 1), 0);
	EXPECT_INT("mouse close, -1", C1(MOUSE_CLOSE, -1), ERR_MOUSE_HANDLE);

	EXPECT_INT("keyboard init", C0(KEYBOARD_INIT), 0);
	EXPECT_INT("keyboard", C4(KEYBOARD_OPEN, USER, 0, 1, 0), 1);
	EXPECT_INT("keyboard type 2", C4(KEYBOARD_OPEN, USER, 2, 0, 0), ERR_KEYBOARD_ARG);
	memset(buffer, 0x55, sizeof(buffer));
	EXPECT_INT("keyboard state", C2(KEYBOARD_READ_STATE, 1, buffer), 0);
	EXPECT("state cleared", AllBytes(buffer, 96, 0) && buffer[96] == 0x55);
	EXPECT_INT("keyboard state, handle 0", C2(KEYBOARD_READ_STATE, 0, buffer), ERR_KEYBOARD_HANDLE);
	EXPECT_INT("keyboard state, null", C2(KEYBOARD_READ_STATE, 1, 0), ERR_KEYBOARD_ARG);
	memset(buffer, 0x55, sizeof(buffer));
	EXPECT_INT("keyboard read", C3(KEYBOARD_READ, 1, buffer, 2), 0);
	EXPECT("two cleared", AllBytes(buffer, 192, 0) && buffer[192] == 0x55);
	EXPECT_INT("keyboard read 17", C3(KEYBOARD_READ, 1, buffer, 17), ERR_KEYBOARD_ARG);
	EXPECT_INT("keyboard read 0", C3(KEYBOARD_READ, 1, buffer, 0), ERR_KEYBOARD_ARG);
	EXPECT_INT("keyboard read, handle -5", C3(KEYBOARD_READ, -5, buffer, 1), ERR_KEYBOARD_HANDLE);
	memset(buffer, 0x55, sizeof(buffer));
	EXPECT_INT("key to character", C6(KEYBOARD_KEY2CHAR, 1, 0, 0, 0, 4, buffer), 0);
	EXPECT("no character", AllBytes(buffer, 20, 0) && buffer[20] == 0x55);
	EXPECT_INT("key to character, 106 keys", C6(KEYBOARD_KEY2CHAR, 1, 1, 0, 0, 4, buffer), 0);
	EXPECT_INT("key to character, mapping 2", C6(KEYBOARD_KEY2CHAR, 1, 2, 0, 0, 4, buffer), ERR_KEYBOARD_ARG);
	EXPECT_INT("key to character, null", C6(KEYBOARD_KEY2CHAR, 1, 0, 0, 0, 4, 0), ERR_KEYBOARD_ARG);
	EXPECT_INT("key to character, handle 0", C6(KEYBOARD_KEY2CHAR, 0, 0, 0, 0, 4, buffer), ERR_KEYBOARD_HANDLE);
	EXPECT_INT("keyboard close", C1(KEYBOARD_CLOSE, 1), 0);
	EXPECT_INT("keyboard close, handle 0", C1(KEYBOARD_CLOSE, 0), ERR_KEYBOARD_HANDLE);
}

static void RunAll(void) {
	TestBeforeInit();
	TestPorts();
	TestInformation();
	TestRead();
	TestMotion();
	TestOutput();
	TestTriggerEffects();
	TestDeviceClass();
	TestSenseControllers();
	TestClose();
	TestMouseAndKeyboard();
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
