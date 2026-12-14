// VideoOut test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks their
// results against KytyPS5's src/graphics/presentation/videoOut.cpp: opening and closing ports on
// each bus, buffer attributes and buffer sets, flips and their status, flip, vblank, pre-vblank
// and output-mode events (with their counts and data), output modes and status, flip masters,
// colour settings, VideoOutVrrStatus and the error codes of each.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs videoout_test.elf). Every check
// prints a line only when it fails; the program ends with "N checks, F failed" and "done".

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
#define A(x) ((u64)(x))
#define C0(n)                         K(n)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)                      K(n)(A(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)                   K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)                K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d)             K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0)
#define C5(n, a, b, c, d, e)          K(n)(A(a), A(b), A(c), A(d), A(e), 0, 0, 0)
#define C8(n, a, b, c, d, e, f, g, h) K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), A(h))

// VideoOut
#define OPEN                    "Up36PTk687E"
#define CLOSE                   "uquVH4-Du78"
#define SET_FLIP_MASTER         "WkYtyOg30do"
#define ADD_ATTRIBUTE_OPTION    "MBlv8YWoyOk"
#define SET_BUFFER_ATTRIBUTE2   "PjS5uASwcV8"
#define REGISTER_BUFFERS2       "rKBUtgRrtbk"
#define CHANGE_ATTRIBUTE2       "HuViW4HnrOw"
#define UNREGISTER_BUFFERS      "N5KDtkIjjJ4"
#define SET_FLIP_RATE           "CBiu4mCE1DA"
#define ADD_FLIP_EVENT          "HXzjK9yI30k"
#define ADD_VBLANK_EVENT        "Xru92wHJRmg"
#define ADD_PRE_VBLANK_EVENT    "keipklF0pMY"
#define DELETE_FLIP_EVENT       "-Ozn0F1AFRg"
#define DELETE_VBLANK_EVENT     "oNOQn3knW6s"
#define DELETE_PRE_VBLANK_EVENT "elWQ9vERF-Q"
#define SUBMIT_FLIP             "U46NwOiJpys"
#define GET_FLIP_STATUS         "SbU3dwp80lQ"
#define IS_FLIP_PENDING         "zgXifHT9ErY"
#define GET_VBLANK_STATUS       "1FZBKy8HeNU"
#define SET_WINDOW_MARGINS      "MTxxrOCeSig"
#define ADD_OUTPUT_MODE_EVENT   "kmSe30JTs+E"
#define GET_EVENT_ID            "U2JJtSqNKZI"
#define GET_EVENT_DATA          "rWUTcKdkUzQ"
#define GET_EVENT_COUNT         "Mt4QHHkxkOc"
#define WAIT_VBLANK             "j6RaAUlaLv0"
#define GET_OUTPUT_STATUS       "utPrVdxio-8"
#define VRR_PEG                 "5tRaBjtdTzY"
#define VRR_UNPEG               "T4ucGB8CsnM"
#define INIT_OUTPUT_OPTIONS     "+I4K03i3EL0"
#define IS_OUTPUT_SUPPORTED     "Nv8c-Kb+DUM"
#define CONFIGURE_OUTPUT        "w0hLuNarQxY"
#define LATENCY_WAIT            "eb-gvTYQcoY"
#define LATENCY_START_POINT     "MCJ8SkzsQxY"
#define SET_GAMMA               "DYhhWbJSeRg"
#define ADJUST_COLOR            "pv9CI5VC+R0"
#define ALLOW_WQHD              "w7Ipp9Xl7hg"
#define VRR_STATUS_GET          "gWT7X8H0bYs"
#define VRR_STATUS_ADD_EVENT    "LibwuIonIBw"
#define VRR_STATUS_DELETE_EVENT "-q-vbO859Tw"
#define VRR_STATUS_INIT         "kP2L8t3j-aM"
// libkernel
#define CREATE_EQUEUE "D0OdFMjp46I"
#define WAIT_EQUEUE   "fzyMKs9kim0"

#define ERR_INVALID_VALUE          0x80290001
#define ERR_INVALID_ADDRESS        0x80290002
#define ERR_INVALID_FLIP_MODE      0x80290006
#define ERR_RESOURCE_BUSY          0x80290009
#define ERR_INVALID_INDEX          0x8029000A
#define ERR_INVALID_HANDLE         0x8029000B
#define ERR_INVALID_EVENT_QUEUE    0x8029000C
#define ERR_INVALID_EVENT          0x8029000D
#define ERR_SLOT_OCCUPIED          0x80290010
#define ERR_UNSUPPORTED_OUTPUT     0x80290016
#define ERR_UNAVAILABLE_OUTPUT     0x80290019
#define ERR_INVALID_OPTION         0x8029001A
#define ERR_UNSUPPORTED_OPERATION  0x8029001C
#define ERR_INVALID_CATEGORY       0x8029001D

struct Attribute {
	u32 reserved0, tiling_mode, aspect_ratio, width, height, pitch_in_pixel;
	u64 option, pixel_format, dcc_clear_color;
	u32 dcc_control, pad0;
	u64 reserved1[3];
};
struct Buffers {
	const void* data;
	const void* metadata;
	const void* reserved[2];
};
struct FlipStatus {
	u64 count, process_time, reserved0;
	i64 flip_arg;
	u64 reserved1, process_time_counter;
	int gc_queue_num, flip_pending_num, current_buffer;
	u32 reserved2;
	u64 submit_process_time_counter, reserved3[7];
};
struct VblankStatus {
	u64 count, process_time, tsc, process_time_counter;
	u8  flags, phase, pad[6];
};
struct OutputStatus {
	u32 resolution, dynamic_range;
	u64 refresh_rate, flags, reserved[3];
};
struct KernelEvent {
	u64   ident;
	short filter;
	u16   flags;
	u32   fflags;
	i64   data;
	u64   udata;
};

static struct Attribute g_attr;
static struct Buffers   g_bufs[4];
static u32              g_fb[4][64 * 64];
static struct KernelEvent g_ev[8];

// Waits on `eq` without blocking; returns how many events came.
static int Poll(u64 eq) {
	int n    = -1;
	u32 zero = 0;
	memset(g_ev, 0, sizeof(g_ev));
	C5(WAIT_EQUEUE, eq, g_ev, 8, &n, &zero);
	return n;
}
// Waits on `eq` until an event comes.
static int Wait(u64 eq) {
	int n = -1;
	memset(g_ev, 0, sizeof(g_ev));
	C5(WAIT_EQUEUE, eq, g_ev, 8, &n, 0);
	return n;
}
static struct FlipStatus Status(u64 handle) {
	struct FlipStatus st;
	memset(&st, 0x5a, sizeof(st));
	C2(GET_FLIP_STATUS, handle, &st);
	return st;
}

static void TestPorts(void) {
	EXPECT_INT("open main", C4(OPEN, 255, 0, 0, 0), 1);
	EXPECT_INT("main again", C4(OPEN, 255, 0, 0, 0), ERR_RESOURCE_BUSY);
	EXPECT_INT("no such bus", C4(OPEN, 255, 5, 0, 0), ERR_INVALID_VALUE);
	EXPECT_INT("index 1", C4(OPEN, 255, 1, 1, 0), ERR_INVALID_VALUE);
	EXPECT_INT("open overlay", C4(OPEN, 1000, 1, 0, 0), 2);
	EXPECT_INT("open sub", C4(OPEN, 0, 2, 0, 0), 3);
	EXPECT_INT("open headset", C4(OPEN, 255, 32, 0, 0), 4);
	EXPECT_INT("close sub", C1(CLOSE, 3), 0);
	EXPECT_INT("close sub again", C1(CLOSE, 3), ERR_INVALID_HANDLE);
	EXPECT_INT("close nothing", C1(CLOSE, 9), ERR_INVALID_HANDLE);
	EXPECT_INT("close 0", C1(CLOSE, 0), ERR_INVALID_HANDLE);
	struct FlipStatus st = Status(1);
	EXPECT("a new port's status", st.count == 0 && st.flip_arg == -1 && st.current_buffer == -1 &&
	                                  st.flip_pending_num == 0 && st.gc_queue_num == 0 && st.reserved3[6] == 0);
	EXPECT_INT("flip status of nothing", C2(GET_FLIP_STATUS, 3, &st), ERR_INVALID_HANDLE);
	EXPECT_INT("flip status to nowhere", C2(GET_FLIP_STATUS, 1, 0), ERR_INVALID_ADDRESS);
}

static void TestBuffers(void) {
	memset(&g_attr, 0xee, sizeof(g_attr));
	C8(SET_BUFFER_ATTRIBUTE2, &g_attr, 0x80000000u, 0, 64, 64, 0x20, 0x11, 0x2233445566778899ull);
	EXPECT("attribute", g_attr.reserved0 == 0 && g_attr.tiling_mode == 0 && g_attr.aspect_ratio == 0 && g_attr.width == 64 &&
	                        g_attr.height == 64 && g_attr.pitch_in_pixel == 0 && g_attr.option == 0x20 &&
	                        g_attr.pixel_format == 0x80000000u && g_attr.dcc_clear_color == 0x2233445566778899ull &&
	                        g_attr.dcc_control == 0x11 && g_attr.pad0 == 0 && g_attr.reserved1[2] == 0);
	C2(ADD_ATTRIBUTE_OPTION, &g_attr, 8);
	EXPECT_EQ("option added", g_attr.option, 0x28);
	C8(SET_BUFFER_ATTRIBUTE2, &g_attr, 0x80000000u, 0, 64, 64, 0, 0, 0);
	for (int i = 0; i < 4; i++) {
		memset(&g_bufs[i], 0, sizeof(g_bufs[i]));
		g_bufs[i].data = g_fb[i];
	}

	EXPECT_INT("register, no port", C8(REGISTER_BUFFERS2, 3, 0, 0, g_bufs, 2, &g_attr, 0, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("register, no buffers", C8(REGISTER_BUFFERS2, 1, 0, 0, 0, 2, &g_attr, 0, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("register, no attribute", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 2, 0, 0, 0), ERR_INVALID_OPTION);
	EXPECT_INT("register, set 4", C8(REGISTER_BUFFERS2, 1, 4, 0, g_bufs, 2, &g_attr, 0, 0), ERR_INVALID_VALUE);
	EXPECT_INT("register, past 16", C8(REGISTER_BUFFERS2, 1, 0, 15, g_bufs, 2, &g_attr, 0, 0), ERR_INVALID_VALUE);
	EXPECT_INT("register, none", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 0, &g_attr, 0, 0), ERR_INVALID_VALUE);
	EXPECT_INT("register, option", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 2, &g_attr, 0, 1), ERR_INVALID_OPTION);
	EXPECT_INT("register, category 2", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 2, &g_attr, 2, 0), ERR_INVALID_CATEGORY);
	EXPECT_INT("register, headset category", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 2, &g_attr, 0x10, 0),
	           ERR_INVALID_CATEGORY);
	EXPECT_INT("headset, plain category", C8(REGISTER_BUFFERS2, 4, 0, 0, g_bufs, 2, &g_attr, 0, 0), ERR_INVALID_CATEGORY);
	EXPECT_INT("headset, no reprojection", C8(REGISTER_BUFFERS2, 4, 0, 0, g_bufs, 2, &g_attr, 0x10, 0), ERR_INVALID_VALUE);
	EXPECT_INT("register", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 2, &g_attr, 0, 0), 0);
	EXPECT_INT("register the set again", C8(REGISTER_BUFFERS2, 1, 0, 2, g_bufs, 2, &g_attr, 0, 0), ERR_INVALID_INDEX);
	EXPECT_INT("register over a buffer", C8(REGISTER_BUFFERS2, 1, 1, 1, g_bufs, 2, &g_attr, 1, 0), ERR_SLOT_OCCUPIED);
	EXPECT_INT("register compressed", C8(REGISTER_BUFFERS2, 1, 1, 2, g_bufs + 2, 2, &g_attr, 1, 0), 0);

	EXPECT_INT("change, no attribute", C4(CHANGE_ATTRIBUTE2, 1, 0, 0, 0), ERR_INVALID_OPTION);
	EXPECT_INT("change, set 5", C4(CHANGE_ATTRIBUTE2, 1, 5, &g_attr, 0), ERR_INVALID_INDEX);
	EXPECT_INT("change, option", C4(CHANGE_ATTRIBUTE2, 1, 0, &g_attr, 1), ERR_INVALID_OPTION);
	EXPECT_INT("change, empty set", C4(CHANGE_ATTRIBUTE2, 1, 3, &g_attr, 0), ERR_INVALID_INDEX);
	EXPECT_INT("change, no port", C4(CHANGE_ATTRIBUTE2, 3, 0, &g_attr, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("change", C4(CHANGE_ATTRIBUTE2, 1, 0, &g_attr, 0), 0);

	EXPECT_INT("unregister, set 4", C2(UNREGISTER_BUFFERS, 1, 4), ERR_INVALID_INDEX);
	EXPECT_INT("unregister, empty set", C2(UNREGISTER_BUFFERS, 1, 2), ERR_INVALID_INDEX);
	EXPECT_INT("unregister, no port", C2(UNREGISTER_BUFFERS, 3, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("unregister", C2(UNREGISTER_BUFFERS, 1, 1), 0);
	EXPECT_INT("flip to a buffer let go", C4(SUBMIT_FLIP, 1, 2, 1, 0), ERR_INVALID_INDEX);
	EXPECT_INT("register them again", C8(REGISTER_BUFFERS2, 1, 1, 2, g_bufs + 2, 2, &g_attr, 0, 0), 0);
}

static u64 g_eq, g_eq2;

static void TestFlips(void) {
	C2(CREATE_EQUEUE, &g_eq, "flips");
	EXPECT_INT("flip event", C3(ADD_FLIP_EVENT, g_eq, 1, 0x1234), 0);
	EXPECT_INT("flip event, no queue", C3(ADD_FLIP_EVENT, 0, 1, 0), ERR_INVALID_EVENT_QUEUE);
	EXPECT_INT("flip event, not a queue", C3(ADD_FLIP_EVENT, &g_eq2, 1, 0), ERR_INVALID_EVENT_QUEUE);
	EXPECT_INT("flip event, no port", C3(ADD_FLIP_EVENT, g_eq, 7, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("no event yet", Poll(g_eq), 0);

	EXPECT_INT("flip", C4(SUBMIT_FLIP, 1, 0, 1, 100), 0);
	EXPECT_INT("flip again", C4(SUBMIT_FLIP, 1, 3, 1, -5), 0);
	EXPECT_INT("one event for both", Poll(g_eq), 1);
	EXPECT("flip event fields", g_ev[0].ident == 0 && g_ev[0].filter == -13 && g_ev[0].fflags == 2 && g_ev[0].udata == 0x1234);
	EXPECT_INT("counted twice", C1(GET_EVENT_COUNT, &g_ev[0]), 2);
	EXPECT_INT("its id", C1(GET_EVENT_ID, &g_ev[0]), 0);
	i64 data = 0;
	EXPECT_INT("its data", C2(GET_EVENT_DATA, &g_ev[0], &data), 0);
	EXPECT_EQ("the last argument, sign and all", (u64)data, (u64)-5);
	EXPECT_INT("delivered once", Poll(g_eq), 0);
	struct FlipStatus st = Status(1);
	EXPECT("flip status", st.count == 2 && st.flip_arg == -5 && st.current_buffer == 3 && st.flip_pending_num == 0 &&
	                          st.gc_queue_num == 0 && st.process_time != 0 && st.process_time_counter != 0 &&
	                          st.submit_process_time_counter != 0);
	EXPECT_INT("nothing pending", C1(IS_FLIP_PENDING, 1), 0);
	EXPECT_INT("pending, no port", C1(IS_FLIP_PENDING, 3), ERR_INVALID_HANDLE);

	EXPECT_INT("flip mode 0", C4(SUBMIT_FLIP, 1, 0, 0, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("flip mode 5", C4(SUBMIT_FLIP, 1, 0, 5, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("slave mode without a master", C4(SUBMIT_FLIP, 1, 0, 8, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("master mode without slaves", C4(SUBMIT_FLIP, 1, 0, 9, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("buffer 16", C4(SUBMIT_FLIP, 1, 16, 1, 0), ERR_INVALID_INDEX);
	EXPECT_INT("buffer -3", C4(SUBMIT_FLIP, 1, -3, 1, 0), ERR_INVALID_INDEX);
	EXPECT_INT("buffer 5", C4(SUBMIT_FLIP, 1, 5, 1, 0), ERR_INVALID_INDEX);
	EXPECT_INT("flip, no port", C4(SUBMIT_FLIP, 3, 0, 1, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("blank", C4(SUBMIT_FLIP, 1, -1, 4, 7), 0);
	st = Status(1);
	EXPECT("showing blank", st.count == 3 && st.current_buffer == -1 && st.flip_arg == 7);
	EXPECT_INT("black", C4(SUBMIT_FLIP, 1, -2, 1, 8), 0);
	EXPECT_INT("both delivered", Poll(g_eq), 1);
	EXPECT_EQ("twice", g_ev[0].fflags, 2);

	EXPECT_INT("delete flip event", C2(DELETE_FLIP_EVENT, g_eq, 1), 0);
	C4(SUBMIT_FLIP, 1, 1, 1, 0);
	EXPECT_INT("no event after deleting it", Poll(g_eq), 0);
	EXPECT_INT("delete it again", C2(DELETE_FLIP_EVENT, g_eq, 1), 0);
	EXPECT_INT("delete from no queue", C2(DELETE_FLIP_EVENT, &g_eq2, 1), ERR_INVALID_EVENT_QUEUE);
	EXPECT_INT("delete, no port", C2(DELETE_FLIP_EVENT, g_eq, 9), ERR_INVALID_HANDLE);
	EXPECT_INT("flip event back", C3(ADD_FLIP_EVENT, g_eq, 1, 0x99), 0);
	C4(SUBMIT_FLIP, 1, 0, 1, 0x0000123456789abcll);
	EXPECT_INT("event back", Poll(g_eq), 1);
	C2(GET_EVENT_DATA, &g_ev[0], &data);
	EXPECT("counter starts again", g_ev[0].fflags == 1 && C1(GET_EVENT_COUNT, &g_ev[0]) == 1 && data == 0x0000123456789abcll &&
	                                    g_ev[0].udata == 0x99);

	struct KernelEvent other;
	memset(&other, 0, sizeof(other));
	other.filter = -11; // a user event
	EXPECT_INT("id of another event", C1(GET_EVENT_ID, &other), ERR_INVALID_EVENT);
	EXPECT_INT("data of another event", C2(GET_EVENT_DATA, &other, &data), ERR_INVALID_EVENT);
	EXPECT_INT("count of another event", C1(GET_EVENT_COUNT, &other), ERR_INVALID_EVENT);
	other.filter = -13;
	other.ident  = 3;
	EXPECT_INT("an unknown video-out event", C1(GET_EVENT_ID, &other), ERR_INVALID_EVENT);
	EXPECT_INT("no event", C1(GET_EVENT_ID, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("data, nowhere to put it", C2(GET_EVENT_DATA, &other, 0), ERR_INVALID_ADDRESS);
}

static void TestVblanks(void) {
	EXPECT_INT("vblank event", C3(ADD_VBLANK_EVENT, g_eq, 1, 0x77), 0);
	EXPECT_INT("pre-vblank event", C3(ADD_PRE_VBLANK_EVENT, g_eq, 1, 0x78), 0);
	struct VblankStatus vb, vb2;
	memset(&vb, 0x5a, sizeof(vb));
	EXPECT_INT("vblank status", C2(GET_VBLANK_STATUS, 1, &vb), 0);
	EXPECT_INT("vblank status, no port", C2(GET_VBLANK_STATUS, 3, &vb2), ERR_INVALID_HANDLE);
	EXPECT_INT("vblank status, nowhere", C2(GET_VBLANK_STATUS, 1, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("wait for a vblank", C1(WAIT_VBLANK, 1), 0);
	EXPECT_INT("wait, no port", C1(WAIT_VBLANK, 3), ERR_INVALID_HANDLE);
	C2(GET_VBLANK_STATUS, 1, &vb2);
	EXPECT("a vblank passed", vb2.count > vb.count && vb2.process_time >= vb.process_time && vb2.flags == 0 &&
	                              vb2.pad[5] == 0);
	const int n = Wait(g_eq);
	int       vblank = -1, pre = -1;
	for (int i = 0; i < n; i++) {
		if (g_ev[i].ident == 1) vblank = i;
		if (g_ev[i].ident == 2) pre = i;
	}
	EXPECT("vblank and pre-vblank events", n == 2 && vblank >= 0 && pre >= 0);
	if (vblank >= 0 && pre >= 0) {
		i64 data = 0, pre_data = 0;
		C2(GET_EVENT_DATA, &g_ev[vblank], &data);
		C2(GET_EVENT_DATA, &g_ev[pre], &pre_data);
		C2(GET_VBLANK_STATUS, 1, &vb2);
		EXPECT("vblank event data is the count", data > (i64)vb.count && data <= (i64)vb2.count && g_ev[vblank].udata == 0x77);
		EXPECT("pre-vblank count", pre_data >= 1 && g_ev[pre].udata == 0x78 && g_ev[pre].fflags >= 1 &&
		                               C1(GET_EVENT_ID, &g_ev[pre]) == 2);
		EXPECT_EQ("counted", C1(GET_EVENT_COUNT, &g_ev[vblank]), g_ev[vblank].fflags);
	}
	EXPECT_INT("delete vblank event", C2(DELETE_VBLANK_EVENT, g_eq, 1), 0);
	EXPECT_INT("delete pre-vblank event", C2(DELETE_PRE_VBLANK_EVENT, g_eq, 1), 0);
	C1(WAIT_VBLANK, 1);
	C1(WAIT_VBLANK, 1);
	EXPECT_INT("no vblank events now", Poll(g_eq), 0);
	EXPECT_INT("flip rate 1", C2(SET_FLIP_RATE, 1, 1), 0);
	EXPECT_INT("flip rate 3", C2(SET_FLIP_RATE, 1, 3), ERR_INVALID_VALUE);
	EXPECT_INT("flip rate, no port", C2(SET_FLIP_RATE, 3, 0), ERR_INVALID_HANDLE);
	C2(SET_FLIP_RATE, 1, 0);
}

static void TestOutput(void) {
	C2(CREATE_EQUEUE, &g_eq2, "modes");
	EXPECT_INT("output mode event", C3(ADD_OUTPUT_MODE_EVENT, g_eq2, 1, 0x55), 0);
	EXPECT_INT("fired at once", Poll(g_eq2), 1);
	i64 data = 0;
	C2(GET_EVENT_DATA, &g_ev[0], &data);
	EXPECT("with the mode", g_ev[0].ident == 8 && g_ev[0].fflags == 1 && data == 1 && g_ev[0].udata == 0x55 &&
	                            C1(GET_EVENT_ID, &g_ev[0]) == 8);

	u32 options[16];
	memset(options, 0xff, sizeof(options));
	EXPECT_INT("output options", C1(INIT_OUTPUT_OPTIONS, options), 0);
	EXPECT("zeroed", options[0] == 0 && options[15] == 0);
	EXPECT_INT("output options, nowhere", C1(INIT_OUTPUT_OPTIONS, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("default mode", C5(IS_OUTPUT_SUPPORTED, 1, 1, options, 0, 0), 1);
	EXPECT_INT("120 Hz", C5(IS_OUTPUT_SUPPORTED, 1, 0xf, options, 0, 0), 0);
	EXPECT_INT("headset 90 Hz", C5(IS_OUTPUT_SUPPORTED, 1, 0x2000c, 0, 0, 0), 1);
	EXPECT_INT("mode 2", C5(IS_OUTPUT_SUPPORTED, 1, 2, options, 0, 0), ERR_UNSUPPORTED_OUTPUT);
	EXPECT_INT("reserved", C5(IS_OUTPUT_SUPPORTED, 1, 1, options, 0, 1), ERR_INVALID_VALUE);
	EXPECT_INT("reserved pointer", C5(IS_OUTPUT_SUPPORTED, 1, 1, options, options, 0), ERR_INVALID_VALUE);
	EXPECT_INT("supported, no port", C5(IS_OUTPUT_SUPPORTED, 3, 1, options, 0, 0), ERR_INVALID_HANDLE);
	options[3] = 1;
	EXPECT_INT("options set", C5(IS_OUTPUT_SUPPORTED, 1, 1, options, 0, 0), ERR_INVALID_OPTION);
	options[3] = 0;
	EXPECT_INT("configure 120 Hz", C5(CONFIGURE_OUTPUT, 1, 0xf, options, 0, 0), ERR_UNAVAILABLE_OUTPUT);
	EXPECT_INT("configure mode 2", C5(CONFIGURE_OUTPUT, 1, 2, options, 0, 0), ERR_UNSUPPORTED_OUTPUT);
	EXPECT_INT("no event for those", Poll(g_eq2), 0);
	EXPECT_INT("configure headset 90 Hz", C5(CONFIGURE_OUTPUT, 1, 0x2000c, 0, 0, 0), 0);
	EXPECT_INT("mode event", Poll(g_eq2), 1);
	C2(GET_EVENT_DATA, &g_ev[0], &data);
	EXPECT_EQ("the new mode", data, 0x2000c);
	C5(CONFIGURE_OUTPUT, 1, 1, 0, 0, 0);
	Poll(g_eq2);

	struct OutputStatus os;
	memset(&os, 0x5a, sizeof(os));
	EXPECT_INT("output status", C2(GET_OUTPUT_STATUS, 1, &os), 0);
	EXPECT("4K SDR at 59.94 Hz", os.resolution == 2 && os.dynamic_range == 1 && os.refresh_rate == 3 && os.flags == 0 &&
	                                 os.reserved[2] == 0);
	EXPECT_INT("output status, nowhere", C2(GET_OUTPUT_STATUS, 1, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("output status, no port", C2(GET_OUTPUT_STATUS, 3, &os), ERR_INVALID_HANDLE);
	u8 vrr[0x38];
	memset(vrr, 0x5a, sizeof(vrr));
	EXPECT_INT("vrr status", C2(VRR_STATUS_GET, 1, vrr), 0);
	EXPECT("vrr range empty", vrr[0] == 2 && vrr[0x30] == 0 && vrr[0x37] == 0);
	EXPECT_INT("vrr status, nowhere", C2(VRR_STATUS_GET, 1, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("vrr status, no port", C2(VRR_STATUS_GET, 3, vrr), ERR_INVALID_HANDLE);
	EXPECT_INT("vrr init", C0(VRR_STATUS_INIT), 0);
	EXPECT_INT("vrr event", C3(VRR_STATUS_ADD_EVENT, g_eq2, 1, 0), 0);
	EXPECT_INT("vrr event deleted", C2(VRR_STATUS_DELETE_EVENT, g_eq2, 1), 0);
	EXPECT_INT("vrr peg", C3(VRR_PEG, 1, 2, 3), 0);
	EXPECT_INT("vrr unpeg", C1(VRR_UNPEG, 1), 0);
}

static void TestMisc(void) {
	EXPECT_INT("margins", C3(SET_WINDOW_MARGINS, 1, 10, 10), 0);
	EXPECT_INT("margins, no port", C3(SET_WINDOW_MARGINS, 3, 0, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("latency wait", C1(LATENCY_WAIT, 1), 0);
	EXPECT_INT("latency point", C2(LATENCY_START_POINT, 1, 2), 0);
	EXPECT_INT("latency, no port", C1(LATENCY_WAIT, 3), ERR_INVALID_HANDLE);
	EXPECT_INT("wqhd", C1(ALLOW_WQHD, 1), 0);
	EXPECT_INT("wqhd, no port", C1(ALLOW_WQHD, 3), ERR_INVALID_HANDLE);

	typedef u64 (*FnF)(u64, float);
	const FnF gamma = (FnF)K(SET_GAMMA);
	struct {
		float gamma;
		u32   reserved[3];
	} color = {1.0f, {0, 0, 0}};
	EXPECT_INT("gamma", gamma((u64)&color, 1.5f), 0);
	EXPECT("gamma set", color.gamma == 1.5f);
	EXPECT_INT("gamma 3", gamma((u64)&color, 3.0f), ERR_INVALID_VALUE);
	EXPECT_INT("gamma 0.05", gamma((u64)&color, 0.05f), ERR_INVALID_VALUE);
	EXPECT("gamma kept", color.gamma == 1.5f);
	EXPECT_INT("gamma, nowhere", gamma(0, 1.0f), ERR_INVALID_ADDRESS);
	EXPECT_INT("adjust color", C2(ADJUST_COLOR, 1, &color), 0);
	EXPECT_INT("adjust color, no settings", C2(ADJUST_COLOR, 1, 0), ERR_INVALID_ADDRESS);
	EXPECT_INT("adjust color, no port", C2(ADJUST_COLOR, 3, &color), ERR_INVALID_HANDLE);
}

static void TestMaster(void) {
	// The overlay port flips with the main one.
	EXPECT_INT("overlay buffers", C8(REGISTER_BUFFERS2, 2, 0, 0, g_bufs, 1, &g_attr, 0, 0), 0);
	EXPECT_INT("flip master", C2(SET_FLIP_MASTER, 2, 1), 0);
	EXPECT_INT("again", C2(SET_FLIP_MASTER, 2, 1), ERR_UNSUPPORTED_OPERATION);
	EXPECT_INT("its own master", C2(SET_FLIP_MASTER, 1, 1), ERR_UNSUPPORTED_OPERATION);
	EXPECT_INT("master of a slave", C2(SET_FLIP_MASTER, 1, 2), ERR_UNSUPPORTED_OPERATION);
	EXPECT_INT("no port", C2(SET_FLIP_MASTER, 3, 1), ERR_INVALID_HANDLE);
	EXPECT_INT("master flips as master", C4(SUBMIT_FLIP, 1, 0, 1, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("master flip", C4(SUBMIT_FLIP, 1, 0, 9, 0), 0);
	EXPECT_INT("slave flips as slave", C4(SUBMIT_FLIP, 2, 0, 1, 0), ERR_INVALID_FLIP_MODE);
	EXPECT_INT("slave flip", C4(SUBMIT_FLIP, 2, 0, 8, 3), 0);
	struct FlipStatus st = Status(2);
	EXPECT("slave shown", st.count == 1 && st.flip_arg == 3 && st.current_buffer == 0);
	EXPECT_INT("close the slave", C1(CLOSE, 2), 0);
	EXPECT_INT("a plain flip again", C4(SUBMIT_FLIP, 1, 0, 1, 0), 0);
}

static void TestClose(void) {
	EXPECT_INT("flip event, before closing", C3(ADD_FLIP_EVENT, g_eq, 1, 0), 0);
	EXPECT_INT("close main", C1(CLOSE, 1), 0);
	EXPECT_INT("flip, closed", C4(SUBMIT_FLIP, 1, 0, 1, 0), ERR_INVALID_HANDLE);
	EXPECT_INT("open main again", C4(OPEN, 255, 0, 0, 0), 1);
	struct FlipStatus st = Status(1);
	EXPECT("fresh status", st.count == 0 && st.flip_arg == -1 && st.current_buffer == -1);
	EXPECT_INT("buffers gone", C4(SUBMIT_FLIP, 1, 0, 1, 0), ERR_INVALID_INDEX);
	EXPECT_INT("events gone", C4(SUBMIT_FLIP, 1, -1, 1, 0), 0);
	EXPECT_INT("no event", Poll(g_eq), 0);
	EXPECT_INT("set 0 free again", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 4, &g_attr, 0, 0), 0);
	EXPECT_INT("close headset", C1(CLOSE, 4), 0);
	EXPECT_INT("close main", C1(CLOSE, 1), 0);
}

static void RunAll(void) {
	TestPorts();
	TestBuffers();
	TestFlips();
	TestVblanks();
	TestOutput();
	TestMisc();
	TestMaster();
	TestClose();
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
