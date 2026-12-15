// Fibers (hle_fiber.cpp), checked against KytyPS5's Fiber namespace in src/libs/libKernel.cpp:
// argument checks, a thread running fiber A, A switching to B and B back to A, A returning to the
// thread, the thread resuming B (which then returns from its entry, ending it) and A again, each
// side getting the values the other passed, the fibers' own stacks, and the states that refuse
// a call.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs fiber_test.elf). Every check prints
// a line only when it fails; the program ends with "N checks, F failed" and "done".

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

static int  g_checks, g_failed;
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
#define C0(n)                   K(n)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)                K(n)(A(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)             K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)          K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d)       K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0)
#define C5(n, a, b, c, d, e)    K(n)(A(a), A(b), A(c), A(d), A(e), 0, 0, 0)
#define C6(n, a, b, c, d, e, f) K(n)(A(a), A(b), A(c), A(d), A(e), A(f), 0, 0)

#define FIBER_INIT          "hVYD7Ou2pCQ"
#define FIBER_INIT_INTERNAL "7+OJIpko9RY"
#define FIBER_OPT_INIT      "asjUJJ+aa8s"
#define FIBER_FINALIZE      "JeNX5F-NzQU"
#define FIBER_RUN           "a0LLrZWac0M"
#define FIBER_SWITCH        "PFT2S-tJ7Uk"
#define FIBER_GET_SELF      "p+zLIOg27zU"
#define FIBER_RETURN        "B0ZX2hx9DMw"
#define FIBER_GET_INFO      "uq2Y5BFz0PE"
#define FIBER_RENAME        "JzyT91ucGDc"
#define FIBER_FRAME_POINTER "0dy4JtMUcMQ"

#define E_NULL       0x80590001
#define E_ALIGNMENT  0x80590002
#define E_RANGE      0x80590003
#define E_INVALID    0x80590004
#define E_PERMISSION 0x80590005
#define E_STATE      0x80590006

#define STACK 16384
static u64 g_fiber_a[32], g_fiber_b[32], g_fiber_c[32]; // SceFiber: 8-byte aligned
static u8  g_stack_a[STACK] __attribute__((aligned(16)));
static u8  g_stack_b[STACK] __attribute__((aligned(16)));
static u64 g_opt[16];
static u64 g_log[32];
static int g_log_len;
static void Log(u64 v) {
	if (g_log_len < 32) g_log[g_log_len++] = v;
}
static int OnStack(const void* p, const u8* stack) {
	return (const u8*)p >= stack && (const u8*)p < stack + STACK;
}

// A: runs from the thread, switches to B, is switched back to, returns to the thread, is run
// again and returns from its entry.
static void EntryA(u64 init, u64 run) {
	u64 self = 0, back = 0, again = 0;
	Log(0x100 | init);
	Log(0x200 | run);
	Log(C1(FIBER_GET_SELF, &self) == 0 && self == (u64)g_fiber_a && OnStack(&self, g_stack_a) ? 0x300 : 0xbad);
	u64 r = C3(FIBER_SWITCH, g_fiber_b, 0x10, &back);
	Log(0x400 | r);
	Log(0x500 | back);
	r = C2(FIBER_RETURN, 0xa1, &again);
	Log(0x600 | r);
	Log(0x700 | again);
}
// B: started by A's switch, switches back to A, and is resumed by the thread.
static void EntryB(u64 init, u64 run) {
	u64 back = 0;
	Log(0x800 | init);
	Log(0x900 | run);
	Log(OnStack(&back, g_stack_b) ? 0xc00 : 0xbad);
	u64 r = C3(FIBER_SWITCH, g_fiber_a, 0x20, &back);
	Log(0xa00 | r);
	Log(0xb00 | back);
}
static void Never(u64 init, u64 run) {
	(void)init;
	(void)run;
	Log(0xbad);
}

static void TestFibers(void) {
	u64 out = 0, self = 1;
	EXPECT_INT("opt param", C1(FIBER_OPT_INIT, g_opt), 0);
	EXPECT_INT("opt param null", C1(FIBER_OPT_INIT, 0), E_NULL);
	EXPECT_INT("null fiber", K(FIBER_INIT)(0, A("a"), A(EntryA), 0, A(g_stack_a), STACK, 0, 0), E_NULL);
	EXPECT_INT("null entry", K(FIBER_INIT)(A(g_fiber_a), A("a"), 0, 0, A(g_stack_a), STACK, 0, 0), E_NULL);
	EXPECT_INT("misaligned context", K(FIBER_INIT)(A(g_fiber_a), A("a"), A(EntryA), 0, A(g_stack_a + 8), STACK - 16, 0, 0), E_ALIGNMENT);
	EXPECT_INT("small context", K(FIBER_INIT)(A(g_fiber_a), A("a"), A(EntryA), 0, A(g_stack_a), 256, 0, 0), E_RANGE);
	EXPECT_INT("odd context size", K(FIBER_INIT)(A(g_fiber_a), A("a"), A(EntryA), 0, A(g_stack_a), STACK - 8, 0, 0), E_INVALID);
	EXPECT_INT("bad opt param", K(FIBER_INIT)(A(g_fiber_a), A("a"), A(EntryA), 0, A(g_stack_a), STACK, A(g_opt + 1), 0), E_INVALID);
	EXPECT_INT("init A", K(FIBER_INIT)(A(g_fiber_a), A("fiberA"), A(EntryA), 1, A(g_stack_a), STACK, A(g_opt), 0x05000000), 0);
	EXPECT_INT("init B", K(FIBER_INIT_INTERNAL)(A(g_fiber_b), A("fiberB"), A(EntryB), 3, A(g_stack_b), STACK, 0, 0), 0);
	EXPECT_EQ("stack magic", *(u64*)g_stack_a, 0x7149f2ca7149f2caull);
	EXPECT_INT("self outside a fiber", C1(FIBER_GET_SELF, &self), 0);
	EXPECT_EQ("no fiber", self, 0);
	EXPECT_INT("switch outside a fiber", C3(FIBER_SWITCH, g_fiber_b, 0, &out), E_PERMISSION);
	EXPECT_INT("return outside a fiber", C2(FIBER_RETURN, 0, &out), E_PERMISSION);
	EXPECT_INT("run an uninitialized fiber", C3(FIBER_RUN, g_fiber_c, 0, &out), E_INVALID);

	// A -> B -> A -> the thread.
	out = 0;
	EXPECT_INT("run A", C3(FIBER_RUN, g_fiber_a, 2, &out), 0);
	EXPECT_EQ("A's return value", out, 0xa1);
	u64 info[16];
	EXPECT_INT("info", C2(FIBER_GET_INFO, g_fiber_a, info), 0);
	EXPECT("info fields", info[0] == 128 && info[1] == (u64)EntryA && info[2] == 1 && info[3] == (u64)g_stack_a &&
	                          info[4] == STACK && ((const char*)info)[40] == 'f' && ((const char*)info)[45] == 'A' &&
	                          ((const char*)info)[46] == 0);
	EXPECT_INT("rename", C2(FIBER_RENAME, g_fiber_b, "worker"), 0);
	EXPECT_INT("info B", C2(FIBER_GET_INFO, g_fiber_b, info), 0);
	EXPECT("renamed", ((const char*)info)[40] == 'w' && ((const char*)info)[46] == 0);
	EXPECT_INT("finalize a fiber that is waiting", C1(FIBER_FINALIZE, g_fiber_a), 0);
	EXPECT_INT("run a finalized fiber", C3(FIBER_RUN, g_fiber_a, 0, &out), E_STATE);

	// The thread resumes B, which returns from its entry.
	out = 7;
	EXPECT_INT("run B to its end", C3(FIBER_RUN, g_fiber_b, 0x40, &out), E_STATE);
	EXPECT_EQ("an ended fiber returns 0", out, 0);
	EXPECT_INT("run B again", C3(FIBER_RUN, g_fiber_b, 0, &out), E_STATE);
	EXPECT_INT("finalize an ended fiber", C1(FIBER_FINALIZE, g_fiber_b), E_STATE);

	// A fiber made again in A's memory, finalized before it runs.
	EXPECT_INT("init C", K(FIBER_INIT)(A(g_fiber_c), A("fiberC"), A(Never), 0, A(g_stack_a), STACK, 0, 0), 0);
	EXPECT_INT("finalize C", C1(FIBER_FINALIZE, g_fiber_c), 0);
	EXPECT_INT("run C", C3(FIBER_RUN, g_fiber_c, 0, &out), E_STATE);
	EXPECT_INT("frame pointer", C1(FIBER_FRAME_POINTER, &out), 0);

	static const u64 want[] = {0x101, 0x202, 0x300, 0x803, 0x910, 0xc00, 0x400, 0x520, 0xa00, 0xb40};
	EXPECT_INT("events", g_log_len, sizeof(want) / sizeof(want[0]));
	for (int i = 0; i < g_log_len && i < (int)(sizeof(want) / sizeof(want[0])); i++) EXPECT_EQ("event", g_log[i], want[i]);
}

static void RunAll(void) {
	TestFibers();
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
