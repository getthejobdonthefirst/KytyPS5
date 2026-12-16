// Big memory test for the KytyPS5 web proof of concept: maps 2.5 GiB of direct memory and touches
// every 4 KiB page of it, so the browser's memory has to grow past 2 GB (the build allows 4 GB),
// then reads it back with a loop the translator turns into WebAssembly, which reaches host pages
// above 2 GB through its TLB.
//
// Every check prints a line only when it fails; the program ends with "N checks, F failed" and
// "done". `node web/tests/kernel_test.mjs big_memory_test.elf` runs it with the translator and
// with the interpreter.

#include "hle_abi.h"

typedef unsigned char      u8;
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

static char g_out[1024];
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
#define EXPECT_EQ(name, got, want)  do { u64 g_ = (u64)(got); Check(g_ == (u64)(want), name, g_); } while (0)
#define EXPECT_INT(name, got, want) do { int g_ = (int)(got); Check(g_ == (int)(want), name, (u32)g_); } while (0)

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C2(nid, a, b)             K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0)
#define C6(nid, a, b, c, d, e, f) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f))

#define DMEM_ALLOC   "rTXw65xmLIA"
#define DMEM_MAP     "L-Q3LEjIbgA"
#define DMEM_RELEASE "MBuItvba6z8"

#define SIZE  (2560ull << 20)
#define PAGES (SIZE >> 12)

static void Run(void) {
	u64 offset = 0, va = 0;
	EXPECT_INT("AllocateDirectMemory 2.5 GiB", C6(DMEM_ALLOC, 0, 12288ull << 20, SIZE, 0, 0, &offset), 0);
	EXPECT_INT("MapDirectMemory 2.5 GiB", C6(DMEM_MAP, &va, SIZE, 3, 0, offset, 0), 0);
	if (va == 0) return;
	volatile u8* p = (volatile u8*)va;
	for (u64 page = 0; page < PAGES; page++) p[page << 12 | (page & 0xfff)] = (u8)(page * 7 + 1);
	u64 sum = 0, wrong = 0;
	for (u64 page = 0; page < PAGES; page++) {
		const u8 v = p[page << 12 | (page & 0xfff)];
		sum += v;
		wrong += v != (u8)(page * 7 + 1);
	}
	EXPECT_EQ("pages that read back wrong", wrong, 0);
	u64 want = 0;
	for (u64 page = 0; page < PAGES; page++) want += (u8)(page * 7 + 1);
	EXPECT_EQ("sum of the pages", sum, want);
	EXPECT_EQ("the last page", p[SIZE - 4096 + ((PAGES - 1) & 0xfff)], (u8)((PAGES - 1) * 7 + 1));
	EXPECT_INT("ReleaseDirectMemory", C2(DMEM_RELEASE, offset, SIZE), 0);
}

void _start(void) {
	Run();
	PutDec((u64)g_checks);
	Put(" checks, ");
	PutDec((u64)g_failed);
	Put(" failed\ndone\n");
	Flush();
	IMPORTS->exit(g_failed);
	for (;;) {
	}
}
