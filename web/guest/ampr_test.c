// Ampr test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web build's
// functions by NID (through the test-only resolve() call in hle_abi.h) and checks what they do:
// file ids (sceKernelApr*), APR command buffers that read files (from the browser's file system,
// and from a lazy file that JavaScript reads in the background, in several chunks), write
// addresses, counters and AMPR events, wait on addresses and counters, and fail with the right
// result; AMM command buffers that map, move and unmap memory; and __cxa_thread_atexit
// destructors when a thread ends.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs ampr_test.elf) after putting
// /app0/mem.bin in the file system and registering /app0/lazy.bin as a lazy file; byte i of
// either is (i * 131 + (i >> 8)) & 0xff. Every check prints a line only when it fails; the program
// ends with "N checks, F failed" and "done".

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

#define ERRNO              "9BcDykPmo1I" // __error
#define USLEEP             "1jfXLRVzisc"
#define CREATE_EQUEUE      "D0OdFMjp46I"
#define WAIT_EQUEUE        "fzyMKs9kim0"
#define ADD_AMPR_EVENT     "bBfz7kMF2Ho"
#define PTHREAD_CREATE     "6UgtwV+0zb4"
#define PTHREAD_JOIN       "onNY9Byn-W8"
#define CXA_THREAD_ATEXIT  "qBS714-Jr3g"

#define APR_RESOLVE              "WT-5NKy42fw"
#define APR_RESOLVE_SIZES        "gEpBkcwxUjw"
#define APR_RESOLVE_PREFIX       "i3HWvW35jao"
#define APR_RESOLVE_FOR_EACH     "eYAh2vlCY-U"
#define APR_GET_FILE_SIZE        "WvEu7yl3Ivg"
#define APR_GET_FILE_STAT        "ApkYaHb8Sek"
#define APR_SUBMIT_GET_RESULT    "ASoW5WE-UPo"
#define APR_SUBMIT_GET_ID        "qvMUCyyaCSI"
#define APR_WAIT                 "rqwFKI4PAiM"
#define CB_CONSTRUCTOR           "8aI7R7WaOlc"
#define APR_CB_CONSTRUCTOR       "a8uLzYY--tM"
#define CB_SET_BUFFER            "N-FSPA4S3nI"
#define CB_RESET                 "baQO9ez2gL4"
#define CB_GET_OFFSET            "GnxKOHEawhk"
#define CB_GET_NUM               "gzndltBEzWc"
#define CB_READ_FILE             "mQ16-QdKv7k"
#define CB_READ_FILE_GATHER      "mZSbNJVJpV8"
#define CB_WRITE_ADDRESS_DONE    "sJXyWHjP-F8"
#define CB_WRITE_EVENT           "H896Pt-yB4I"
#define CB_WAIT_ON_ADDRESS       "DLfoNxTFNVk"
#define CB_WRITE_COUNTER_DONE    "3wn42MWTzTs"
#define CB_WAIT_ON_COUNTER       "cQb8Zr8Q0Y0"
#define CB_SET_MARKER            "4quckD2y7Pg"
#define MEASURE_READ_FILE        "vWU-odnS+fU"
#define AMM_RANGES               "wkQR9+xTFKY"
#define AMM_MAP                  "JEVYGhDc97M"
#define AMM_MAP_AS_PRT           "ZJCgt+aPHAU"
#define AMM_REMAP_INTO_PRT       "0Xo9g4goDXU"
#define AMM_UNMAP                "M-VFI2DJWQA"
#define AMM_SUBMIT_GET_ID        "NnKhlMJtIsI"
#define AMM_WAIT                 "HXymib4T8gc"

static u8 Expected(u64 i) {
	return (u8)(i * 131 + (i >> 8));
}
static int Errno(void) {
	return *(int*)C0(ERRNO);
}

#define MEM_SIZE  100000u
#define LAZY_SIZE ((5u << 20) + 4321u)

struct CommandBuffer { // the 0x18-byte header and the APR reserved state after it
	u32 type, offset;
	int num;
	u32 size;
	u64 buffer;
	u64 reserved[2];
};
struct Result {
	int result;
	u32 error_offset;
};

static u32 g_mem_id, g_lazy_id;

// --- File ids ---

static void TestResolve(void) {
	const char* paths[3] = {"/app0/mem.bin", "/app0/lazy.bin", "/app0/missing.bin"};
	u32         ids[3]   = {0, 0, 0};
	u64         sizes[3] = {0, 0, 0};
	u32         err      = 77;
	EXPECT_INT("ResolveFilepathsToIdsAndFileSizes", C5(APR_RESOLVE_SIZES, paths, 2, ids, sizes, &err), 0);
	EXPECT("ids differ", ids[0] != 0 && ids[1] != 0 && ids[0] != ids[1]);
	EXPECT_EQ("size of mem.bin", sizes[0], MEM_SIZE);
	EXPECT_EQ("size of lazy.bin", sizes[1], LAZY_SIZE);
	g_mem_id  = ids[0];
	g_lazy_id = ids[1];

	u32 again[2] = {0, 0};
	EXPECT_INT("ResolveFilepathsToIds again", C4(APR_RESOLVE, paths, 2, again, &err), 0);
	EXPECT("same ids again", again[0] == ids[0] && again[1] == ids[1]);

	u32 ids3[3] = {0, 0, 0};
	EXPECT_INT("Resolve with a missing file", C4(APR_RESOLVE, paths, 3, ids3, &err), -1);
	EXPECT_INT("errno ENOENT", Errno(), 2);
	EXPECT_INT("error index", err, 2);
	EXPECT_EQ("missing id", ids3[2], 0xffffffffu);

	int results[3] = {0, 0, 0};
	EXPECT_INT("ForEach counts the ones found", C4(APR_RESOLVE_FOR_EACH, paths, 3, ids3, results), 2);
	EXPECT_INT("ForEach result of the missing one", results[2], 0x80020002);
	EXPECT_INT("ForEach result of a found one", results[0], 0);

	const char* names[1] = {"mem.bin"};
	u32         id       = 0;
	EXPECT_INT("ResolveFilepathsWithPrefixToIds", C5(APR_RESOLVE_PREFIX, "/app0/", names, 1, &id, &err), 0);
	EXPECT_EQ("prefix gives the same id", id, ids[0]);
	EXPECT_INT("Resolve no paths", C4(APR_RESOLVE, paths, 0, ids3, &err), -1);
	EXPECT_INT("errno EINVAL", Errno(), 22);

	u64 size = 0;
	EXPECT_INT("GetFileSize", C2(APR_GET_FILE_SIZE, ids[1], &size), 0);
	EXPECT_EQ("GetFileSize size", size, LAZY_SIZE);
	EXPECT_INT("GetFileSize of an unknown id", C2(APR_GET_FILE_SIZE, 9999, &size), -1);
	u8 st[120];
	memset(st, 0, sizeof(st));
	EXPECT_INT("GetFileStat", C2(APR_GET_FILE_STAT, ids[0], st), 0);
	EXPECT_EQ("GetFileStat size", *(i64*)(st + 72), MEM_SIZE);
}

// --- APR command buffers ---

static u32                  g_records[1024];
static struct CommandBuffer g_cb;
static u8                   g_small[3000];
static u8                   g_big[LAZY_SIZE + 64];
static volatile u64         g_flag, g_gate, g_flag2;

static void NewBuffer(void) {
	memset(&g_cb, 0xcc, sizeof(g_cb));
	EXPECT_INT("CommandBufferConstructor", C1(CB_CONSTRUCTOR, &g_cb), 0);
	EXPECT_INT("AprCommandBufferConstructor", C3(APR_CB_CONSTRUCTOR, &g_cb, 0, 0), 0);
	EXPECT_EQ("reserved state zeroed", g_cb.reserved[0] | g_cb.reserved[1], 0);
	EXPECT_INT("SetBuffer", C3(CB_SET_BUFFER, &g_cb, g_records, sizeof(g_records)), 0);
}

static int Matches(const u8* p, u64 file_offset, u64 n) {
	for (u64 i = 0; i < n; i++) {
		if (p[i] != Expected(file_offset + i)) return 0;
	}
	return 1;
}

static void TestReadFromMemfs(void) {
	NewBuffer();
	EXPECT_INT("SetBuffer twice", C3(CB_SET_BUFFER, &g_cb, g_records, sizeof(g_records)), 0x80020010);
	EXPECT_EQ("MeasureCommandSizeReadFile", C4(MEASURE_READ_FILE, 0, g_small, 100, 10), 0x14);
	EXPECT_EQ("MeasureCommandSizeReadFile past 4 GiB", C4(MEASURE_READ_FILE, 0, g_small, 100, 1ull << 32), 0x18);
	EXPECT_EQ("MeasureCommandSizeReadFile of nothing", C4(MEASURE_READ_FILE, 0, g_small, 0, 0), 0x80020016u);

	memset(g_small, 0, sizeof(g_small));
	g_flag = 0;
	EXPECT_INT("ReadFile", C7(CB_READ_FILE, &g_cb, 0, 0, g_mem_id, g_small, 1000, 10), 0);
	EXPECT_INT("ReadFileGather", C5(CB_READ_FILE_GATHER, &g_cb, 0, 0, 500, 5000), 0);
	EXPECT_INT("SetMarker", C2(CB_SET_MARKER, &g_cb, "mark"), 0);
	EXPECT_INT("WriteAddressOnCompletion", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag, 5), 0);
	EXPECT_EQ("GetNumCommands", C1(CB_GET_NUM, &g_cb), 4);
	EXPECT_EQ("GetCurrentOffset", C1(CB_GET_OFFSET, &g_cb), 0x14 + 0x8 + 12 + 12);
	EXPECT_EQ("header offset", g_cb.offset, 0x14 + 0x8 + 12 + 12);
	EXPECT_EQ("read record opcode", g_records[0] & 0xff, 0x17);

	struct Result res = {-1, 99};
	u32           id  = 0;
	EXPECT_INT("SubmitCommandBufferAndGetResult", C4(APR_SUBMIT_GET_RESULT, &g_cb, 0, &res, &id), 0);
	EXPECT("submission id", id != 0);
	EXPECT_INT("WaitCommandBuffer", C1(APR_WAIT, id), 0);
	EXPECT_INT("WaitCommandBuffer again", C1(APR_WAIT, id), -1);
	EXPECT_INT("errno ESRCH", Errno(), 3);
	EXPECT_INT("result", res.result, 0);
	EXPECT("read data", Matches(g_small, 10, 1000));
	EXPECT("gathered data", Matches(g_small + 1000, 5000, 500));
	EXPECT_EQ("bytes after the reads untouched", g_small[1500], 0);
	EXPECT_EQ("write on completion", g_flag, 5);

	// A read of an unknown file fails the buffer at its record.
	EXPECT_INT("Reset", C1(CB_RESET, &g_cb), 0);
	EXPECT_EQ("Reset offset", g_cb.offset, 0);
	g_flag = 0;
	EXPECT_INT("WriteAddressOnCompletion", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag, 1), 0);
	EXPECT_INT("ReadFile of an unknown id", C7(CB_READ_FILE, &g_cb, 0, 0, 4242, g_small, 10, 0), 0);
	EXPECT_INT("WriteAddressOnCompletion after", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag2, 1), 0);
	g_flag2 = 0;
	EXPECT_INT("Submit", C4(APR_SUBMIT_GET_RESULT, &g_cb, 3, &res, &id), 0);
	EXPECT_INT("Wait", C1(APR_WAIT, id), 0);
	EXPECT_INT("failed result", res.result, 0x80020002);
	EXPECT_INT("failed record", res.error_offset, 8);
	EXPECT_EQ("commands before the failure ran", g_flag, 1);
	EXPECT_EQ("commands after the failure didn't", g_flag2, 0);
}

static void TestLazyRead(void) {
	// The whole lazy file and a bit more: two chunks for JavaScript, then an event and a write.
	u64 eq = 0;
	EXPECT_INT("CreateEqueue", C2(CREATE_EQUEUE, &eq, "ampr"), 0);
	EXPECT_INT("AddAmprEvent", C3(ADD_AMPR_EVENT, eq, 7, 0xabc), 0);
	NewBuffer();
	memset(g_big + LAZY_SIZE - 16, 0xee, 80); // the read overwrites all before LAZY_SIZE
	g_flag = 0;
	EXPECT_INT("ReadFile lazy", C7(CB_READ_FILE, &g_cb, 0, 0, g_lazy_id, g_big, LAZY_SIZE + 64, 0), 0);
	EXPECT_INT("WriteKernelEventQueue", C6(CB_WRITE_EVENT, &g_cb, eq, 7, 0x1234, 0, 0), 0);
	EXPECT_INT("WriteAddressOnCompletion", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag, 9), 0);
	u32 id = 0;
	EXPECT_INT("SubmitCommandBufferAndGetId", C3(APR_SUBMIT_GET_ID, &g_cb, 2, &id), 0);
	EXPECT_EQ("not done right away", g_flag, 0);
	// The guest runs on while JavaScript reads: wait by polling, as games do.
	int polls = 0;
	while (g_flag == 0 && polls < 100000) {
		C1(USLEEP, 100);
		polls++;
	}
	EXPECT_EQ("done after polling", g_flag, 9);
	EXPECT_INT("WaitCommandBuffer", C1(APR_WAIT, id), 0);
	EXPECT("lazy data, start", Matches(g_big, 0, 4096));
	EXPECT("lazy data, chunk border", Matches(g_big + (4u << 20) - 100, (4u << 20) - 100, 200));
	EXPECT("lazy data, end", Matches(g_big + LAZY_SIZE - 300, LAZY_SIZE - 300, 300));
	EXPECT_EQ("nothing past the end of the file", g_big[LAZY_SIZE], 0xee);

	u8  ev[32];
	int n = 0;
	u32 zero = 0;
	memset(ev, 0, sizeof(ev));
	EXPECT_INT("WaitEqueue", C5(WAIT_EQUEUE, eq, ev, 1, &n, &zero), 0);
	EXPECT_INT("one event", n, 1);
	EXPECT_EQ("event id", *(u64*)ev, 7);
	EXPECT_INT("event filter", *(short*)(ev + 8), -25);
	EXPECT_EQ("event data", *(u64*)(ev + 16), 0x1234);
	EXPECT_EQ("event user data", *(u64*)(ev + 24), 0xabc);

	// WaitCommandBuffer blocks until the background reads are done.
	NewBuffer();
	memset(g_big, 0, 64);
	EXPECT_INT("ReadFile lazy at an offset", C7(CB_READ_FILE, &g_cb, 0, 0, g_lazy_id, g_big, 64, 4000000), 0);
	struct Result res = {-1, 0};
	EXPECT_INT("SubmitCommandBufferAndGetResult", C4(APR_SUBMIT_GET_RESULT, &g_cb, 6, &res, &id), 0);
	EXPECT_INT("WaitCommandBuffer blocks", C1(APR_WAIT, id), 0);
	EXPECT_INT("lazy result", res.result, 0);
	EXPECT("lazy data at an offset", Matches(g_big, 4000000, 64));
}

static void TestWaits(void) {
	// A wait on an address holds the buffer until the guest writes it.
	NewBuffer();
	g_gate  = 0;
	g_flag2 = 0;
	EXPECT_INT("WaitOnAddress", C5(CB_WAIT_ON_ADDRESS, &g_cb, &g_gate, 1, 0, 0), 0);
	EXPECT_INT("WriteAddressOnCompletion", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag2, 3), 0);
	u32 id = 0;
	EXPECT_INT("Submit", C3(APR_SUBMIT_GET_ID, &g_cb, 0, &id), 0);
	C1(USLEEP, 1000);
	EXPECT_EQ("still waiting", g_flag2, 0);
	g_gate = 1;
	EXPECT_INT("Wait", C1(APR_WAIT, id), 0);
	EXPECT_EQ("went on once written", g_flag2, 3);

	// Counters: one buffer writes, the next waits for it.
	NewBuffer();
	g_flag2 = 0;
	EXPECT_INT("WaitOnCounter", C8(CB_WAIT_ON_COUNTER, &g_cb, 3, 1, 77, 0, 0, 0, 0), 0);
	EXPECT_INT("WriteAddressOnCompletion", C3(CB_WRITE_ADDRESS_DONE, &g_cb, &g_flag2, 4), 0);
	u32 waiter = 0;
	EXPECT_INT("Submit the waiter", C3(APR_SUBMIT_GET_ID, &g_cb, 1, &waiter), 0);
	static struct CommandBuffer cb2;
	static u32                  rec2[64];
	EXPECT_INT("CommandBufferConstructor", C1(CB_CONSTRUCTOR, &cb2), 0);
	EXPECT_INT("SetBuffer", C3(CB_SET_BUFFER, &cb2, rec2, sizeof(rec2)), 0);
	EXPECT_INT("WriteCounterOnCompletion", C3(CB_WRITE_COUNTER_DONE, &cb2, 3, 77), 0);
	EXPECT_INT("WriteCounterOnCompletion bad index", C3(CB_WRITE_COUNTER_DONE, &cb2, 200, 1), 0x80020016);
	u32 writer = 0;
	EXPECT_INT("Submit the writer", C3(APR_SUBMIT_GET_ID, &cb2, 0, &writer), 0);
	EXPECT_INT("Wait for the writer", C1(APR_WAIT, writer), 0);
	EXPECT_INT("Wait for the waiter", C1(APR_WAIT, waiter), 0);
	EXPECT_EQ("waiter went on", g_flag2, 4);
}

// --- AMM ---

static void TestAmm(void) {
	u64 start = 0, end = 0, mstart = 0, mend = 0;
	C4(AMM_RANGES, &start, &end, &mstart, &mend);
	EXPECT_EQ("AMM range start", start, 0x080000000000ull);
	EXPECT_EQ("AMM range end", end, 0x080000000000ull + (512ull << 30));

	static struct CommandBuffer cb;
	static u32                  rec[256];
	const u64                   va = start + 0x100000, prt = start + 0x400000, size = 0x10000;
	EXPECT_INT("CommandBufferConstructor", C1(CB_CONSTRUCTOR, &cb), 0);
	EXPECT_INT("SetBuffer", C3(CB_SET_BUFFER, &cb, rec, sizeof(rec)), 0);
	EXPECT_INT("AmmCommandBufferMap", C5(AMM_MAP, &cb, va, size, 0, 3), 0);
	EXPECT_INT("AmmCommandBufferMap unaligned", C5(AMM_MAP, &cb, va + 1, size, 0, 3), 0x80020016);
	u32 id = 0;
	EXPECT_INT("AmmSubmitCommandBufferAndGetId", C4(AMM_SUBMIT_GET_ID, rec, cb.offset, 0, &id), 0);
	EXPECT_INT("AmmWaitCommandBufferCompletion", C1(AMM_WAIT, id), 0);
	volatile u64* p = (volatile u64*)va;
	p[0]            = 0x1122334455667788ull;
	p[size / 8 - 1] = 42;
	EXPECT_EQ("mapped memory works", p[0] + p[size / 8 - 1], 0x1122334455667788ull + 42);

	// Move the pages onto PRT addresses, then unmap them.
	EXPECT_INT("CommandBufferConstructor", C1(CB_CONSTRUCTOR, &cb), 0);
	EXPECT_INT("SetBuffer", C3(CB_SET_BUFFER, &cb, rec, sizeof(rec)), 0);
	EXPECT_INT("AmmCommandBufferMapAsPrt", C3(AMM_MAP_AS_PRT, &cb, prt, size), 0);
	EXPECT_INT("AmmCommandBufferRemapIntoPrt", C6(AMM_REMAP_INTO_PRT, &cb, prt, va, size, 3, 0x3f3), 0);
	EXPECT_INT("AmmCommandBufferRemapIntoPrt with execute", C6(AMM_REMAP_INTO_PRT, &cb, prt, va, size, 7, 0x3f3), 0x80020016);
	EXPECT_INT("AmmSubmitCommandBufferAndGetId", C4(AMM_SUBMIT_GET_ID, rec, cb.offset, 1, &id), 0);
	EXPECT_INT("AmmWaitCommandBufferCompletion", C1(AMM_WAIT, id), 0);
	volatile u64* q = (volatile u64*)prt;
	EXPECT_EQ("data moved", q[0], 0x1122334455667788ull);
	EXPECT_EQ("data moved, end", q[size / 8 - 1], 42);
	EXPECT_INT("CommandBufferConstructor", C1(CB_CONSTRUCTOR, &cb), 0);
	EXPECT_INT("SetBuffer", C3(CB_SET_BUFFER, &cb, rec, sizeof(rec)), 0);
	EXPECT_INT("AmmCommandBufferUnmap", C3(AMM_UNMAP, &cb, prt, size), 0);
	EXPECT_INT("AmmSubmitCommandBufferAndGetId", C4(AMM_SUBMIT_GET_ID, rec, cb.offset, 2, &id), 0);
	EXPECT_INT("AmmWaitCommandBufferCompletion", C1(AMM_WAIT, id), 0);
	EXPECT_INT("AmmWaitCommandBufferCompletion again", C1(AMM_WAIT, id), 0x80020003);
}

// --- Thread destructors ---

static u64 g_order[4];
static int g_ran;
static void Destructor(u64 object) {
	if (g_ran < 4) g_order[g_ran] = object;
	g_ran++;
}
static u64 Worker(u64 arg) {
	C3(CXA_THREAD_ATEXIT, Destructor, 11, 0);
	C3(CXA_THREAD_ATEXIT, Destructor, 22, 0);
	return arg + 1;
}
static void TestThreadAtexit(void) {
	u64 t = 0, ret = 0;
	EXPECT_INT("PthreadCreate", C5(PTHREAD_CREATE, &t, 0, Worker, 41, "atexit"), 0);
	EXPECT_INT("PthreadJoin", C2(PTHREAD_JOIN, t, &ret), 0);
	EXPECT_EQ("thread result", ret, 42);
	EXPECT_INT("destructors ran", g_ran, 2);
	EXPECT_EQ("last registered first", g_order[0], 22);
	EXPECT_EQ("then the first", g_order[1], 11);
}

static void RunAll(void) {
	TestResolve();
	TestReadFromMemfs();
	TestLazyRead();
	TestWaits();
	TestAmm();
	TestThreadAtexit();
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
