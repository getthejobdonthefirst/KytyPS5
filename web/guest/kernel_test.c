// libkernel test for the KytyPS5 web proof of concept. It calls the web build's libkernel
// functions by NID (through the test-only resolve() call in hle_abi.h) and checks what they do:
// thread attributes, per-thread keys, threads taking turns while one polls with system calls or
// spins with pause, read/write locks, semaphores, waiting on an address, _umtx_op, event queues and
// timer events, time zones, files and directories, mmap and a few others.
//
// Every check prints a line only when it fails; the program ends with "N checks, F failed" and
// "done". tests/kernel_test.mjs runs it with the translator and with the interpreter.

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
static int StrEq(const char* a, const char* b) {
	while (*a && *a == *b) a++, b++;
	return *a == *b;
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

// --- Calling libkernel by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C0(nid)                   K(nid)(0, 0, 0, 0, 0, 0)
#define C1(nid, a)                K(nid)((u64)(a), 0, 0, 0, 0, 0)
#define C2(nid, a, b)             K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0)
#define C3(nid, a, b, c)          K(nid)((u64)(a), (u64)(b), (u64)(c), 0, 0, 0)
#define C4(nid, a, b, c, d)       K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), 0, 0)
#define C5(nid, a, b, c, d, e)    K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), 0)
#define C6(nid, a, b, c, d, e, f) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f))

#define ATTR_INIT          "nsYoNRywwNg"
#define ATTR_DESTROY       "62KCwEMmzcM"
#define ATTR_SETSTACKSIZE  "UTXzJbWhhTE"
#define ATTR_GETSTACKSIZE  "-fA+7ZlGDQs"
#define ATTR_SETDETACH     "-Wreprtu0Qs"
#define ATTR_GETDETACH     "JaRMy+QcpeU"
#define ATTR_SETSCHEDPARAM "DzES9hQF4f4"
#define ATTR_GETSCHEDPARAM "FXPWHNk8Of0"
#define ATTR_SETAFFINITY   "3qxgM4ezETA"
#define ATTR_GETAFFINITY   "8+s5BzZjxSg"
#define ATTR_SETGUARD      "El+cQ20DynU"
#define ATTR_GETGUARD      "txHtngJ+eyc"
#define ATTR_SETSTACK      "Bvn74vj6oLo"
#define ATTR_GETSTACK      "-quPa4SEJUw"
#define ATTR_GET           "x1X76arYMxU"
#define PTHREAD_SELF       "aI+OeCz8xrQ"
#define PTHREAD_CREATE     "6UgtwV+0zb4"
#define PTHREAD_JOIN       "onNY9Byn-W8"
#define PTHREAD_GETNAME    "How7B8Oet6k"
#define PTHREAD_RENAME     "GBUY7ywdULE"
#define PTHREAD_GETPRIO    "1tKyG7RlMJo"
#define PTHREAD_SETPRIO    "W0Hpm2X0uPE"
#define PTHREAD_EQUAL      "3PtV6p3QNX4"
#define PTHREAD_YIELD      "T72hz6ffq08"
#define PTHREAD_CANCEL     "qBDmpCyGssE"
#define KEY_CREATE         "geDaqgH9lTg"
#define KEY_DELETE         "PrdHuuDekhY"
#define GETSPECIFIC        "eoht7mQOCmo"
#define SETSPECIFIC        "+BzXYkqYeLE"
#define MUTEX_INIT         "cmo1RIYva9o"
#define MUTEX_DESTROY      "2Of0f+3mhhE"
#define MUTEX_LOCK         "9UK1vLZQft4"
#define MUTEX_UNLOCK       "tn3VlD0hG60"
#define COND_INIT          "2Tb92quprl0"
#define COND_WAIT          "WKAXJ4XBPQ4"
#define COND_SIGNALTO      "o69RpYO-Mu0"
#define RW_INIT            "6ULAa0fq4jA"
#define RW_DESTROY         "BB+kb08Tl9A"
#define RW_RDLOCK          "Ox9i0c7L5w0"
#define RW_WRLOCK          "mqdNorrB+gI"
#define RW_UNLOCK          "+L98PIbGttk"
#define RW_TRYRDLOCK       "XD3mDeybCnk"
#define RW_TRYWRLOCK       "bIHoZCTomsI"
#define RW_TIMEDWRLOCK     "adh--6nIqTk"
#define PSEM_INIT          "GEnUkDZoUwY"
#define PSEM_DESTROY       "Vwc+L05e6oE"
#define PSEM_WAIT          "C36iRE0F5sE"
#define PSEM_TRYWAIT       "H2a+IN9TP0E"
#define PSEM_TIMEDWAIT     "fjN6NQHhK8k"
#define PSEM_POST          "aishVAiFaYM"
#define PSEM_GETVALUE      "DjpBvGlaWbQ"
#define SEM_INIT           "pDuPEf3m4fI"
#define SEM_TIMEDWAIT      "w5IHyvahg-o"
#define SEM_RELTIMEDWAIT   "4SbrhCozqQU"
#define ERRNO_ADDR         "9BcDykPmo1I"
#define SYNC_WAIT32        "B2n8aDorSH4"
#define SYNC_WAIT64        "PZQhiiLXRFs"
#define SYNC_WAKE          "q2y-wDIVWZA"
#define UMTX_OP            "04AjkP0jO9U"
#define USLEEP             "1jfXLRVzisc"
#define CREATE_EQUEUE      "D0OdFMjp46I"
#define DELETE_EQUEUE      "jpFjmgAC5AE"
#define WAIT_EQUEUE        "fzyMKs9kim0"
#define ADD_USER           "4R6-OvI2cEA"
#define ADD_USER_EDGE      "WDszmSbWuDk"
#define TRIGGER_USER       "F6e0kwo4cnk"
#define DELETE_USER        "LJDwdSNTnDg"
#define ADD_TIMER          "57ZK+ODEXWY"
#define DELETE_TIMER       "YWQFUyXIVdU"
#define ADD_HRTIMER        "R74tt43xP6k"
#define EVENT_FILTER       "23CPPI1tyBY"
#define EVENT_DATA         "kwGyyjohI50"
#define EVENT_ID           "mJ7aghmgvfc"
#define GETTIMEZONE        "kOcnerypnQA"
#define UTC_TO_LOCAL       "-o5uEDpN+oY"
#define LOCAL_TO_UTC       "0NTHN1NKONI"
#define CLOCK_GETRES       "wRYVA5Zolso"
#define GETARGC            "iKJMWrAumPE"
#define GETARGV            "FJmglmTMdr4"
#define UUID_CREATE        "Xjoosiw+XPI"
#define CURRENT_CPU        "g0VTBxfJyu0"
#define SETAFFINITY        "bt3CTBKmGyI"
#define READ_TSC           "-2IRUCO--PM"
#define TSC_FREQUENCY      "1j3S3n-tTW4"
#define CPUMASK            "La9uyZv4Kvw"
#define GETPAGESIZE        "k+AXqu2-eBc"
#define MKDIR              "1-LFLmRFxxM"
#define OPEN               "1G3lF1Gg1k8"
#define CLOSE              "UK2Tl2DWUns"
#define WRITE              "4wSze92BhLI"
#define READ               "Cg4srZ6TKbU"
#define LSEEK              "oib76F-12fk"
#define FSTAT              "kBwCPsYX-m4"
#define STAT               "eV9wAD2riIA"
#define GETDENTS           "j2AIqSqJP0w"
#define GETDIRENTRIES      "taRWhTJFTgE"
#define RENAME             "52NcYU9+lEo"
#define UNLINK             "AUXVxWeJU-A"
#define RMDIR              "naInUjYt3so"
#define PWRITE             "nKWi-N2HBV4"
#define PREADV             "yTj62I7kw4s"
#define WRITEV             "kAt6VDbHmro"
#define FTRUNCATE          "VW3TVZiM4-E"
#define FSYNC              "fTx66l5iWIA"
#define REACHABLE          "uWyW3v98sU4"
#define MMAP               "BPE9s9vQQXo"
#define DMEM_SIZE          "pO96TwzOm5E"
#define DMEM_ALLOC         "rTXw65xmLIA"
#define DMEM_ALLOC_MAIN    "B+vc2AO2Zrc"
#define DMEM_AVAILABLE     "C0f7TJcbfac"
#define DMEM_RELEASE       "MBuItvba6z8"
#define DMEM_CHECKED_RELEASE "hwVSPCmp5tM"
#define DMEM_QUERY         "BHouLQzh0X0"
#define DMEM_MAP           "L-Q3LEjIbgA"
#define POOL_EXPAND        "qCSfqDILlns"
#define QUERY_PROTECTION   "WFcfL2lzido"
#define MAP_FLEXIBLE       "IWIBBdTHit4"
#define MUNMAP             "cQke9UuBQOk"
#define INET_PTON          "4n51s0zEf0c"
#define INET_NTOP          "5jRCs2axtr4"
#define AIO_INIT_IMPL      "vYU8P9Td2Zo"
#define AIO_INIT_PARAM     "nu4a0-arQis"
#define AIO_SUBMIT_READ    "HgX7+AORI58"
#define AIO_SUBMIT_WRITE   "XQ8C8y+de+E"
#define AIO_POLL           "2pOuoWoCxdk"
#define AIO_POLL_N         "o7O4z3jwKzo"
#define AIO_WAIT           "KOF-oJbQVvc"
#define AIO_WAIT_N         "lgK+oIWkJyA"
#define AIO_DELETE         "5TgME6AYty4"
#define AIO_DELETE_N       "Ft3EtsZzAoY"

// SCE kernel errors (0x80020000 | FreeBSD errno).
#define K_ESRCH     0x80020003
#define K_ENOENT    0x80020002
#define K_EBADF     0x80020009
#define K_EFAULT    0x8002000E
#define K_EDEADLK   0x8002000B
#define K_EBUSY     0x80020010
#define K_EINVAL    0x80020016
#define K_ENOMEM    0x8002000C
#define K_EACCES    0x8002000D
#define K_EROFS     0x8002001E
#define K_EAGAIN    0x80020023
#define K_ETIMEDOUT 0x8002003C
#define K_ENOTEMPTY 0x80020042

static int Errno(void) {
	return *(volatile int*)C0(ERRNO_ADDR);
}
static u64 Self(void) {
	return C0(PTHREAD_SELF);
}
static u64 Spawn(void* (*fn)(void*), u64 arg, const char* name) {
	u64 t = 0;
	EXPECT_INT("scePthreadCreate", C5(PTHREAD_CREATE, &t, 0, fn, arg, name), 0);
	return t;
}
static u64 Join(u64 t) {
	u64 ret = 0;
	EXPECT_INT("scePthreadJoin", C2(PTHREAD_JOIN, t, &ret), 0);
	return ret;
}

// --- Thread attributes and keys ---

static u64          g_key;
static volatile u64 g_worker_stack_ok, g_worker_prio, g_worker_specific, g_worker_name_ok;

static void* Worker(void* arg) {
	u64 attr = 0;
	C1(ATTR_INIT, &attr);
	C2(ATTR_GET, Self(), &attr);
	u64 addr = 0, size = 0;
	C3(ATTR_GETSTACK, &attr, &addr, &size);
	const u64 local   = (u64)&attr;
	g_worker_stack_ok = addr <= local && local < addr + size && size >= 0x20000;
	C1(ATTR_DESTROY, &attr);
	int prio = 0;
	C2(PTHREAD_GETPRIO, Self(), &prio);
	g_worker_prio = (u64)prio;
	C2(SETSPECIFIC, g_key, 222);
	C0(PTHREAD_YIELD);
	g_worker_specific = C1(GETSPECIFIC, g_key);
	char name[32];
	C2(PTHREAD_GETNAME, Self(), name);
	g_worker_name_ok = StrEq(name, "worker1");
	return (void*)((u64)arg * 3);
}

static void TestThreads(void) {
	u64 attr = 0;
	EXPECT_INT("AttrInit", C1(ATTR_INIT, &attr), 0);
	u64 size = 0;
	EXPECT_INT("AttrSetstacksize", C2(ATTR_SETSTACKSIZE, &attr, 0x20000), 0);
	C2(ATTR_GETSTACKSIZE, &attr, &size);
	EXPECT_EQ("AttrGetstacksize", size, 0x20000);
	int state = -1;
	EXPECT_INT("AttrSetdetachstate", C2(ATTR_SETDETACH, &attr, 1), 0);
	C2(ATTR_GETDETACH, &attr, &state);
	EXPECT_INT("AttrGetdetachstate", state, 1);
	C2(ATTR_SETDETACH, &attr, 0);
	int prio = 300, prio2 = 0;
	EXPECT_INT("AttrSetschedparam", C2(ATTR_SETSCHEDPARAM, &attr, &prio), 0);
	C2(ATTR_GETSCHEDPARAM, &attr, &prio2);
	EXPECT_INT("AttrGetschedparam", prio2, 300);
	u64 mask = 0;
	C2(ATTR_SETAFFINITY, &attr, 3);
	C2(ATTR_GETAFFINITY, &attr, &mask);
	EXPECT_EQ("AttrGetaffinity", mask, 3);
	u64 guard = 0;
	C2(ATTR_SETGUARD, &attr, 0x2000);
	C2(ATTR_GETGUARD, &attr, &guard);
	EXPECT_EQ("AttrGetguardsize", guard, 0x2000);
	u64 none = 0;
	EXPECT_INT("AttrGetstacksize of an uninitialized attribute", C2(ATTR_GETSTACKSIZE, &none, &size), K_EINVAL);

	// The main thread's own stack.
	u64 self_attr = 0, addr = 0;
	C1(ATTR_INIT, &self_attr);
	EXPECT_INT("AttrGet(main)", C2(ATTR_GET, Self(), &self_attr), 0);
	C3(ATTR_GETSTACK, &self_attr, &addr, &size);
	EXPECT("main stack holds a local", addr <= (u64)&self_attr && (u64)&self_attr < addr + size);

	// A worker created with the attribute: its stack, priority, name and keys.
	EXPECT_INT("KeyCreate", C2(KEY_CREATE, &g_key, 0), 0);
	C2(SETSPECIFIC, g_key, 111);
	u64 t = 0;
	EXPECT_INT("PthreadCreate with attr", C5(PTHREAD_CREATE, &t, &attr, Worker, 7, "worker1"), 0);
	EXPECT_EQ("PthreadEqual(t, t)", C2(PTHREAD_EQUAL, t, t), 1);
	EXPECT_EQ("PthreadEqual(t, self)", C2(PTHREAD_EQUAL, t, Self()), 0);
	C0(PTHREAD_YIELD);
	EXPECT_EQ("worker return value", Join(t), 21);
	EXPECT("worker stack holds a local", g_worker_stack_ok);
	EXPECT_EQ("worker priority from the attribute", g_worker_prio, 300);
	EXPECT_EQ("worker's key value", g_worker_specific, 222);
	EXPECT_EQ("main's key value", C1(GETSPECIFIC, g_key), 111);
	EXPECT("worker name", g_worker_name_ok);
	EXPECT_INT("KeyDelete", C1(KEY_DELETE, g_key), 0);
	EXPECT_EQ("value after KeyDelete", C1(GETSPECIFIC, g_key), 0);
	C1(ATTR_DESTROY, &attr);

	char name[32];
	C2(PTHREAD_GETNAME, Self(), name);
	EXPECT("main thread name", StrEq(name, "main"));
	C2(PTHREAD_RENAME, Self(), "renamed");
	C2(PTHREAD_GETNAME, Self(), name);
	EXPECT("Rename", StrEq(name, "renamed"));
	C2(PTHREAD_RENAME, Self(), "main");
	C2(PTHREAD_SETPRIO, Self(), 500);
	C2(PTHREAD_GETPRIO, Self(), &prio);
	EXPECT_INT("Setprio/Getprio", prio, 500);

	// Destroyed mutexes are reused, and a reused one works.
	u64 m1 = 0, m2 = 0;
	C3(MUTEX_INIT, &m1, 0, "m1");
	const u64 first = m1;
	EXPECT_INT("MutexDestroy", C1(MUTEX_DESTROY, &m1), 0);
	C3(MUTEX_INIT, &m2, 0, "m2");
	EXPECT_EQ("destroyed mutex object reused", m2, first);
	EXPECT_INT("lock reused mutex", C1(MUTEX_LOCK, &m2), 0);
	EXPECT_INT("unlock reused mutex", C1(MUTEX_UNLOCK, &m2), 0);
}

// --- Each thread's own errno and core, and the time stamp counter ---

static u64 Rdtsc(u32* core) { // RDTSCP
	u32 lo, hi;
	__asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(*core));
	return (u64)hi << 32 | lo;
}

static void* OwnErrnoWorker(void* arg) {
	u64* out = (u64*)arg;
	u32  core = 0;
	C2(SETAFFINITY, Self(), 1 << 5);
	out[0] = C0(CURRENT_CPU);
	Rdtsc(&core);
	out[1] = core;
	const u8 ip[4] = {192, 168, 1, 20};
	char     text[4];
	C4(INET_NTOP, 2, ip, text, sizeof(text)); // ENOSPC
	out[2] = (u64)Errno();
	return 0;
}

static void TestThreadState(void) {
	u8  ip[4];
	u64 seen[3] = {0, 0, 0};
	C3(INET_PTON, 99, "1.2.3.4", ip); // EAFNOSUPPORT
	EXPECT_INT("errno", Errno(), 47);
	Join(Spawn(OwnErrnoWorker, (u64)seen, "errno"));
	EXPECT_EQ("a worker's errno", seen[2], 28);
	EXPECT_INT("errno after a worker's failed call", Errno(), 47);
	EXPECT_EQ("core of a pinned thread", seen[0], 5);
	EXPECT_EQ("core of a pinned thread from rdtscp", seen[1], 5);

	const u64 frequency = C0(TSC_FREQUENCY);
	EXPECT_EQ("GetTscFrequency", frequency, 1600000000);
	u32       core  = 0;
	const u64 first = C0(READ_TSC), second = Rdtsc(&core), third = C0(READ_TSC);
	EXPECT("rdtsc reads the same counter as ReadTsc", first < second && second < third && third - first < frequency);
	u64 last = third;
	int rises = 1;
	for (int i = 0; i < 1000; i++) {
		const u64 now = Rdtsc(&core);
		rises &= now > last;
		last = now;
	}
	EXPECT("rdtsc never repeats a value", rises);
	C1(USLEEP, 20000);
	const u64 slept = Rdtsc(&core) - last;
	EXPECT("rdtsc runs at its frequency", slept > frequency / 60 && slept < frequency / 2);
}

// --- Cancel and CondSignalto ---

static void* Sleeper(void* arg) {
	(void)arg;
	for (;;) C1(USLEEP, 100000);
	return 0;
}
static u64          g_mutex, g_cond;
static volatile int g_waiting, g_woke;
static void*        CondWaiter(void* arg) {
	(void)arg;
	C1(MUTEX_LOCK, &g_mutex);
	g_waiting = 1;
	while (!g_woke) {
		C2(COND_WAIT, &g_cond, &g_mutex);
		g_woke = 1;
	}
	C1(MUTEX_UNLOCK, &g_mutex);
	return 0;
}
// A thread that polls a flag and calls the system on every turn of its loop (here
// sceKernelGetProcessTime, which returns at once) must still let the thread that sets the flag
// run. Each system call used to start the poller's turn afresh, so it kept the CPU for good.
#define GET_PROCESS_TIME "4J2sUJmuHZQ"
static volatile u64 g_flag;

static void* FlagSetter(void* arg) {
	volatile u64 work = 0;
	for (u64 i = 0; i < 1000; i++) {
		work += i;
	}
	g_flag = (u64)arg;
	return 0;
}

static void TestFairTurns(void) {
	g_flag      = 0;
	const u64 t = Spawn(FlagSetter, 5, "setter");
	u64       polls;
	for (polls = 0; g_flag == 0 && polls < 200000; polls++) {
		C0(GET_PROCESS_TIME);
	}
	EXPECT_EQ("a thread that polls with system calls lets the others run", g_flag, 5);
	Join(t);
}

// Two threads hand a token back and forth, each spinning with pause until it is its turn. On one
// emulated CPU a pause ends the spinner's turn, so a hand-off takes a spin or two instead of a
// whole turn of spinning (about 40,000 spins each).
static volatile u64 g_token, g_spins;

static void* PingPong(void* arg) {
	(void)arg;
	for (int i = 0; i < 100; i++) {
		while (g_token != 1) {
			__builtin_ia32_pause();
			g_spins++;
		}
		g_token = 2;
	}
	return 0;
}

static void TestPauseYields(void) {
	g_token     = 2;
	g_spins     = 0;
	const u64 t = Spawn(PingPong, 0, "pong");
	for (int i = 0; i < 100; i++) {
		while (g_token != 2) {
			__builtin_ia32_pause();
			g_spins++;
		}
		g_token = 1;
	}
	Join(t);
	EXPECT("threads that spin with pause hand over quickly", g_spins < 20000);
}

static void TestCancelAndSignalto(void) {
	const u64 t = Spawn(Sleeper, 0, "sleeper");
	C1(USLEEP, 1000);
	EXPECT_INT("PthreadCancel", C1(PTHREAD_CANCEL, t), 0);
	EXPECT_EQ("cancelled thread's return value", Join(t), (u64)-1);

	C3(MUTEX_INIT, &g_mutex, 0, "m");
	C3(COND_INIT, &g_cond, 0, "c");
	const u64 w = Spawn(CondWaiter, 0, "waiter");
	while (!g_waiting) C0(PTHREAD_YIELD);
	C1(MUTEX_LOCK, &g_mutex);
	EXPECT_INT("CondSignalto", C2(COND_SIGNALTO, &g_cond, w), 0);
	C1(MUTEX_UNLOCK, &g_mutex);
	Join(w);
	EXPECT("CondSignalto woke the thread", g_woke);
}

// --- Read/write locks ---

static u64          g_rw;
static volatile int g_writer_done;
static void*        Writer(void* arg) {
	(void)arg;
	C1(RW_WRLOCK, &g_rw);
	C1(USLEEP, 2000);
	g_writer_done = 1;
	C1(RW_UNLOCK, &g_rw);
	return 0;
}
static void TestRwlock(void) {
	EXPECT_INT("RwlockInit", C3(RW_INIT, &g_rw, 0, "rw"), 0);
	EXPECT_INT("Rdlock", C1(RW_RDLOCK, &g_rw), 0);
	EXPECT_INT("second Rdlock", C1(RW_TRYRDLOCK, &g_rw), 0);
	EXPECT_INT("Trywrlock while read", C1(RW_TRYWRLOCK, &g_rw), K_EBUSY);
	EXPECT_INT("Timedwrlock while read", C2(RW_TIMEDWRLOCK, &g_rw, 2000), K_ETIMEDOUT);
	C1(RW_UNLOCK, &g_rw);
	C1(RW_UNLOCK, &g_rw);
	EXPECT_INT("Trywrlock when free", C1(RW_TRYWRLOCK, &g_rw), 0);
	EXPECT_INT("Rdlock by the writer", C1(RW_RDLOCK, &g_rw), K_EDEADLK);
	C1(RW_UNLOCK, &g_rw);

	const u64 t = Spawn(Writer, 0, "writer");
	while (!g_writer_done && C1(RW_TRYWRLOCK, &g_rw) == 0) { // wait until the writer holds it
		C1(RW_UNLOCK, &g_rw);
		C0(PTHREAD_YIELD);
	}
	EXPECT_INT("Rdlock waits for the writer", C1(RW_RDLOCK, &g_rw), 0);
	EXPECT("writer finished first", g_writer_done);
	C1(RW_UNLOCK, &g_rw);
	Join(t);
	EXPECT_INT("RwlockDestroy", C1(RW_DESTROY, &g_rw), 0);
}

// --- Semaphores ---

static u64   g_sem;
static void* Poster(void* arg) {
	(void)arg;
	C1(USLEEP, 1000);
	C1(PSEM_POST, &g_sem);
	C1(PSEM_POST, &g_sem);
	return 0;
}
static void TestSemaphores(void) {
	EXPECT_INT("PthreadSemInit", C4(PSEM_INIT, &g_sem, 0, 0, "sem"), 0);
	EXPECT_INT("PthreadSemTrywait on 0", C1(PSEM_TRYWAIT, &g_sem), K_EAGAIN);
	EXPECT_INT("PthreadSemTimedwait times out", C2(PSEM_TIMEDWAIT, &g_sem, 1000), K_ETIMEDOUT);
	const u64 t = Spawn(Poster, 0, "poster");
	EXPECT_INT("PthreadSemWait", C1(PSEM_WAIT, &g_sem), 0);
	Join(t);
	int value = -1;
	C2(PSEM_GETVALUE, &g_sem, &value);
	EXPECT_INT("PthreadSemGetvalue", value, 1);
	EXPECT_INT("PthreadSemDestroy", C1(PSEM_DESTROY, &g_sem), 0);

	u64 sem = 0;
	C3(SEM_INIT, &sem, 0, 0);
	const i64 past[2] = {1, 0};
	EXPECT_INT("sem_timedwait in the past", C2(SEM_TIMEDWAIT, &sem, past), -1);
	EXPECT_INT("sem_timedwait errno", Errno(), 60);
	EXPECT_INT("sem_reltimedwait_np", C2(SEM_RELTIMEDWAIT, &sem, 500), -1);
}

// --- Waiting on an address ---

static volatile u32 g_word;
static volatile u64 g_word64;
static void*        Waker(void* arg) {
	C1(USLEEP, 1000);
	if (arg) {
		g_word64 = 1;
		C5(UMTX_OP, &g_word64, 3, 1, 0, 0);
	} else {
		g_word = 1;
		C2(SYNC_WAKE, &g_word, 1);
	}
	return 0;
}
static void TestSyncOnAddress(void) {
	EXPECT_INT("Wait32 with another value", C3(SYNC_WAIT32, &g_word, 5, 0), 0);
	u32 timeout = 1000;
	EXPECT_INT("Wait32 times out", C3(SYNC_WAIT32, &g_word, 0, &timeout), K_ETIMEDOUT);
	EXPECT_INT("Wait32 unaligned", C3(SYNC_WAIT32, (u64)&g_word + 1, 0, 0), K_EINVAL);
	u64 t = Spawn(Waker, 0, "waker");
	EXPECT_INT("Wait32 woken", C3(SYNC_WAIT32, &g_word, 0, 0), 0);
	EXPECT_EQ("word after wake", g_word, 1);
	Join(t);
	EXPECT_INT("Wait64 times out", C3(SYNC_WAIT64, &g_word64, 0, &timeout), K_ETIMEDOUT);

	const i64 ts[2] = {0, 1000000};
	EXPECT_INT("_umtx_op wait times out", C5(UMTX_OP, &g_word64, 2, 0, 0, ts), -1);
	EXPECT_INT("_umtx_op errno", Errno(), 60);
	t = Spawn(Waker, 1, "waker64");
	EXPECT_INT("_umtx_op wait woken", C5(UMTX_OP, &g_word64, 2, 0, 0, 0), 0);
	Join(t);
	EXPECT_EQ("word64 after wake", g_word64, 1);
}

// --- Event queues and timer events ---

struct Event { // KernelEvent
	u64   ident;
	short filter;
	u16   flags;
	u32   fflags;
	u64   data, udata;
};

static u64   g_eq;
static void* Trigger(void* data) {
	C1(USLEEP, 1000);
	return (void*)C3(TRIGGER_USER, g_eq, 3, data);
}

static void TestEventQueues(void) {
	struct Event ev[4];
	int          n   = -1;
	u32          now = 0;
	EXPECT_INT("CreateEqueue without a name", C2(CREATE_EQUEUE, &g_eq, 0), K_EINVAL);
	EXPECT_INT("CreateEqueue", C2(CREATE_EQUEUE, &g_eq, "events"), 0);
	EXPECT_INT("asking an empty queue", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), K_ETIMEDOUT);
	EXPECT_INT("no events", n, 0);
	EXPECT_INT("WaitEqueue for no events", C5(WAIT_EQUEUE, g_eq, ev, 0, &n, &now), K_EINVAL);
	EXPECT_INT("WaitEqueue without a place for them", C5(WAIT_EQUEUE, g_eq, 0, 4, &n, &now), K_EFAULT);

	// A user event stays triggered for every wait, one added for its edge only until the first.
	EXPECT_INT("AddUserEvent", C2(ADD_USER, g_eq, 3), 0);
	EXPECT_INT("AddUserEventEdge", C2(ADD_USER_EDGE, g_eq, 4), 0);
	EXPECT_INT("asking before they are triggered", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), K_ETIMEDOUT);
	const u64 t = Spawn(Trigger, 0x33, "trigger");
	EXPECT_INT("waiting for another thread's event", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, 0), 0);
	EXPECT_INT("TriggerUserEvent", Join(t), 0);
	EXPECT("the event", n == 1 && ev[0].ident == 3 && ev[0].filter == -11 && ev[0].data == 0x33 && ev[0].udata == 0x33);
	EXPECT_INT("TriggerUserEvent (edge)", C3(TRIGGER_USER, g_eq, 4, 0x44), 0);
	EXPECT_INT("asking for one event", C5(WAIT_EQUEUE, g_eq, ev, 1, &n, &now), 0);
	EXPECT("only the first", n == 1 && ev[0].ident == 3);
	EXPECT_INT("asking for both", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), 0);
	EXPECT("both", n == 2 && ev[0].ident == 3 && ev[0].data == 0x33 && ev[1].ident == 4 && ev[1].data == 0x44);
	EXPECT_INT("asking again", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), 0);
	EXPECT("the one that stays", n == 1 && ev[0].ident == 3 && ev[0].data == 0x33);
	EXPECT_INT("DeleteUserEvent", C2(DELETE_USER, g_eq, 3), 0);
	EXPECT_INT("asking once it is deleted", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), K_ETIMEDOUT);
	EXPECT_INT("DeleteUserEvent again", C2(DELETE_USER, g_eq, 3), K_ENOENT);
	EXPECT_INT("TriggerUserEvent of a deleted event", C3(TRIGGER_USER, g_eq, 3, 0), K_ENOENT);

	EXPECT_INT("DeleteEqueue", C1(DELETE_EQUEUE, g_eq), 0);
	EXPECT_INT("DeleteEqueue again", C1(DELETE_EQUEUE, g_eq), K_EBADF);
	EXPECT_INT("WaitEqueue of a deleted queue", C5(WAIT_EQUEUE, g_eq, ev, 4, &n, &now), K_EBADF);
	EXPECT_INT("AddUserEvent to a deleted queue", C2(ADD_USER, g_eq, 3), K_EBADF);
	EXPECT_INT("TriggerUserEvent on a deleted queue", C3(TRIGGER_USER, g_eq, 3, 0), K_EBADF);
}

static void TestTimers(void) {
	u64 eq = 0;
	EXPECT_INT("CreateEqueue", C2(CREATE_EQUEUE, &eq, "timers"), 0);
	EXPECT_INT("AddTimerEvent", C4(ADD_TIMER, eq, 7, 2000, 0x1234), 0);
	u8  ev[32 * 4];
	int n = 0;
	EXPECT_INT("WaitEqueue for the timer", C5(WAIT_EQUEUE, eq, ev, 4, &n, 0), 0);
	EXPECT_INT("one event", n, 1);
	EXPECT_INT("timer filter", C1(EVENT_FILTER, ev), -7);
	EXPECT_EQ("timer id", C1(EVENT_ID, ev), 7);
	EXPECT("timer count", C1(EVENT_DATA, ev) >= 1);
	EXPECT_EQ("timer udata", *(u64*)(ev + 24), 0x1234);
	EXPECT_INT("WaitEqueue again", C5(WAIT_EQUEUE, eq, ev, 4, &n, 0), 0);
	EXPECT_INT("the timer fires again", n, 1);
	EXPECT_INT("DeleteTimerEvent", C2(DELETE_TIMER, eq, 7), 0);

	const i64 ts[2] = {0, 1000000};
	EXPECT_INT("AddHRTimerEvent", C4(ADD_HRTIMER, eq, 9, ts, 0x55), 0);
	EXPECT_INT("WaitEqueue for the HR timer", C5(WAIT_EQUEUE, eq, ev, 4, &n, 0), 0);
	EXPECT_INT("HR timer filter", C1(EVENT_FILTER, ev), -15);
	u32 timeout = 3000;
	EXPECT_INT("an HR timer fires once", C5(WAIT_EQUEUE, eq, ev, 4, &n, &timeout), K_ETIMEDOUT);
}

// --- Time, process and CPU ---

static void TestMisc(void) {
	int tz[2] = {-1, -1};
	EXPECT_INT("Gettimezone", C1(GETTIMEZONE, tz), 0);
	i64 local = 0, utc = 0;
	u64 timesec[2] = {0, 0}, dst = 0;
	int zone[2] = {0, 0}, dst2 = 0;
	EXPECT_INT("ConvertUtcToLocaltime", C4(UTC_TO_LOCAL, 1000000000, &local, timesec, &dst), 0);
	EXPECT_EQ("timesec.t", timesec[0], 1000000000);
	EXPECT_INT("ConvertLocaltimeToUtc", C5(LOCAL_TO_UTC, local, 0, &utc, zone, &dst2), 0);
	EXPECT_EQ("local time round trip", utc, 1000000000);
	i64 res[2] = {-1, -1};
	EXPECT_INT("ClockGetres", C2(CLOCK_GETRES, 0, res), 0);
	EXPECT("clock resolution", res[0] == 0 && res[1] > 0);
	EXPECT_EQ("getargc", C0(GETARGC), 1);
	const char* const* argv = (const char* const*)C0(GETARGV);
	EXPECT("getargv", argv != 0 && StrEq(argv[0], "/app0/eboot.bin") && argv[1] == 0);
	u32 uuid[4] = {0, 0, 0, 0};
	EXPECT_INT("UuidCreate", C1(UUID_CREATE, uuid), 0);
	EXPECT("uuid is random", (uuid[0] | uuid[1] | uuid[2] | uuid[3]) != 0);
	EXPECT_EQ("GetCurrentCpu", C0(CURRENT_CPU), 0);
	EXPECT_EQ("GetAvailableCpumask", C0(CPUMASK), 0x1fff);
	EXPECT_EQ("getpagesize", C0(GETPAGESIZE), 0x4000);

	u8* p = (u8*)C6(MMAP, 0, 0x5000, 3, 0x1002, -1, 0); // MAP_PRIVATE | MAP_ANON
	EXPECT("mmap", p != (u8*)-1 && ((u64)p & 0x3fff) == 0);
	if (p != (u8*)-1) {
		p[0x4fff] = 7;
		EXPECT_INT("mmap memory", p[0x4fff] + p[0], 7);
	}
	u8 ip[4] = {0, 0, 0, 0};
	EXPECT_INT("inet_pton", C3(INET_PTON, 2, "192.168.1.20", ip), 1);
	EXPECT("inet_pton bytes", ip[0] == 192 && ip[1] == 168 && ip[2] == 1 && ip[3] == 20);
	char text[16];
	EXPECT("inet_ntop", C4(INET_NTOP, 2, ip, text, sizeof(text)) == (u64)text && StrEq(text, "192.168.1.20"));
	EXPECT_INT("inet_pton rejects", C3(INET_PTON, 2, "1.2.3", ip), 0);
}

// --- Direct memory ---

// The block holding `offset` (DirectMemoryQuery): 0 and its start, end and type, or the error.
static int QueryDirect(u64 offset, u64* start, u64* end, int* type) {
	u8 info[24];
	const int r = (int)C4(DMEM_QUERY, offset, 0, info, 24);
	*start = *(u64*)info;
	*end   = *(u64*)(info + 8);
	*type  = *(int*)(info + 16);
	return r;
}

static void TestDirectMemory(void) {
	// A window of its own, far above anything else the program allocates.
	const u64 W = 0x100000000ull, W_END = W + 0x100000;
	EXPECT_EQ("GetDirectMemorySize", C0(DMEM_SIZE), 12288ull << 20);
	u64 a = 0, b = 0, c = 0, start = 0, end = 0;
	int type = 0;
	EXPECT_INT("AllocateDirectMemory", C6(DMEM_ALLOC, W, W_END, 0x40000, 0x40000, 3, &a), 0);
	EXPECT_EQ("first block at the window's start", a, W);
	EXPECT_INT("AllocateDirectMemory again", C6(DMEM_ALLOC, W, W_END, 0x40000, 0, 3, &b), 0);
	EXPECT_EQ("second block after it", b, W + 0x40000);
	EXPECT_INT("DirectMemoryQuery", QueryDirect(b + 0x100, &start, &end, &type), 0);
	EXPECT("DirectMemoryQuery block", start == b && end == b + 0x40000 && type == 3);
	EXPECT_INT("ReleaseDirectMemory", C2(DMEM_RELEASE, a, 0x40000), 0);
	EXPECT_INT("DirectMemoryQuery of released memory", QueryDirect(a, &start, &end, &type), K_EACCES);
	EXPECT_INT("AllocateDirectMemory after a release", C6(DMEM_ALLOC, W, W_END, 0x40000, 0, 1, &a), 0);
	EXPECT_EQ("released memory is used again", a, W);
	EXPECT_INT("AllocateDirectMemory, window full", C6(DMEM_ALLOC, W, W_END, 0x100000, 0, 0, &c), K_EAGAIN);
	u64 avail = 0, avail_size = 0;
	EXPECT_INT("AvailableDirectMemorySize", C5(DMEM_AVAILABLE, W, W_END, 0, &avail, &avail_size), 0);
	EXPECT("largest free range", avail == W + 0x80000 && avail_size == 0x80000);
	EXPECT_INT("AvailableDirectMemorySize aligned", C5(DMEM_AVAILABLE, W, W_END, 0x100000, &avail, &avail_size), K_ENOMEM);

	// Releasing part of a block keeps the rest; a checked release wants every page allocated.
	EXPECT_INT("AllocateDirectMemory 48 KiB", C6(DMEM_ALLOC, W, W_END, 0xc000, 0, 2, &c), 0);
	EXPECT_EQ("48 KiB block", c, W + 0x80000);
	EXPECT_INT("ReleaseDirectMemory of the middle page", C2(DMEM_RELEASE, c + 0x4000, 0x4000), 0);
	EXPECT_INT("DirectMemoryQuery of the left part", QueryDirect(c, &start, &end, &type), 0);
	EXPECT("left part", start == c && end == c + 0x4000 && type == 2);
	EXPECT_INT("DirectMemoryQuery of the right part", QueryDirect(c + 0x8000, &start, &end, &type), 0);
	EXPECT("right part", start == c + 0x8000 && end == c + 0xc000 && type == 2);
	EXPECT_INT("CheckedReleaseDirectMemory of free memory", C2(DMEM_CHECKED_RELEASE, c + 0x4000, 0x4000), K_ENOENT);
	EXPECT_INT("CheckedReleaseDirectMemory over a gap", C2(DMEM_CHECKED_RELEASE, c, 0xc000), K_ENOENT);
	EXPECT_INT("a refused checked release changes nothing", QueryDirect(c, &start, &end, &type), 0);
	EXPECT_INT("ReleaseDirectMemory over a gap", C2(DMEM_RELEASE, c, 0xc000), 0);
	EXPECT_INT("both parts released", QueryDirect(c + 0x8000, &start, &end, &type), K_EACCES);
	EXPECT_INT("CheckedReleaseDirectMemory", C2(DMEM_CHECKED_RELEASE, b, 0x40000), 0);

	// Released memory is unmapped too.
	u64 va = 0;
	EXPECT_INT("AllocateDirectMemory 16 KiB", C6(DMEM_ALLOC, W, W_END, 0x4000, 0, 0, &c), 0);
	EXPECT_INT("MapDirectMemory", C6(DMEM_MAP, &va, 0x4000, 3, 0, c, 0), 0);
	if (va != 0) {
		*(volatile u8*)va = 5;
	}
	u64 m_start = 0, m_end = 0;
	int prot = 0;
	EXPECT_INT("QueryMemoryProtection of the mapping", C4(QUERY_PROTECTION, va, &m_start, &m_end, &prot), 0);
	EXPECT_INT("ReleaseDirectMemory of mapped memory", C2(DMEM_RELEASE, c, 0x4000), 0);
	EXPECT_INT("the mapping went with it", C4(QUERY_PROTECTION, va, &m_start, &m_end, &prot), K_EACCES);

	// Requests the kernel refuses.
	EXPECT_INT("AllocateDirectMemory, odd length", C6(DMEM_ALLOC, W, W_END, 0x1000, 0, 0, &c), K_EINVAL);
	EXPECT_INT("AllocateDirectMemory, odd alignment", C6(DMEM_ALLOC, W, W_END, 0x4000, 0x1000, 0, &c), K_EINVAL);
	EXPECT_INT("AllocateDirectMemory, empty window", C6(DMEM_ALLOC, W_END, W, 0x4000, 0, 0, &c), K_EINVAL);
	EXPECT_INT("AllocateMainDirectMemory, odd length", C4(DMEM_ALLOC_MAIN, 0x2000, 0, 0, &c), K_EINVAL);
	EXPECT_INT("ReleaseDirectMemory, odd start", C2(DMEM_RELEASE, W + 0x1000, 0x4000), K_EINVAL);
	EXPECT_INT("MemoryPoolExpand, odd alignment", C5(POOL_EXPAND, W, W_END, 0x10000, 0x30000, &c), K_EINVAL);
	EXPECT_INT("MemoryPoolExpand, small window", C5(POOL_EXPAND, W, W + 0x8000, 0x10000, 0, &c), K_ENOMEM);
	EXPECT_INT("MemoryPoolExpand", C5(POOL_EXPAND, W, W_END, 0x10000, 0, &c), 0);
	EXPECT("pool memory in the window", c >= W && c + 0x10000 <= W_END && (c & 0xffff) == 0);
}

// --- Code and the memory map ---

// The harness answers this print with the number of regions the translator has made (0 with the
// interpreter alone).
static u64 JitRegions(void) {
	return ((u64 (*)(const char*))IMPORTS->print)("@jit-regions");
}
static u64 Spin(u64 n) {
	u64 s = 0;
	for (u64 i = 0; i < n; i++) s += i ^ (s >> 3);
	return s;
}
static u64 CallCode(u64 fn, int times) {
	u64 s = 0;
	for (int i = 0; i < times; i++) s += ((u64 (*)(void))fn)();
	return s;
}
static void WriteReturn(u64 at, u8 value) { // mov eax, value; ret
	u8* code = (u8*)at;
	code[0] = 0xb8, code[1] = value, code[2] = code[3] = code[4] = 0, code[5] = 0xc3;
}

static void TestCodeAndMemoryMap(void) {
	// Mapping fresh memory leaves the translated code alone: Spin's loop isn't translated again.
	const u64 first = Spin(20000);
	const u64 before = JitRegions();
	u64 va = 0;
	const int mapped = (int)C4(MAP_FLEXIBLE, &va, 0x4000, 3, 0);
	const u64 second = Spin(20000);
	const u64 after  = JitRegions();
	EXPECT_INT("MapFlexibleMemory", mapped, 0);
	EXPECT_EQ("Spin", second, first);
	EXPECT_EQ("mapping fresh memory keeps translated code", after - before, 0);
	EXPECT_INT("munmap", C2(MUNMAP, va, 0x4000), 0);

	// Code replaced through the memory map runs as the new code, not as the old translation.
	u64 code = 0;
	EXPECT_INT("MapFlexibleMemory for code", C4(MAP_FLEXIBLE, &code, 0x4000, 7, 0), 0);
	WriteReturn(code, 1);
	EXPECT_EQ("code in mapped memory", CallCode(code, 200), 200);
	EXPECT_INT("munmap of the code", C2(MUNMAP, code, 0x4000), 0);
	u64 again = code;
	EXPECT_INT("MapFlexibleMemory at the same place", C4(MAP_FLEXIBLE, &again, 0x4000, 7, 0x10), 0);
	EXPECT_EQ("same address", again, code);
	WriteReturn(code, 2);
	EXPECT_EQ("the new code runs", CallCode(code, 200), 400);
	EXPECT_INT("munmap of the new code", C2(MUNMAP, code, 0x4000), 0);
}

// Code that keeps losing its translation cache entry to code at colliding addresses is found
// again, not translated again into new regions: three functions whose addresses share a cache set,
// each running a loop and making a call (so no caller copies it), called in turn.
static void WriteCountdown(u64 at, u8 value) {
	const u8 code[] = {
	    0xb9, 40, 0, 0, 0,     // mov ecx, 40
	    0xff, 0xc9,            // 1: dec ecx
	    0x75, 0xfc,            // jnz 1b
	    0xe8, 6, 0, 0, 0,      // call 2f
	    0xb8, value, 0, 0, 0,  // mov eax, value
	    0xc3,                  // ret
	    0xc3,                  // 2: ret
	};
	for (u64 i = 0; i < sizeof(code); i++) ((u8*)at)[i] = code[i];
}
static u64 CallInTurn(const u64* fns, int rounds) {
	u64 s = 0;
	for (int r = 0; r < rounds; r++) {
		for (int i = 0; i < 3; i++) s += ((u64 (*)(void))fns[i])();
	}
	return s;
}
static void TestTranslationsAreKept(void) {
	// 16 GiB apart: the same set of the translation cache (and of its old, direct-mapped form).
	const u64 fns[3] = {0x1000000000ull, 0x1400000000ull, 0x1800000000ull};
	for (int i = 0; i < 3; i++) {
		u64 at = fns[i];
		EXPECT_INT("MapFlexibleMemory at a fixed address", C4(MAP_FLEXIBLE, &at, 0x4000, 7, 0x10), 0);
		EXPECT_EQ("at that address", at, fns[i]);
		WriteCountdown(fns[i], (u8)(i + 1));
		EXPECT_EQ("the countdown code", CallCode(fns[i], 40), 40 * (u64)(i + 1));
	}
	EXPECT_EQ("calls in turn", CallInTurn(fns, 50), 50 * 6);
	const u64 before = JitRegions();
	EXPECT_EQ("more calls in turn", CallInTurn(fns, 20), 20 * 6);
	EXPECT_EQ("code that lost its cache entry isn't translated again", JitRegions() - before, 0);
	for (int i = 0; i < 3; i++) C2(MUNMAP, fns[i], 0x4000);
}

// --- Files and directories ---

static int FindName(const u8* buf, int len, const char* name) {
	for (int off = 0; off < len;) {
		const u16 reclen = *(const u16*)(buf + off + 4);
		if (reclen == 0) break;
		if (buf[off + 7] != 0 && StrEq((const char*)buf + off + 8, name)) return 1;
		off += reclen;
	}
	return 0;
}
static void TestFiles(void) {
	EXPECT_INT("Mkdir", C2(MKDIR, "/download0/kt", 0777), 0);
	int fd = (int)C3(OPEN, "/download0/kt/a.txt", 0x601, 0666); // O_WRONLY | O_CREAT | O_TRUNC
	EXPECT("Open a.txt", fd >= 0);
	EXPECT_INT("Write", C3(WRITE, fd, "hello", 5), 5);
	EXPECT_INT("Fsync", C1(FSYNC, fd), 0);
	C1(CLOSE, fd);

	fd = (int)C3(OPEN, "/download0/kt/b.txt", 0x602, 0666); // O_RDWR | O_CREAT | O_TRUNC
	const struct {
		const char* base;
		u64         len;
	} iov[2] = {{"ab", 2}, {"cd", 2}};
	EXPECT_INT("Writev", C3(WRITEV, fd, iov, 2), 4);
	EXPECT_INT("Pwrite", C4(PWRITE, fd, "XY", 2, 1), 2);
	char b1[1] = {0}, b2[3] = {0, 0, 0};
	const struct {
		char* base;
		u64   len;
	} riov[2] = {{b1, 1}, {b2, 3}};
	EXPECT_INT("Preadv", C4(PREADV, fd, riov, 2, 0), 4);
	EXPECT("Preadv data", b1[0] == 'a' && b2[0] == 'X' && b2[1] == 'Y' && b2[2] == 'd');
	EXPECT_INT("Ftruncate", C2(FTRUNCATE, fd, 2), 0);
	u8 st[120];
	C2(FSTAT, fd, st);
	EXPECT_EQ("size after Ftruncate", *(i64*)(st + 72), 2);
	C1(CLOSE, fd);

	int dir = (int)C3(OPEN, "/download0/kt", 0, 0);
	EXPECT("Open a directory", dir >= 0);
	u8  buf[1024];
	int n = (int)C3(GETDENTS, dir, buf, sizeof(buf));
	EXPECT_INT("Getdents", n, 512);
	EXPECT("a.txt listed", FindName(buf, n, "a.txt"));
	EXPECT("b.txt listed", FindName(buf, n, "b.txt"));
	EXPECT_INT("Getdents at the end", C3(GETDENTS, dir, buf, sizeof(buf)), 0);
	EXPECT_INT("Getdents with a small buffer", C3(GETDENTS, dir, buf, 100), K_EINVAL);
	i64 base = -1;
	C3(LSEEK, dir, 0, 0);
	EXPECT_INT("Getdirentries", C4(GETDIRENTRIES, dir, buf, 512, &base), 512);
	EXPECT_EQ("Getdirentries base", base, 0);
	C1(CLOSE, dir);

	EXPECT_INT("Rename", C2(RENAME, "/download0/kt/b.txt", "/download0/kt/c.txt"), 0);
	EXPECT_INT("CheckReachability c.txt", C1(REACHABLE, "/download0/kt/c.txt"), 0);
	EXPECT_INT("CheckReachability b.txt", C1(REACHABLE, "/download0/kt/b.txt"), K_ENOENT);
	EXPECT_INT("Rmdir of a full directory", C1(RMDIR, "/download0/kt"), K_ENOTEMPTY);
	EXPECT_INT("Unlink a.txt", C1(UNLINK, "/download0/kt/a.txt"), 0);
	EXPECT_INT("Unlink c.txt", C1(UNLINK, "/download0/kt/c.txt"), 0);
	EXPECT_INT("Unlink a missing file", C1(UNLINK, "/download0/kt/c.txt"), K_ENOENT);
	EXPECT_INT("Rmdir", C1(RMDIR, "/download0/kt"), 0);
	EXPECT_INT("Unlink in /app0", C1(UNLINK, "/app0/eboot.bin"), K_EROFS);
}

// --- Asynchronous file requests (sceKernelAio*) ---
//
// tests/kernel_test.mjs gives the program /app0/mem.bin (in the file system) and /app0/lazy.bin
// (read on demand, (5 << 20) + 4321 bytes), byte i of either being Content(i). A background read
// from lazy.bin gets its data only between two of the runner's slices.

struct AioResult {
	i64 value;
	u32 state;
	u32 padding;
};
struct AioRequest {
	i64               offset;
	u64               nbyte;
	void*             buf;
	struct AioResult* result;
	int               fd;
	int               padding;
};
#define AIO_SUBMITTED  1
#define AIO_PROCESSING 2
#define AIO_COMPLETED  3
#define AIO_ABORTED    4
#define AIO_NOTIFIED   0x10000
#define LAZY_SIZE      ((5ull << 20) + 4321)

static u8 Content(u64 at) {
	return (u8)(at * 131 + at / 256);
}
static int ContentMatches(const u8* p, u64 offset, u64 n) {
	for (u64 i = 0; i < n; i++) {
		if (p[i] != Content(offset + i)) return 0;
	}
	return 1;
}
// Ends the runner's slice, so the calls right after this see background reads in progress.
static void NewSlice(void) {
	Flush();
}

// Game folder paths spelled another way still find the file, as on KytyPS5 (Windows): letter case,
// "." and "..", doubled slashes. A path that isn't there is noted for the reports.
static void TestGamePathSpellings(void) {
	u8 buf[16];
	const int mem = (int)C3(OPEN, "/app0/MEM.Bin", 0, 0);
	EXPECT("open /app0/MEM.Bin", mem >= 0);
	EXPECT_INT("read it", C3(READ, mem, buf, 16), 16);
	EXPECT("mem.bin's bytes", ContentMatches(buf, 0, 16));
	C1(CLOSE, mem);
	const int lazy = (int)C3(OPEN, "/app0/./sub/../LAZY.bin", 0, 0);
	EXPECT("open /app0/./sub/../LAZY.bin", lazy >= 0);
	EXPECT_INT("seek", C3(LSEEK, lazy, 5 << 20, 0), 5 << 20);
	EXPECT_INT("read it", C3(READ, lazy, buf, 16), 16);
	EXPECT("lazy.bin's bytes", ContentMatches(buf, 5 << 20, 16));
	C1(CLOSE, lazy);
	u8 st[120];
	EXPECT_INT("stat /app0//Lazy.bin", C2(STAT, "/app0//Lazy.bin", st), 0);
	EXPECT_EQ("its size", *(i64*)(st + 72), (5 << 20) + 4321);
	EXPECT_INT("open a file that isn't there", C3(OPEN, "/app0/not-there.bin", 0, 0), K_ENOENT);
	EXPECT_INT("stat it", C2(STAT, "/app0/not-there.bin", st), K_ENOENT);
}

static u8 g_aio[3][0x11000];

static void TestAio(void) {
	EXPECT_INT("AioInitializeImpl", C2(AIO_INIT_IMPL, 0, 0), 0);
	C1(AIO_INIT_PARAM, 0);
	const int mem  = (int)C3(OPEN, "/app0/mem.bin", 0, 0);
	const int lazy = (int)C3(OPEN, "/app0/lazy.bin", 0, 0);
	EXPECT("open the game files", mem >= 0 && lazy >= 0);

	struct AioResult  res[3];
	struct AioRequest req[3] = {
	    {1000, 4096, g_aio[0], &res[0], mem, 0},
	    {(5 << 20) + 4000, 1000, g_aio[1], &res[1], lazy, 0}, // 321 bytes to the end
	    {3 << 20, 0x11000, g_aio[2], &res[2], lazy, 0},       // two background reads
	};
	memset(res, 0xee, sizeof(res));
	int id = -1, state = -1, ret = -1;
	NewSlice();
	EXPECT_INT("submit reads", C4(AIO_SUBMIT_READ, req, 3, 0, &id), 0);
	EXPECT("an id", id >= 1 && id < 512);
	EXPECT("file system read done", res[0].value == 4096 && res[0].state == AIO_COMPLETED &&
	                                    ContentMatches(g_aio[0], 1000, 4096));
	EXPECT("lazy reads submitted", res[1].state == AIO_SUBMITTED && res[2].state == AIO_SUBMITTED);
	EXPECT_INT("poll", C2(AIO_POLL, id, &state), 0);
	EXPECT_INT("processing", state, AIO_PROCESSING);
	EXPECT_INT("delete while processing", C2(AIO_DELETE, id, &ret), 0);
	EXPECT_INT("busy", ret, K_EBUSY);
	u32 usec = 0;
	EXPECT_INT("wait, no time", C3(AIO_WAIT, id, &state, &usec), K_ETIMEDOUT);
	EXPECT_INT("still processing", state, AIO_PROCESSING);
	usec = 30u * 1000 * 1000;
	EXPECT_INT("wait", C3(AIO_WAIT, id, &state, &usec), 0);
	EXPECT_INT("completed", state, AIO_COMPLETED);
	EXPECT("time left", usec > 0 && usec <= 30u * 1000 * 1000);
	EXPECT("read to the end", res[1].value == 321 && res[1].state == AIO_COMPLETED &&
	                              ContentMatches(g_aio[1], (5 << 20) + 4000, 321));
	EXPECT("read in two pieces", res[2].value == 0x11000 && res[2].state == AIO_COMPLETED &&
	                                 ContentMatches(g_aio[2], 3 << 20, 0x11000));
	EXPECT_INT("poll after the wait", C2(AIO_POLL, id, &state), 0);
	EXPECT_INT("notified", state, AIO_NOTIFIED | AIO_COMPLETED);
	EXPECT_INT("delete", C2(AIO_DELETE, id, &ret), 0);
	EXPECT_INT("deleted", ret, 0);
	EXPECT_INT("poll a deleted id", C2(AIO_POLL, id, &state), 0);
	EXPECT_INT("no such request", state, K_ESRCH);
	EXPECT_INT("delete again", C2(AIO_DELETE, id, &ret), 0);
	EXPECT_INT("no such request to delete", ret, K_ESRCH);

	// One finished and one in progress: OR returns at once, AND waits for both.
	struct AioRequest one_lazy = {0, 100, g_aio[1], &res[1], lazy, 0};
	struct AioRequest one_mem  = {0, 100, g_aio[0], &res[0], mem, 0};
	int ids[2] = {-1, -1}, states[2] = {-1, -1};
	NewSlice();
	EXPECT_INT("submit a lazy read", C4(AIO_SUBMIT_READ, &one_lazy, 1, 0, &ids[0]), 0);
	EXPECT_INT("submit a read", C4(AIO_SUBMIT_READ, &one_mem, 1, 0, &ids[1]), 0);
	EXPECT("the next id", ids[1] == ids[0] + 1 || (ids[0] == 511 && ids[1] == 1));
	EXPECT_INT("wait for either", C5(AIO_WAIT_N, ids, 2, states, 2, 0), 0);
	EXPECT("one done", states[0] == AIO_PROCESSING && states[1] == AIO_COMPLETED);
	EXPECT_INT("wait for both", C5(AIO_WAIT_N, ids, 2, states, 1, 0), 0);
	EXPECT("both done", states[0] == AIO_COMPLETED && states[1] == (AIO_NOTIFIED | AIO_COMPLETED));
	EXPECT("both read", res[0].value == 100 && res[1].value == 100 && ContentMatches(g_aio[1], 0, 100));
	EXPECT_INT("poll both", C3(AIO_POLL_N, ids, 2, states), 0);
	EXPECT("both notified", states[0] == (AIO_NOTIFIED | AIO_COMPLETED) && states[1] == (AIO_NOTIFIED | AIO_COMPLETED));
	int rets[2] = {-1, -1};
	EXPECT_INT("delete both", C3(AIO_DELETE_N, ids, 2, rets), 0);
	EXPECT("both deleted", rets[0] == 0 && rets[1] == 0);

	// Errors.
	EXPECT_INT("submit 0", C4(AIO_SUBMIT_READ, req, 0, 0, &id), K_EINVAL);
	EXPECT_INT("submit 129", C4(AIO_SUBMIT_READ, req, 129, 0, &id), K_EINVAL);
	EXPECT_INT("submit, no requests", C4(AIO_SUBMIT_READ, 0, 1, 0, &id), K_EFAULT);
	EXPECT_INT("submit, no id", C4(AIO_SUBMIT_READ, req, 1, 0, 0), K_EFAULT);
	struct AioRequest no_result[2] = {{0, 10, g_aio[0], &res[0], mem, 0}, {0, 10, g_aio[0], 0, mem, 0}};
	id = -1;
	EXPECT_INT("a request without a result", C4(AIO_SUBMIT_READ, no_result, 2, 0, &id), K_EFAULT);
	EXPECT("no id", id == -1 && res[0].value == 10);
	struct AioRequest bad[2] = {{0, 10, g_aio[0], &res[0], 999, 0}, {-1, 10, g_aio[0], &res[1], mem, 0}};
	EXPECT_INT("bad requests", C4(AIO_SUBMIT_READ, bad, 2, 0, &id), 0);
	EXPECT("no such file", res[0].value == (i64)(int)K_EBADF && res[0].state == AIO_ABORTED);
	EXPECT("negative offset", res[1].value == (i64)(int)K_EINVAL && res[1].state == AIO_ABORTED);
	EXPECT_INT("still completed", (C2(AIO_POLL, id, &state), state), AIO_COMPLETED);
	EXPECT_INT("delete it", (C2(AIO_DELETE, id, &ret), ret), 0);
	EXPECT_INT("poll id 0", (C2(AIO_POLL, 0, &state), state), K_ESRCH);
	EXPECT_INT("poll id 512", (C2(AIO_POLL, 512, &state), state), K_ESRCH);
	EXPECT_INT("poll, no state", C2(AIO_POLL, 1, 0), K_EFAULT);
	EXPECT_INT("poll 0 requests", C3(AIO_POLL_N, ids, 0, states), K_EINVAL);
	EXPECT_INT("poll, no states", C3(AIO_POLL_N, ids, 2, 0), K_EFAULT);
	EXPECT_INT("wait for 2, mode 0", C5(AIO_WAIT_N, ids, 2, states, 0, 0), K_EINVAL);
	EXPECT_INT("wait 129", C5(AIO_WAIT_N, ids, 129, states, 1, 0), K_EINVAL);
	EXPECT_INT("wait, no ids", C5(AIO_WAIT_N, 0, 1, states, 1, 0), K_EFAULT);
	EXPECT_INT("delete id 0", (C2(AIO_DELETE, 0, &ret), ret), K_ESRCH);
	EXPECT_INT("delete, no result", C2(AIO_DELETE, 1, 0), K_EFAULT);
	EXPECT_INT("delete 0 requests", C3(AIO_DELETE_N, ids, 0, rets), K_EINVAL);
	C1(CLOSE, mem);
	C1(CLOSE, lazy);

	// Writes.
	EXPECT_INT("Mkdir", C2(MKDIR, "/download0/aio", 0777), 0);
	const int fd = (int)C3(OPEN, "/download0/aio/w.bin", 0x602, 0666); // O_RDWR | O_CREAT | O_TRUNC
	struct AioRequest writes[3] = {
	    {5, 5, "world", &res[0], fd, 0},
	    {0, 5, "hello", &res[1], fd, 0},
	    {0, 5, "nope!", &res[2], 999, 0},
	};
	EXPECT_INT("submit writes", C4(AIO_SUBMIT_WRITE, writes, 3, 0, &id), 0);
	EXPECT("written", res[0].value == 5 && res[0].state == AIO_COMPLETED && res[1].value == 5 &&
	                      res[1].state == AIO_COMPLETED);
	EXPECT("no such file to write", res[2].value == (i64)(int)K_EBADF && res[2].state == AIO_ABORTED);
	EXPECT_INT("writes done", (C3(AIO_WAIT, id, &state, 0), state), AIO_COMPLETED);
	char text[11] = {0};
	C3(LSEEK, fd, 0, 0);
	EXPECT_INT("read back", C3(READ, fd, text, 10), 10);
	EXPECT("helloworld", StrEq(text, "helloworld"));
	C1(CLOSE, fd);
	EXPECT_INT("Unlink w.bin", C1(UNLINK, "/download0/aio/w.bin"), 0);
	EXPECT_INT("Rmdir aio", C1(RMDIR, "/download0/aio"), 0);
}

static void RunAll(void) {
	TestThreads();
	TestThreadState();
	TestFairTurns();
	TestPauseYields();
	TestCancelAndSignalto();
	TestRwlock();
	TestSemaphores();
	TestSyncOnAddress();
	TestEventQueues();
	TestTimers();
	TestMisc();
	TestDirectMemory();
	TestCodeAndMemoryMap();
	TestTranslationsAreKept();
	TestFiles();
	TestAio();
	TestGamePathSpellings();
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
