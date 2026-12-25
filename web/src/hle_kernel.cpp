// See hle_kernel.h. Each handler names the KytyPS5 function it stands in for.

#include "hle_kernel.h"
#include "hle_internal.h"

#include "guest_cpu.h"
#include "graphics/guest_gpu/pm4.h"

#include <emscripten.h>
#include <emscripten/html5.h>

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace WebHle {
namespace {

constexpr uint64_t kOk = 0;
// SCE kernel error codes (src/libs/errno.h).
constexpr uint64_t kErrNoent = 0x80020002u;
constexpr uint64_t kErrBadf  = 0x80020009u;
constexpr uint64_t kErrNomem = 0x8002000Cu;
constexpr uint64_t kErrInval = 0x80020016u;
constexpr uint64_t kErrAcces = 0x8002000Du;
constexpr uint64_t kErrFault = 0x8002000Eu;

// Guest pages owned by the handlers.
constexpr uint64_t kObjects     = 0x0000000010400000ull; // the main thread's handle (RW)
constexpr uint64_t kObjectsSize = 0x100000;
// Mutexes, condition variables, attributes and the other objects the guest holds a handle to.
// Mapped 1 MiB at a time as it fills; destroyed 64-byte objects are reused.
constexpr uint64_t kObjectHeap     = 0x0000000b00000000ull;
constexpr uint64_t kObjectHeapSize = 0x0000000040000000ull; // 1 GiB, about 16 million objects
constexpr uint64_t kObjectChunk    = 0x100000;
constexpr uint64_t kFreedObject    = 0x6465657246797479ull; // marks a destroyed object
constexpr uint64_t kErrnoOffset = 16; // of a thread's errno in the object its handle points to
constexpr uint64_t kSelfAddr    = kObjects + 0x100;
constexpr uint64_t kCode        = 0x0000000010500000ull; // trampolines (RX)
constexpr uint64_t kCallVoidAndReturn0 = kCode;          // sub rsp,8; call rdi; add rsp,8; xor eax,eax; ret

// Flexible and direct memory: virtual addresses are handed out from here, 16 KiB aligned. Blink
// only backs pages that are touched, so large reservations are cheap.
constexpr uint64_t kMapBase         = 0x0000001000000000ull;
// Direct memory, as KytyPS5 sizes it for a PS5 game: GUEST_MEMORY_BUDGET (12800 MiB) less
// RESERVED_CACHE_SIZE (64 MiB) and the default flexible memory (448 MiB), so 12 GiB.
constexpr uint64_t kDirectMemorySize = (12800ull - 64 - 448) << 20;
constexpr uint64_t kPage16k          = 0x4000;

Context  g_ctx;
// Calls CallGuestThenRetry started, by the stack pointer of the call they run again.
struct PendingRetry {
	uint64_t stub = 0, cookie = 0;
};
std::unordered_map<uint64_t, PendingRetry> g_retries;
uint64_t                                   g_retry_cookie = 0;
uint64_t g_calls       = 0;
uint64_t g_next_object = 0;
double   g_start_ms    = 0;

std::unordered_map<uint64_t, uint64_t> g_specific; // thread index << 32 | pthread key -> value
uint64_t                               g_next_key = 1;
std::unordered_map<int, int>           g_fds; // guest fd -> host fd
int                                    g_next_fd = 3;

// Files read on demand from the picked folder (see AddLazyFile), and open handles to them.
std::map<std::string, uint64_t> g_lazy; // path -> size
struct LazyFd {
	std::string path;
	uint64_t    size = 0;
	uint64_t    pos  = 0;
};
std::unordered_map<int, LazyFd> g_lazy_fds;
struct PendingIo {
	bool     active = false;
	int      fd     = 0;
	bool     pread  = false; // pread doesn't move the file position
	bool     posix  = false;
	uint64_t offset = 0, length = 0, buffer = 0;
	// Set for a whole lazy file that a module load needs in the browser's file system (FetchFirst).
	std::string fetch;
};
PendingIo             g_pending;
std::set<std::string> g_fetch_failed; // lazy files FetchFirst couldn't store; not tried again
std::string           g_call_note;    // see NoteCall
// Reads from lazy files that don't hold up a guest call (Ampr command buffers, sceKernelAio):
// JavaScript takes each one (TakeBackgroundRead) and hands the data back by id.
struct BackgroundRead {
	uint32_t    id = 0;
	std::string path;
	uint64_t    offset = 0, length = 0, dest = 0;
	std::function<void(uint64_t, int)> done;
	bool        taken = false;
};
std::vector<BackgroundRead> g_reads;
uint32_t                    g_next_read = 1; // not reset, so a read of an earlier run is seen as stale

bool IsLazyDir(const std::string& path) {
	const std::string prefix = path.back() == '/' ? path : path + "/";
	auto it = g_lazy.lower_bound(prefix);
	return it != g_lazy.end() && it->first.rfind(prefix, 0) == 0;
}

uint64_t              g_object_mapped = 0; // end of the mapped part of the object heap
std::vector<uint64_t> g_free_objects;      // destroyed 64-byte objects

bool IsObject(uint64_t h) {
	return h >= kObjectHeap && h < g_next_object;
}
// A zeroed object of at least `size` bytes, or 0 when the heap is full.
uint64_t NewObject(uint64_t size = 64) {
	size = size <= 64 ? 64 : (size + 63) & ~63ull;
	if (size == 64 && !g_free_objects.empty()) {
		const uint64_t       addr = g_free_objects.back();
		static const uint8_t kZero[64] = {};
		g_free_objects.pop_back();
		kyty_cpu_write(addr, kZero, sizeof(kZero));
		return addr;
	}
	const uint64_t addr = g_next_object;
	if (addr + size > kObjectHeap + kObjectHeapSize) {
		return 0;
	}
	while (addr + size > g_object_mapped) {
		kyty_cpu_map(g_object_mapped, kObjectChunk, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE);
		g_object_mapped += kObjectChunk;
	}
	g_next_object = addr + size;
	return addr;
}
// Gives back a 64-byte object a destroy function was handed. Destroying twice is harmless.
void FreeObject(uint64_t h) {
	uint64_t mark = 0;
	if (!IsObject(h) || (h & 63) != 0 || kyty_cpu_read(h + 56, &mark, 8) != 0 || mark == kFreedObject) {
		return;
	}
	mark = kFreedObject;
	kyty_cpu_write(h + 56, &mark, 8);
	g_free_objects.push_back(h);
}

uint64_t Align(uint64_t v, uint64_t a) {
	return (v + a - 1) & ~(a - 1);
}

uint64_t NowNs() {
	return static_cast<uint64_t>((emscripten_get_now() - g_start_ms) * 1e6);
}

uint64_t ErrnoAddr(); // the current thread's, defined with the threads below
void     SetErrno(int e) {
	Write32(ErrnoAddr(), static_cast<uint32_t>(e));
}

// --- Time (LibKernel time functions in src/kernel/pthread.cpp) ---

Action GetProcessTime(const uint64_t* /*a*/, uint64_t* r) { // sceKernelGetProcessTime: microseconds
	*r = NowNs() / 1000;
	return Action::Return;
}
// The time stamp counter, at the PS5's rate (GUEST_TSC_FREQUENCY in KytyPS5) and counted from the
// program's start: what RDTSC, sceKernelReadTsc and the process time counter return. It never returns
// a value twice. Browsers only move their clock every 5 to 100 microseconds, and programs divide by
// the time between two readings.
constexpr uint64_t kTscFrequency = 1600000000;
uint64_t           g_last_tsc    = 0;
uint64_t           ReadTsc() {
	g_last_tsc = std::max(NowNs() * 8 / 5, g_last_tsc + 1);
	return g_last_tsc;
}
Action GetCounter(const uint64_t* /*a*/, uint64_t* r) { // ProcessTimeCounter, ReadTsc
	*r = ReadTsc();
	return Action::Return;
}
Action GetCounterFrequency(const uint64_t* /*a*/, uint64_t* r) {
	*r = kTscFrequency;
	return Action::Return;
}
bool WriteTimespec(uint64_t clock, uint64_t tp) {
	// CLOCK_REALTIME is 0; everything else is treated as monotonic since start.
	const uint64_t ns = clock == 0 ? static_cast<uint64_t>(emscripten_date_now() * 1e6) : NowNs();
	return Write64(tp, ns / 1000000000ull) && Write64(tp + 8, ns % 1000000000ull);
}
Action KernelClockGettime(const uint64_t* a, uint64_t* r) {
	*r = WriteTimespec(a[0], a[1]) ? kOk : kErrInval;
	return Action::Return;
}
Action PosixClockGettime(const uint64_t* a, uint64_t* r) {
	*r = WriteTimespec(a[0], a[1]) ? 0 : static_cast<uint64_t>(-1);
	return Action::Return;
}
bool WriteTimeval(uint64_t tv) {
	const auto us = static_cast<uint64_t>(emscripten_date_now() * 1000);
	return Write64(tv, us / 1000000) && Write64(tv + 8, us % 1000000);
}
Action KernelGettimeofday(const uint64_t* a, uint64_t* r) {
	*r = WriteTimeval(a[0]) ? kOk : kErrInval;
	return Action::Return;
}
Action PosixGettimeofday(const uint64_t* a, uint64_t* r) {
	*r = WriteTimeval(a[0]) ? 0 : static_cast<uint64_t>(-1);
	return Action::Return;
}
// --- errno, TLS, process (src/libs/libKernel.cpp) ---

Action GetErrorAddr(const uint64_t* /*a*/, uint64_t* r) { // __error
	*r = ErrnoAddr();
	return Action::Return;
}
Action TlsGetAddr(const uint64_t* a, uint64_t* r); // defined with the threads below
Action GetProcParam(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_ctx.proc_param;
	return Action::Return;
}
Action GetCompiledSdkVersion(const uint64_t* a, uint64_t* r) {
	const uint64_t p   = g_ctx.proc_param;
	const uint32_t ver = p != 0 && Read64(p) >= 0x18 ? Read32(p + 0x14) : 0;
	*r = Write32(a[0], ver) ? kOk : kErrInval;
	return Action::Return;
}
Action Exit(const uint64_t* a, uint64_t* /*r*/) { // exit(code): leave through the web EXIT stub
	kyty_cpu_set_args(a[0], 0, 0);
	kyty_cpu_set_ip(g_ctx.exit_stub);
	return Action::Jumped;
}
Action ReturnZero(const uint64_t* /*a*/, uint64_t* r) {
	*r = 0;
	return Action::Return;
}
// scePthreadMutexDestroy and the other destroy functions: (handle*). The guest's handle is cleared
// so a later use makes a fresh object instead of touching a reused one.
Action DestroyHandle(const uint64_t* a, uint64_t* r) {
	uint64_t h = 0;
	if (a[0] != 0 && kyty_cpu_read(a[0], &h, 8) == 0 && IsObject(h)) {
		FreeObject(h);
		Write64(a[0], 0);
	}
	*r = 0;
	return Action::Return;
}
// pthread functions return an errno value where the sce ones return an SCE error.
template <Action (*F)(const uint64_t*, uint64_t*)>
Action PosixRet(const uint64_t* a, uint64_t* r) {
	const Action act = F(a, r);
	if (act == Action::Return && (*r & 0xffffffff80000000ull) == 0x80000000ull) {
		*r &= 0xffu;
	}
	return act;
}

// --- Threads, one guest thread only (src/kernel/pthread.cpp) ---

// Mutexes, attributes and condition variables: an opaque handle is written where the guest
// expects one, and with one thread lock/unlock always succeed.
Action NewHandle(const uint64_t* a, uint64_t* r) {
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action PthreadOnce(const uint64_t* a, uint64_t* r) {
	// pthread_once_t starts with an int state. Run the routine once, then return 0.
	if (Read32(a[0]) != 0) {
		*r = 0;
		return Action::Return;
	}
	Write32(a[0], 1);
	kyty_cpu_set_args(a[1], 0, 0);
	kyty_cpu_set_ip(kCallVoidAndReturn0);
	return Action::Jumped;
}
size_t CurIndex(); // the running thread, with the threads below

Action PthreadKeyCreate(const uint64_t* a, uint64_t* r) {
	*r = Write32(a[0], static_cast<uint32_t>(g_next_key++)) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadKeyDelete(const uint64_t* a, uint64_t* r) {
	const uint64_t key = a[0] & 0xffffffffu;
	for (auto it = g_specific.begin(); it != g_specific.end();) {
		it = (it->first & 0xffffffffu) == key ? g_specific.erase(it) : std::next(it);
	}
	*r = kOk;
	return Action::Return;
}
// Values are per thread.
Action PthreadGetspecific(const uint64_t* a, uint64_t* r) {
	auto it = g_specific.find(static_cast<uint64_t>(CurIndex()) << 32u | (a[0] & 0xffffffffu));
	*r      = it == g_specific.end() ? 0 : it->second;
	return Action::Return;
}
Action PthreadSetspecific(const uint64_t* a, uint64_t* r) {
	g_specific[static_cast<uint64_t>(CurIndex()) << 32u | (a[0] & 0xffffffffu)] = a[1];
	*r = kOk;
	return Action::Return;
}

// --- Threads (src/kernel/pthread.cpp) ---
//
// Guest threads take turns on the one emulated CPU. Each has its own registers, stack and static
// TLS block. A call that has to wait (a contended mutex, a condition variable, a join) returns
// Action::Block: the loader puts the thread back on the trap stub, so the call runs again when the
// thread next gets the CPU, and switches to another thread. Sleeps make a thread wait until the
// time has passed.

constexpr uint64_t kStacks       = 0x0000000c00000000ull; // thread stacks, then their TLS blocks
constexpr uint64_t kStackSize    = 0x400000;              // 4 MiB unless the attribute says more
constexpr uint64_t kErrBusy      = 0x80020010u;
constexpr uint64_t kErrSrch      = 0x80020003u;
constexpr uint64_t kErrTimedout  = 0x8002003Cu;

struct Thread {
	uint64_t       handle = 0; // the guest's pthread_t
	KytyCpuContext ctx {};
	bool           started  = true;
	bool           finished = false;
	bool           blocked  = false; // last call blocked (for the stats)
	double         wake_ms  = 0;     // sleeping until this time
	uint64_t       tls_block = 0;
	uint64_t       retval    = 0;
	std::unordered_map<uint64_t, uint64_t> module_tls; // module handle -> this thread's block
	// Condition variable wait in progress.
	uint64_t cond = 0, cond_mutex = 0, cond_count = 0;
	bool     cond_signaled = false;
	double   cond_deadline = 0;
	// Semaphore/event flag wait in progress (see WaitTimedOut).
	uint64_t wait_key      = 0;
	double   wait_deadline = 0;
	// Wait on an address in progress (sceKernelSyncOnAddressWait, _umtx_op).
	uint64_t sync_addr  = 0;
	bool     sync_woken = false;
	std::string name;
	// __cxa_thread_atexit destructors (function, object), run last first when the thread ends;
	// while they run, the value the thread ends with and the stack they use.
	std::vector<std::pair<uint64_t, uint64_t>> atexit;
	bool     exiting   = false;
	uint64_t exit_value = 0, exit_sp = 0;
	// What scePthreadAttrGet reports.
	uint64_t stack_addr = 0, stack_size = 0, guard_size = 0x1000, affinity = 0;
	uint32_t prio = 700, policy = 1, detached = 0;
};
std::vector<Thread> g_threads;
size_t              g_cur        = 0;
uint64_t            g_next_stack = kStacks;

double NowMs() {
	return emscripten_get_now();
}

void RecordStack(uint64_t start, uint64_t size); // with the memory functions below

Thread& Cur() {
	return g_threads[g_cur];
}
size_t CurIndex() {
	return g_cur;
}
uint64_t ErrnoAddr() {
	return Cur().handle + kErrnoOffset;
}

// Everything runs on one core, but each thread is told one that its affinity mask allows, the same
// every time: a game that keeps data for each core and pins its threads to different ones doesn't
// expect two threads to share it.
constexpr uint64_t kAllCores = 0x1fff;
uint32_t           CurrentCore() {
	const uint64_t mask = (Cur().affinity & kAllCores) != 0 ? Cur().affinity & kAllCores : kAllCores;
	size_t         skip = g_cur % static_cast<size_t>(std::popcount(mask));
	for (uint32_t core = 0;; core++) {
		if (((mask >> core) & 1u) != 0 && skip-- == 0) {
			return core;
		}
	}
}

bool Runnable(const Thread& t, double now) {
	return !t.finished && t.wake_ms <= now;
}

void SwitchTo(size_t i) {
	if (i == g_cur) {
		return;
	}
	kyty_cpu_save(&Cur().ctx);
	g_cur = i;
	kyty_cpu_load(&Cur().ctx);
}

// Next runnable thread after the current one (round robin), or the current one, or -1.
int64_t PickNext(bool include_current) {
	double now = -1; // read once, and only if a thread sleeps
	for (size_t k = 1; k <= g_threads.size(); k++) {
		const size_t i = (g_cur + k) % g_threads.size();
		Thread&      t = g_threads[i];
		if ((i == g_cur && !include_current) || t.finished) {
			continue;
		}
		if (t.wake_ms != 0) {
			if (now < 0) {
				now = NowMs();
			}
			if (t.wake_ms > now) {
				continue;
			}
			t.wake_ms = 0; // its sleep is over
		}
		return static_cast<int64_t>(i);
	}
	return -1;
}

// Objects the guest refers to through a pointer-sized handle (mutexes, conds, attrs). A handle
// that is 0 or not one of ours (a static initializer) is replaced by a fresh object.
uint64_t ObjectAt(uint64_t ptr) {
	if (ptr == 0) {
		return 0;
	}
	uint64_t h = Read64(ptr);
	if (!IsObject(h)) {
		h = NewObject();
		Write64(ptr, h);
	}
	return h;
}

// Mutex object: +0 owner (thread index + 1), +8 lock count.
bool TryLock(uint64_t m, uint64_t count = 1) {
	const uint64_t owner = Read64(m);
	if (owner != 0 && owner != g_cur + 1) {
		return false;
	}
	Write64(m, g_cur + 1);
	Write64(m + 8, owner == 0 ? count : Read64(m + 8) + count);
	return true;
}
uint64_t Unlock(uint64_t m) { // returns the count it held
	if (Read64(m) != g_cur + 1) {
		return 0;
	}
	const uint64_t count = Read64(m + 8);
	if (count <= 1) {
		Write64(m, 0);
		Write64(m + 8, 0);
	} else {
		Write64(m + 8, count - 1);
	}
	return count;
}

Action MutexInit(const uint64_t* a, uint64_t* r) {
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action MutexLock(const uint64_t* a, uint64_t* r) {
	const uint64_t m = ObjectAt(a[0]);
	if (m == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	if (!TryLock(m)) {
		return Action::Block;
	}
	*r = 0;
	return Action::Return;
}
Action MutexTrylock(const uint64_t* a, uint64_t* r) {
	const uint64_t m = ObjectAt(a[0]);
	*r = m == 0 ? kErrInval : TryLock(m) ? 0 : kErrBusy;
	return Action::Return;
}
Action PosixMutexTrylock(const uint64_t* a, uint64_t* r) {
	const uint64_t m = ObjectAt(a[0]);
	*r = m == 0 ? 22 : TryLock(m) ? 0 : 16; // EINVAL, EBUSY
	return Action::Return;
}
Action MutexUnlock(const uint64_t* a, uint64_t* r) {
	const uint64_t m = ObjectAt(a[0]);
	if (m != 0) {
		Unlock(m);
	}
	*r = 0;
	return Action::Return;
}

Action CondInit(const uint64_t* a, uint64_t* r) {
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
// (cond, mutex[, timeout in microseconds])
Action CondWaitImpl(const uint64_t* a, double timeout_ms, uint64_t* r) {
	Thread& t = Cur();
	const uint64_t c = ObjectAt(a[0]);
	const uint64_t m = ObjectAt(a[1]);
	if (t.cond == 0) {
		t.cond          = c;
		t.cond_mutex    = m;
		t.cond_count    = Unlock(m);
		t.cond_signaled = false;
		t.cond_deadline = timeout_ms >= 0 ? NowMs() + timeout_ms : 0;
		return Action::Block;
	}
	const bool timed_out = t.cond_deadline != 0 && NowMs() >= t.cond_deadline;
	if (!t.cond_signaled && !timed_out) {
		return Action::Block;
	}
	if (!TryLock(m, t.cond_count == 0 ? 1 : t.cond_count)) {
		return Action::Block;
	}
	*r     = t.cond_signaled ? 0 : kErrTimedout;
	t.cond = 0;
	return Action::Return;
}
Action CondWait(const uint64_t* a, uint64_t* r) {
	return CondWaitImpl(a, -1, r);
}
Action CondTimedwait(const uint64_t* a, uint64_t* r) {
	return CondWaitImpl(a, static_cast<double>(a[2]) / 1000.0, r);
}
double MsUntil(uint64_t abstime); // with the semaphores below
// pthread_cond_timedwait(cond, mutex, const timespec* abstime)
Action CondTimedwaitAbs(const uint64_t* a, uint64_t* r) {
	return CondWaitImpl(a, MsUntil(a[2]), r);
}
Action CondSignalImpl(const uint64_t* a, bool all, uint64_t* r) {
	const uint64_t c = ObjectAt(a[0]);
	for (auto& t: g_threads) {
		if (t.cond == c && !t.cond_signaled) {
			t.cond_signaled = true;
			if (!all) {
				break;
			}
		}
	}
	*r = 0;
	return Action::Return;
}
Action CondSignal(const uint64_t* a, uint64_t* r) {
	return CondSignalImpl(a, false, r);
}
Action CondBroadcast(const uint64_t* a, uint64_t* r) {
	return CondSignalImpl(a, true, r);
}

// Thread attributes: a 64-byte object, laid out as below.
constexpr uint64_t kAttrStackSize = 0, kAttrStackAddr = 8, kAttrGuard = 16, kAttrAffinity = 24,
                   kAttrDetach = 32, kAttrInherit = 36, kAttrPolicy = 40, kAttrPrio = 44, kAttrSolo = 48;
constexpr uint32_t kDefaultPrio = 700, kInheritSched = 4, kSchedFifo = 1; // as PthreadAttrInit
Action AttrInit(const uint64_t* a, uint64_t* r) {
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(a[0], h) && Write64(h + kAttrStackSize, kStackSize) &&
	             Write64(h + kAttrGuard, 0x1000) && Write32(h + kAttrInherit, kInheritSched) &&
	             Write32(h + kAttrPolicy, kSchedFifo) && Write32(h + kAttrPrio, kDefaultPrio)
	         ? kOk
	         : kErrNomem;
	return Action::Return;
}
// The attribute object behind a ScePthreadAttr*, or 0 if it wasn't initialized.
uint64_t AttrAt(uint64_t ptr) {
	const uint64_t h = ptr != 0 ? Read64(ptr) : 0;
	return IsObject(h) ? h : 0;
}
Action AttrGetField(const uint64_t* a, uint64_t field, bool wide, uint64_t* r) { // (attr*, T* out)
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && (wide ? Write64(a[1], Read64(h + field)) : Write32(a[1], Read32(h + field))) ? kOk : kErrInval;
	return Action::Return;
}
Action AttrSetField(const uint64_t* a, uint64_t field, bool wide, uint64_t* r) { // (attr*, T value)
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && (wide ? Write64(h + field, a[1]) : Write32(h + field, static_cast<uint32_t>(a[1]))) ? kOk
	                                                                                                   : kErrInval;
	return Action::Return;
}
Action AttrSetdetachstate(const uint64_t* a, uint64_t* r) {
	return a[1] > 1 ? (*r = kErrInval, Action::Return) : AttrSetField(a, kAttrDetach, false, r);
}
Action AttrGetdetachstate(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrDetach, false, r);
}
Action AttrSetinheritsched(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrInherit, false, r);
}
Action AttrGetinheritsched(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrInherit, false, r);
}
Action AttrSetschedpolicy(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrPolicy, false, r);
}
Action AttrGetschedpolicy(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrPolicy, false, r);
}
Action AttrSetguardsize(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrGuard, true, r);
}
Action AttrGetguardsize(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrGuard, true, r);
}
Action AttrSetsolosched(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrSolo, false, r);
}
Action AttrGetsolosched(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrSolo, false, r);
}
Action AttrSetaffinity(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrAffinity, true, r);
}
Action AttrGetaffinity(const uint64_t* a, uint64_t* r) { // an attribute without a CPU set reads as all
	const uint64_t h = AttrAt(a[0]);
	const uint64_t m = h != 0 ? Read64(h + kAttrAffinity) : 0;
	*r = h != 0 && Write64(a[1], m != 0 ? m : ~0ull) ? kOk : kErrInval;
	return Action::Return;
}
Action AttrSetschedparam(const uint64_t* a, uint64_t* r) { // (attr*, const SceKernelSchedParam*)
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && a[1] != 0 && Write32(h + kAttrPrio, Read32(a[1])) ? kOk : kErrInval;
	return Action::Return;
}
Action AttrGetschedparam(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrPrio, false, r);
}
Action AttrSetstackaddr(const uint64_t* a, uint64_t* r) {
	return AttrSetField(a, kAttrStackAddr, true, r);
}
Action AttrGetstackaddr(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrStackAddr, true, r);
}
Action AttrSetstack(const uint64_t* a, uint64_t* r) { // (attr*, void* addr, size_t size)
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && a[1] != 0 && a[2] != 0 && Write64(h + kAttrStackAddr, a[1]) &&
	             Write64(h + kAttrStackSize, a[2])
	         ? kOk
	         : kErrInval;
	return Action::Return;
}
Action AttrGetstack(const uint64_t* a, uint64_t* r) { // (attr*, void** addr, size_t* size)
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && Write64(a[1], Read64(h + kAttrStackAddr)) && Write64(a[2], Read64(h + kAttrStackSize))
	         ? kOk
	         : kErrInval;
	return Action::Return;
}
Action AttrSetstacksize(const uint64_t* a, uint64_t* r) {
	const uint64_t h = AttrAt(a[0]);
	*r = h != 0 && a[1] != 0 && Write64(h + kAttrStackSize, a[1]) ? kOk : kErrInval;
	return Action::Return;
}
Action AttrGetstacksize(const uint64_t* a, uint64_t* r) {
	return AttrGetField(a, kAttrStackSize, true, r);
}

// A static TLS block plus TCB for a new thread, initialized from the main program's TLS image
// (variant II, like CreateThreadTls).
uint64_t NewTls(uint64_t* tcb_out) {
	const uint64_t image = g_ctx.tls_size;
	const uint64_t size  = Align(image + 0x100, 0x1000);
	const uint64_t base  = g_next_stack;
	g_next_stack += size;
	kyty_cpu_map(base, size, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE);
	const uint64_t tcb   = base + ((size - 0x100) & ~0xfull);
	const uint64_t block = tcb - image;
	if (g_ctx.tls_init_size != 0) {
		std::vector<uint8_t> init(g_ctx.tls_init_size);
		kyty_cpu_read(g_ctx.tls_image, init.data(), init.size());
		kyty_cpu_write(block, init.data(), init.size());
	}
	Write64(tcb, tcb);
	*tcb_out = tcb;
	return block;
}

// scePthreadCreate(ScePthread* out, const attr*, entry, arg, name)
Action PthreadCreateImpl(uint64_t out, uint64_t attr, uint64_t entry, uint64_t arg, uint64_t name,
                         uint64_t* r) {
	Thread t;
	uint64_t stack = kStackSize, user_stack = 0;
	if (const uint64_t h = AttrAt(attr); h != 0) {
		// A stack the program allocated itself is used as it is. Otherwise the thread gets at
		// least kStackSize: games size stacks for native code, and ours runs deeper.
		user_stack = Read64(h + kAttrStackAddr);
		stack      = user_stack != 0 ? Read64(h + kAttrStackSize)
		                             : Align(std::max(Read64(h + kAttrStackSize), kStackSize), 0x10000);
		t.guard_size = Read64(h + kAttrGuard);
		t.affinity   = Read64(h + kAttrAffinity);
		t.detached   = Read32(h + kAttrDetach);
		t.policy     = Read32(h + kAttrPolicy);
		t.prio       = Read32(h + kAttrPrio);
	}
	if (t.affinity == 0) {
		t.affinity = Cur().affinity;
	}
	t.handle = NewObject();
	if (t.handle == 0) {
		*r = kErrNomem;
		return Action::Return;
	}
	Write64(t.handle, t.handle);
	t.name = ReadString(name, 32);

	uint64_t stack_base = user_stack;
	if (stack_base == 0) {
		stack_base = g_next_stack;
		g_next_stack += stack + 0x10000; // guard gap
		kyty_cpu_map(stack_base, stack, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE);
		RecordStack(stack_base, stack);
	}
	t.stack_addr = stack_base;
	t.stack_size = stack;
	uint64_t tcb = 0;
	t.tls_block  = NewTls(&tcb);

	kyty_cpu_save(&t.ctx); // flags and mxcsr from the creating thread
	std::memset(t.ctx.gpr, 0, sizeof(t.ctx.gpr));
	std::memset(t.ctx.xmm, 0, sizeof(t.ctx.xmm));
	const uint64_t sp = ((stack_base + stack) & ~15ull) - 64 - 8; // rsp + 8 aligned, as after a call
	Write64(sp, g_ctx.thread_exit_stub);
	t.ctx.gpr[4]  = sp;  // rsp
	t.ctx.gpr[7]  = arg; // rdi
	t.ctx.ip      = entry;
	t.ctx.fs_base = tcb;

	Write64(out, t.handle);
	g_threads.push_back(t);
	*r = kOk;
	return Action::Return;
}
Action PthreadCreate(const uint64_t* a, uint64_t* r) {
	return PthreadCreateImpl(a[0], a[1], a[2], a[3], a[4], r);
}
Action PosixPthreadCreateName(const uint64_t* a, uint64_t* r) { // pthread_create_name_np
	return PthreadCreateImpl(a[0], a[1], a[2], a[3], a[4], r);
}
Action PosixPthreadCreate(const uint64_t* a, uint64_t* r) { // pthread_create(thread*, attr*, entry, arg)
	return PthreadCreateImpl(a[0], a[1], a[2], a[3], 0, r);
}
Thread* FindThread(uint64_t handle) {
	for (auto& t: g_threads) {
		if (t.handle == handle) {
			return &t;
		}
	}
	return nullptr;
}
Action PthreadJoin(const uint64_t* a, uint64_t* r) {
	Thread* t = FindThread(a[0]);
	if (t == nullptr) {
		*r = kErrSrch;
		return Action::Return;
	}
	if (!t->finished) {
		return Action::Block;
	}
	if (a[1] != 0) {
		Write64(a[1], t->retval);
	}
	*r = kOk;
	return Action::Return;
}
Action PthreadExit(const uint64_t* a, uint64_t* /*r*/) {
	ExitCurrentThread(a[0]); // runs the thread's destructors first, if it has any
	return Action::Jumped;   // the loader switches to another thread
}
Action PthreadSelf(const uint64_t* /*a*/, uint64_t* r) {
	*r = Cur().handle;
	return Action::Return;
}
Action PthreadGetthreadid(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_cur + 1;
	return Action::Return;
}
// scePthreadAttrGet(thread, attr*), pthread_attr_get_np: the thread's stack and scheduling.
Action PthreadAttrGet(const uint64_t* a, uint64_t* r) {
	const Thread* t = FindThread(a[0]);
	const uint64_t h = t != nullptr && a[1] != 0 ? ObjectAt(a[1]) : 0;
	if (h == 0) {
		*r = t == nullptr ? kErrSrch : kErrInval;
		return Action::Return;
	}
	Write64(h + kAttrStackSize, t->stack_size);
	Write64(h + kAttrStackAddr, t->stack_addr);
	Write64(h + kAttrGuard, t->guard_size);
	Write64(h + kAttrAffinity, t->affinity);
	Write32(h + kAttrDetach, t->detached);
	Write32(h + kAttrInherit, kInheritSched);
	Write32(h + kAttrPolicy, t->policy);
	Write32(h + kAttrPrio, t->prio);
	*r = kOk;
	return Action::Return;
}
// scePthreadCondSignalto(cond, thread): wakes that thread if it waits on the condition.
Action CondSignalto(const uint64_t* a, uint64_t* r) {
	const uint64_t c = ObjectAt(a[0]);
	Thread*        t = FindThread(a[1]);
	if (t != nullptr && c != 0 && t->cond == c) {
		t->cond_signaled = true;
	}
	*r = t != nullptr ? kOk : kErrSrch;
	return Action::Return;
}
Action PthreadEqual(const uint64_t* a, uint64_t* r) {
	*r = a[0] == a[1] ? 1 : 0;
	return Action::Return;
}
Action PthreadGetname(const uint64_t* a, uint64_t* r) { // (thread, char name[32])
	const Thread* t = FindThread(a[0]);
	if (t == nullptr || a[1] == 0) {
		*r = t == nullptr ? kErrSrch : kErrFault;
		return Action::Return;
	}
	char name[32] = {};
	std::strncpy(name, t->name.c_str(), sizeof(name) - 1);
	*r = kyty_cpu_write(a[1], name, std::strlen(name) + 1) == 0 ? kOk : kErrFault;
	return Action::Return;
}
Action PthreadRename(const uint64_t* a, uint64_t* r) { // (thread, const char* name)
	Thread* t = FindThread(a[0]);
	if (t != nullptr && a[1] != 0) {
		t->name = ReadString(a[1], 31);
	}
	*r = t != nullptr ? kOk : kErrSrch;
	return Action::Return;
}
Action PthreadGetprio(const uint64_t* a, uint64_t* r) { // (thread, int* prio)
	const Thread* t = FindThread(a[0]);
	*r = t == nullptr ? kErrSrch : Write32(a[1], t->prio) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadSetprio(const uint64_t* a, uint64_t* r) { // (thread, int prio)
	Thread* t = FindThread(a[0]);
	if (t != nullptr) {
		t->prio = static_cast<uint32_t>(a[1]);
	}
	*r = t != nullptr ? kOk : kErrSrch;
	return Action::Return;
}
Action PthreadGetschedparam(const uint64_t* a, uint64_t* r) { // (thread, int* policy, param*)
	const Thread* t = FindThread(a[0]);
	if (t == nullptr) {
		*r = kErrSrch;
		return Action::Return;
	}
	if (a[1] != 0) {
		Write32(a[1], t->policy);
	}
	*r = Write32(a[2], t->prio) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadSetschedparam(const uint64_t* a, uint64_t* r) { // (thread, int policy, const param*)
	Thread* t = FindThread(a[0]);
	if (t == nullptr || a[2] == 0) {
		*r = t == nullptr ? kErrSrch : kErrInval;
		return Action::Return;
	}
	t->policy = static_cast<uint32_t>(a[1]);
	t->prio   = Read32(a[2]);
	*r        = kOk;
	return Action::Return;
}
Action PthreadGetaffinity(const uint64_t* a, uint64_t* r) { // (thread, SceKernelCpumask*)
	const Thread* t = FindThread(a[0]);
	*r = t == nullptr ? kErrSrch : Write64(a[1], t->affinity != 0 ? t->affinity : kAllCores) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadSetaffinity(const uint64_t* a, uint64_t* r) { // (thread, mask)
	Thread* t = FindThread(a[0]);
	if (t != nullptr) {
		t->affinity = a[1];
	}
	*r = t != nullptr ? kOk : kErrSrch;
	return Action::Return;
}
// Cancellation is immediate here: a cancelled thread stops where it is, with PTHREAD_CANCELED.
Action PthreadCancel(const uint64_t* a, uint64_t* r) {
	Thread* t = FindThread(a[0]);
	if (t == nullptr) {
		*r = kErrSrch;
		return Action::Return;
	}
	if (t == &Cur()) {
		ExitCurrentThread(static_cast<uint64_t>(-1));
		return Action::Jumped;
	}
	t->finished = true;
	t->retval   = static_cast<uint64_t>(-1);
	*r          = kOk;
	return Action::Return;
}
Action PthreadSetcancelstate(const uint64_t* a, uint64_t* r) { // (state, int* old)
	if (a[1] != 0) {
		Write32(a[1], 0);
	}
	*r = kOk;
	return Action::Return;
}
Action Yield(const uint64_t* /*a*/, uint64_t* r) {
	*r = 0;
	return Action::Yield;
}
Action SleepUs(uint64_t us, uint64_t* r) {
	*r = 0;
	Cur().wake_ms = NowMs() + static_cast<double>(us) / 1000.0;
	return Action::Yield;
}
Action KernelUsleep(const uint64_t* a, uint64_t* r) {
	return SleepUs(a[0], r);
}
Action KernelSleep(const uint64_t* a, uint64_t* r) { // seconds
	return SleepUs(a[0] * 1000000, r);
}
Action Nanosleep(const uint64_t* a, uint64_t* r) { // (const timespec*, timespec* rem)
	return SleepUs(Read64(a[0]) * 1000000 + Read64(a[0] + 8) / 1000, r);
}
// __tls_get_addr({module, offset}). The program's variables are in the thread's static block;
// each module with its own PT_TLS gets a block per thread the first time the thread touches it,
// copied from the module's TLS image (RuntimeLinker::TlsGetAddr).
Action TlsGetAddr(const uint64_t* a, uint64_t* r) {
	const uint64_t module = Read64(a[0]);
	const uint64_t offset = Read64(a[0] + 8);
	Thread&        t      = Cur();
	if (module <= 1) {
		*r = t.tls_block + offset;
		return Action::Return;
	}
	auto it = t.module_tls.find(module);
	if (it == t.module_tls.end()) {
		ModuleView m;
		uint64_t   block = 0;
		if (g_ctx.find_module != nullptr && g_ctx.find_module(0, module, &m)) {
			const uint64_t align = std::max<uint64_t>(m.tls_align, 64);
			const uint64_t raw   = NewObject(m.tls_size + align);
			block                = raw == 0 ? 0 : Align(raw, align);
			if (block != 0 && m.tls_init_size != 0) {
				std::vector<uint8_t> init(m.tls_init_size);
				kyty_cpu_read(m.tls_image, init.data(), init.size());
				kyty_cpu_write(block, init.data(), init.size());
			}
		}
		it = t.module_tls.emplace(module, block).first;
	}
	*r = it->second + offset;
	return Action::Return;
}

// --- Semaphores and event flags (src/kernel/semaphore.cpp, eventFlag.cpp) ---

std::string HostPath(const std::string& guest); // with the file functions below

// Starts or continues a wait on `key`; true once the timeout (KernelUseconds*, may be 0) passed.
bool WaitTimedOut(uint64_t key, uint64_t timeout_ptr) {
	Thread& t = Cur();
	if (t.wait_key != key) {
		t.wait_key      = key;
		t.wait_deadline = timeout_ptr != 0 ? NowMs() + Read32(timeout_ptr) / 1000.0 : 0;
	}
	return t.wait_deadline != 0 && NowMs() >= t.wait_deadline;
}
// The same with the timeout as a value in milliseconds; a negative timeout never passes.
bool WaitTimedOutMs(uint64_t key, double timeout_ms) {
	Thread& t = Cur();
	if (t.wait_key != key) {
		t.wait_key      = key;
		t.wait_deadline = timeout_ms >= 0 ? NowMs() + timeout_ms : 0;
	}
	return t.wait_deadline != 0 && NowMs() >= t.wait_deadline;
}
void WaitDone() {
	Cur().wait_key = 0;
}
// Milliseconds from now until an absolute CLOCK_REALTIME timespec, at least 0.
double MsUntil(uint64_t abstime) {
	const double at = static_cast<double>(Read64(abstime)) * 1000.0 + static_cast<double>(Read64(abstime + 8)) / 1e6;
	return std::max(0.0, at - emscripten_date_now());
}

constexpr uint64_t kErrDeadlk = 0x8002000Bu;
constexpr uint64_t kErrAgain  = 0x80020023u;

// --- Read/write locks (src/kernel/pthread.cpp) ---
//
// Object: +0 the writer (thread index + 1), +8 the number of readers.
Action RwLock(const uint64_t* a, bool write, bool try_only, double timeout_ms, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	if (h == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const uint64_t writer = Read64(h), readers = Read64(h + 8);
	if (writer == g_cur + 1) {
		WaitDone();
		*r = kErrDeadlk;
		return Action::Return;
	}
	if (writer == 0 && (!write || readers == 0)) {
		if (write) {
			Write64(h, g_cur + 1);
		} else {
			Write64(h + 8, readers + 1);
		}
		WaitDone();
		*r = kOk;
		return Action::Return;
	}
	if (try_only) {
		*r = kErrBusy;
		return Action::Return;
	}
	if (WaitTimedOutMs(h, timeout_ms)) {
		WaitDone();
		*r = kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
Action RwRdlock(const uint64_t* a, uint64_t* r) {
	return RwLock(a, false, false, -1, r);
}
Action RwWrlock(const uint64_t* a, uint64_t* r) {
	return RwLock(a, true, false, -1, r);
}
Action RwTryrdlock(const uint64_t* a, uint64_t* r) {
	return RwLock(a, false, true, -1, r);
}
Action RwTrywrlock(const uint64_t* a, uint64_t* r) {
	return RwLock(a, true, true, -1, r);
}
Action RwTimedrdlock(const uint64_t* a, uint64_t* r) { // (rwlock*, KernelUseconds)
	return RwLock(a, false, false, static_cast<double>(static_cast<uint32_t>(a[1])) / 1000.0, r);
}
Action RwTimedwrlock(const uint64_t* a, uint64_t* r) {
	return RwLock(a, true, false, static_cast<double>(static_cast<uint32_t>(a[1])) / 1000.0, r);
}
Action RwUnlock(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	if (h == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	if (Read64(h) == g_cur + 1) {
		Write64(h, 0);
	} else if (const uint64_t readers = Read64(h + 8); readers != 0) {
		Write64(h + 8, readers - 1);
	}
	*r = kOk;
	return Action::Return;
}

// Semaphore object: +0 count, +8 max.
Action CreateSema(const uint64_t* a, uint64_t* r) { // (sem*, name, attr, init, max, opt)
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(h, static_cast<uint32_t>(a[3])) && Write64(h + 8, static_cast<uint32_t>(a[4])) &&
	             Write64(a[0], h)
	         ? kOk
	         : kErrNomem;
	return Action::Return;
}
Action WaitSema(const uint64_t* a, uint64_t* r) { // (sem, need, timeout*)
	const uint64_t h = a[0], need = static_cast<uint32_t>(a[1]);
	const uint64_t count = Read64(h);
	if (count >= need) {
		Write64(h, count - need);
		WaitDone();
		*r = kOk;
		return Action::Return;
	}
	if (WaitTimedOut(h, a[2])) {
		WaitDone();
		Write32(a[2], 0);
		*r = kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
Action PollSema(const uint64_t* a, uint64_t* r) {
	const uint64_t count = Read64(a[0]), need = static_cast<uint32_t>(a[1]);
	if (count >= need) {
		Write64(a[0], count - need);
		*r = kOk;
	} else {
		*r = kErrBusy;
	}
	return Action::Return;
}
Action SignalSema(const uint64_t* a, uint64_t* r) {
	const uint64_t max = Read64(a[0] + 8), count = Read64(a[0]) + static_cast<uint32_t>(a[1]);
	Write64(a[0], max != 0 && count > max ? max : count);
	*r = kOk;
	return Action::Return;
}
// POSIX semaphores keep a handle in the guest's sem_t.
Action SemInit(const uint64_t* a, uint64_t* r) { // (sem_t*, pshared, value)
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(h, static_cast<uint32_t>(a[2])) && Write64(a[0], h) ? 0 : static_cast<uint64_t>(-1);
	return Action::Return;
}
Action SemWait(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	if (Read64(h) == 0) {
		return Action::Block;
	}
	Write64(h, Read64(h) - 1);
	*r = 0;
	return Action::Return;
}
Action SemTrywait(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	if (Read64(h) == 0) {
		SetErrno(35); // EAGAIN
		*r = static_cast<uint64_t>(-1);
	} else {
		Write64(h, Read64(h) - 1);
		*r = 0;
	}
	return Action::Return;
}
Action SemPost(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	Write64(h, Read64(h) + 1);
	*r = 0;
	return Action::Return;
}
Action SemGetvalue(const uint64_t* a, uint64_t* r) {
	*r = Write32(a[1], static_cast<uint32_t>(Read64(ObjectAt(a[0])))) ? 0 : static_cast<uint64_t>(-1);
	return Action::Return;
}
// sem_timedwait(sem, const timespec* abstime), sem_reltimedwait_np(sem, usec): -1 with ETIMEDOUT.
Action SemWaitFor(uint64_t sem, double timeout_ms, uint64_t* r) {
	const uint64_t h = ObjectAt(sem);
	if (h == 0) {
		SetErrno(22);
		*r = static_cast<uint64_t>(-1);
		return Action::Return;
	}
	if (const uint64_t count = Read64(h); count != 0) {
		Write64(h, count - 1);
		WaitDone();
		*r = 0;
		return Action::Return;
	}
	if (WaitTimedOutMs(h, timeout_ms)) {
		WaitDone();
		SetErrno(60); // ETIMEDOUT
		*r = static_cast<uint64_t>(-1);
		return Action::Return;
	}
	return Action::Block;
}
Action SemTimedwait(const uint64_t* a, uint64_t* r) {
	return SemWaitFor(a[0], MsUntil(a[1]), r); // the deadline is fixed when the wait starts
}
Action SemReltimedwait(const uint64_t* a, uint64_t* r) {
	return SemWaitFor(a[0], static_cast<double>(static_cast<uint32_t>(a[1])) / 1000.0, r);
}
// scePthreadSem*: the same objects as sem_t, with SCE errors.
Action PthreadSemInit(const uint64_t* a, uint64_t* r) { // (sem*, flag, value, name)
	if (a[1] != 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(h, static_cast<uint32_t>(a[2])) && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action PthreadSemWaitFor(uint64_t sem, double timeout_ms, bool try_only, uint64_t* r) {
	const uint64_t h = ObjectAt(sem);
	if (h == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	if (const uint64_t count = Read64(h); count != 0) {
		Write64(h, count - 1);
		WaitDone();
		*r = kOk;
		return Action::Return;
	}
	if (try_only) {
		*r = kErrAgain;
		return Action::Return;
	}
	if (WaitTimedOutMs(h, timeout_ms)) {
		WaitDone();
		*r = kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
Action PthreadSemWait(const uint64_t* a, uint64_t* r) {
	return PthreadSemWaitFor(a[0], -1, false, r);
}
Action PthreadSemTrywait(const uint64_t* a, uint64_t* r) {
	return PthreadSemWaitFor(a[0], -1, true, r);
}
Action PthreadSemTimedwait(const uint64_t* a, uint64_t* r) { // (sem*, KernelUseconds)
	return PthreadSemWaitFor(a[0], static_cast<double>(static_cast<uint32_t>(a[1])) / 1000.0, false, r);
}
Action PthreadSemPost(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	*r = h != 0 && Write64(h, Read64(h) + 1) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadSemGetvalue(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	*r = h != 0 && Write32(a[1], static_cast<uint32_t>(Read64(h))) ? kOk : kErrInval;
	return Action::Return;
}
// sceKernelCancelSema(sem, count, int* waiters): sets the count. Waiters aren't woken with an
// error here; they see the new count.
Action CancelSema(const uint64_t* a, uint64_t* r) {
	if (a[0] == 0) {
		*r = kErrSrch;
		return Action::Return;
	}
	if (static_cast<int32_t>(a[1]) >= 0) {
		Write64(a[0], static_cast<uint32_t>(a[1]));
	}
	if (a[2] != 0) {
		Write32(a[2], 0);
	}
	*r = kOk;
	return Action::Return;
}

// --- Waiting on an address (src/kernel/syncOnAddress.cpp, UmtxOp in src/libs/libKernel.cpp) ---
//
// A thread waits while the 32- or 64-bit word at `addr` holds `expected`, until a wake for that
// address or the timeout. Returns 0, ETIMEDOUT or EINVAL as an SCE error.
Action SyncWait(uint64_t addr, uint64_t expected, bool wide, double timeout_ms, uint64_t* r) {
	Thread& t = Cur();
	if (addr == 0 || (addr & (wide ? 7u : 3u)) != 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const uint64_t value = wide ? Read64(addr) : Read32(addr);
	const uint64_t want  = wide ? expected : (expected & 0xffffffffu);
	if (t.sync_addr != addr) {
		if (value != want) {
			*r = kOk;
			return Action::Return;
		}
		t.sync_addr  = addr;
		t.sync_woken = false;
		WaitDone();
		WaitTimedOutMs(addr ^ 0x5359, timeout_ms);
		return Action::Block;
	}
	if (t.sync_woken || value != want) {
		t.sync_addr = 0;
		WaitDone();
		*r = kOk;
		return Action::Return;
	}
	if (WaitTimedOutMs(addr ^ 0x5359, timeout_ms)) {
		t.sync_addr = 0;
		WaitDone();
		*r = kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
double TimeoutUs(uint64_t ptr) { // const uint32_t* microseconds, or none
	return ptr != 0 ? static_cast<double>(Read32(ptr)) / 1000.0 : -1;
}
Action SyncOnAddressWait32(const uint64_t* a, uint64_t* r) { // (u32* addr, expected, u32* timeout)
	return SyncWait(a[0], a[1], false, TimeoutUs(a[2]), r);
}
Action SyncOnAddressWait64(const uint64_t* a, uint64_t* r) { // (u64* addr, expected, u32* timeout)
	return SyncWait(a[0], a[1], true, TimeoutUs(a[2]), r);
}
uint64_t SyncWake(uint64_t addr, int64_t count) {
	if (addr == 0 || (addr & 3u) != 0 || count < 0) {
		return kErrInval;
	}
	for (auto& t: g_threads) {
		if (count == 0) {
			break;
		}
		if (t.sync_addr == addr && !t.sync_woken && !t.finished) {
			t.sync_woken = true;
			count--;
		}
	}
	return kOk;
}
Action SyncOnAddressWake(const uint64_t* a, uint64_t* r) { // (addr, int count)
	*r = SyncWake(a[0], static_cast<int32_t>(a[1]));
	return Action::Return;
}
// _umtx_op(addr, op, value, uaddr, const timespec* timeout): the wait and wake operations.
Action UmtxOp(const uint64_t* a, uint64_t* r) {
	constexpr uint64_t kWait = 2, kWake = 3, kWaitUint = 11, kWaitUintPrivate = 15, kWakePrivate = 16;
	uint64_t v = kErrInval;
	Action   act = Action::Return;
	const uint64_t op = a[1] & 0xffffffffu;
	if (op == kWait || op == kWaitUint || op == kWaitUintPrivate) {
		double timeout_ms = -1;
		if (a[4] != 0) {
			const int64_t sec = static_cast<int64_t>(Read64(a[4])), nsec = static_cast<int64_t>(Read64(a[4] + 8));
			if (sec < 0 || nsec < 0 || nsec >= 1000000000) {
				SetErrno(22);
				*r = static_cast<uint64_t>(-1);
				return Action::Return;
			}
			timeout_ms = static_cast<double>(sec) * 1000.0 + static_cast<double>(nsec) / 1e6;
		}
		act = SyncWait(a[0], a[2], op == kWait, timeout_ms, &v);
		if (act != Action::Return) {
			return act;
		}
	} else if (op == kWake || op == kWakePrivate) {
		v = SyncWake(a[0], static_cast<int64_t>(std::min<uint64_t>(a[2], INT32_MAX)));
	}
	if (v != kOk) {
		SetErrno(static_cast<int>(v & 0xffu));
		*r = static_cast<uint64_t>(-1);
	} else {
		*r = 0;
	}
	return act;
}

// Event flag object: +0 bit pattern.
constexpr uint32_t kEfWaitAnd = 0x01, kEfClearAll = 0x10, kEfClearPat = 0x20;
bool EfMatch(uint64_t pattern, uint64_t bits, uint64_t mode) {
	return (mode & kEfWaitAnd) != 0 ? (pattern & bits) == bits : (pattern & bits) != 0;
}
void EfConsume(uint64_t h, uint64_t bits, uint64_t mode) {
	const uint64_t p = Read64(h);
	if ((mode & kEfClearAll) != 0) {
		Write64(h, 0);
	} else if ((mode & kEfClearPat) != 0) {
		Write64(h, p & ~bits);
	}
}
Action CreateEventFlag(const uint64_t* a, uint64_t* r) { // (ef*, name, attr, init, param)
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(h, a[3]) && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action WaitEventFlag(const uint64_t* a, uint64_t* r) { // (ef, bits, mode, result*, timeout*)
	const uint64_t h = a[0], p = Read64(h);
	if (EfMatch(p, a[1], a[2])) {
		if (a[3] != 0) {
			Write64(a[3], p);
		}
		EfConsume(h, a[1], a[2]);
		WaitDone();
		*r = kOk;
		return Action::Return;
	}
	if (WaitTimedOut(h, a[4])) {
		WaitDone();
		if (a[3] != 0) {
			Write64(a[3], p);
		}
		Write32(a[4], 0);
		*r = kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
Action PollEventFlag(const uint64_t* a, uint64_t* r) { // (ef, bits, mode, result*)
	const uint64_t h = a[0], p = Read64(h);
	if (a[3] != 0) {
		Write64(a[3], p);
	}
	if (!EfMatch(p, a[1], a[2])) {
		*r = kErrBusy;
		return Action::Return;
	}
	EfConsume(h, a[1], a[2]);
	*r = kOk;
	return Action::Return;
}
Action SetEventFlag(const uint64_t* a, uint64_t* r) {
	Write64(a[0], Read64(a[0]) | a[1]);
	*r = kOk;
	return Action::Return;
}
Action ClearEventFlag(const uint64_t* a, uint64_t* r) {
	Write64(a[0], Read64(a[0]) & a[1]);
	*r = kOk;
	return Action::Return;
}
Action CancelEventFlag(const uint64_t* a, uint64_t* r) { // (ef, set_pattern, int* waiters)
	Write64(a[0], a[1]);
	if (a[2] != 0) {
		Write32(a[2], 0);
	}
	*r = kOk;
	return Action::Return;
}

// --- Modules (KernelLoadStartModule in src/libs/libKernel.cpp) ---

constexpr uint64_t kCallInitReturnHandle = kCode + 0x20;
constexpr uint64_t kCallThenReturn       = kCode + 0x40; // r8(rdi, rsi, rdx, rcx), then return r9
// Pops the six argument registers, r11 (CallGuestThenRetry's cookie) and a pad, then returns to
// the import stub the frame names, which runs the call again.
constexpr uint64_t kCallThenRetry        = kCode + 0x60;

// Where a module's file is: a relative path is taken from the game folder.
std::string ModuleHostPath(const std::string& guest) {
	return HostPath(!guest.empty() && guest[0] != '/' ? "/app0/" + guest : guest);
}

// The loader reads a module from the browser's file system, but most game files stay in the
// picked folder (AddLazyFile). For such a module JavaScript first reads the whole file
// (PendingRead), CompleteRead puts it in the file system, and the call runs again. False when the
// file is already there or isn't a game file.
bool FetchFirst(const std::string& host_path) {
	uint64_t        size = 0;
	std::error_code ec;
	if (!LazyFileSize(host_path, &size) || g_fetch_failed.count(host_path) != 0 ||
	    std::filesystem::exists(host_path, ec)) {
		return false;
	}
	g_pending        = {};
	g_pending.active = true;
	g_pending.fetch  = host_path;
	g_pending.length = size;
	return true;
}

// sceKernelLoadStartModule(path, args, argp, flags, opt, int* res): loads and links the module
// through the loader, then runs its initializer through a trampoline that stores the result in
// *res and returns the module handle.
Action LoadStartModule(const uint64_t* a, uint64_t* r) {
	const std::string guest = ReadString(a[0]);
	const std::string path  = ModuleHostPath(guest);
	NoteCall(guest);
	if (FetchFirst(path)) {
		return Action::Wait;
	}
	uint64_t init = 0, handle = 0;
	const uint64_t err = g_ctx.load_module != nullptr ? g_ctx.load_module(path, &init, &handle) : kErrNoent;
	if (err != 0 || init == 0) {
		if (a[5] != 0) {
			Write32(a[5], static_cast<uint32_t>(err));
		}
		*r = err != 0 ? err : handle;
		return Action::Return;
	}
	// rdi = args, rsi = argp, rdx = 0 for init(args, argp, nullptr); rcx = handle, r8 = init;
	// r9 still holds res.
	kyty_cpu_set_args(a[1], a[2], 0);
	kyty_cpu_set_reg(1, handle);
	kyty_cpu_set_reg(8, init);
	kyty_cpu_set_ip(kCallInitReturnHandle);
	return Action::Jumped;
}

// sceKernelGetModuleInfoForUnwind(addr, flags, info): the module's name, eh_frame_hdr, eh_frame
// and loaded range, which libc's unwinder needs to throw C++ exceptions (KernelGetModuleInfoForUnwind
// in src/libs/libKernel.cpp).
// Reads a pointer in one of the encodings eh_frame_hdr uses (DecodeEhFramePointer).
bool ReadEhPointer(uint64_t at, uint8_t enc, uint64_t* out) {
	uint64_t v = 0;
	switch (enc & 0x0f) {
		case 0x00:
		case 0x04:
		case 0x0c: v = Read64(at); break;
		case 0x03: v = Read32(at); break;
		case 0x0b: v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Read32(at)))); break;
		default: return false;
	}
	switch (enc & 0x70) {
		case 0x00: break;
		case 0x10: v += at; break; // pc-relative
		default: return false;
	}
	*out = v;
	return true;
}
Action GetModuleInfoForUnwind(const uint64_t* a, uint64_t* r) {
	const uint64_t info = a[2];
	if (a[1] >= 3) {
		*r = kErrInval;
		return Action::Return;
	}
	if (info == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (Read64(info) < 304) {
		*r = kErrInval;
		return Action::Return;
	}
	uint8_t    out[304] = {};
	uint64_t*  q        = reinterpret_cast<uint64_t*>(out + 264); // eh_frame_hdr, eh_frame, size, seg0
	const auto set_name = [&](const std::string& n) { std::memcpy(out + 8, n.c_str(), std::min<size_t>(n.size(), 255)); };
	const uint64_t size = 304;
	std::memcpy(out, &size, 8);
	ModuleView m;
	if (g_ctx.find_module == nullptr || !g_ctx.find_module(a[0], 0, &m)) {
		if (a[0] >= 0x800000000ull) {
			*r = kErrSrch;
			return Action::Return;
		}
		// Below the modules (trap stubs and trampolines): a boundary with no unwind tables, as
		// KytyPS5 reports for host return addresses.
		set_name("KytyHostBoundary");
		q[3] = a[0] & ~0xfffffull;
		q[4] = 0x100000;
	} else {
		set_name(m.name);
		q[0] = m.eh_frame_hdr;
		if (m.eh_frame_hdr != 0 && m.eh_frame_hdr_size >= 8) {
			uint8_t head[4] = {};
			kyty_cpu_read(m.eh_frame_hdr, head, 4);
			uint64_t eh_frame = 0;
			if (head[0] == 1 && ReadEhPointer(m.eh_frame_hdr + 4, head[1], &eh_frame)) {
				q[1] = eh_frame;
				// eh_frame runs to the end of its segment (no section headers in a SELF).
				for (const auto& seg: m.segments) {
					if (eh_frame >= seg.addr && eh_frame < seg.addr + seg.size) {
						q[2] = eh_frame < m.eh_frame_hdr && m.eh_frame_hdr < seg.addr + seg.size
						           ? m.eh_frame_hdr - eh_frame
						           : seg.addr + seg.size - eh_frame;
					}
				}
			}
		}
		q[3] = m.start;
		q[4] = m.end - m.start;
	}
	*r = kyty_cpu_write(info, out, sizeof(out)) == 0 ? kOk : kErrFault;
	return Action::Return;
}

// sceKernelGetModuleInfoFromAddr(addr, n, ModuleInfo*): the handle of the module holding addr,
// at offset 264 (KernelGetModuleInfoFromAddr).
Action GetModuleInfoFromAddr(const uint64_t* a, uint64_t* r) {
	ModuleView m;
	const bool found = g_ctx.find_module != nullptr && g_ctx.find_module(a[0], 0, &m);
	if (a[2] != 0) {
		Write32(a[2] + 264, found ? static_cast<uint32_t>(m.handle) : 0);
	}
	*r = found ? kOk : static_cast<uint64_t>(-1);
	return Action::Return;
}

// sceKernelGetModuleInfo(handle, SceKernelModuleInfo*): size 0x160, name[256], 4 segments of
// {addr, u32 size, s32 prot}, segment count, fingerprint[20].
Action GetModuleInfo(const uint64_t* a, uint64_t* r) {
	ModuleView m;
	if (a[1] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (g_ctx.find_module == nullptr || !g_ctx.find_module(0, static_cast<uint32_t>(a[0]), &m)) {
		*r = kErrSrch;
		return Action::Return;
	}
	uint8_t out[0x160] = {};
	const uint64_t size = sizeof(out);
	std::memcpy(out, &size, 8);
	std::memcpy(out + 8, m.name.c_str(), std::min<size_t>(m.name.size(), 255));
	uint32_t n = 0;
	for (const auto& seg: m.segments) {
		if (n == 4) break;
		const uint64_t addr = seg.addr & ~0x3fffull;
		const uint32_t len  = static_cast<uint32_t>(Align(seg.addr + seg.size, kPage16k) - addr);
		const int32_t  prot = seg.prot;
		std::memcpy(out + 264 + n * 16, &addr, 8);
		std::memcpy(out + 264 + n * 16 + 8, &len, 4);
		std::memcpy(out + 264 + n * 16 + 12, &prot, 4);
		n++;
	}
	std::memcpy(out + 328, &n, 4);
	*r = kyty_cpu_write(a[1], out, sizeof(out)) == 0 ? kOk : kErrFault;
	return Action::Return;
}

// sceKernelGetModuleList(int* handles, size_t max, size_t* count)
Action GetModuleList(const uint64_t* a, uint64_t* r) {
	const uint64_t n = g_ctx.module_count != nullptr ? g_ctx.module_count() : 0;
	if (a[0] == 0 || a[2] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	for (uint64_t i = 0; i < n && i < a[1]; i++) {
		Write32(a[0] + i * 4, static_cast<uint32_t>(i + 1));
	}
	Write64(a[2], std::min(n, a[1]));
	*r = n > a[1] ? kErrNomem : kOk;
	return Action::Return;
}

// sceKernelDlsym(handle, symbol, void** addr) (KernelDlsym)
Action Dlsym(const uint64_t* a, uint64_t* r) {
	const std::string name = ReadString(a[1]);
	NoteCall(name);
	const uint64_t addr = g_ctx.dlsym != nullptr ? g_ctx.dlsym(static_cast<uint32_t>(a[0]), name) : 0;
	if (a[2] != 0) {
		Write64(a[2], addr);
	}
	*r = addr != 0 ? kOk : kErrSrch;
	return Action::Return;
}

// --- Event queues (src/kernel/eventQueue.cpp) ---

constexpr int16_t kEvfiltTimer    = -7;
constexpr int16_t kEvfiltUser     = -11;
constexpr int16_t kEvfiltVideoOut = -13;
constexpr int16_t kEvfiltHrTimer  = -15;
constexpr int16_t kEvfiltAmpr     = -25;

// KernelEvent flags.
constexpr uint16_t kEvAdd     = 0x01;
constexpr uint16_t kEvOneshot = 0x10; // gone once delivered
constexpr uint16_t kEvClear   = 0x20; // triggered until delivered; a user event without it, until deleted

struct QueuedEvent {
	uint64_t ident  = 0;
	int16_t  filter = 0;
	uint16_t flags  = 0;
	uint32_t fflags = 0; // video-out and graphics events count their triggers here
	uint64_t data   = 0;
	uint64_t udata  = 0;
	bool     triggered = false;
	// Timers: when it next fires, and the period (0 for a one-shot HR timer).
	double deadline_ms = 0, interval_ms = 0;
	// AMPR and graphics events fired again before the guest took the last one, oldest first.
	struct Pending {
		uint64_t data   = 0;
		uint32_t fflags = 0;
	};
	std::deque<Pending> pending;
};
std::map<uint64_t, std::vector<QueuedEvent>> g_equeues; // handle -> events

// Video-out event data, as MakeVideoOutEventData builds it from the data before: the low bits of
// the time stamp counter, a 4-bit counter that stops at 15, and the payload.
uint64_t VideoOutEventData(uint64_t old_data, uint64_t payload) {
	uint64_t counter = (old_data >> 12u) & 0xfu;
	if (counter != 0xfu) {
		counter++;
	}
	return (NowNs() & 0xfffu) | (counter << 12u) | ((payload & 0x0000ffffffffffffull) << 16u);
}

// Timer events whose time has come (KernelEqueuePrivate::TriggerExpiredTimers). A periodic timer
// counts its expirations in data.
void TriggerTimers() {
	const double now = NowMs();
	for (auto& [h, events]: g_equeues) {
		for (auto& e: events) {
			if (e.deadline_ms == 0 || now < e.deadline_ms) {
				continue;
			}
			if (e.interval_ms > 0) {
				const auto n = static_cast<uint64_t>((now - e.deadline_ms) / e.interval_ms) + 1;
				e.data += n;
				e.deadline_ms += static_cast<double>(n) * e.interval_ms;
			} else {
				e.deadline_ms = 0;
			}
			e.triggered = true;
		}
	}
}

Action CreateEqueue(const uint64_t* a, uint64_t* r) { // (eq*, name)
	if (a[0] == 0 || a[1] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const uint64_t h = NewObject(16);
	g_equeues[h];
	*r = h != 0 && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action DeleteEqueue(const uint64_t* a, uint64_t* r) {
	*r = g_equeues.erase(a[0]) != 0 ? kOk : kErrBadf;
	return Action::Return;
}
QueuedEvent* FindEvent(uint64_t eq, int16_t filter, uint64_t ident) {
	if (auto it = g_equeues.find(eq); it != g_equeues.end()) {
		for (auto& e: it->second) {
			if (e.filter == filter && e.ident == ident) {
				return &e;
			}
		}
	}
	return nullptr;
}
// KernelEqueuePrivate::AddEvent: adding an event again changes its user data (and a timer's time).
uint64_t AddEvent(uint64_t eq, const QueuedEvent& event) {
	auto it = g_equeues.find(eq);
	if (it == g_equeues.end()) {
		return kErrBadf;
	}
	if (QueuedEvent* e = FindEvent(eq, event.filter, event.ident); e != nullptr) {
		TriggerTimers();
		e->deadline_ms = event.deadline_ms;
		e->interval_ms = event.interval_ms;
		e->udata       = event.udata;
	} else {
		it->second.push_back(event);
	}
	return kOk;
}
uint64_t DeleteEvent(uint64_t eq, int16_t filter, uint64_t ident) {
	auto it = g_equeues.find(eq);
	if (it == g_equeues.end()) {
		return kErrBadf;
	}
	return std::erase_if(it->second, [&](const QueuedEvent& e) { return e.filter == filter && e.ident == ident; }) != 0 ? kOk : kErrNoent;
}
Action AddUserEvent(const uint64_t* a, uint64_t* r) { // (eq, id)
	*r = AddEvent(a[0], {.ident = static_cast<uint32_t>(a[1]), .filter = kEvfiltUser, .flags = kEvAdd});
	return Action::Return;
}
Action AddUserEventEdge(const uint64_t* a, uint64_t* r) { // (eq, id)
	*r = AddEvent(a[0], {.ident = static_cast<uint32_t>(a[1]), .filter = kEvfiltUser, .flags = kEvAdd | kEvClear});
	return Action::Return;
}
Action TriggerUserEvent(const uint64_t* a, uint64_t* r) { // (eq, id, udata)
	QueuedEvent* e = FindEvent(a[0], kEvfiltUser, static_cast<uint32_t>(a[1]));
	if (e != nullptr) {
		e->triggered = true;
		e->data      = a[2];
		e->udata     = a[2];
	}
	*r = e != nullptr ? kOk : g_equeues.contains(a[0]) ? kErrNoent : kErrBadf;
	return Action::Return;
}
Action DeleteUserEvent(const uint64_t* a, uint64_t* r) { // (eq, id)
	*r = DeleteEvent(a[0], kEvfiltUser, static_cast<uint32_t>(a[1]));
	return Action::Return;
}
// sceKernelAddAmprEvent(eq, id, udata) and the System variant: Ampr command buffers fire them
// (WriteKernelEventQueue), with their data.
Action AddAmprEvent(const uint64_t* a, uint64_t* r) {
	AddEvent(a[0], {.ident = static_cast<uint32_t>(a[1]), .filter = kEvfiltAmpr, .flags = kEvAdd | kEvClear, .udata = a[2]});
	*r = kOk;
	return Action::Return;
}
Action DeleteAmprEvent(const uint64_t* a, uint64_t* r) { // (eq, id)
	DeleteEvent(a[0], kEvfiltAmpr, static_cast<uint32_t>(a[1]));
	*r = kOk;
	return Action::Return;
}
// sceKernelAddTimerEvent(eq, id, usec, udata): fires every `usec`.
// sceKernelAddHRTimerEvent(eq, id, const timespec*, udata): fires once.
Action AddTimer(uint64_t eq, uint64_t id, double ms, bool periodic, uint64_t udata, uint64_t* r) {
	*r = AddEvent(eq, {.ident       = id,
	                   .filter      = periodic ? kEvfiltTimer : kEvfiltHrTimer,
	                   .flags       = static_cast<uint16_t>(kEvAdd | (periodic ? kEvClear : kEvOneshot)),
	                   .udata       = udata,
	                   .deadline_ms = NowMs() + ms,
	                   .interval_ms = periodic ? std::max(ms, 0.001) : 0});
	return Action::Return;
}
Action AddTimerEvent(const uint64_t* a, uint64_t* r) {
	return AddTimer(a[0], static_cast<uint32_t>(a[1]), static_cast<double>(static_cast<uint32_t>(a[2])) / 1000.0,
	                true, a[3], r);
}
Action AddHrTimerEvent(const uint64_t* a, uint64_t* r) {
	if (a[2] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	const int64_t sec = static_cast<int64_t>(Read64(a[2])), nsec = static_cast<int64_t>(Read64(a[2] + 8));
	if (sec < 0 || nsec < 0 || nsec >= 1000000000) {
		*r = kErrInval;
		return Action::Return;
	}
	return AddTimer(a[0], static_cast<uint32_t>(a[1]),
	                static_cast<double>(sec) * 1000.0 + static_cast<double>(nsec) / 1e6, false, a[3], r);
}
Action DeleteTimerEvent(const uint64_t* a, uint64_t* r) {
	*r = DeleteEvent(a[0], kEvfiltTimer, static_cast<uint32_t>(a[1]));
	return Action::Return;
}
Action DeleteHrTimerEvent(const uint64_t* a, uint64_t* r) {
	*r = DeleteEvent(a[0], kEvfiltHrTimer, static_cast<uint32_t>(a[1]));
	return Action::Return;
}
// KernelEvent: ident at 0, filter (i16) at 8, flags (u16) at 10, fflags (u32) at 12, data at 16.
Action GetEventFflags(const uint64_t* a, uint64_t* r) {
	*r = a[0] != 0 ? Read32(a[0] + 12) : 0;
	return Action::Return;
}
Action GetEventError(const uint64_t* a, uint64_t* r) { // data, if EV_ERROR is set
	*r = a[0] != 0 && (Read32(a[0] + 8) >> 16 & 0x4000u) != 0 ? static_cast<uint32_t>(Read64(a[0] + 16)) : 0;
	return Action::Return;
}

// sceKernelWaitEqueue(eq, KernelEvent* out, int num, int* count, KernelUseconds* timeout)
Action WaitEqueue(const uint64_t* a, uint64_t* r) {
	VideoOutTick();
	TriggerTimers();
	const auto num = static_cast<int32_t>(a[2]);
	auto       it  = g_equeues.find(a[0]);
	if (it == g_equeues.end() || a[1] == 0 || num < 1) {
		WaitDone();
		*r = it == g_equeues.end() ? kErrBadf : a[1] == 0 ? kErrFault : kErrInval;
		return Action::Return;
	}
	auto&   events = it->second;
	int32_t n      = 0;
	// GetTriggeredEvents: an event that fired more than once is there more than once; a user event
	// added without the edge flag stays triggered, for the next wait to deliver again.
	for (size_t i = 0; i < events.size() && n < num; ++i) {
		QueuedEvent& e = events[i];
		while (e.triggered && n < num) {
			uint8_t ev[32] = {};
			std::memcpy(ev, &e.ident, 8);
			std::memcpy(ev + 8, &e.filter, 2);
			std::memcpy(ev + 10, &e.flags, 2);
			std::memcpy(ev + 12, &e.fflags, 4);
			std::memcpy(ev + 16, &e.data, 8);
			std::memcpy(ev + 24, &e.udata, 8);
			kyty_cpu_write(a[1] + 32ull * static_cast<uint32_t>(n++), ev, sizeof(ev));
			if ((e.flags & kEvOneshot) != 0) {
				events.erase(events.begin() + static_cast<ptrdiff_t>(i--));
				break;
			}
			if ((e.flags & kEvClear) == 0 && e.filter == kEvfiltUser) {
				break;
			}
			e.triggered = !e.pending.empty();
			e.fflags    = e.triggered ? e.pending.front().fflags : 0;
			e.data      = e.triggered ? e.pending.front().data : 0;
			if (e.triggered) {
				e.pending.pop_front();
			}
		}
	}
	if (n != 0 || WaitTimedOut(a[0] ^ 0x5157, a[4])) {
		WaitDone();
		Write32(a[3], static_cast<uint32_t>(n));
		*r = n != 0 ? kOk : kErrTimedout;
		return Action::Return;
	}
	return Action::Block;
}
Action GetEventData(const uint64_t* a, uint64_t* r) {
	*r = Read64(a[0] + 16);
	return Action::Return;
}
Action GetEventId(const uint64_t* a, uint64_t* r) {
	*r = Read64(a[0]);
	return Action::Return;
}
Action GetEventFilter(const uint64_t* a, uint64_t* r) {
	*r = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(Read32(a[0] + 8) & 0xffff)));
	return Action::Return;
}
Action GetEventUserData(const uint64_t* a, uint64_t* r) {
	*r = Read64(a[0] + 24);
	return Action::Return;
}

// --- AudioOut (src/libs/audio.cpp) ---
//
// A port keeps the format the game opened it with. Each output is converted to stereo float and
// queued for the page, which plays it with WebAudio (see TakeAudio). An output returns when its
// buffer is due, by the port's sample clock: KytyPS5 paces a port that has no audio device the
// same way, so the game makes sound at the speed the page plays it.

constexpr uint64_t kAudioErrInvalidPort     = 0x80260003u;
constexpr uint64_t kAudioErrInvalidPointer  = 0x80260004u;
constexpr uint64_t kAudioErrPortFull        = 0x80260005u;
constexpr uint64_t kAudioErrInvalidSize     = 0x80260006u;
constexpr uint64_t kAudioErrInvalidFormat   = 0x80260007u;
constexpr uint64_t kAudioErrInvalidFreq     = 0x80260008u;
constexpr uint64_t kAudioErrInvalidPortType = 0x8026000Au;
constexpr int      kAudioPortTypeVibration  = 10; // goes to the controller's haptics, not speakers
constexpr size_t   kAudioQueueMax           = 2 * 2 * 48000; // per port: 2 s of stereo at 48 kHz

struct AudioPort {
	bool     used     = false;
	int      type     = 0;
	uint32_t frames   = 0; // samples per channel in each output
	uint32_t freq     = 0;
	int      channels = 0;
	bool     is_float = false;
	int32_t  volume[8] {};
	uint64_t next_us = 0, remainder = 0; // KytyPS5's OutputClock
};
std::array<AudioPort, 32> g_audio;
// Per port: stereo samples, interleaved, not yet taken by the page, and their rate. Kept apart
// from the port so a buffer output just before sceAudioOutClose still plays.
std::array<std::vector<float>, 32> g_audio_queue;
std::array<uint32_t, 32>           g_audio_rate {};
AudioStats                         g_audio_stats;

AudioPort* AudioPortAt(uint64_t handle) {
	const auto h = static_cast<int32_t>(handle);
	return h >= 1 && h <= static_cast<int32_t>(g_audio.size()) && g_audio[h - 1].used ? &g_audio[h - 1]
	                                                                                   : nullptr;
}

// OutputClock::Advance: when this buffer starts playing, in microseconds since Reset.
uint64_t AdvanceAudioClock(AudioPort& p, uint64_t now) {
	if (p.next_us == 0 || (now > p.next_us && now - p.next_us > 100000)) {
		p.next_us   = now; // first output, or more than 100 ms late: drop the timing debt
		p.remainder = 0;
	}
	const uint64_t deadline = p.next_us;
	const uint64_t duration = 1000000ull * p.frames + p.remainder;
	p.next_us += duration / p.freq;
	p.remainder = duration % p.freq;
	return deadline;
}

// Converts one buffer to stereo float with the port's volumes and queues it.
void QueueAudio(AudioPort& p, uint64_t data) {
	if (data == 0 || p.type == kAudioPortTypeVibration) {
		return;
	}
	const size_t         samples = static_cast<size_t>(p.frames) * p.channels;
	std::vector<uint8_t> raw(samples * (p.is_float ? 4 : 2));
	if (kyty_cpu_read(data, raw.data(), raw.size()) != 0) {
		return;
	}
	float scale[8];
	for (int ch = 0; ch < p.channels; ch++) {
		scale[ch] = static_cast<float>(p.volume[ch]) / 32768.0f;
	}
	const size_t port  = static_cast<size_t>(&p - g_audio.data());
	auto&        queue = g_audio_queue[port];
	if (g_audio_rate[port] != p.freq) {
		queue.clear(); // a new port with another rate: the old samples went unplayed
		g_audio_rate[port] = p.freq;
	}
	const size_t base = queue.size();
	queue.resize(base + 2 * static_cast<size_t>(p.frames));
	float* out = queue.data() + base;
	for (uint32_t f = 0; f < p.frames; f++) {
		float s[8];
		for (int ch = 0; ch < p.channels; ch++) {
			const size_t i = static_cast<size_t>(f) * p.channels + ch;
			float        v = 0;
			if (p.is_float) {
				std::memcpy(&v, raw.data() + 4 * i, 4);
			} else {
				int16_t x = 0;
				std::memcpy(&x, raw.data() + 2 * i, 2);
				v = static_cast<float>(x) / 32768.0f;
			}
			s[ch] = v * scale[ch];
		}
		if (p.channels == 1) {
			out[2 * f] = out[2 * f + 1] = s[0];
		} else if (p.channels == 2) {
			out[2 * f]     = s[0];
			out[2 * f + 1] = s[1];
		} else {
			// 7.1 to stereo, LFE left out. Side and back speakers swap places between the STD and
			// non-STD layouts, but both pairs are left (4, 6) and right (5, 7).
			constexpr float k = 0.7071f;
			out[2 * f]        = s[0] + k * (s[2] + s[4] + s[6]);
			out[2 * f + 1]    = s[1] + k * (s[2] + s[5] + s[7]);
		}
	}
	if (queue.size() > kAudioQueueMax) { // the page isn't taking it: keep the newest 2 s
		queue.erase(queue.begin(), queue.begin() + static_cast<ptrdiff_t>(queue.size() - kAudioQueueMax));
	}
	g_audio_stats.frames += p.frames;
}

// Audio::AudioOutOutputs without a device: queue every buffer, then wait until the latest
// buffer's start time.
Action AudioOutputs(AudioPort* const* ports, const uint64_t* data, uint32_t num, uint64_t* r) {
	const uint64_t now      = NowNs() / 1000;
	uint64_t       deadline = 0;
	for (uint32_t i = 0; i < num; i++) {
		QueueAudio(*ports[i], data[i]);
		deadline = std::max(deadline, AdvanceAudioClock(*ports[i], now));
	}
	g_audio_stats.outputs++;
	*r = ports[0]->frames;
	if (deadline <= now) {
		return Action::Return;
	}
	Cur().wake_ms = g_start_ms + static_cast<double>(deadline) / 1000.0;
	return Action::Yield;
}

Action AudioOutOpen(const uint64_t* a, uint64_t* r) { // (user, type, index, len, freq, param)
	const auto type  = static_cast<int32_t>(a[1]);
	const auto len   = static_cast<uint32_t>(a[3]);
	const auto freq  = static_cast<uint32_t>(a[4]);
	const auto param = static_cast<uint32_t>(a[5]);
	// S16 mono, stereo, 8ch; float mono, stereo, 8ch; S16 8ch STD; float 8ch STD.
	static constexpr int kChannels[8] = {1, 2, 8, 1, 2, 8, 8, 8};
	const uint32_t       format       = param & 0xffu;
	if (!((type >= 0 && type <= 4) || type == kAudioPortTypeVibration || type == 126 || type == 127)) {
		*r = kAudioErrInvalidPortType;
	} else if (freq == 0) {
		*r = kAudioErrInvalidFreq;
	} else if (format >= 8) {
		*r = kAudioErrInvalidFormat;
	} else if (len == 0) {
		*r = kAudioErrInvalidSize;
	} else {
		*r = kAudioErrPortFull;
		for (size_t i = 0; i < g_audio.size(); i++) {
			if (g_audio[i].used) {
				continue;
			}
			AudioPort& p = g_audio[i];
			p            = {};
			p.used       = true;
			p.type       = type;
			p.frames     = len;
			p.freq       = freq;
			p.channels   = kChannels[format];
			p.is_float   = format == 3 || format == 4 || format == 5 || format == 7;
			for (auto& v: p.volume) {
				v = 32768;
			}
			*r = i + 1;
			break;
		}
	}
	return Action::Return;
}
Action AudioOutClose(const uint64_t* a, uint64_t* r) {
	AudioPort* p = AudioPortAt(a[0]);
	if (p != nullptr) {
		*p = {};
	}
	*r = p != nullptr ? kOk : kAudioErrInvalidPort;
	return Action::Return;
}
Action AudioOutOutput(const uint64_t* a, uint64_t* r) { // (handle, const void* data)
	AudioPort* p = AudioPortAt(a[0]);
	if (p == nullptr) {
		*r = kAudioErrInvalidPort;
		return Action::Return;
	}
	return AudioOutputs(&p, &a[1], 1, r);
}
Action AudioOutOutputs(const uint64_t* a, uint64_t* r) { // ({int handle; const void* ptr}*, num)
	const auto num = static_cast<uint32_t>(a[1]);
	if (a[0] == 0) {
		*r = kAudioErrInvalidPointer;
		return Action::Return;
	}
	if (num == 0 || num > g_audio.size()) {
		*r = kAudioErrInvalidSize;
		return Action::Return;
	}
	AudioPort* ports[32];
	uint64_t   data[32];
	for (uint32_t i = 0; i < num; i++) {
		ports[i] = AudioPortAt(Read32(a[0] + 16 * i));
		data[i]  = Read64(a[0] + 16 * i + 8);
		if (ports[i] == nullptr) {
			*r = kAudioErrInvalidPort;
			return Action::Return;
		}
	}
	return AudioOutputs(ports, data, num, r);
}
Action AudioOutSetVolume(const uint64_t* a, uint64_t* r) { // (handle, channel bits, const int* vol)
	AudioPort* p = AudioPortAt(a[0]);
	if (p == nullptr || a[2] == 0) {
		*r = p == nullptr ? kAudioErrInvalidPort : kAudioErrInvalidPointer;
		return Action::Return;
	}
	for (int ch = 0; ch < p->channels; ch++) {
		if ((a[1] >> ch) & 1u) {
			p->volume[ch] = static_cast<int32_t>(Read32(a[2] + 4 * ch));
		}
	}
	*r = kOk;
	return Action::Return;
}
Action AudioOutGetPortState(const uint64_t* a, uint64_t* r) { // (handle, SceAudioOutPortState*)
	const AudioPort* p = AudioPortAt(a[0]);
	if (p == nullptr) {
		*r = kAudioErrInvalidPort;
		return Action::Return;
	}
	// GetPortOutput for KytyPS5's default output (stereo speakers): personal ports only play on
	// headphones, the pad speaker reports a volume.
	uint16_t output = 1, channels = 2;
	int16_t  volume = -1;
	if (p->type == 3) {
		output = channels = 0;
	} else if (p->type == 4) {
		output = 4, channels = 1, volume = 127;
	} else if (p->type == kAudioPortTypeVibration) {
		output = 4;
	}
	uint8_t state[32] = {}; // output u16, channel u8, reserved, volume s16, reroute counter u16, flag u64
	std::memcpy(state, &output, 2);
	state[2] = static_cast<uint8_t>(std::min<int>(p->channels, channels));
	std::memcpy(state + 4, &volume, 2);
	*r = kyty_cpu_write(a[1], state, sizeof(state)) == 0 ? kOk : kAudioErrInvalidPointer;
	return Action::Return;
}
Action AudioOutGetSystemState(const uint64_t* a, uint64_t* r) { // (SceAudioOutSystemState*)
	uint8_t     state[32] = {};
	const float loudness  = -70.0f; // AUDIO_OUT_STATE_LOUDNESS_MIN
	std::memcpy(state, &loudness, 4);
	*r = a[0] != 0 && kyty_cpu_write(a[0], state, sizeof(state)) == 0 ? kOk : kAudioErrInvalidPointer;
	return Action::Return;
}

// --- GPU command processor front end (src/libs/agc.cpp submits, pm4Handlers.cpp) ---
//
// Command buffers the program submits are walked packet by packet, as CommandProcessor does.
// Draws and dispatches are recorded for the page's WebGPU renderer (TakeDraws); what the other
// packets do to memory is carried out here.

constexpr int16_t kEvfiltGraphics = -14;

uint64_t g_gpu_submits = 0, g_gpu_packets = 0, g_gpu_draws = 0, g_gpu_dispatches = 0;
uint64_t g_gpu_labels = 0, g_gpu_unknown = 0;

std::map<uint64_t, GpuWrite> g_gpu_writes; // by start

// --- What the GPU does to memory, in its order ---
//
// Command buffers are walked well before the browser GPU has made the draws in them. With one
// (SetGpuFenceDeferral), what else they do waits here for the draws before it:
//   - fences (RELEASE_MEM, EVENT_WRITE_EOP), occlusion query results and flips, until the page
//     reports the batch with those draws finished, with the shaders' results in guest memory
//     (CompleteDrawBatch);
//   - WRITE_DATA, DMA_DATA and COPY_DATA, until the page gets to them: they stand among the draws
//     as DrawRecords of kind 2, so that the draws on either side find the memory they should
//     (RunGpuMemoryOp).
// With nothing before it, everything happens at once.

// A WRITE_DATA, DMA_DATA or COPY_DATA into memory.
struct GpuMemoryOp {
	uint64_t             dst = 0, src = 0; // src: the memory to copy, if it isn't 0
	uint32_t             size = 0;
	std::vector<uint8_t> data;             // else what to write, over and over up to size
	bool                 clock = false;    // or the reference clock when it happens
	const char*          by    = "";       // for NoteGpuWrite
};

struct GpuEvent {
	enum Kind : uint8_t { kFence, kOcclusion, kFlip, kMemory };
	Kind     kind  = kFence;
	uint32_t batch = 0; // the batch of draws it waits for; 0: draws not taken yet
	// kFence: the label's address, value and kind (RELEASE_MEM's DATA_SEL, 0 for none), and the
	// interrupt. kOcclusion: address and value. kFlip: the port's generation and the argument.
	uint64_t addr = 0, data = 0;
	uint32_t data_sel   = 0;
	bool     interrupt  = false;
	uint32_t event_id   = 0, context_id = 0;
	int      port = 0, index = 0;
	bool     from_gpu = false;
	GpuMemoryOp memory;
};

std::vector<DrawRecord> g_draws;
bool                    g_defer_fences = false;
std::deque<GpuEvent>    g_gpu_events;             // oldest first
uint32_t                g_gpu_events_gone = 0;    // the number of the first one
uint32_t                g_draw_batch = 0, g_draw_batch_done = 0; // last batch taken, last finished
// The memory that operations changed for the draws after them (HoldGpuMemoryOp), as it was.
std::vector<std::pair<uint64_t, std::vector<uint8_t>>> g_held_memory;

constexpr uint32_t kOcclusionCounters = 16; // one per DB, 16 bytes apart (begin and end pairs)
uint64_t           g_occlusion_counter = 0; // what the next occlusion query report says

uint64_t ReferenceClock() { return NowNs() / 10; } // 100 MHz

uint32_t LabelSize(const GpuEvent& e) { return e.data_sel == 1 ? 4 : e.data_sel == 2 || e.data_sel == 3 ? 8 : 0; }

// Whether something before what comes now is still to happen.
bool GpuBehind() { return g_defer_fences && (!g_draws.empty() || !g_gpu_events.empty() || g_draw_batch_done != g_draw_batch); }

void QueueGpuEvent(GpuEvent e) {
	e.batch = g_draws.empty() ? g_draw_batch : 0;
	g_gpu_events.push_back(std::move(e));
}

// The bytes [offset, offset + size) of what a memory operation that copies nothing writes.
void GpuMemoryOpBytes(const GpuMemoryOp& op, uint64_t offset, uint8_t* out, uint32_t size) {
	if (op.clock) {
		const uint64_t now = ReferenceClock();
		std::memcpy(out, reinterpret_cast<const uint8_t*>(&now) + offset, size);
		return;
	}
	if (offset + size <= op.data.size()) {
		std::memcpy(out, op.data.data() + offset, size);
		return;
	}
	for (uint32_t i = 0; i < size; ++i) out[i] = op.data[(offset + i) % op.data.size()];
}

// Guest memory as the command processor finds it: with what the events before it (or the first
// `events` of them) are still to write. False when it isn't mapped.
bool GpuPeek(uint64_t addr, void* out, uint32_t size, size_t events = SIZE_MAX) {
	auto* bytes = static_cast<uint8_t*>(out);
	if (kyty_cpu_read(addr, bytes, size) != 0) return false;
	events = std::min(events, g_gpu_events.size());
	for (size_t i = 0; i < events; ++i) {
		const GpuEvent& e = g_gpu_events[i];
		const uint64_t  start = e.kind == GpuEvent::kMemory ? e.memory.dst : e.addr;
		const uint64_t  bytes_written = e.kind == GpuEvent::kFence ? LabelSize(e)
		                                : e.kind == GpuEvent::kOcclusion ? kOcclusionCounters * 16u
		                                : e.kind == GpuEvent::kMemory ? e.memory.size : 0;
		const uint64_t from = std::max(addr, start), to = std::min(addr + size, start + bytes_written);
		if (from >= to) continue;
		uint8_t* at = bytes + (from - addr);
		if (e.kind == GpuEvent::kMemory) {
			const auto n = static_cast<uint32_t>(to - from);
			if (e.memory.src != 0) GpuPeek(e.memory.src + (from - start), at, n, i);
			else GpuMemoryOpBytes(e.memory, from - start, at, n);
			continue;
		}
		const uint64_t value = e.kind == GpuEvent::kFence && e.data_sel == 3 ? ReferenceClock() : e.data;
		for (uint64_t a = from; a < to; ++a) {
			const uint64_t offset = (a - start) % 16u; // the end counters aren't written
			if (offset < 8) bytes[a - addr] = static_cast<uint8_t>(value >> (8u * offset));
		}
	}
	return true;
}

void WriteMemoryOp(const GpuMemoryOp& op) {
	constexpr uint32_t   kChunk = 1u << 20u;
	std::vector<uint8_t> bytes(op.src != 0 ? op.size : std::min(op.size, kChunk));
	if (op.src != 0) {
		if (kyty_cpu_read(op.src, bytes.data(), op.size) == 0) kyty_cpu_write(op.dst, bytes.data(), op.size);
		return;
	}
	for (uint32_t at = 0; at < op.size; at += kChunk) {
		const uint32_t n = std::min(kChunk, op.size - at);
		GpuMemoryOpBytes(op, at, bytes.data(), n);
		kyty_cpu_write(op.dst + at, bytes.data(), n);
	}
}

void RunMemoryOp(const GpuMemoryOp& op) {
	WriteMemoryOp(op);
	NoteGpuWrite(op.dst, op.size, op.by);
}

void GpuMemory(GpuMemoryOp op) {
	if (op.dst == 0 || op.size == 0) return;
	if (!GpuBehind()) {
		RunMemoryOp(op);
		return;
	}
	DrawRecord d;
	d.kind      = 2;
	d.memory_op = g_gpu_events_gone + static_cast<uint32_t>(g_gpu_events.size());
	d.memory_dst  = op.dst;
	d.memory_src  = op.src;
	d.memory_size = op.size;
	d.memory_zero = op.src == 0 && !op.clock && std::all_of(op.data.begin(), op.data.end(), [](uint8_t b) { return b == 0; });
	g_draws.push_back(d);
	QueueGpuEvent({.kind = GpuEvent::kMemory, .memory = std::move(op)});
}

// RenderContext::TriggerInterrupt: event `event_id` of every event queue that has it. Interrupts
// the program hasn't taken yet add up while their data is the same (InterruptEventTriggerFunc).
void TriggerGraphicsEvent(uint32_t event_id, uint32_t context_id) {
	const uint64_t data = (static_cast<uint64_t>(context_id) << 16u) | event_id;
	for (auto& [handle, events]: g_equeues) {
		QueuedEvent* e = FindEvent(handle, kEvfiltGraphics, event_id);
		if (e == nullptr) continue;
		if (!e->triggered) {
			e->triggered = true;
			e->fflags++;
			e->data = data;
		} else if (e->pending.empty() ? e->data == data : e->pending.back().data == data) {
			(e->pending.empty() ? e->fflags : e->pending.back().fflags)++;
		} else {
			e->pending.push_back({data, e->fflags + 1});
		}
	}
}

// Carries out an event whose turn has come.
void RunGpuEvent(const GpuEvent& e) {
	switch (e.kind) {
		case GpuEvent::kFence:
			g_gpu_labels++;
			if (const uint32_t size = LabelSize(e); size != 0) {
				const uint64_t value = e.data_sel == 3 ? ReferenceClock() : e.data;
				kyty_cpu_write(e.addr, &value, size);
				NoteGpuWrite(e.addr, size, "fences");
			}
			if (e.interrupt) TriggerGraphicsEvent(e.event_id, e.context_id);
			break;
		case GpuEvent::kOcclusion:
			for (uint32_t i = 0; i < kOcclusionCounters; ++i) Write64(e.addr + 16ull * i, e.data);
			NoteGpuWrite(e.addr, kOcclusionCounters * 16u, "occlusion queries");
			break;
		case GpuEvent::kFlip: VideoOutShowFlip(e.port, e.index, static_cast<int64_t>(e.data), e.addr, e.from_gpu); break;
		case GpuEvent::kMemory: RunMemoryOp(e.memory); break;
	}
}

// Carries out the oldest event.
void RunNextGpuEvent() {
	const GpuEvent e = std::move(g_gpu_events.front());
	g_gpu_events.pop_front();
	g_gpu_events_gone++;
	RunGpuEvent(e);
}

// Now, or once what comes before it has happened.
void GpuDo(GpuEvent e) {
	if (GpuBehind()) {
		QueueGpuEvent(std::move(e));
	} else {
		RunGpuEvent(e);
	}
}

// CommandProcessor::ReleaseMem. int_sel is QueuedInterrupt (kNone, kOnly, kAfterWriteConfirm,
// kDataAfterWriteConfirm, kSendIntCtx): the last has no label, and kOnly writes none on the
// graphics queue.
void GpuReleaseMem(uint32_t queue, uint32_t data_sel, uint32_t int_sel, uint64_t addr, uint64_t data, uint32_t context_id) {
	GpuEvent e {.kind = GpuEvent::kFence, .addr = addr, .data = data, .data_sel = data_sel};
	if (addr == 0 || int_sel == 4 || (int_sel == 1 && queue == 0)) e.data_sel = 0;
	e.interrupt  = int_sel != 0 && int_sel != 3;
	e.event_id   = queue == 0 ? 0 : 0x20 + queue - 1; // ComputeQueueBase
	e.context_id = context_id;
	GpuDo(std::move(e));
}

// CommandProcessor::DmaData. The selectors: an address, plain (0) or through the GPU's L2 cache (3),
// GDS (1), nowhere (2, for a prefetch), and for a source the packet's own 32-bit value (2).
void GpuDmaData(uint32_t dst_sel, uint64_t dst, uint32_t src_sel, uint64_t src, uint32_t size) {
	if (dst_sel != 0 && dst_sel != 3) return;
	GpuMemoryOp op {.dst = dst, .size = size};
	if (src_sel == 2) {
		op.data.resize(4);
		std::memcpy(op.data.data(), &src, op.data.size());
		op.by = "DMA_DATA fills";
	} else if (src != 0 && (src_sel == 0 || src_sel == 3)) {
		op.src = src;
		op.by  = "DMA_DATA copies";
	} else {
		return;
	}
	GpuMemory(std::move(op));
}

// Register state for draws (pm4Handlers.cpp CpOpSetShaderReg / CpOpSetContextReg and friends).
struct GpuRegisters {
	std::array<uint32_t, 0x400>  sh {};
	std::array<uint32_t, 0x400>  cx {};
	std::array<bool, 0x400>      cx_set {}; // context registers written so far
	std::array<uint32_t, 0x1000> uc {};
	uint64_t index_base = 0;
	uint32_t index_type = 0, instances = 1;
	uint32_t index_size = 0; // INDEX_BUFFER_SIZE, in indices
	// SET_BASE: where DRAW_INDIRECT and DISPATCH_INDIRECT offsets count from.
	uint64_t draw_base = 0, dispatch_base = 0;
	// After an indirect draw, NUM_INSTANCES is the last record's instance count, read when the
	// next draw needs it (CommandProcessor::NumInstances).
	uint64_t instances_addr = 0;
	bool     predicate_skip = false; // SET_PREDICATION: packets with the predicate bit are skipped
};
// One register file per queue, as KytyPS5 has a CommandProcessor per queue (GetProcessor).
std::map<uint32_t, GpuRegisters> g_queue_regs;
GpuRegisters*                    g_regs = &g_queue_regs[0];

constexpr uint32_t kRegSelectorMask = 0x70000000u;

void GpuSetRegs(uint32_t* file, uint32_t file_size, uint32_t offset, const uint32_t* values, uint32_t count,
                bool* written = nullptr) {
	for (uint32_t i = 0; i < count; ++i) {
		if (offset + i >= file_size) continue;
		file[offset + i] = values[i];
		if (written != nullptr) written[offset + i] = true;
	}
}

// SET_*_REG_INDIRECT: pairs of (offset, value) in memory.
void GpuSetRegsIndirect(uint32_t* file, uint32_t file_size, const uint32_t* b, bool* written = nullptr) {
	const uint64_t addr  = (b[0] & 0xfffffffcu) | (static_cast<uint64_t>(b[1]) << 32u);
	const uint32_t pairs = b[3] & 0x3fffu;
	if (addr == 0 || pairs == 0) return;
	std::vector<uint32_t> list(pairs * 2u);
	if (kyty_cpu_read(addr, list.data(), list.size() * 4ull) != 0) return;
	for (uint32_t i = 0; i < pairs; ++i) {
		const uint32_t offset = list[i * 2] & ~kRegSelectorMask;
		if (list[i * 2] == 0xffffffffu || offset >= file_size) continue;
		file[offset] = list[i * 2 + 1];
		if (written != nullptr) written[offset] = true;
	}
}

// A context register, or KytyPS5's HardwareContext default when the program hasn't set it.
uint32_t CxOr(uint32_t reg, uint32_t fallback) {
	return g_regs->cx_set[reg] ? g_regs->cx[reg] : fallback;
}

// The scissor rectangle a draw ends up with, as KytyPS5's calc_final_scissor (debug.cpp):
// screen, window and generic scissors, viewport 0's scissor when PA_SC_MODE_CNTL_0 enables it,
// then the clip rectangles PA_SC_CLIPRECT_RULE selects. {left, top, right, bottom}.
std::array<int32_t, 4> GpuFinalScissor() {
	namespace P = Libs::Graphics::Pm4;
	constexpr uint32_t kFull = (16384u << 16u) | 16384u;
	const auto xy = [](uint32_t v, uint32_t mask) {
		return std::array<int32_t, 2> {static_cast<int16_t>(static_cast<uint16_t>(v & mask)),
		                               static_cast<int16_t>(static_cast<uint16_t>((v >> 16u) & mask))};
	};
	const uint32_t offset = CxOr(P::PA_SC_WINDOW_OFFSET, 0);
	const auto     win    = xy(offset, 0xffffu);
	std::array<int32_t, 4> rect {0, 0, 16384, 16384};
	const auto intersect = [&](uint32_t tl_reg, uint32_t br_reg, uint32_t mask, bool has_offset_bit) {
		const uint32_t tl = CxOr(tl_reg, 0), br = CxOr(br_reg, kFull);
		const auto a = xy(tl, mask), b = xy(br, mask);
		std::array<int32_t, 4> r {a[0], a[1], b[0], b[1]};
		if (has_offset_bit && (tl >> 31u) == 0u) {
			r[0] += win[0], r[2] += win[0];
			r[1] += win[1], r[3] += win[1];
		}
		rect = {std::max(rect[0], r[0]), std::max(rect[1], r[1]), std::min(rect[2], r[2]), std::min(rect[3], r[3])};
	};
	intersect(P::PA_SC_SCREEN_SCISSOR_TL, P::PA_SC_SCREEN_SCISSOR_BR, 0xffffu, false);
	intersect(P::PA_SC_WINDOW_SCISSOR_TL, P::PA_SC_WINDOW_SCISSOR_BR, 0x7fffu, true);
	intersect(P::PA_SC_GENERIC_SCISSOR_TL, P::PA_SC_GENERIC_SCISSOR_BR, 0x7fffu, true);
	if ((CxOr(P::PA_SC_MODE_CNTL_0, 2u) & 2u) != 0) // VPORT_SCISSOR_ENABLE
		intersect(P::PA_SC_VPORT_SCISSOR_0_TL, P::PA_SC_VPORT_SCISSOR_0_BR, 0x7fffu, true);
	const uint32_t rule = CxOr(P::PA_SC_CLIPRECT_RULE, 0xffffu) & 0xffffu;
	if (rule == 0) {
		rect = {0, 0, 0, 0};
	} else if (rule != 0xffffu) {
		// The rule is a truth table over the four clip rectangles; KytyPS5 handles the ones that
		// mean "inside all of the rectangles in a set" (debug.cpp ScissorClipRuleToIntersectionMask).
		for (uint32_t set = 0; set < 16; ++set) {
			uint32_t table = 0;
			for (uint32_t combination = 0; combination < 16; ++combination)
				if ((combination & set) == set) table |= 1u << combination;
			if (table != rule) continue;
			for (uint32_t i = 0; i < 4; ++i)
				if ((set & (1u << i)) != 0)
					intersect(P::PA_SC_CLIPRECT_0_TL + i * 2u, P::PA_SC_CLIPRECT_0_TL + i * 2u + 1u, 0x7fffu, true);
			break;
		}
	}
	return rect;
}

uint32_t GpuNumInstances() {
	if (g_regs->instances_addr != 0) {
		uint32_t n = 1;
		if (GpuPeek(g_regs->instances_addr, &n, 4)) g_regs->instances = n;
		g_regs->instances_addr = 0;
	}
	return std::max<uint32_t>(g_regs->instances, 1);
}

// Program address -> ShaderBinaryType, for telling primitive shaders' front halves from whole ones.
std::unordered_map<uint64_t, uint8_t> g_shader_programs;

DrawRecord* GpuRecordDraw(uint32_t vertex_count, uint64_t index_addr, uint32_t instance_count = 0) {
	namespace P = Libs::Graphics::Pm4;
	if (g_draws.size() >= 4096) return nullptr;
	const auto& sh = g_regs->sh;
	const auto& cx = g_regs->cx;
	DrawRecord d;
	// PS5 runs vertex shaders as NGG primitive shaders: the GS stage's program and user data.
	const auto pgm = [&](uint32_t lo, uint32_t hi) {
		return (static_cast<uint64_t>(sh[lo]) << 8u) | (static_cast<uint64_t>(sh[hi] & 0xffu) << 40u);
	};
	d.vs_addr = pgm(P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES);
	if (d.vs_addr == 0) d.vs_addr = pgm(P::SPI_SHADER_PGM_LO_GS, P::SPI_SHADER_PGM_HI_GS);
	d.ps_addr = pgm(P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS);
	std::copy_n(&sh[P::SPI_SHADER_USER_DATA_GS_0], 32, d.vs_user_data);
	std::copy_n(&sh[P::SPI_SHADER_USER_DATA_PS_0], 32, d.ps_user_data);
	d.vertex_count   = vertex_count;
	d.instance_count = instance_count != 0 ? instance_count : GpuNumInstances();
	d.index_addr     = index_addr;
	d.index_type     = g_regs->index_type & 3u;
	d.prim_type      = g_regs->uc[P::VGT_PRIMITIVE_TYPE] & 0x3fu;
	d.ps_in_control  = cx[P::SPI_PS_IN_CONTROL];
	d.ps_input_ena   = cx[P::SPI_PS_INPUT_ENA];
	d.ps_input_addr  = cx[P::SPI_PS_INPUT_ADDR];
	std::copy_n(&cx[P::SPI_PS_INPUT_CNTL_0], 32, d.ps_input_cntl);
	d.rt_base    = (static_cast<uint64_t>(cx[P::CB_COLOR0_BASE]) << 8u) |
	               (static_cast<uint64_t>(cx[P::CB_COLOR0_BASE_EXT] & 0xffu) << 40u);
	d.rt_width   = ((cx[P::CB_COLOR0_ATTRIB2] >> 14u) & 0x3fffu) + 1u;
	d.rt_height  = (cx[P::CB_COLOR0_ATTRIB2] & 0x3fffu) + 1u;
	d.rt_info    = cx[P::CB_COLOR0_INFO];
	d.rt_attrib3 = cx[P::CB_COLOR0_ATTRIB3];
	for (int i = 0; i < 6; ++i) std::memcpy(&d.viewport[i], &cx[P::PA_CL_VPORT_XSCALE + i], 4);
	d.blend0 = cx[P::CB_BLEND0_CONTROL];
	for (int i = 0; i < 4; ++i) std::memcpy(&d.blend_const[i], &cx[P::CB_BLEND_RED + i], 4);
	d.target_mask    = cx[P::CB_TARGET_MASK] & 0xfu;
	d.color_control  = cx[P::CB_COLOR_CONTROL];
	d.mode_cntl      = cx[P::PA_SU_SC_MODE_CNTL];
	d.depth_control  = cx[P::DB_DEPTH_CONTROL];
	d.render_control = cx[P::DB_RENDER_CONTROL];
	d.z_info         = cx[P::DB_Z_INFO];
	d.z_read_base    = (static_cast<uint64_t>(cx[P::DB_Z_READ_BASE]) << 8u) |
	                   (static_cast<uint64_t>(cx[P::DB_Z_READ_BASE_HI] & 0xffu) << 40u);
	d.z_write_base   = (static_cast<uint64_t>(cx[P::DB_Z_WRITE_BASE]) << 8u) |
	                   (static_cast<uint64_t>(cx[P::DB_Z_WRITE_BASE_HI] & 0xffu) << 40u);
	d.depth_width    = (cx[P::DB_DEPTH_SIZE_XY] & 0x3fffu) + 1u;
	d.depth_height   = ((cx[P::DB_DEPTH_SIZE_XY] >> 16u) & 0x3fffu) + 1u;
	std::memcpy(&d.depth_clear, &cx[P::DB_DEPTH_CLEAR], 4);
	// All eight colour targets: BASE/INFO repeat every 15 registers, BASE_EXT/ATTRIB2/ATTRIB3
	// every one (pm4Handlers.cpp).
	for (uint32_t i = 0; i < 8; ++i) {
		d.mrt_base[i]    = (static_cast<uint64_t>(cx[P::CB_COLOR0_BASE + i * 15u]) << 8u) |
		                   (static_cast<uint64_t>(cx[P::CB_COLOR0_BASE_EXT + i] & 0xffu) << 40u);
		d.mrt_info[i]    = cx[P::CB_COLOR0_INFO + i * 15u];
		d.mrt_width[i]   = ((cx[P::CB_COLOR0_ATTRIB2 + i] >> 14u) & 0x3fffu) + 1u;
		d.mrt_height[i]  = (cx[P::CB_COLOR0_ATTRIB2 + i] & 0x3fffu) + 1u;
		d.mrt_attrib3[i] = cx[P::CB_COLOR0_ATTRIB3 + i];
		d.mrt_blend[i]   = cx[P::CB_BLEND0_CONTROL + i];
	}
	d.target_mask_all     = cx[P::CB_TARGET_MASK];
	d.shader_mask         = CxOr(P::CB_SHADER_MASK, 0xffffffffu);
	d.col_format          = cx[P::SPI_SHADER_COL_FORMAT];
	d.stencil_info        = cx[P::DB_STENCIL_INFO];
	d.stencil_control     = cx[P::DB_STENCIL_CONTROL];
	d.stencil_ref_mask    = cx[P::DB_STENCILREFMASK];
	d.stencil_ref_mask_bf = cx[P::DB_STENCILREFMASK_BF];
	d.stencil_clear       = cx[P::DB_STENCIL_CLEAR] & 0xffu;
	d.stencil_write_base  = (static_cast<uint64_t>(cx[P::DB_STENCIL_WRITE_BASE]) << 8u) |
	                        (static_cast<uint64_t>(cx[P::DB_STENCIL_WRITE_BASE_HI] & 0xffu) << 40u);
	const auto scissor = GpuFinalScissor();
	std::copy(scissor.begin(), scissor.end(), d.scissor);
	d.shader_stages    = cx[P::VGT_SHADER_STAGES_EN];
	d.gs_rsrc1         = sh[P::SPI_SHADER_PGM_RSRC1_GS];
	d.gs_rsrc2         = sh[P::SPI_SHADER_PGM_RSRC2_GS];
	d.ge_cntl          = g_regs->uc[P::GE_CNTL];
	d.ge_max_output    = cx[P::GE_MAX_OUTPUT_PER_SUBGROUP];
	d.ngg_subgrp_cntl  = cx[P::GE_NGG_SUBGRP_CNTL];
	d.gs_out_prim_type = cx[P::VGT_GS_OUT_PRIM_TYPE];
	d.gs_max_vert_out  = cx[P::VGT_GS_MAX_VERT_OUT];
	d.primitive_id_en  = cx[P::VGT_PRIMITIVEID_EN] & 1u;
	d.ge_user_vgpr_en  = g_regs->uc[P::GE_USER_VGPR_EN];
	d.vs_out_cntl      = cx[P::PA_CL_VS_OUT_CNTL];
	if (const auto type = g_shader_programs.find(d.vs_addr); type != g_shader_programs.end()) d.vs_type = type->second;
	g_draws.push_back(d);
	return &g_draws.back();
}

// DRAW_INDIRECT / DRAW_INDEX_INDIRECT and their _MULTI forms (CommandProcessor::DrawIndirectMulti):
// the page reads the records (Vulkan's DrawIndirectCommand / DrawIndexedIndirectCommand layout)
// when it draws, from guest memory or from the GPU buffer a shader wrote them into. regs are the
// SH registers each record's vertex offset, first instance, first index and draw number go to.
void GpuRecordIndirectDraw(uint32_t data_offset, uint32_t count, uint64_t count_addr, uint32_t stride,
                           const std::array<uint32_t, 4>& regs, bool indexed) {
	g_gpu_draws++;
	const uint32_t record = indexed ? 20u : 16u;
	if (g_regs->draw_base == 0 || count == 0 || (stride & 3u) != 0 || stride < record) return;
	const uint64_t args = g_regs->draw_base + data_offset;
	DrawRecord*    d    = GpuRecordDraw(indexed ? g_regs->index_size : 0, indexed ? g_regs->index_base : 0, 1);
	if (d == nullptr) return;
	d->indirect_args       = args;
	d->indirect_count      = count;
	d->indirect_count_addr = count_addr;
	d->indirect_stride     = stride;
	std::copy(regs.begin(), regs.end(), d->indirect_regs);
	// NUM_INSTANCES keeps the last record's instance count (as far as the CPU can see it now).
	uint32_t n = count;
	if (count_addr != 0) {
		uint32_t value = 0;
		if (GpuPeek(count_addr, &value, 4)) n = std::min(n, value);
	}
	if (n != 0) g_regs->instances_addr = args + static_cast<uint64_t>(n - 1) * stride + 4;
}

void GpuRecordDispatch(const uint32_t* b, uint64_t indirect_args = 0) {
	namespace P = Libs::Graphics::Pm4;
	if (g_draws.size() >= 4096) return;
	const auto& sh = g_regs->sh;
	DrawRecord  d;
	d.kind    = 1;
	d.vs_addr = (static_cast<uint64_t>(sh[P::COMPUTE_PGM_LO]) << 8u) | (static_cast<uint64_t>(sh[P::COMPUTE_PGM_HI] & 0xffu) << 40u);
	std::copy_n(&sh[P::COMPUTE_USER_DATA_0], 16, d.vs_user_data);
	for (int i = 0; i < 3; ++i) {
		d.groups[i]  = b[i];
		d.threads[i] = sh[P::COMPUTE_NUM_THREAD_X + i] & 0x3ffu;
	}
	d.cs_rsrc2  = sh[P::COMPUTE_PGM_RSRC2];
	d.initiator = b[3];
	d.indirect_args = indirect_args; // DISPATCH_INDIRECT: groups come from there (x, y, z)
	g_draws.push_back(d);
}

}  // namespace

// A flip VideoOut reserved (sceVideoOutSubmitFlip, or a command buffer's sceAgcDcbSetFlip): shown
// once the draws before it are drawn.
void QueueFlip(int handle, int index, int64_t arg, uint64_t generation, bool gpu) {
	GpuDo({.kind = GpuEvent::kFlip, .addr = generation, .data = static_cast<uint64_t>(arg), .port = handle, .index = index, .from_gpu = gpu});
}

namespace {

// The context registers sceAgcDcbContextStateOp and the queue reset save (CommandProcessor's
// ApplyContextStateOperation and ResetQueue in src/graphics/guest_gpu/graphicsRun.cpp).
struct SavedContext {
	std::array<uint32_t, 0x400> cx;
	std::array<bool, 0x400>     cx_set;
};
std::optional<SavedContext> g_saved_cx;

void GpuContextState(uint32_t operation) {
	const auto clear = [] {
		g_regs->cx.fill(0);
		g_regs->cx_set.fill(false);
	};
	switch (operation) {
		case 0: clear(); break; // Clear
		case 1: g_saved_cx = SavedContext {g_regs->cx, g_regs->cx_set}; break; // Push
		case 2: // Pop
			if (g_saved_cx) {
				g_regs->cx     = g_saved_cx->cx;
				g_regs->cx_set = g_saved_cx->cx_set;
				g_saved_cx.reset();
			}
			break;
		case 3: // PushClear
			g_saved_cx = SavedContext {g_regs->cx, g_regs->cx_set};
			clear();
			break;
		default: break;
	}
}

// The driver operations Agc tags into SQ_THREAD_TRACE_USERDATA_2 (CpOpSetUconfigReg in
// src/graphics/guest_gpu/command_processor/pm4Handlers.cpp): the dwords the block covers from its
// header, or 0 for an ordinary register write. `b` is the packet after its header.
uint32_t GpuUserDataOp(uint32_t header, const uint32_t* b, uint32_t avail) {
	namespace P = Libs::Graphics::Pm4;
	const uint32_t tag = b[1];
	switch (tag & 0xff000000u) {
		case P::USERDATA_TAG_FLIP:
			if (avail + 1 < P::FLIP_PACKET_DW) return 0;
			// The tag holds the buffer index (bits 3..7, signed) and the flip mode; the WRITE_DATA
			// after it the flip argument; the RELEASE_MEM the port (CpFlip).
			VideoOutFlipFromGpu(static_cast<int>(b[16] & 0x0fffffffu), static_cast<int32_t>(tag << 24u) >> 27,
			                    static_cast<int>((tag >> 8u) & 0xfu), static_cast<int64_t>(b[7] | (static_cast<uint64_t>(b[8]) << 32u)));
			return P::FLIP_PACKET_DW;
		case P::USERDATA_TAG_WAIT_FLIP_DONE:
			// Flips here are done as soon as they are shown.
			return avail + 1 >= P::WAIT_FLIP_DONE_PACKET_DW ? P::WAIT_FLIP_DONE_PACKET_DW : 0;
		case P::USERDATA_TAG_WORKLOAD_ACTIVE:
			return avail + 1 >= P::WORKLOAD_ACTIVE_PACKET_DW ? P::WORKLOAD_ACTIVE_PACKET_DW : 0;
		case P::USERDATA_TAG_WORKLOAD_COMPLETE:
			return avail + 1 >= P::WORKLOAD_COMPLETE_PACKET_DW ? P::WORKLOAD_COMPLETE_PACKET_DW : 0;
		case P::USERDATA_TAG_RESET_QUEUE:
			if ((tag & P::ResetQueueOp::PopContext) != 0 && g_saved_cx) GpuContextState(2);
			if ((tag & P::ResetQueueOp::CxState) != 0) GpuContextState(0);
			if ((tag & P::ResetQueueOp::ShState) != 0) g_regs->sh.fill(0);
			if ((tag & P::ResetQueueOp::UcState) != 0) g_regs->uc.fill(0);
			return P::PacketSizeDw(header);
		default: return 0;
	}
}

// TestWaitRegMemValue (src/graphics/guest_gpu/graphicsRun.cpp).
bool GpuCompare(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	value &= mask;
	switch (func) {
		case 0: return true;
		case 1: return value < ref;
		case 2: return value <= ref;
		case 3: return value == ref;
		case 4: return value != ref;
		case 5: return value >= ref;
		case 6: return value > ref;
		default: return false;
	}
}

// --- GPU queues (GuestGpu and Pm4Execution in src/graphics/guest_gpu/graphicsRun.cpp) ---
//
// Queue 0 is graphics and 1 + n the n-th compute queue (driver queues 0x20..0x57), each with its
// own registers, running its submissions in order. A packet that has to wait (WAIT_REG_MEM, a
// MEM_SEMAPHORE wait, a REWIND not yet valid) suspends its submission at that packet, as
// CommandProcessor::SuspendPm4 does, and the queue's later submissions wait behind it. PumpGpu
// runs it again once the condition holds: it is checked whenever the guest calls a system
// function and when the page finishes a batch of GPU work. Labels that fences and memory
// operations still waiting for the browser GPU will write count as written (GpuPeek), since
// WebGPU runs the batches in order. A wait that nothing satisfies for kGpuWaitTimeoutMs is let
// through and reported, so that a label this build never writes doesn't stop the GPU for good.

struct GpuCursor {
	uint64_t              addr   = 0;
	uint32_t              num_dw = 0;
	uint32_t              offset = 0;
	std::vector<uint32_t> data; // read when the processor reaches the buffer, and again after a wait
};
struct GpuExecution {
	std::vector<GpuCursor> stack; // indirect buffers called, innermost last
	uint32_t               queue   = 0;
	bool                   suspend_point = false; // sceAgcSuspendPoint: no commands
	bool                   blocked = false;
	bool                   force   = false; // the wait timed out: let it pass once
	GpuWait                wait;
};
std::map<uint32_t, std::deque<GpuExecution>> g_gpu_queues;
size_t                                       g_gpu_queued = 0; // submissions not finished
uint64_t g_gpu_waits = 0, g_gpu_waits_timed_out = 0, g_gpu_steps = 0;
constexpr double kGpuWaitTimeoutMs = 5000;

bool GpuWaitPasses(const GpuWait& w) {
	switch (w.kind) {
		case GpuWait::kRegMem32:
		case GpuWait::kRegMem64: {
			uint64_t value = 0;
			if (!GpuPeek(w.addr, &value, w.kind == GpuWait::kRegMem64 ? 8 : 4)) return true; // unmapped: nothing will come
			return GpuCompare(value, w.ref, w.mask, w.func);
		}
		case GpuWait::kSemaphore: return Read64(w.addr) != 0;
		case GpuWait::kOcclusion: {
			uint64_t counters[kOcclusionCounters * 2] {};
			if (!GpuPeek(w.addr, counters, sizeof(counters))) return true;
			return std::all_of(std::begin(counters), std::end(counters), [](uint64_t c) { return (c >> 63u) != 0; });
		}
		case GpuWait::kRewind: return (Read32(w.addr) & 0x80000000u) != 0;
		default: return true;
	}
}

// Runs a submission until it ends (true) or has to wait (false).
bool GpuExecute(GpuExecution& ex) {
	g_regs             = &g_queue_regs[ex.queue];
	if (ex.suspend_point) { // CommandProcessor::Reset
		*g_regs = {};
		g_saved_cx.reset();
		g_gpu_steps++;
		return true;
	}
	const bool compute = ex.queue != 0;
	while (!ex.stack.empty()) {
		GpuCursor& cur = ex.stack.back();
		if (cur.data.empty()) {
			if (cur.addr == 0 || cur.num_dw == 0 || cur.num_dw > (16u << 20u)) {
				ex.stack.pop_back();
				continue;
			}
			cur.data.resize(cur.num_dw);
			if (kyty_cpu_read(cur.addr, cur.data.data(), cur.num_dw * 4ull) != 0) {
				ex.stack.pop_back();
				continue;
			}
		}
		if (cur.offset >= cur.num_dw) {
			ex.stack.pop_back();
			continue;
		}
		const uint32_t dw     = cur.offset;
		const uint32_t num_dw = cur.num_dw;
		const uint32_t header = cur.data[dw];
		const uint32_t type   = header >> 30u;
		uint32_t       size   = 1;
		GpuCursor      next;          // an indirect buffer to run next
		bool           chain = false; // instead of the rest of this one
		g_gpu_steps++;
		// A wait that fails leaves the submission at this packet.
		const auto must_wait = [&](const GpuWait& w) {
			if (ex.force) {
				ex.force = false;
				return false;
			}
			if (GpuWaitPasses(w)) return false;
			ex.blocked = true;
			ex.wait    = w;
			ex.wait.since = NowMs();
			g_gpu_waits++;
			return true;
		};
		if (type == 3) {
			size = Libs::Graphics::Pm4::PacketSizeDw(header);
			const uint32_t op = (header >> 8u) & 0xffu;
			const uint32_t* b  = cur.data.data() + dw + 1;
			const uint32_t avail = num_dw - dw - 1;
			g_gpu_packets++;
			if ((header & 1u) != 0 && g_regs->predicate_skip) { // a predicated packet
				cur.offset = dw + std::max<uint32_t>(size, 1);
				continue;
			}
			switch (op) {
				case 0x37: // WRITE_DATA: control, addr lo, addr hi, data... (CommandProcessor::WriteData)
					if (avail >= 3 && size >= 4) {
						const uint32_t sel = ((b[0] >> 30u) & 1u) | ((b[0] >> 7u) & 0x1eu);
						const uint32_t n   = std::min(size - 4, avail - 3);
						if (sel == 6 || n == 0) break; // a GDS destination: there is no GDS here
						GpuMemoryOp op;
						op.dst = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
						// Bit 16: every value goes to the one address, where the last one stays.
						const auto* values = reinterpret_cast<const uint8_t*>(b + 3);
						op.data.assign((b[0] & 0x10000u) != 0 ? values + (n - 1) * 4ull : values, values + n * 4ull);
						op.size = static_cast<uint32_t>(op.data.size());
						op.by   = "WRITE_DATA";
						GpuMemory(std::move(op));
					}
					break;
				case 0x40: // COPY_DATA: control, src lo, src hi, dst lo, dst hi (CpOpCopyData)
					if (avail >= 5) {
						const uint32_t src_sel = ((b[0] & 0xfu) << 1u) | ((b[0] >> 30u) & 1u);
						const uint32_t dst_sel = ((b[0] >> 8u) & 0xfu) << 1u;
						const uint32_t bytes   = (b[0] & 0x10000u) != 0 ? 8u : 4u;
						const uint64_t src     = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
						const uint64_t dst     = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
						if (dst_sel != 2 && dst_sel != 4) break; // to memory only: no GDS or registers
						GpuMemoryOp op {.dst = dst, .size = bytes, .by = "COPY_DATA"};
						if (src_sel == 9 || src_sel == 18) { // the GPU and reference clocks
							op.clock = true;
						} else if (src != 0 && (src_sel == 2 || src_sel == 4 || src_sel == 5)) { // memory
							op.src = src;
						} else if (src_sel == 10 || src_sel == 11) { // the packet's own value
							op.data.resize(bytes);
							std::memcpy(op.data.data(), &src, bytes);
						} else {
							break;
						}
						GpuMemory(std::move(op));
					}
					break;
				case 0x50: // DMA_DATA: control, src lo, src hi, dst lo, dst hi, size and more selector bits
					if (avail >= 6) {
						GpuDmaData(((b[0] >> 20u) & 3u) | ((b[5] >> 25u) & 4u) | ((b[5] >> 26u) & 8u), b[3] | (static_cast<uint64_t>(b[4]) << 32u),
						           ((b[0] >> 29u) & 3u) | ((b[5] >> 24u) & 4u) | ((b[5] >> 25u) & 8u), b[1] | (static_cast<uint64_t>(b[2]) << 32u),
						           b[5] & 0x03ffffffu);
					}
					break;
				case 0x49: // RELEASE_MEM
					if (avail >= 6) {
						GpuReleaseMem(ex.queue, (b[1] >> 29u) & 7u, (b[1] >> 24u) & 7u,
						              (b[2] & ~3u) | (static_cast<uint64_t>(b[3]) << 32u),
						              b[4] | (static_cast<uint64_t>(b[5]) << 32u), avail >= 7 && size >= 8 ? b[6] & 0x07ffffffu : 0);
					}
					break;
				case 0x47: // EVENT_WRITE_EOP: event, addr lo, addr hi | sel, data lo, data hi
					if (avail >= 5) {
						GpuReleaseMem(ex.queue, (b[2] >> 29u) & 7u, (b[2] >> 24u) & 3u,
						              (b[1] & ~3u) | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u),
						              b[3] | (static_cast<uint64_t>(b[4]) << 32u), 0);
					}
					break;
				case 0x46: // EVENT_WRITE: event, and for ZPASS_DONE the address of the query's counters
					// Every draw counts as visible, as in KytyPS5 without --occlusion-queries: the counters
					// go up by one at each report, and bit 63 says that they are ready.
					if (avail >= 3 && size == 4 && (b[0] & 0x3fu) == 0x39u && (b[1] | b[2]) != 0) {
						GpuDo({.kind = GpuEvent::kOcclusion, .addr = b[1] | (static_cast<uint64_t>(b[2]) << 32u), .data = (1ull << 63u) | g_occlusion_counter++});
					}
					break;
				case 0x20: // SET_PREDICATION: control, addr lo, addr hi; or addr lo, addr hi | control
					if (avail >= 2 && size >= 3) {
						const bool     wide    = size >= 4 && avail >= 3 && (b[0] & ~0x00071100u) == 0 && b[2] <= 0xffffu;
						const uint32_t control = wide ? b[0] : b[1];
						const uint64_t addr    = wide ? (static_cast<uint64_t>(b[2]) << 32u) | (b[1] & ~0xfu)
						                              : (static_cast<uint64_t>(b[1] & 0xffu) << 32u) | (b[0] & ~0xfu);
						const uint32_t kind    = (control >> 16u) & 7u;
						uint64_t       value   = 0;
						g_regs->predicate_skip = false;
						if (addr == 0) break;
						if (kind == 1) { // an occlusion query: begin and end counters, with bit 63 once they are ready
							const GpuWait w {.addr = addr, .kind = GpuWait::kOcclusion};
							if (!GpuWaitPasses(w)) {
								if ((control & 0x1000u) == 0 && must_wait(w)) return false;
								break; // draws that don't wait for the result are made
							}
							uint64_t counters[kOcclusionCounters * 2] {};
							GpuPeek(addr, counters, sizeof(counters));
							for (uint32_t i = 0; i < kOcclusionCounters; ++i) value += counters[i * 2 + 1] - counters[i * 2];
						} else if (kind == 3) { // a value in memory
							GpuPeek(addr, &value, 8);
						} else {
							break;
						}
						g_regs->predicate_skip = (control & 0x100u) != 0 ? value == 0 : value != 0;
					}
					break;
				case 0x8E: // GET_LOD_STATS: size, addr lo, addr hi, reset (CpOpGetLodStats)
					// No mip statistics: every slot reports its id and mip 15, no samples, and the first
					// word that the report is complete.
					if (avail >= 4) {
						const uint64_t dst   = (b[1] & 0xffffffc0u) | (static_cast<uint64_t>(b[2]) << 32u);
						const uint32_t slots = b[0] >= 64 ? std::min((b[0] - 64) / 8, 256u) : 0;
						if (dst == 0 || b[0] < 64) break;
						GpuMemoryOp op;
						op.dst  = dst + 64;
						op.size = slots * 8;
						op.by   = "GET_LOD_STATS";
						std::vector<uint32_t> words(slots * 2ull);
						for (uint32_t i = 0; i < slots; ++i) {
							words[i * 2ull]      = i << 24u;
							words[i * 2ull + 1u] = 15u << 24u;
						}
						op.data.resize(op.size);
						std::memcpy(op.data.data(), words.data(), op.size);
						GpuMemory(std::move(op));
						GpuMemory({.dst = dst, .size = 4, .data = {1, 0, 0, 0}, .by = "GET_LOD_STATS"});
					}
					break;
				case 0x3C: // WAIT_REG_MEM: control, addr lo, addr hi, reference, mask, interval
				case 0x93: // WAIT_REG_MEM_64: control, addr lo, addr hi, reference (2), mask (2), interval
					if (avail >= (op == 0x93 ? 7u : 5u) && (b[0] & 0x10u) != 0) { // memory, not a register
						const bool wide = op == 0x93;
						GpuWait    w;
						w.kind = wide ? GpuWait::kRegMem64 : GpuWait::kRegMem32;
						w.func = b[0] & 7u;
						w.addr = (b[1] & (wide ? ~7u : ~3u)) | (static_cast<uint64_t>(b[2] & 0x3ffffu) << 32u);
						w.ref  = wide ? b[3] | (static_cast<uint64_t>(b[4]) << 32u) : b[3];
						w.mask = wide ? b[5] | (static_cast<uint64_t>(b[6]) << 32u) : b[4];
						if (w.addr != 0 && must_wait(w)) return false;
					}
					break;
				case 0x39: // MEM_SEMAPHORE: addr lo, addr hi, control (CommandProcessor::MemSemaphore)
					if (avail >= 3) {
						const uint64_t counter = (b[0] & ~7u) | (static_cast<uint64_t>(b[1] & 0x3ffffu) << 32u);
						const uint32_t sem_op  = b[2] >> 29u;
						if (counter == 0) break;
						if (sem_op == 6) { // signal: set to 1, or count up
							Write64(counter, (b[2] & 0x100000u) != 0 ? 1 : Read64(counter) + 1);
						} else if (sem_op == 7) { // wait until it isn't 0, then count down
							GpuWait w;
							w.kind = GpuWait::kSemaphore;
							w.addr = counter;
							if (must_wait(w)) return false;
							if (const uint64_t v = Read64(counter); v != 0) Write64(counter, v - 1);
						}
					}
					break;
				case 0x59: // REWIND: waits until the CPU marks the packet valid (bit 31)
					if (avail >= 1 && (b[0] & 0x80000000u) == 0) {
						GpuWait w;
						w.kind = GpuWait::kRewind;
						w.addr = cur.addr + 4ull * (dw + 1);
						if (must_wait(w)) return false;
					}
					break;
				case 0x3F: // INDIRECT_BUFFER: addr lo, addr hi, control (size, bit 20: chain)
				case 0x33:
					if (avail >= 3 && size == 4) {
						next  = {(b[0] & ~3u) | (static_cast<uint64_t>(b[1]) << 32u), b[2] & 0xfffffu};
						chain = (b[2] & (1u << 20u)) != 0;
					} else if (op == 0x3F && size == 14 && avail >= 13) {
						// sceAgcCbBranch: a compare picks the "then" or (mode 2) the "else" buffer, chained.
						const uint64_t compare = (b[1] & 0xfffffff8u) | (static_cast<uint64_t>(b[2]) << 32u);
						uint64_t       value   = 0;
						if (compare != 0 && GpuPeek(compare, &value, 8)) {
							const uint64_t mask = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
							const uint64_t ref  = b[5] | (static_cast<uint64_t>(b[6]) << 32u);
							if (GpuCompare(value, ref, mask, (b[0] >> 8u) & 7u)) {
								next = {(b[7] & ~3u) | (static_cast<uint64_t>(b[8]) << 32u), b[9] & 0xfffffu};
							} else if ((b[0] & 3u) == 2u) {
								next = {(b[10] & ~3u) | (static_cast<uint64_t>(b[11]) << 32u), b[12] & 0xfffffu};
							}
							chain = true;
						}
					}
					break;
				case 0x22: // COND_EXEC: skips the next count dwords when the dword at the address is 0
					if (avail >= 4) {
						const uint64_t cond = (b[0] & 0xfffffffcu) | (static_cast<uint64_t>(b[1]) << 32u);
						uint32_t       value = 1;
						if (cond != 0) GpuPeek(cond, &value, 4);
						if (value == 0) size += b[3] & 0x3fffu;
					}
					break;
				case 0x10: // NOP: Agc's context state operations ride on one (sceAgcDcbContextStateOp)
					if (((header >> 2u) & 0x3fu) == Libs::Graphics::Pm4::R_CONTEXT_STATE && avail >= 1) GpuContextState(b[0]);
					break;
				case 0x76: // SET_SH_REG
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs->sh.data(), 0x400, b[0] & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1));
					break;
				case 0x69: // SET_CONTEXT_REG
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs->cx.data(), 0x400, b[0] & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1), g_regs->cx_set.data());
					break;
				case 0x79: case 0x7A: // SET_UCONFIG_REG(_INDEX)
					// Tagged driver operations have R = 1 in a DCB, any R on a compute queue.
					if (op == 0x79 && avail >= 2 && size >= 3 && b[0] == Libs::Graphics::Pm4::SQ_THREAD_TRACE_USERDATA_2 &&
					    (((header >> 2u) & 0x3fu) == 1u || compute)) {
						if (const uint32_t block = GpuUserDataOp(header, b, avail); block != 0) {
							size = block;
							break;
						}
					}
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs->uc.data(), 0x1000, b[0] & 0x0fffffffu & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1));
					break;
				case 0x63: if (avail >= 4) GpuSetRegsIndirect(g_regs->sh.data(), 0x400, b); break; // SET_SH_REG_INDIRECT
				case 0x9F: if (avail >= 4) GpuSetRegsIndirect(g_regs->cx.data(), 0x400, b, g_regs->cx_set.data()); break; // SET_CONTEXT_REG_INDIRECT
				case 0x64: if (avail >= 4) GpuSetRegsIndirect(g_regs->uc.data(), 0x1000, b); break; // SET_UCONFIG_REG_INDIRECT
				case 0x26: if (avail >= 2) g_regs->index_base = b[0] | (static_cast<uint64_t>(b[1]) << 32u); break; // INDEX_BASE
				case 0x13: if (avail >= 1) g_regs->index_size = b[0]; break; // INDEX_BUFFER_SIZE
				case 0x12: GpuContextState(0); break; // CLEAR_STATE
				case 0x11: // SET_BASE: index 1 is the indirect arguments base, for draws (shader type 0) or dispatches
					if (avail >= 3 && (b[0] & 0xfu) == 1u) {
						const uint64_t base = (b[1] & ~7u) | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u);
						if (((header >> 1u) & 3u) == 0u) g_regs->draw_base = base;
						else g_regs->dispatch_base = base;
					}
					break;
				case 0x2A: if (avail >= 1) g_regs->index_type = b[0]; break; // INDEX_TYPE
				case 0x2F: if (avail >= 1) g_regs->instances = b[0], g_regs->instances_addr = 0; break; // NUM_INSTANCES
				case 0x2D: // DRAW_INDEX_AUTO: count, initiator
					g_gpu_draws++;
					if (avail >= 1) GpuRecordDraw(b[0], 0);
					break;
				case 0x27: // DRAW_INDEX_2: max, addr lo, addr hi, count, initiator
					g_gpu_draws++;
					if (avail >= 4) GpuRecordDraw(b[3], b[1] | (static_cast<uint64_t>(b[2]) << 32u));
					break;
				case 0x35: // DRAW_INDEX_OFFSET_2: max size, index offset, count, initiator
					g_gpu_draws++;
					if (avail >= 3) {
						const uint64_t size = (g_regs->index_type & 3u) == 1u ? 4u : (g_regs->index_type & 3u) == 2u ? 1u : 2u;
						GpuRecordDraw(b[2], g_regs->index_base + b[1] * size);
					}
					break;
				case 0x3A: // DRAW_INDEX_MULTI_INST: instances, -, -, max, addr lo, addr hi, count, initiator
					g_gpu_draws++;
					if (avail >= 7 && b[0] != 0) GpuRecordDraw(b[6], b[4] | (static_cast<uint64_t>(b[5]) << 32u), b[0]);
					break;
				case 0x24: case 0x25: // DRAW_(INDEX_)INDIRECT: offset, vertex|first index reg, instance reg (bit 28: first index), initiator
					if (avail >= 4) {
						const bool indexed = op == 0x25;
						GpuRecordIndirectDraw(b[0], 1, 0, indexed ? 20u : 16u,
						                      {b[1] & 0xffffu, b[2] & 0xffffu, indexed && (b[2] & (1u << 28u)) != 0 ? b[1] >> 16u : 0u, 0u},
						                      indexed);
					}
					break;
				case 0x2C: case 0x38: // DRAW_(INDEX_)INDIRECT_MULTI: offset, regs, regs, flags|draw reg, count, count addr, stride, initiator
					if (avail >= 9) {
						const bool     indexed    = op == 0x38;
						const uint64_t count_addr = ((b[3] >> 30u) & 1u) != 0 ? b[5] | (static_cast<uint64_t>(b[6]) << 32u) : 0;
						GpuRecordIndirectDraw(b[0], b[4], count_addr, b[7],
						                      {b[1] & 0xffffu, b[2] & 0xffffu, indexed && (b[3] & (1u << 28u)) != 0 ? b[1] >> 16u : 0u,
						                       (b[3] >> 31u) != 0 ? b[3] & 0xffffu : 0u},
						                      indexed);
					}
					break;
				case 0x15: // DISPATCH_DIRECT: x, y, z, initiator
					g_gpu_dispatches++;
					if (avail >= 4) GpuRecordDispatch(b);
					break;
				case 0x16: // DISPATCH_INDIRECT: address lo, hi, initiator; or an offset from SET_BASE and the initiator
					g_gpu_dispatches++;
					if (size == 4 && avail >= 3) {
						const uint32_t groups[4] {0, 0, 0, b[2]};
						GpuRecordDispatch(groups, b[0] | (static_cast<uint64_t>(b[1]) << 32u));
					} else if (size == 3 && avail >= 2 && g_regs->dispatch_base != 0) {
						const uint32_t groups[4] {0, 0, 0, b[1]};
						GpuRecordDispatch(groups, g_regs->dispatch_base + b[0]);
					}
					break;
				case 0x8D: g_gpu_dispatches++; break;
				default: break;
			}
		} else if (type == 2) {
			size = 1; // filler
		} else {
			g_gpu_unknown++;
			size = 1;
		}
		// `cur` is still the innermost buffer: nothing was pushed yet.
		cur.offset = dw + std::max<uint32_t>(size, 1);
		if (next.addr != 0 && next.num_dw != 0) {
			if (chain) {
				ex.stack.back() = std::move(next);
			} else if (ex.stack.size() < 16) {
				ex.stack.push_back(std::move(next));
			}
		}
	}
	return true;
}

// Runs what the queues can: blocked submissions whose condition now holds, then what waited
// behind them, until no queue moves.
void PumpGpuQueues() {
	if (g_gpu_queued == 0) return;
	for (int pass = 0; pass < 64; ++pass) {
		const uint64_t steps = g_gpu_steps;
		for (auto& [queue, list]: g_gpu_queues) {
			while (!list.empty()) {
				GpuExecution& ex = list.front();
				if (ex.blocked) {
					if (!GpuWaitPasses(ex.wait)) {
						if (NowMs() - ex.wait.since < kGpuWaitTimeoutMs) break;
						g_gpu_waits_timed_out++;
						std::printf("GPU queue %u gave up waiting on 0x%llx after %.0f s; carrying on\n", queue,
						            static_cast<unsigned long long>(ex.wait.addr), kGpuWaitTimeoutMs / 1000);
						ex.force = true;
					}
					ex.blocked = false;
					for (auto& c: ex.stack) c.data.clear(); // the program may have changed them meanwhile
				}
				if (!GpuExecute(ex)) break;
				list.pop_front();
				g_gpu_queued--;
			}
		}
		if (g_gpu_steps == steps) break;
	}
}

// A submission goes to the back of its queue and runs at once unless the queue is waiting.
void GpuEnqueue(uint64_t addr, uint32_t num_dw, uint32_t queue) {
	g_gpu_submits++;
	if (addr == 0 || num_dw == 0) return;
	GpuExecution ex;
	ex.queue = queue;
	ex.stack.push_back({addr, num_dw});
	g_gpu_queues[queue].push_back(std::move(ex));
	g_gpu_queued++;
	PumpGpuQueues();
}

}  // namespace

bool GpuSuspendPoint() {
	auto& queue = g_gpu_queues[0];
	if (std::any_of(queue.begin(), queue.end(), [](const GpuExecution& ex) { return ex.suspend_point; })) return false;
	GpuExecution ex;
	ex.suspend_point = true;
	queue.push_back(std::move(ex));
	g_gpu_queued++;
	PumpGpuQueues();
	return true;
}

namespace {

// KytyPS5's queue number for a driver queue: 0x20..0x57 are compute queues 1 and on.
uint32_t GpuQueueFor(uint32_t driver_queue, bool compute) {
	if (driver_queue >= 0x20 && driver_queue < 0x58) return 1 + driver_queue - 0x20;
	return compute ? 1 : 0;
}

// Packet { uint32_t* addr; uint32_t dw_num; uint8_t flags; }
Action AgcDriverSubmitDcb(const uint64_t* a, uint64_t* r) {
	GpuEnqueue(Read64(a[0]), Read32(a[0] + 8), 0);
	*r = kOk;
	return Action::Return;
}
constexpr uint64_t kAgcErrEmptySubmit = 0x8a6d0109u; // AGC_DRIVER_ERROR_EMPTY_SUBMIT
Action AgcDriverSubmitMultiDcbs(const uint64_t* a, uint64_t* r) { // (addrs*, sizes*, count)
	const uint32_t count = static_cast<uint32_t>(a[2]);
	if (count == 0 || a[0] == 0 || a[1] == 0) {
		*r = count == 0 ? kAgcErrEmptySubmit : kErrInval;
		return Action::Return;
	}
	for (uint32_t i = 0; i < count; i++) {
		GpuEnqueue(Read64(a[0] + 8ull * i), Read32(a[1] + 4ull * i), 0);
	}
	*r = kOk;
	return Action::Return;
}
// The queue context names its driver queue at +4; queues 0x20..0x57 are asynchronous compute
// (get_driver_queue and submit_command_buffer in src/libs/agc.cpp).
uint32_t QueueOfContext(uint64_t queue_context) {
	return GpuQueueFor(Read32(queue_context + 4), false);
}
Action AgcDriverSubmitCommandBuffer(const uint64_t* a, uint64_t* r) { // (queue_ctx, packet)
	if (a[0] == 0 || a[1] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	GpuEnqueue(Read64(a[1]), Read32(a[1] + 8), QueueOfContext(a[0]));
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitMultiCommandBuffers(const uint64_t* a, uint64_t* r) { // (ctx, addrs*, sizes*, n)
	const uint32_t count = static_cast<uint32_t>(a[3]);
	if (count == 0 || a[0] == 0 || a[1] == 0 || a[2] == 0) {
		*r = count == 0 ? kAgcErrEmptySubmit : kErrInval;
		return Action::Return;
	}
	const uint32_t queue = QueueOfContext(a[0]);
	for (uint32_t i = 0; i < count; i++) {
		GpuEnqueue(Read64(a[1] + 8ull * i), Read32(a[2] + 4ull * i), queue);
	}
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitAcb(const uint64_t* a, uint64_t* r) { // (queue, packet)
	if (a[1] != 0) {
		GpuEnqueue(Read64(a[1]), Read32(a[1] + 8), GpuQueueFor(static_cast<uint32_t>(a[0]), true));
	}
	*r = kOk;
	return Action::Return;
}
Action AgcDriverAddEqEvent(const uint64_t* a, uint64_t* r) { // (eq, id, udata)
	const auto id = static_cast<uint32_t>(a[1]);
	*r = AddEvent(a[0], {.ident = id, .filter = kEvfiltGraphics, .data = id, .udata = a[2]});
	return Action::Return;
}
Action AgcDriverDeleteEqEvent(const uint64_t* a, uint64_t* r) { // (eq, id)
	*r = DeleteEvent(a[0], kEvfiltGraphics, static_cast<uint32_t>(a[1]));
	return Action::Return;
}
Action AgcDriverGetEqEventType(const uint64_t* a, uint64_t* r) {
	*r = Read64(a[0] + 16);
	return Action::Return;
}

// --- Memory (src/kernel/memory.cpp) ---
//
// Every mapping is recorded (start, size, protection, kind, name) so the query functions answer
// as KytyPS5's VirtualRanges does. Mapped memory is always fresh and zeroed: two mappings of the
// same direct memory don't share pages. Blink only backs pages that are touched, so large
// reservations are cheap.

constexpr uint64_t kMapFixed       = 0x10;
constexpr uint64_t kMapNoOverwrite = 0x80;
constexpr uint64_t kFlexibleSize   = 448ull << 20; // DEFAULT_FLEXIBLE_MEMORY_SIZE
constexpr uint64_t kMapEnd         = 0x0000010000000000ull;

enum class VmaKind : uint8_t { Reserved, Flexible, Direct, PoolReserved, Pooled, Stack };
struct Vma {
	uint64_t    size   = 0;
	int         prot   = 0;
	VmaKind     kind   = VmaKind::Reserved;
	uint64_t    offset = 0; // direct memory offset of the first byte
	int         mtype  = 0;
	bool        prt    = false; // AMM partially resident range: addresses without memory yet
	std::string name;
};
std::map<uint64_t, Vma> g_vmas;          // by start address; never overlapping
std::map<uint64_t, std::pair<uint64_t, int>> g_direct; // allocated direct memory: start -> (size, type)
std::map<uint64_t, uint64_t> g_direct_free = {{0, kDirectMemorySize}}; // free direct memory: start -> size
uint64_t g_flexible_used = 0;
uint64_t g_pool_size     = 0, g_pool_committed = 0;

bool IsPooledKind(VmaKind k) {
	return k == VmaKind::PoolReserved || k == VmaKind::Pooled;
}

// Cuts the recorded mappings at `addr`, so a range can be changed without touching its
// neighbours.
void VmaSplit(uint64_t addr) {
	auto it = g_vmas.upper_bound(addr);
	if (it == g_vmas.begin()) {
		return;
	}
	--it;
	const uint64_t start = it->first;
	if (addr <= start || addr >= start + it->second.size) {
		return;
	}
	Vma tail = it->second;
	tail.size   = start + it->second.size - addr;
	tail.offset = it->second.offset + (addr - start);
	it->second.size = addr - start;
	g_vmas.emplace(addr, tail);
}

// The recorded mappings in [start, start + size), split at both ends.
std::vector<std::map<uint64_t, Vma>::iterator> VmaRange(uint64_t start, uint64_t size) {
	VmaSplit(start);
	VmaSplit(start + size);
	std::vector<std::map<uint64_t, Vma>::iterator> out;
	for (auto it = g_vmas.lower_bound(start); it != g_vmas.end() && it->first < start + size; ++it) {
		out.push_back(it);
	}
	return out;
}

bool VmaOverlaps(uint64_t start, uint64_t size) {
	auto it = g_vmas.lower_bound(start);
	if (it != g_vmas.end() && it->first < start + size) {
		return true;
	}
	if (it != g_vmas.begin()) {
		--it;
		return it->first + it->second.size > start;
	}
	return false;
}

void VmaRemove(uint64_t start, uint64_t size) {
	for (auto it: VmaRange(start, size)) {
		if (it->second.kind == VmaKind::Flexible) {
			g_flexible_used -= std::min(g_flexible_used, it->second.size);
		}
		if (it->second.kind == VmaKind::Pooled) {
			g_pool_committed -= std::min(g_pool_committed, it->second.size);
		}
		g_vmas.erase(it);
	}
}

void VmaAdd(uint64_t start, uint64_t size, Vma v) {
	VmaRemove(start, size);
	v.size = size;
	if (v.kind == VmaKind::Flexible) {
		g_flexible_used += size;
	}
	if (v.kind == VmaKind::Pooled) {
		g_pool_committed += size;
	}
	g_vmas.emplace(start, std::move(v));
}

// The mapping holding `addr`, or with `next`, the first one after it.
const std::pair<const uint64_t, Vma>* VmaFind(uint64_t addr, bool next = false) {
	auto it = g_vmas.upper_bound(addr);
	if (it != g_vmas.begin()) {
		auto prev = std::prev(it);
		if (addr < prev->first + prev->second.size) {
			return &*prev;
		}
	}
	return next && it != g_vmas.end() ? &*it : nullptr;
}

// First free, aligned range of `size` bytes at or above `hint` (FindGuestFreeRange).
uint64_t FindFree(uint64_t hint, uint64_t size, uint64_t alignment) {
	uint64_t addr = Align(std::max(hint, kMapBase), alignment);
	while (addr + size <= kMapEnd) {
		auto it = g_vmas.upper_bound(addr);
		if (it != g_vmas.begin()) {
			auto prev = std::prev(it);
			if (prev->first + prev->second.size > addr) {
				addr = Align(prev->first + prev->second.size, alignment);
				continue;
			}
		}
		if (it == g_vmas.end() || it->first >= addr + size) {
			return addr;
		}
		addr = Align(it->first + it->second.size, alignment);
	}
	return 0;
}

// Guest protection bits: CPU read 1, write 2, execute 4, GPU read 0x10, GPU write 0x20. The CPU
// side always gets read and write (the GPU work happens on the CPU here), execute when asked.
int CpuProt(int prot) {
	return KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE | ((prot & 4) != 0 ? KYTY_CPU_PROT_EXEC : 0);
}

// Maps `len` bytes of fresh zeroed memory and stores the address at `addr_in_out`. With
// MAP_FIXED the address the guest passed in is used; otherwise it is a hint.
uint64_t MapMemory(uint64_t addr_in_out, uint64_t len, int prot, uint64_t flags, uint64_t alignment,
                   VmaKind kind, uint64_t offset, int mtype, const std::string& name) {
	if (len == 0 || addr_in_out == 0 || (len & (kPage16k - 1)) != 0) {
		return kErrInval;
	}
	// Bits 24-31 of the flags can ask for a power-of-two alignment (1 << n, n from 14 to 31).
	const uint64_t shift = (flags >> 24) & 0xff;
	if (shift != 0) {
		if (shift < 14 || shift > 31) {
			return kErrInval;
		}
		alignment = std::max(alignment, uint64_t {1} << shift);
	}
	const uint64_t a    = alignment > kPage16k ? alignment : kPage16k;
	uint64_t       addr = Read64(addr_in_out);
	if ((flags & kMapFixed) != 0) {
		if (addr == 0 || (addr & (kPage16k - 1)) != 0) {
			return kErrInval;
		}
		if ((flags & kMapNoOverwrite) != 0 && VmaOverlaps(addr, len)) {
			return kErrNomem;
		}
	} else {
		addr = FindFree(addr, len, a);
		if (addr == 0) {
			return kErrNomem;
		}
	}
	if (kind == VmaKind::Flexible && g_flexible_used + len > kFlexibleSize) {
		return kErrNomem;
	}
	if (kyty_cpu_map(addr, len, CpuProt(prot)) != 0) {
		return kErrNomem;
	}
	Vma v;
	v.prot   = prot;
	v.kind   = kind;
	v.offset = offset;
	v.mtype  = mtype;
	v.name   = name;
	VmaAdd(addr, len, std::move(v));
	return Write64(addr_in_out, addr) ? kOk : kErrInval;
}
// Thread stacks, so sceKernelIsStack and sceKernelVirtualQuery know them.
void RecordStack(uint64_t start, uint64_t size) {
	Vma v;
	v.kind = VmaKind::Stack;
	v.prot = 3;
	v.name = "stack";
	VmaAdd(start, size, std::move(v));
}

// Name argument of the Named variants, limited like KERNEL_MAXIMUM_NAME_LENGTH.
std::string MapName(uint64_t p) {
	return p != 0 ? ReadString(p, 31) : "anon";
}
int DirectType(uint64_t offset) {
	auto it = g_direct.upper_bound(offset);
	if (it != g_direct.begin() && offset < std::prev(it)->first + std::prev(it)->second.first) {
		return std::prev(it)->second.second;
	}
	return 0;
}

Action MapFlexible(const uint64_t* a, uint64_t* r) { // (void** addr, len, prot, flags)
	*r = MapMemory(a[0], a[1], static_cast<int>(a[2]), a[3], 0, VmaKind::Flexible, 0, 0, "anon");
	return Action::Return;
}
Action MapNamedFlexible(const uint64_t* a, uint64_t* r) { // (void** addr, len, prot, flags, name)
	*r = MapMemory(a[0], a[1], static_cast<int>(a[2]), a[3], 0, VmaKind::Flexible, 0, 0,
	               MapName(a[4]));
	return Action::Return;
}
Action MapDirect(const uint64_t* a, uint64_t* r) { // (void** addr, len, prot, flags, start, align)
	*r = MapMemory(a[0], a[1], static_cast<int>(a[2]), a[3], a[5], VmaKind::Direct, a[4],
	               DirectType(a[4]), "anon");
	return Action::Return;
}
// (void** addr, len, prot, flags, start, align, name): the name is on the stack.
Action MapNamedDirect(const uint64_t* a, uint64_t* r) {
	uint64_t name = 0;
	kyty_cpu_read(kyty_cpu_get_sp() + 8, &name, sizeof(name));
	*r = MapMemory(a[0], a[1], static_cast<int>(a[2]), a[3], a[5], VmaKind::Direct, a[4],
	               DirectType(a[4]), MapName(name));
	return Action::Return;
}
Action MapDirect2(const uint64_t* a, uint64_t* r) { // (void** addr, len, type, prot, flags, start, align)
	uint64_t align = 0;
	kyty_cpu_read(kyty_cpu_get_sp() + 8, &align, sizeof(align)); // 7th argument is on the stack
	*r = MapMemory(a[0], a[1], static_cast<int>(a[3]), a[4], align, VmaKind::Direct, a[5],
	               static_cast<int>(a[2]), "anon");
	return Action::Return;
}

uint64_t UnmapMemory(uint64_t addr, uint64_t len) {
	if (len == 0 || (addr & (kPage16k - 1)) != 0) {
		return kErrInval;
	}
	len = Align(len, kPage16k);
	VmaRemove(addr, len);
	kyty_cpu_unmap(addr, len);
	return kOk;
}
Action Munmap(const uint64_t* a, uint64_t* r) { // sceKernelMunmap(addr, len)
	*r = UnmapMemory(a[0], a[1]);
	return Action::Return;
}
Action PosixMunmap(const uint64_t* a, uint64_t* r) {
	*r = UnmapMemory(a[0], a[1]) == kOk ? 0 : static_cast<uint64_t>(-1);
	return Action::Return;
}

uint64_t ProtectMemory(uint64_t addr, uint64_t len, int prot, int mtype = -1) {
	const uint64_t start = addr & ~(kPage16k - 1);
	const uint64_t size  = Align(addr + len, kPage16k) - start;
	for (auto it: VmaRange(start, size)) {
		if (it->second.kind != VmaKind::Reserved && it->second.kind != VmaKind::PoolReserved) {
			it->second.prot = prot;
			if (mtype >= 0) {
				it->second.mtype = mtype;
			}
			kyty_cpu_protect(it->first, it->second.size, CpuProt(prot));
		}
	}
	return kOk;
}
Action Mprotect(const uint64_t* a, uint64_t* r) { // (addr, len, prot)
	*r = ProtectMemory(a[0], a[1], static_cast<int>(a[2]));
	return Action::Return;
}
Action PosixMprotect(const uint64_t* a, uint64_t* r) {
	ProtectMemory(a[0], a[1], static_cast<int>(a[2]));
	*r = 0;
	return Action::Return;
}
Action Mtypeprotect(const uint64_t* a, uint64_t* r) { // (addr, len, type, prot)
	*r = ProtectMemory(a[0], a[1], static_cast<int>(a[3]), static_cast<int>(a[2]));
	return Action::Return;
}

// sceKernelReserveVirtualRange(void** addr, len, flags, alignment)
uint64_t ReserveRange(uint64_t addr_ptr, uint64_t len, uint64_t flags, uint64_t alignment,
                      VmaKind kind) {
	if (addr_ptr == 0 || len == 0 || (len & (kPage16k - 1)) != 0) {
		return kErrInval;
	}
	if (alignment != 0 && ((alignment & (alignment - 1)) != 0 || (alignment & (kPage16k - 1)) != 0)) {
		return kErrInval;
	}
	uint64_t addr = Read64(addr_ptr);
	if ((flags & kMapFixed) != 0) {
		if (addr == 0 || (addr & (kPage16k - 1)) != 0) {
			return kErrInval;
		}
		if ((flags & kMapNoOverwrite) != 0 && VmaOverlaps(addr, len)) {
			return kErrNomem;
		}
	} else {
		addr = FindFree(addr, len, alignment != 0 ? alignment : kPage16k);
		if (addr == 0) {
			return kErrNomem;
		}
	}
	if (kyty_cpu_map(addr, len, 0) != 0) {
		return kErrNomem;
	}
	Vma v;
	v.kind = kind;
	v.name = "anon";
	VmaAdd(addr, len, std::move(v));
	return Write64(addr_ptr, addr) ? kOk : kErrInval;
}
Action ReserveVirtualRange(const uint64_t* a, uint64_t* r) {
	*r = ReserveRange(a[0], a[1], a[2], a[3], VmaKind::Reserved);
	return Action::Return;
}

Action QueryMemoryProtection(const uint64_t* a, uint64_t* r) { // (addr, void** start, void** end, int* prot)
	const auto* v = VmaFind(a[0]);
	if (v == nullptr) {
		*r = kErrAcces;
		return Action::Return;
	}
	if (a[1] != 0) Write64(a[1], v->first);
	if (a[2] != 0) Write64(a[2], v->first + v->second.size);
	if (a[3] != 0) Write32(a[3], static_cast<uint32_t>(v->second.prot));
	*r = kOk;
	return Action::Return;
}

// sceKernelVirtualQuery(addr, flags, VirtualQueryInfo* info, info_size): 72 bytes of start, end,
// offset, protection, memory type, kind bits and name.
Action VirtualQuery(const uint64_t* a, uint64_t* r) {
	if (a[2] == 0 || a[3] != 72 || a[1] > 1) {
		*r = kErrInval;
		return Action::Return;
	}
	const auto* v = VmaFind(a[0], a[1] == 1);
	if (v == nullptr) {
		*r = kErrAcces;
		return Action::Return;
	}
	uint8_t info[72] = {};
	const Vma& m     = v->second;
	const uint64_t start = v->first, end = v->first + m.size;
	const int32_t  prot = m.kind == VmaKind::Reserved || m.kind == VmaKind::PoolReserved ? 0 : m.prot;
	std::memcpy(info, &start, 8);
	std::memcpy(info + 8, &end, 8);
	std::memcpy(info + 16, &m.offset, 8);
	std::memcpy(info + 24, &prot, 4);
	std::memcpy(info + 28, &m.mtype, 4);
	const uint32_t bits = (m.kind == VmaKind::Flexible ? 1u : 0u) | (m.kind == VmaKind::Direct ? 2u : 0u) |
	                      (m.kind == VmaKind::Stack ? 4u : 0u) | (IsPooledKind(m.kind) ? 8u : 0u) |
	                      (m.kind == VmaKind::Pooled ? 16u : 0u);
	std::memcpy(info + 32, &bits, 4);
	std::memcpy(info + 36, m.name.c_str(), std::min<size_t>(m.name.size(), 31));
	*r = kyty_cpu_write(a[2], info, sizeof(info)) == 0 ? kOk : kErrFault;
	return Action::Return;
}

Action SetVirtualRangeName(const uint64_t* a, uint64_t* r) { // (addr, len, name)
	const std::string name = ReadString(a[2], 31);
	for (auto it: VmaRange(a[0], Align(a[1], kPage16k))) {
		it->second.name = name;
	}
	*r = kOk;
	return Action::Return;
}
Action ClearVirtualRangeName(const uint64_t* a, uint64_t* r) { // (addr, len)
	for (auto it: VmaRange(a[0], Align(a[1], kPage16k))) {
		it->second.name = "anon";
	}
	*r = kOk;
	return Action::Return;
}

Action IsStack(const uint64_t* a, uint64_t* r) { // (addr, void** start, void** end)
	const auto* v = VmaFind(a[0]);
	const bool stack = v != nullptr && v->second.kind == VmaKind::Stack;
	if (a[1] != 0) Write64(a[1], stack ? v->first : 0);
	if (a[2] != 0) Write64(a[2], stack ? v->first + v->second.size : 0);
	*r = kOk;
	return Action::Return;
}

Action AvailableFlexibleMemorySize(const uint64_t* a, uint64_t* r) { // (size_t* size)
	*r = a[0] != 0 && Write64(a[0], kFlexibleSize - std::min(kFlexibleSize, g_flexible_used)) ? kOk : kErrInval;
	return Action::Return;
}
Action ConfiguredFlexibleMemorySize(const uint64_t* a, uint64_t* r) {
	*r = a[0] != 0 && Write64(a[0], kFlexibleSize) ? kOk : kErrInval;
	return Action::Return;
}

Action GetDirectMemorySize(const uint64_t* /*a*/, uint64_t* r) {
	*r = kDirectMemorySize;
	return Action::Return;
}
// Free ranges, merged with their neighbours (AddFreeRange and RemoveFreeRange in
// src/kernel/memory.cpp).
void FreeRangeRemove(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	const uint64_t end = start + size;
	auto           it  = ranges.upper_bound(start);
	if (it != ranges.begin()) {
		--it;
	}
	while (it != ranges.end() && it->first < end) {
		const uint64_t range_start = it->first, range_end = it->first + it->second;
		if (range_end <= start) {
			++it;
			continue;
		}
		it = ranges.erase(it);
		if (range_start < start) {
			ranges.emplace(range_start, start - range_start);
		}
		if (end < range_end) {
			it = ranges.emplace(end, range_end - end).first;
		}
	}
}
void FreeRangeAdd(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	uint64_t end  = start + size;
	auto     next = ranges.lower_bound(start);
	if (next != ranges.begin()) {
		auto prev = std::prev(next);
		if (prev->first + prev->second >= start) {
			start = prev->first;
			end   = std::max(end, prev->first + prev->second);
			next  = ranges.erase(prev);
		}
	}
	while (next != ranges.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = ranges.erase(next);
	}
	ranges.emplace(start, end - start);
}
// `pos` rounded up to `alignment` (any value; 0 or 1 leaves it), or false past the end of the
// address space (GetAlignedPos).
bool AlignUpTo(uint64_t pos, uint64_t alignment, uint64_t* out) {
	const uint64_t rem  = alignment > 1 ? pos % alignment : 0;
	const uint64_t step = rem != 0 ? alignment - rem : 0;
	if (step > UINT64_MAX - pos) {
		return false;
	}
	*out = pos + step;
	return true;
}

// Direct memory, as KytyPS5's PhysicalMemory::Alloc: the first free range in
// [search_start, search_end) with room for `len` bytes at the alignment. EAGAIN when there is none.
// Lengths are whole 16 KiB pages.
uint64_t AllocatePhysical(uint64_t search_start, uint64_t search_end, uint64_t len, uint64_t alignment,
                          int type, uint64_t out) {
	if (len == 0 || out == 0) {
		return kErrInval;
	}
	len        = Align(len, kPage16k);
	alignment  = alignment == 0 ? kPage16k : Align(alignment, kPage16k); // ranges stay whole pages
	search_end = std::min(search_end, kDirectMemorySize);
	if (search_start >= search_end) {
		return kErrAgain;
	}
	auto it = g_direct_free.upper_bound(search_start);
	if (it != g_direct_free.begin()) {
		--it;
	}
	for (; it != g_direct_free.end() && it->first < search_end; ++it) {
		const uint64_t range_end = std::min(it->first + it->second, search_end);
		uint64_t       pos       = 0;
		if (!AlignUpTo(std::max(it->first, search_start), alignment, &pos) || pos > range_end ||
		    len > range_end - pos) {
			continue;
		}
		if (!Write64(out, pos)) {
			return kErrInval;
		}
		FreeRangeRemove(g_direct_free, pos, len);
		g_direct[pos] = {len, type};
		return kOk;
	}
	return kErrAgain;
}
// The checks sceKernelAllocateDirectMemory makes first (AllocateDirectMemory).
bool BadDirectRequest(uint64_t search_start, uint64_t search_end, uint64_t len, uint64_t alignment) {
	return static_cast<int64_t>(search_start) < 0 || search_end <= search_start || len == 0 ||
	       (len & (kPage16k - 1)) != 0 || (alignment & (kPage16k - 1)) != 0;
}
Action AllocateDirectMemory(const uint64_t* a, uint64_t* r) { // (start, end, len, align, type, *out)
	*r = BadDirectRequest(a[0], a[1], a[2], a[3]) || a[5] == 0
	         ? kErrInval
	         : AllocatePhysical(a[0], a[1], a[2], a[3], static_cast<int>(a[4]), a[5]);
	return Action::Return;
}
Action AllocateMainDirectMemory(const uint64_t* a, uint64_t* r) { // (len, align, type, *out)
	*r = BadDirectRequest(0, kDirectMemorySize, a[0], a[1]) || a[3] == 0
	         ? kErrInval
	         : AllocatePhysical(0, kDirectMemorySize, a[0], a[1], static_cast<int>(a[2]), a[3]);
	return Action::Return;
}
// The largest free range in [start, end) at the alignment (PhysicalMemory::Available).
Action AvailableDirectMemorySize(const uint64_t* a, uint64_t* r) { // (start, end, align, *addr, *size)
	if (a[3] == 0 || a[4] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	Write64(a[3], 0);
	Write64(a[4], 0);
	if (static_cast<int64_t>(a[0]) < 0 || static_cast<int64_t>(a[1]) < 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const uint64_t end       = std::min(a[1], kDirectMemorySize);
	uint64_t       best_addr = 0, best_size = 0;
	auto           it        = g_direct_free.upper_bound(a[0]);
	if (it != g_direct_free.begin()) {
		--it;
	}
	for (; a[0] < end && it != g_direct_free.end() && it->first < end; ++it) {
		const uint64_t range_end = std::min(it->first + it->second, end);
		uint64_t       pos       = 0;
		if (AlignUpTo(std::max(it->first, a[0]), a[2], &pos) && pos < range_end && range_end - pos > best_size) {
			best_addr = pos;
			best_size = range_end - pos;
		}
	}
	if (best_size == 0) {
		*r = kErrNomem;
		return Action::Return;
	}
	Write64(a[3], best_addr);
	Write64(a[4], best_size);
	*r = kOk;
	return Action::Return;
}
// Takes [start, start + len) of direct memory back (PhysicalMemory::Release): the blocks it
// covers are cut to what is left of them, the range is free again, and every mapping of it is
// unmapped, as UnmapMemoryOwners does. A checked release fails with ENOENT, changing nothing,
// when part of the range isn't allocated; an unchecked one skips those parts.
uint64_t ReleasePhysical(uint64_t start, uint64_t len, bool checked) {
	if (static_cast<int64_t>(start) < 0 || (start & (kPage16k - 1)) != 0 || (len & (kPage16k - 1)) != 0) {
		return kErrInval;
	}
	if (len == 0) {
		return kOk;
	}
	const uint64_t end = start + len;
	auto           it  = g_direct.upper_bound(start);
	if (it != g_direct.begin() && std::prev(it)->first + std::prev(it)->second.first > start) {
		--it;
	}
	if (checked) {
		uint64_t covered = start;
		for (auto c = it; c != g_direct.end() && c->first < end; ++c) {
			if (c->first > covered) {
				return kErrNoent;
			}
			covered = std::max(covered, c->first + c->second.first);
		}
		if (covered < end) {
			return kErrNoent;
		}
	}
	std::vector<std::pair<uint64_t, uint64_t>> freed; // parts that were allocated
	while (it != g_direct.end() && it->first < end) {
		const uint64_t b_start = it->first, b_end = it->first + it->second.first;
		const int      type    = it->second.second;
		it                     = g_direct.erase(it);
		if (b_start < start) {
			g_direct[b_start] = {start - b_start, type};
		}
		if (end < b_end) {
			it = g_direct.emplace(end, std::make_pair(b_end - end, type)).first;
		}
		const uint64_t lo = std::max(b_start, start), hi = std::min(b_end, end);
		FreeRangeAdd(g_direct_free, lo, hi - lo);
		freed.emplace_back(lo, hi);
	}
	// Mappings of the freed memory go away with it.
	std::vector<std::pair<uint64_t, uint64_t>> unmap; // virtual start, size
	for (const auto& [va, v]: g_vmas) {
		if (v.kind != VmaKind::Direct) {
			continue;
		}
		for (const auto& [lo, hi]: freed) {
			const uint64_t from = std::max(lo, v.offset), to = std::min(hi, v.offset + v.size);
			if (from < to) {
				unmap.emplace_back(va + (from - v.offset), to - from);
			}
		}
	}
	for (const auto& [va, size]: unmap) {
		VmaRemove(va, size);
		kyty_cpu_unmap(va, size);
	}
	return kOk;
}
Action ReleaseDirectMemory(const uint64_t* a, uint64_t* r) { // (start, len)
	*r = ReleasePhysical(a[0], a[1], false);
	return Action::Return;
}
Action CheckedReleaseDirectMemory(const uint64_t* a, uint64_t* r) { // (start, len)
	*r = ReleasePhysical(a[0], a[1], true);
	return Action::Return;
}
// sceKernelDirectMemoryQuery(offset, flags, {int64 start, end; int type}*, info_size)
Action DirectMemoryQuery(const uint64_t* a, uint64_t* r) {
	if (a[1] > 1 || a[3] != 24 || a[2] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	auto it = g_direct.upper_bound(a[0]);
	if (it != g_direct.begin() && a[0] < std::prev(it)->first + std::prev(it)->second.first) {
		--it;
	} else if (a[1] == 0 || it == g_direct.end()) {
		*r = kErrAcces;
		return Action::Return;
	}
	uint8_t info[24] = {};
	const uint64_t end  = it->first + it->second.first;
	const int32_t  type = it->second.second;
	std::memcpy(info, &it->first, 8);
	std::memcpy(info + 8, &end, 8);
	std::memcpy(info + 16, &type, 4);
	*r = kyty_cpu_write(a[2], info, sizeof(info)) == 0 ? kOk : kErrFault;
	return Action::Return;
}

// KernelBatchMapEntry: start, offset, length, protection (u8), type (u8), reserved, operation.
uint64_t BatchMapImpl(uint64_t entries, uint64_t num, uint64_t out, uint64_t flags) {
	if (entries == 0 || static_cast<int64_t>(num) < 0) {
		return kErrInval;
	}
	uint64_t result = kOk;
	uint32_t done   = 0;
	for (; done < num; done++) {
		const uint64_t e = entries + done * 32ull;
		const uint64_t start = Read64(e), offset = Read64(e + 8), length = Read64(e + 16);
		uint8_t        prot_type[2] = {};
		kyty_cpu_read(e + 24, prot_type, 2);
		const int32_t op = static_cast<int32_t>(Read32(e + 28));
		if (length == 0 || op < 0 || op > 4) {
			result = kErrInval;
			break;
		}
		switch (op) {
			case 0: // map direct; the address goes back into the entry
				result = MapMemory(e, length, prot_type[0], flags, 0, VmaKind::Direct, offset,
				                   DirectType(offset), "anon");
				break;
			case 1: result = UnmapMemory(start, length); break;
			case 2: result = ProtectMemory(start, length, prot_type[0]); break;
			case 3:
				result = MapMemory(e, length, prot_type[0], flags, 0, VmaKind::Flexible, 0, 0, "anon");
				break;
			case 4: result = ProtectMemory(start, length, prot_type[0], prot_type[1]); break;
		}
		if (result != kOk) {
			break;
		}
	}
	if (out != 0) {
		Write32(out, done);
	}
	return result;
}
Action BatchMap(const uint64_t* a, uint64_t* r) { // (entries, num, int* num_out)
	*r = BatchMapImpl(a[0], a[1], a[2], kMapFixed);
	return Action::Return;
}
Action BatchMap2(const uint64_t* a, uint64_t* r) { // (entries, num, int* num_out, flags)
	*r = BatchMapImpl(a[0], a[1], a[2], a[3]);
	return Action::Return;
}

// Memory pools: Expand adds direct memory to the pool, Reserve sets addresses aside, Commit maps
// pool memory there and Decommit takes it away again.
Action MemoryPoolExpand(const uint64_t* a, uint64_t* r) { // (start, end, len, align, int64* out)
	const uint64_t align = a[3];
	if (static_cast<int64_t>(a[0]) < 0 || a[1] <= a[0] || a[2] == 0 || (a[2] & 0xffff) != 0 || a[4] == 0 ||
	    (align != 0 && ((align & (align - 1)) != 0 || (align & 0xffff) != 0))) {
		*r = kErrInval;
		return Action::Return;
	}
	if (a[1] - a[0] < a[2]) {
		*r = kErrNomem;
		return Action::Return;
	}
	*r = AllocatePhysical(a[0], a[1], a[2], align != 0 ? align : 0x10000, 0, a[4]);
	if (*r == kOk) {
		g_pool_size += a[2];
	} else if (*r == kErrAgain) {
		*r = kErrNomem; // KernelMemoryPoolExpand
	}
	return Action::Return;
}
Action MemoryPoolReserve(const uint64_t* a, uint64_t* r) { // (addr_in, len, align, flags, void** out)
	if (a[4] == 0 || a[1] == 0 || (a[1] & 0x1fffff) != 0) {
		*r = kErrInval;
		return Action::Return;
	}
	Write64(a[4], a[0]);
	*r = ReserveRange(a[4], a[1], a[3], a[2] != 0 ? a[2] : 0x200000, VmaKind::PoolReserved);
	return Action::Return;
}
uint64_t PoolCommit(uint64_t addr, uint64_t len, int type, int prot) {
	if (addr == 0 || len == 0 || (len & 0xffff) != 0 || (addr & 0xffff) != 0 || (prot & 4) != 0) {
		return kErrInval;
	}
	for (auto it: VmaRange(addr, len)) {
		if (!IsPooledKind(it->second.kind)) {
			return kErrInval;
		}
	}
	if (kyty_cpu_map(addr, len, CpuProt(prot)) != 0) {
		return kErrNomem;
	}
	Vma v;
	v.kind  = VmaKind::Pooled;
	v.prot  = prot;
	v.mtype = type;
	v.name  = "anon";
	VmaAdd(addr, len, std::move(v));
	return kOk;
}
uint64_t PoolDecommit(uint64_t addr, uint64_t len) {
	if (addr == 0 || len == 0 || (len & 0xffff) != 0 || (addr & 0xffff) != 0) {
		return kErrInval;
	}
	for (auto it: VmaRange(addr, len)) {
		if (!IsPooledKind(it->second.kind)) {
			return kErrAcces;
		}
	}
	kyty_cpu_map(addr, len, 0);
	Vma v;
	v.kind = VmaKind::PoolReserved;
	v.name = "anon";
	VmaAdd(addr, len, std::move(v));
	return kOk;
}
Action MemoryPoolCommit(const uint64_t* a, uint64_t* r) { // (addr, len, type, prot, flags)
	*r = PoolCommit(a[0], a[1], static_cast<int>(a[2]), static_cast<int>(a[3]));
	return Action::Return;
}
Action MemoryPoolDecommit(const uint64_t* a, uint64_t* r) { // (addr, len, flags)
	*r = PoolDecommit(a[0], a[1]);
	return Action::Return;
}
// KernelMemoryPoolBatchEntry: op, flags, then the operation's arguments (32 bytes in all).
Action MemoryPoolBatch(const uint64_t* a, uint64_t* r) { // (entries, num, int* num_out, flags)
	if (a[0] == 0 || static_cast<int64_t>(a[1]) < 0) {
		*r = kErrInval;
		return Action::Return;
	}
	uint64_t result = kOk;
	uint32_t done   = 0;
	for (; done < a[1]; done++) {
		const uint64_t e  = a[0] + done * 32ull;
		const uint32_t op = Read32(e);
		const uint64_t addr = Read64(e + 8), len = Read64(e + 16);
		uint8_t        prot_type[2] = {};
		kyty_cpu_read(e + 24, prot_type, 2);
		switch (op) {
			case 1: result = PoolCommit(addr, len, prot_type[1], prot_type[0]); break;
			case 2: result = PoolDecommit(addr, len); break;
			case 3: result = ProtectMemory(addr, len, prot_type[0]); break;
			case 4: result = ProtectMemory(addr, len, prot_type[0], prot_type[1]); break;
			default: result = kErrInval; break;
		}
		if (result != kOk) {
			break;
		}
	}
	if (a[2] != 0) {
		Write32(a[2], done);
	}
	*r = result;
	return Action::Return;
}
Action MemoryPoolGetBlockStats(const uint64_t* a, uint64_t* r) { // (stats*, size)
	const int32_t stats[4] = {static_cast<int32_t>((g_pool_size - std::min(g_pool_size, g_pool_committed)) / 0x10000), 0,
	                          static_cast<int32_t>(g_pool_committed / 0x10000), 0};
	*r = a[0] == 0 && a[1] != 0 ? kErrFault
	     : kyty_cpu_write(a[0], stats, std::min<uint64_t>(a[1], sizeof(stats))) == 0 || a[1] == 0 ? kOk
	                                                                                             : kErrFault;
	return Action::Return;
}

// The page table use KytyPS5 reports: plenty free.
Action GetPageTableStats(const uint64_t* a, uint64_t* r) { // (int* cpu_total, cpu_avail, gpu_total, gpu_avail)
	const uint32_t values[4] = {0x100000, 0xf0000, 0x100000, 0xf0000};
	for (int i = 0; i < 4; i++) {
		if (a[i] != 0) Write32(a[i], values[i]);
	}
	*r = kOk;
	return Action::Return;
}

// Partially resident texture apertures: remembered and given back.
std::array<std::pair<uint64_t, uint64_t>, 3> g_prt_apertures {};
Action SetPrtAperture(const uint64_t* a, uint64_t* r) { // (index, addr, len)
	if (a[0] >= g_prt_apertures.size()) {
		*r = kErrInval;
		return Action::Return;
	}
	g_prt_apertures[a[0]] = {a[1], a[2]};
	*r = kOk;
	return Action::Return;
}
Action GetPrtAperture(const uint64_t* a, uint64_t* r) { // (index, void** addr, size_t* len)
	if (a[0] >= g_prt_apertures.size()) {
		*r = kErrInval;
		return Action::Return;
	}
	Write64(a[1], g_prt_apertures[a[0]].first);
	Write64(a[2], g_prt_apertures[a[0]].second);
	*r = kOk;
	return Action::Return;
}

// The libc heap's trace hooks (LibcHeapGetTraceInfo in src/libs/libC.cpp): a 32-byte info whose
// pointers at 16 and 24 go to a mask and a 64-entry table that stay zero.
uint64_t g_heap_trace_mask = 0, g_heap_trace_table = 0;
Action LibcHeapGetTraceInfo(const uint64_t* a, uint64_t* r) {
	if (g_heap_trace_mask == 0) {
		g_heap_trace_mask  = NewObject(8);
		g_heap_trace_table = NewObject(64 * 8);
	}
	*r = a[0] != 0 && Write64(a[0] + 16, g_heap_trace_mask) && Write64(a[0] + 24, g_heap_trace_table)
	         ? kOk
	         : kErrInval;
	return Action::Return;
}

// LibcInternalExtCxaThreadAtexit(destructor, object, module_id): runs when the thread ends.
Action CxaThreadAtexit(const uint64_t* a, uint64_t* r) {
	Cur().atexit.emplace_back(a[0], a[1]);
	*r = kOk;
	return Action::Return;
}

// --- Other libkernel functions (src/libs/libKernel.cpp, src/kernel/pthread.cpp) ---

Action ClockGetres(const uint64_t* a, uint64_t* r) { // (clock, timespec*): microsecond timers
	*r = a[1] == 0 ? kErrFault : Write64(a[1], 0) && Write64(a[1] + 8, 1000) ? kOk : kErrFault;
	return Action::Return;
}
// The browser's time zone, as KernelGettimezone works it out.
struct ZoneInfo {
	int32_t minutes_west = 0;
	int32_t dst_seconds  = 0;
};
ZoneInfo LocalZone() {
	const time_t now = time(nullptr);
	struct tm    local {}, utc {};
	localtime_r(&now, &local);
	gmtime_r(&now, &utc);
	utc.tm_isdst = local.tm_isdst;
	ZoneInfo z;
	z.dst_seconds  = local.tm_isdst > 0 ? 3600 : 0;
	z.minutes_west = static_cast<int32_t>((mktime(&utc) - mktime(&local)) / 60) + z.dst_seconds / 60;
	return z;
}
Action Gettimezone(const uint64_t* a, uint64_t* r) { // (struct timezone* {minuteswest, dsttime})
	const ZoneInfo z = LocalZone();
	*r = a[0] != 0 && Write32(a[0], static_cast<uint32_t>(z.minutes_west)) && Write32(a[0] + 4, z.dst_seconds != 0)
	         ? kOk
	         : kErrFault;
	return Action::Return;
}
// sceKernelConvertLocaltimeToUtc(local, reserved, time_t* utc, timezone*, int* dst_seconds)
Action ConvertLocaltimeToUtc(const uint64_t* a, uint64_t* r) {
	if (a[3] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	const ZoneInfo z = LocalZone();
	Write32(a[3], static_cast<uint32_t>(z.minutes_west));
	Write32(a[3] + 4, z.dst_seconds != 0);
	if (a[2] != 0) {
		Write64(a[2], a[0] + static_cast<int64_t>(z.minutes_west) * 60 - z.dst_seconds);
	}
	if (a[4] != 0) {
		Write32(a[4], static_cast<uint32_t>(z.dst_seconds));
	}
	*r = kOk;
	return Action::Return;
}
// sceKernelConvertUtcToLocaltime(utc, time_t* local, SceKernelTimesec* {t, west_sec, dst_sec}, u64* dst)
Action ConvertUtcToLocaltime(const uint64_t* a, uint64_t* r) {
	const ZoneInfo z    = LocalZone();
	const int64_t  west = static_cast<int64_t>(z.minutes_west) * 60;
	if (a[1] != 0) {
		Write64(a[1], a[0] - west + z.dst_seconds);
	}
	if (a[2] != 0) {
		Write64(a[2], a[0]);
		Write32(a[2] + 8, static_cast<uint32_t>(-west));
		Write32(a[2] + 12, static_cast<uint32_t>(z.dst_seconds));
	}
	if (a[3] != 0) {
		Write64(a[3], static_cast<uint64_t>(z.dst_seconds));
	}
	*r = kOk;
	return Action::Return;
}
Action DebugRaiseException(const uint64_t* a, uint64_t* r) { // (code, code2): a failed assert
	std::printf("sceKernelDebugRaiseException(0x%x, 0x%x) in %s\n", static_cast<uint32_t>(a[0]),
	            static_cast<uint32_t>(a[1]), CurrentThreadName().c_str());
	std::fflush(stdout);
	*r = 0;
	return Action::Return;
}
Action GetAvailableCpumask(const uint64_t* /*a*/, uint64_t* r) {
	*r = 0x1fff; // 13 cores, as KytyPS5 reports
	return Action::Return;
}
uint64_t g_gpo_bits = 0;
Action SetGpo(const uint64_t* a, uint64_t* r) {
	g_gpo_bits = static_cast<uint32_t>(a[0]);
	*r         = 0;
	return Action::Return;
}
Action GetGpi(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_gpo_bits;
	return Action::Return;
}
Action GetOperationMode(const uint64_t* a, uint64_t* r) { // (int* mode, int* submode): not Pro mode
	*r = Write32(a[0], 2) && Write32(a[1], 0) ? kOk : kErrInval;
	return Action::Return;
}
// sceKernelGetSanitizerMallocReplaceExternal and ...NewReplaceExternal: a table of replacement
// functions, all empty.
Action GetSanitizerReplace(const uint64_t* /*a*/, uint64_t* r) {
	static uint64_t table = 0;
	if (table == 0 || !IsObject(table)) {
		table = NewObject(256);
	}
	*r = table;
	return Action::Return;
}
// Exception handlers are recorded but never called: the signals they are for (SIGUSR1 from
// sceKernelRaiseException, SIGSEGV for guard pages) don't reach guest code here.
std::map<int, uint64_t> g_exception_handlers;
Action InstallExceptionHandler(const uint64_t* a, uint64_t* r) { // (signum, handler)
	const int sig = static_cast<int>(a[0]);
	if (sig <= 0 || sig >= 32) {
		*r = kErrInval;
	} else if (g_exception_handlers.count(sig) != 0 && g_exception_handlers[sig] != 0) {
		*r = kErrAgain;
	} else {
		g_exception_handlers[sig] = a[1];
		*r                        = kOk;
	}
	return Action::Return;
}
Action RemoveExceptionHandler(const uint64_t* a, uint64_t* r) {
	g_exception_handlers.erase(static_cast<int>(a[0]));
	*r = kOk;
	return Action::Return;
}
Action RaiseException(const uint64_t* a, uint64_t* r) { // (thread, signum)
	*r = a[0] == 0 || static_cast<int>(a[1]) != 30 ? kErrInval : kOk;
	return Action::Return;
}
Action UuidCreate(const uint64_t* a, uint64_t* r) { // (SceKernelUuid*): random
	if (a[0] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	uint32_t uuid[4];
	for (auto& w: uuid) {
		w = static_cast<uint32_t>(emscripten_random() * 4294967296.0);
	}
	*r = kyty_cpu_write(a[0], uuid, sizeof(uuid)) == 0 ? kOk : kErrInval;
	return Action::Return;
}
// elf_phdr_match_addr(ModuleInfo*, addr): 1 if `addr` is in the module the info describes.
Action ElfPhdrMatchAddr(const uint64_t* a, uint64_t* r) {
	ModuleView m;
	*r = a[0] != 0 && g_ctx.find_module != nullptr && g_ctx.find_module(a[1], 0, &m) &&
	             m.handle == Read32(a[0] + 264)
	         ? 1
	         : 0;
	return Action::Return;
}
Action Getargc(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_ctx.argc;
	return Action::Return;
}
Action Getargv(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_ctx.argv;
	return Action::Return;
}
// __stack_chk_fail: the program found its stack overwritten. Report where and stop.
Action StackChkFail(const uint64_t* /*a*/, uint64_t* r) {
	const uint64_t caller = Read64(kyty_cpu_get_sp());
	ModuleView     m;
	std::string    where;
	if (g_ctx.find_module != nullptr && g_ctx.find_module(caller, 0, &m)) {
		char buf[64];
		std::snprintf(buf, sizeof(buf), " (%s+0x%llx)", m.name.c_str(),
		              static_cast<unsigned long long>(caller - m.start));
		where = buf;
	}
	std::printf("Stack smashing detected: __stack_chk_fail called from 0x%llx%s in %s\n",
	            static_cast<unsigned long long>(caller), where.c_str(), CurrentThreadName().c_str());
	std::fflush(stdout);
	const uint64_t code[6] = {134};
	*r = 0;
	return Exit(code, r);
}
Action Getpid(const uint64_t* /*a*/, uint64_t* r) {
	*r = 100; // as KytyPS5
	return Action::Return;
}
Action SchedGetPriorityMax(const uint64_t* /*a*/, uint64_t* r) {
	*r = 767;
	return Action::Return;
}
Action SchedGetPriorityMin(const uint64_t* /*a*/, uint64_t* r) {
	*r = 256;
	return Action::Return;
}
// sceKernelDeleteSema and sceKernelDeleteEventFlag take the handle itself.
Action DeleteHandleValue(const uint64_t* a, uint64_t* r) {
	FreeObject(a[0]);
	*r = kOk;
	return Action::Return;
}
Action Getpagesize(const uint64_t* /*a*/, uint64_t* r) {
	*r = kPage16k;
	return Action::Return;
}
Action GetCurrentCpu(const uint64_t* /*a*/, uint64_t* r) { // sceKernelGetCurrentCpu
	*r = CurrentCore();
	return Action::Return;
}
// inet_pton(af, const char* src, void* dst) for IPv4: 1, 0 if not an address, -1 for another family.
Action InetPton(const uint64_t* a, uint64_t* r) {
	if (a[0] != 2) {
		SetErrno(47); // EAFNOSUPPORT
		*r = static_cast<uint64_t>(-1);
		return Action::Return;
	}
	const std::string src = ReadString(a[1], 64);
	unsigned          b[4] = {};
	char              tail = 0;
	if (std::sscanf(src.c_str(), "%u.%u.%u.%u%c", &b[0], &b[1], &b[2], &b[3], &tail) != 4 || b[0] > 255 ||
	    b[1] > 255 || b[2] > 255 || b[3] > 255) {
		*r = 0;
		return Action::Return;
	}
	const uint8_t out[4] = {static_cast<uint8_t>(b[0]), static_cast<uint8_t>(b[1]), static_cast<uint8_t>(b[2]),
	                        static_cast<uint8_t>(b[3])};
	*r = kyty_cpu_write(a[2], out, 4) == 0 ? 1 : 0;
	return Action::Return;
}
// inet_ntop(af, const void* src, char* dst, socklen_t size) for IPv4: dst, or null.
Action InetNtop(const uint64_t* a, uint64_t* r) {
	uint8_t b[4] = {};
	char    text[16];
	if (a[0] != 2 || kyty_cpu_read(a[1], b, 4) != 0) {
		SetErrno(47);
		*r = 0;
		return Action::Return;
	}
	const int n = std::snprintf(text, sizeof(text), "%u.%u.%u.%u", b[0], b[1], b[2], b[3]);
	if (static_cast<uint64_t>(n) + 1 > (a[3] & 0xffffffffu)) {
		SetErrno(28); // ENOSPC
		*r = 0;
		return Action::Return;
	}
	*r = kyty_cpu_write(a[2], text, static_cast<uint64_t>(n) + 1) == 0 ? a[2] : 0;
	return Action::Return;
}
// socket(): there is no network in the browser build.
Action PosixSocket(const uint64_t* /*a*/, uint64_t* r) {
	SetErrno(50); // ENETDOWN
	*r = static_cast<uint64_t>(-1);
	return Action::Return;
}
// mmap(addr, len, prot, flags, fd, offset): anonymous memory is flexible memory (Posix::mmap).
constexpr uint64_t kScratch = kObjects + 0x200; // a word the handlers use to pass an address
Action PosixMmap(const uint64_t* a, uint64_t* r) {
	constexpr uint64_t kMapSharing = 0x3, kMapAnon = 0x1000;
	if ((a[3] & kMapAnon) == 0 || static_cast<int32_t>(a[4]) != -1) {
		SetErrno(19); // ENODEV: file mappings aren't supported
		*r = static_cast<uint64_t>(-1);
		return Action::Return;
	}
	Write64(kScratch, a[0]);
	const uint64_t v = MapMemory(kScratch, Align(a[1], kPage16k), static_cast<int>(a[2]),
	                             a[3] & ~(kMapSharing | kMapAnon), 0, VmaKind::Flexible, 0, 0, "anon");
	if (v != kOk) {
		SetErrno(static_cast<int>(v & 0xffu));
		*r = static_cast<uint64_t>(-1);
	} else {
		*r = Read64(kScratch);
	}
	return Action::Return;
}

// --- Files, on the in-browser file system where the game folder is mounted at /app0 ---

std::map<std::string, std::string> g_mounts; // guest mount point -> browser directory

// Paths the program looked for that weren't there (open, stat), with how often: for the reports.
std::map<std::string, uint64_t> g_missing_paths;
constexpr size_t                kMaxMissingPaths = 64;

// The path with "." and ".." resolved and repeated slashes dropped.
std::string NormalizedPath(const std::string& path) {
	std::vector<std::string> parts;
	size_t                   at = 0;
	while (at <= path.size()) {
		const size_t      slash = std::min(path.find('/', at), path.size());
		const std::string part  = path.substr(at, slash - at);
		if (part == "..") {
			if (!parts.empty()) {
				parts.pop_back();
			}
		} else if (!part.empty() && part != ".") {
			parts.push_back(part);
		}
		at = slash + 1;
	}
	std::string out;
	for (const auto& part: parts) {
		out += "/" + part;
	}
	return out.empty() ? "/" : out;
}
std::string Lowercase(std::string s) {
	for (char& c: s) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return s;
}
bool AppPathExists(const std::string& path) {
	return g_lazy.count(path) != 0 || IsLazyDir(path) || ::access(path.c_str(), F_OK) == 0;
}
// Every file and directory of the game folder, by its lowercased path; rebuilt when files are added.
std::unordered_map<std::string, std::string> g_app_paths_lower;
size_t                                       g_app_paths_built_for = SIZE_MAX; // g_lazy.size() then
std::string FindAppPathIgnoringCase(const std::string& path) {
	if (g_app_paths_built_for != g_lazy.size()) {
		g_app_paths_lower.clear();
		auto add = [&](const std::string& p) {
			for (size_t slash = p.find('/', 1); slash != std::string::npos; slash = p.find('/', slash + 1)) {
				g_app_paths_lower.emplace(Lowercase(p.substr(0, slash)), p.substr(0, slash));
			}
			g_app_paths_lower.emplace(Lowercase(p), p);
		};
		for (const auto& [p, size]: g_lazy) {
			add(p);
		}
		std::error_code ec;
		for (auto it = std::filesystem::recursive_directory_iterator("/app0", ec);
		     !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
			add(it->path().string());
		}
		g_app_paths_built_for = g_lazy.size();
	}
	auto it = g_app_paths_lower.find(Lowercase(path));
	return it != g_app_paths_lower.end() ? it->second : std::string();
}
// A game folder path as the program spells it, as the folder spells it: KytyPS5 runs on Windows,
// where letter case doesn't matter and "." and ".." resolve, so games that open files that way
// work there.
std::string AppPath(const std::string& path) {
	if (AppPathExists(path)) {
		return path;
	}
	const std::string normal = NormalizedPath(path);
	if (normal != path && AppPathExists(normal)) {
		return normal;
	}
	const std::string found = FindAppPathIgnoringCase(normal);
	return found.empty() ? path : found;
}

std::string HostPath(const std::string& guest) {
	if (guest.rfind("/app0", 0) == 0) {
		return AppPath(guest);
	}
	if (guest == "/hostapp" || guest.rfind("/hostapp/", 0) == 0) {
		return AppPath("/app0" + guest.substr(8)); // KytyPS5 mounts the game folder here too
	}
	for (const auto& [point, dir]: g_mounts) {
		if (guest == point || guest.rfind(point + "/", 0) == 0) {
			return dir + guest.substr(point.size());
		}
	}
	return "/ps5" + guest; // /download0, /temp0, /data, ... live under /ps5 in the browser
}
int OpenFlags(uint64_t f) {
	// FreeBSD flags to Emscripten (Linux) flags.
	int out = static_cast<int>(f & 3u);
	out |= (f & 0x8u) != 0 ? O_APPEND : 0;
	out |= (f & 0x200u) != 0 ? O_CREAT : 0;
	out |= (f & 0x400u) != 0 ? O_TRUNC : 0;
	out |= (f & 0x800u) != 0 ? O_EXCL : 0;
	out |= (f & 0x20000u) != 0 ? O_DIRECTORY : 0;
	return out;
}
// A host (Linux numbering) errno as an SCE error, which uses FreeBSD's numbers.
uint64_t KernelErrno(int e) {
	int bsd = 22; // EINVAL
	switch (e) {
		case EPERM: bsd = 1; break;
		case ENOENT: bsd = 2; break;
		case EIO: bsd = 5; break;
		case EBADF: bsd = 9; break;
		case ENOMEM: bsd = 12; break;
		case EACCES: bsd = 13; break;
		case EBUSY: bsd = 16; break;
		case EEXIST: bsd = 17; break;
		case EXDEV: bsd = 18; break;
		case ENOTDIR: bsd = 20; break;
		case EISDIR: bsd = 21; break;
		case ENOSPC: bsd = 28; break;
		case EROFS: bsd = 30; break;
		case EAGAIN: bsd = 35; break;
		case ENAMETOOLONG: bsd = 63; break;
		case ENOTEMPTY: bsd = 66; break;
		default: break;
	}
	return 0x80020000u | static_cast<uint32_t>(bsd);
}
constexpr uint64_t kErrRofs = 0x8002001Eu;

// Open directories: their entries as FreeBSD dirents in 512-byte blocks (PackDirents in
// src/kernel/fileSystem.cpp), read with getdents or read.
struct DirFd {
	std::vector<uint8_t> dirents;
	uint64_t             pos = 0;
};
std::unordered_map<int, DirFd> g_dir_fds;
constexpr uint64_t             kDirBlock = 512;

uint16_t Read16From(const std::vector<uint8_t>& v, uint64_t off) {
	uint16_t x = 0;
	std::memcpy(&x, v.data() + off, 2);
	return x;
}
bool IsDir(const std::string& path) {
	struct stat st {};
	return IsLazyDir(path) || (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}
std::vector<uint8_t> ListDir(const std::string& path) {
	std::map<std::string, bool> entries; // name -> is a file
	const std::string           prefix = path.back() == '/' ? path : path + "/";
	for (auto it = g_lazy.lower_bound(prefix); it != g_lazy.end() && it->first.rfind(prefix, 0) == 0; ++it) {
		const std::string rest  = it->first.substr(prefix.size());
		const size_t      slash = rest.find('/');
		entries.emplace(rest.substr(0, slash), slash == std::string::npos);
	}
	std::error_code ec;
	for (const auto& e: std::filesystem::directory_iterator(path, ec)) {
		entries.emplace(e.path().filename().string(), !e.is_directory());
	}
	std::vector<uint8_t> out;
	uint64_t             offset = 0, last = 0;
	for (const auto& [name, is_file]: entries) {
		if (name.empty() || name.size() > 255) {
			continue;
		}
		const uint64_t reclen = Align(8 + name.size() + 1, 4);
		if (offset + reclen > out.size()) {
			if (!out.empty()) { // the last entry of a block takes up its rest
				const uint16_t len = static_cast<uint16_t>(Read16From(out, last) + (out.size() - offset));
				std::memcpy(out.data() + last, &len, 2);
			}
			offset = out.size();
			out.resize(offset + kDirBlock);
		}
		const uint32_t fileno = static_cast<uint32_t>(std::hash<std::string> {}(name)) | 1u;
		const uint16_t len    = static_cast<uint16_t>(reclen);
		std::memcpy(out.data() + offset, &fileno, 4);
		std::memcpy(out.data() + offset + 4, &len, 2);
		out[offset + 6] = is_file ? 8 : 4; // DT_REG, DT_DIR
		out[offset + 7] = static_cast<uint8_t>(name.size());
		std::memcpy(out.data() + offset + 8, name.c_str(), name.size() + 1);
		last = offset + 4;
		offset += reclen;
	}
	if (!out.empty()) {
		const uint16_t len = static_cast<uint16_t>(Read16From(out, last) + (out.size() - offset));
		std::memcpy(out.data() + last, &len, 2);
	}
	return out;
}
uint64_t OpenImpl(const uint64_t* a) {
	const std::string guest = ReadString(a[0]);
	const std::string path  = HostPath(guest);
	NoteCall(guest);
	const int         flags = OpenFlags(a[1]);
	if (auto it = g_lazy.find(path); it != g_lazy.end() && (flags & 3) == O_RDONLY) {
		g_lazy_fds[g_next_fd] = {path, it->second, 0};
		return static_cast<uint64_t>(g_next_fd++);
	}
	if (IsDir(path)) {
		if ((flags & 3) != O_RDONLY) {
			return KernelErrno(EISDIR);
		}
		g_dir_fds[g_next_fd] = {ListDir(path), 0};
		return static_cast<uint64_t>(g_next_fd++);
	}
	if ((flags & O_DIRECTORY) != 0) {
		if (g_lazy.count(path) != 0) {
			return KernelErrno(ENOTDIR);
		}
		NoteMissingPath(guest);
		return kErrNoent;
	}
	if ((flags & O_CREAT) != 0) {
		std::error_code ec;
		std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
	}
	const int fd = ::open(path.c_str(), flags, 0644);
	if (fd < 0) {
		if (errno == ENOENT) {
			NoteMissingPath(guest);
		}
		return KernelErrno(errno);
	}
	g_fds[g_next_fd] = fd;
	return static_cast<uint64_t>(g_next_fd++);
}
bool IsKernelError(uint64_t v) {
	return (v & 0xffffffff80000000ull) == 0x80000000ull && (v >> 32) == 0;
}
// POSIX flavour: -1 with errno set instead of an SCE error code.
uint64_t ToPosix(uint64_t v) {
	if (IsKernelError(v)) {
		SetErrno(static_cast<int>(v & 0xffu));
		return static_cast<uint64_t>(-1);
	}
	return v;
}
Action KernelOpen(const uint64_t* a, uint64_t* r) {
	*r = OpenImpl(a);
	return Action::Return;
}
Action PosixOpen(const uint64_t* a, uint64_t* r) {
	*r = ToPosix(OpenImpl(a));
	return Action::Return;
}
int HostFd(uint64_t guest_fd) {
	auto it = g_fds.find(static_cast<int>(guest_fd));
	return it == g_fds.end() ? -1 : it->second;
}
Action KernelClose(const uint64_t* a, uint64_t* r) {
	if (g_lazy_fds.erase(static_cast<int>(a[0])) != 0 || g_dir_fds.erase(static_cast<int>(a[0])) != 0) {
		*r = kOk;
		return Action::Return;
	}
	const int fd = HostFd(a[0]);
	if (fd < 0) {
		*r = kErrBadf;
		return Action::Return;
	}
	::close(fd);
	g_fds.erase(static_cast<int>(a[0]));
	*r = kOk;
	return Action::Return;
}
// read/pread. For a lazy file this asks JavaScript for the data and waits.
uint64_t ReadDir(DirFd& d, uint64_t buffer, uint64_t length) {
	const uint64_t n = d.pos < d.dirents.size() ? std::min(length, d.dirents.size() - d.pos) : 0;
	if (n != 0 && kyty_cpu_write(buffer, d.dirents.data() + d.pos, n) != 0) {
		return kErrFault;
	}
	d.pos += n;
	return n;
}
Action ReadImpl(uint64_t guest_fd, uint64_t buffer, uint64_t length, bool pread, uint64_t offset,
                bool posix, uint64_t* r) {
	if (auto it = g_dir_fds.find(static_cast<int>(guest_fd)); it != g_dir_fds.end()) {
		const uint64_t v = ReadDir(it->second, buffer, length);
		*r               = posix ? ToPosix(v) : v;
		return Action::Return;
	}
	if (auto it = g_lazy_fds.find(static_cast<int>(guest_fd)); it != g_lazy_fds.end()) {
		const uint64_t pos = pread ? offset : it->second.pos;
		const uint64_t n   = pos >= it->second.size ? 0 : std::min(length, it->second.size - pos);
		if (n == 0) {
			*r = 0;
			return Action::Return;
		}
		g_pending = {true, static_cast<int>(guest_fd), pread, posix, pos, n, buffer};
		return Action::Wait;
	}
	const int fd = HostFd(guest_fd);
	if (fd < 0) {
		*r = posix ? ToPosix(kErrBadf) : kErrBadf;
		return Action::Return;
	}
	std::vector<uint8_t> buf(length);
	const ssize_t n = pread ? ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(offset))
	                        : ::read(fd, buf.data(), buf.size());
	uint64_t v = static_cast<uint64_t>(n);
	if (n < 0 || (n > 0 && kyty_cpu_write(buffer, buf.data(), static_cast<uint64_t>(n)) != 0)) {
		v = n < 0 ? KernelErrno(errno) : kErrInval;
	}
	*r = posix ? ToPosix(v) : v;
	return Action::Return;
}
Action KernelRead(const uint64_t* a, uint64_t* r) {
	return ReadImpl(a[0], a[1], a[2], false, 0, false, r);
}
Action PosixRead(const uint64_t* a, uint64_t* r) {
	return ReadImpl(a[0], a[1], a[2], false, 0, true, r);
}
Action KernelPread(const uint64_t* a, uint64_t* r) {
	return ReadImpl(a[0], a[1], a[2], true, a[3], false, r);
}
Action PosixClose(const uint64_t* a, uint64_t* r) {
	Action act = KernelClose(a, r);
	*r = ToPosix(*r);
	return act;
}
Action KernelMkdir(const uint64_t* a, uint64_t* r) {
	const std::string path = HostPath(ReadString(a[0]));
	std::error_code ec;
	std::filesystem::create_directories(path, ec);
	*r = ec ? kErrInval : kOk;
	return Action::Return;
}
uint64_t WriteImpl(uint64_t guest_fd, uint64_t addr, uint64_t len) {
	std::vector<uint8_t> buf(len);
	if (len != 0 && kyty_cpu_read(addr, buf.data(), len) != 0) {
		return kErrInval;
	}
	if (guest_fd == 1 || guest_fd == 2) {
		std::fwrite(buf.data(), 1, buf.size(), stdout);
		std::fflush(stdout);
		return len;
	}
	const int fd = HostFd(guest_fd);
	if (fd < 0) {
		return kErrBadf;
	}
	const ssize_t n = ::write(fd, buf.data(), buf.size());
	return n < 0 ? KernelErrno(errno) : static_cast<uint64_t>(n);
}
Action KernelWrite(const uint64_t* a, uint64_t* r) {
	*r = WriteImpl(a[0], a[1], a[2]);
	return Action::Return;
}
Action PosixWrite(const uint64_t* a, uint64_t* r) {
	const uint64_t v = WriteImpl(a[0], a[1], a[2]);
	if ((v & 0xffffffff80000000ull) == 0x80000000ull) {
		SetErrno(static_cast<int>(v & 0xffu));
		*r = static_cast<uint64_t>(-1);
	} else {
		*r = v;
	}
	return Action::Return;
}
Action KernelLseek(const uint64_t* a, uint64_t* r) {
	if (auto it = g_dir_fds.find(static_cast<int>(a[0])); it != g_dir_fds.end()) {
		const int64_t pos = (a[2] == 1 ? static_cast<int64_t>(it->second.pos) : 0) + static_cast<int64_t>(a[1]);
		if (pos < 0 || a[2] > 1) {
			*r = kErrInval;
		} else {
			it->second.pos = static_cast<uint64_t>(pos);
			*r             = it->second.pos;
		}
		return Action::Return;
	}
	if (auto it = g_lazy_fds.find(static_cast<int>(a[0])); it != g_lazy_fds.end()) {
		auto&         f    = it->second;
		const int64_t base = a[2] == 0 ? 0 : a[2] == 1 ? static_cast<int64_t>(f.pos)
		                                                : static_cast<int64_t>(f.size);
		const int64_t pos  = base + static_cast<int64_t>(a[1]);
		if (pos < 0 || a[2] > 2) {
			*r = kErrInval;
		} else {
			f.pos = static_cast<uint64_t>(pos);
			*r    = f.pos;
		}
		return Action::Return;
	}
	const int fd = HostFd(a[0]);
	if (fd < 0) {
		*r = kErrBadf;
		return Action::Return;
	}
	const off_t pos = ::lseek(fd, static_cast<off_t>(a[1]), static_cast<int>(a[2]));
	*r              = pos < 0 ? KernelErrno(errno) : static_cast<uint64_t>(pos);
	return Action::Return;
}
// FreeBSD struct stat: st_mode is a u16 at 8, st_size an i64 at 72, st_blocks at 80,
// st_blksize a u32 at 88; 120 bytes in all.
uint64_t WriteStat(bool dir, int64_t size, uint64_t out) {
	uint8_t buf[120] = {};
	const uint16_t mode = static_cast<uint16_t>((dir ? 0040000 : 0100000) | 0555);
	const int64_t blocks = (size + 511) / 512;
	const uint32_t blksize = 0x10000;
	std::memcpy(buf + 8, &mode, 2);
	std::memcpy(buf + 72, &size, 8);
	std::memcpy(buf + 80, &blocks, 8);
	std::memcpy(buf + 88, &blksize, 4);
	return kyty_cpu_write(out, buf, sizeof(buf)) == 0 ? kOk : kErrInval;
}
Action KernelStat(const uint64_t* a, uint64_t* r) {
	const std::string guest = ReadString(a[0]);
	const std::string path  = HostPath(guest);
	NoteCall(guest);
	struct stat       st {};
	if (auto it = g_lazy.find(path); it != g_lazy.end()) {
		*r = WriteStat(false, static_cast<int64_t>(it->second), a[1]);
	} else if (::stat(path.c_str(), &st) == 0) {
		*r = WriteStat(S_ISDIR(st.st_mode), st.st_size, a[1]);
	} else if (IsLazyDir(path)) {
		*r = WriteStat(true, 0, a[1]);
	} else {
		NoteMissingPath(guest);
		*r = kErrNoent;
	}
	return Action::Return;
}
Action KernelFstat(const uint64_t* a, uint64_t* r) {
	if (g_dir_fds.count(static_cast<int>(a[0])) != 0) {
		*r = WriteStat(true, 0, a[1]);
		return Action::Return;
	}
	if (auto it = g_lazy_fds.find(static_cast<int>(a[0])); it != g_lazy_fds.end()) {
		*r = WriteStat(false, static_cast<int64_t>(it->second.size), a[1]);
		return Action::Return;
	}
	struct stat st {};
	const int fd = HostFd(a[0]);
	*r = fd < 0 || ::fstat(fd, &st) != 0 ? kErrBadf : WriteStat(S_ISDIR(st.st_mode), st.st_size, a[1]);
	return Action::Return;
}

// sceKernelGetdirentries(fd, buf, nbytes, int64_t* basep), sceKernelGetdents(fd, buf, nbytes):
// whole 512-byte blocks of entries; 0 at the end.
Action Getdirentries(const uint64_t* a, uint64_t* r) {
	auto it = g_dir_fds.find(static_cast<int>(a[0]));
	if (it == g_dir_fds.end()) {
		*r = g_lazy_fds.count(static_cast<int>(a[0])) != 0 || HostFd(a[0]) >= 0 ? kErrInval : kErrBadf;
		return Action::Return;
	}
	const uint64_t nbytes = a[2] & 0xffffffffu;
	if (a[1] == 0 || nbytes < kDirBlock || it->second.pos % kDirBlock != 0) {
		*r = a[1] == 0 ? kErrFault : kErrInval;
		return Action::Return;
	}
	if (a[3] != 0) {
		Write64(a[3], it->second.pos);
	}
	*r = ReadDir(it->second, a[1], nbytes & ~(kDirBlock - 1));
	return Action::Return;
}
Action Getdents(const uint64_t* a, uint64_t* r) {
	const uint64_t args[6] = {a[0], a[1], a[2], 0, 0, 0};
	return Getdirentries(args, r);
}
// Paths under /app0 are the game's own files: read-only, as on the console.
bool ReadOnly(const std::string& host_path) {
	return host_path.rfind("/app0", 0) == 0;
}
uint64_t PathCall(uint64_t guest_path, int (*fn)(const char*)) {
	const std::string path = HostPath(ReadString(guest_path));
	if (ReadOnly(path)) {
		return kErrRofs;
	}
	return fn(path.c_str()) == 0 ? kOk : KernelErrno(errno);
}
Action KernelUnlink(const uint64_t* a, uint64_t* r) {
	*r = PathCall(a[0], [](const char* p) { return ::unlink(p); });
	return Action::Return;
}
Action KernelRmdir(const uint64_t* a, uint64_t* r) {
	*r = PathCall(a[0], [](const char* p) { return ::rmdir(p); });
	return Action::Return;
}
Action KernelRename(const uint64_t* a, uint64_t* r) {
	const std::string from = HostPath(ReadString(a[0])), to = HostPath(ReadString(a[1]));
	*r = ReadOnly(from) || ReadOnly(to) ? kErrRofs : ::rename(from.c_str(), to.c_str()) == 0 ? kOk : KernelErrno(errno);
	return Action::Return;
}
Action KernelTruncate(const uint64_t* a, uint64_t* r) { // (path, length)
	const std::string path = HostPath(ReadString(a[0]));
	*r = ReadOnly(path) ? kErrRofs : ::truncate(path.c_str(), static_cast<off_t>(a[1])) == 0 ? kOk : KernelErrno(errno);
	return Action::Return;
}
Action KernelFtruncate(const uint64_t* a, uint64_t* r) { // (fd, length)
	const int fd = HostFd(a[0]);
	*r = fd < 0 ? (g_lazy_fds.count(static_cast<int>(a[0])) != 0 ? kErrInval : kErrBadf)
	     : ::ftruncate(fd, static_cast<off_t>(a[1])) == 0 ? kOk
	                                                       : KernelErrno(errno);
	return Action::Return;
}
Action KernelFsync(const uint64_t* a, uint64_t* r) {
	const int fd = static_cast<int>(a[0]);
	*r = HostFd(a[0]) >= 0 || g_lazy_fds.count(fd) != 0 || g_dir_fds.count(fd) != 0 ? kOk : kErrBadf;
	return Action::Return;
}
Action KernelCheckReachability(const uint64_t* a, uint64_t* r) { // (path)
	const std::string path = HostPath(ReadString(a[0]));
	struct stat       st {};
	*r = g_lazy.count(path) != 0 || IsLazyDir(path) || ::stat(path.c_str(), &st) == 0 ? kOk : kErrNoent;
	return Action::Return;
}
// Writes at an offset or from several buffers. `offset` < 0 writes at the file position.
uint64_t WriteBuffers(uint64_t guest_fd, const std::vector<std::pair<uint64_t, uint64_t>>& bufs, int64_t offset) {
	std::vector<uint8_t> data;
	for (const auto& [addr, len]: bufs) {
		const size_t at = data.size();
		data.resize(at + len);
		if (len != 0 && kyty_cpu_read(addr, data.data() + at, len) != 0) {
			return kErrFault;
		}
	}
	if (guest_fd == 1 || guest_fd == 2) {
		std::fwrite(data.data(), 1, data.size(), stdout);
		std::fflush(stdout);
		return data.size();
	}
	const int fd = HostFd(guest_fd);
	if (fd < 0) {
		return kErrBadf;
	}
	const ssize_t n = offset < 0 ? ::write(fd, data.data(), data.size())
	                             : ::pwrite(fd, data.data(), data.size(), static_cast<off_t>(offset));
	return n < 0 ? KernelErrno(errno) : static_cast<uint64_t>(n);
}
std::vector<std::pair<uint64_t, uint64_t>> ReadIovec(uint64_t iov, uint64_t count) {
	std::vector<std::pair<uint64_t, uint64_t>> out;
	for (uint64_t i = 0; i < std::min<uint64_t>(count & 0xffffffffu, 1024); i++) {
		out.emplace_back(Read64(iov + 16 * i), Read64(iov + 16 * i + 8));
	}
	return out;
}
Action KernelPwrite(const uint64_t* a, uint64_t* r) { // (fd, buf, n, offset)
	*r = static_cast<int64_t>(a[3]) < 0 ? kErrInval : WriteBuffers(a[0], {{a[1], a[2]}}, static_cast<int64_t>(a[3]));
	return Action::Return;
}
Action KernelWritev(const uint64_t* a, uint64_t* r) { // (fd, iovec*, count)
	*r = WriteBuffers(a[0], ReadIovec(a[1], a[2]), -1);
	return Action::Return;
}
Action KernelPwritev(const uint64_t* a, uint64_t* r) { // (fd, iovec*, count, offset)
	*r = static_cast<int64_t>(a[3]) < 0 ? kErrInval : WriteBuffers(a[0], ReadIovec(a[1], a[2]), static_cast<int64_t>(a[3]));
	return Action::Return;
}
// sceKernelPreadv(fd, iovec*, count, offset). From the game folder this reads into the first
// buffer only (a short read, which callers handle).
Action KernelPreadv(const uint64_t* a, uint64_t* r) {
	const auto bufs = ReadIovec(a[1], a[2]);
	if (static_cast<int64_t>(a[3]) < 0) {
		*r = kErrInval;
		return Action::Return;
	}
	if (g_lazy_fds.count(static_cast<int>(a[0])) != 0) {
		for (const auto& [addr, len]: bufs) {
			if (len != 0) {
				return ReadImpl(a[0], addr, len, true, a[3], false, r);
			}
		}
		*r = 0;
		return Action::Return;
	}
	const int fd = HostFd(a[0]);
	if (fd < 0) {
		*r = kErrBadf;
		return Action::Return;
	}
	uint64_t total = 0;
	for (const auto& [addr, len]: bufs) {
		std::vector<uint8_t> buf(len);
		const ssize_t n = ::pread(fd, buf.data(), len, static_cast<off_t>(a[3] + total));
		if (n < 0) {
			*r = total != 0 ? total : KernelErrno(errno);
			return Action::Return;
		}
		kyty_cpu_write(addr, buf.data(), static_cast<uint64_t>(n));
		total += static_cast<uint64_t>(n);
		if (static_cast<uint64_t>(n) < len) {
			break;
		}
	}
	*r = total;
	return Action::Return;
}
// POSIX flavours of the file functions: -1 and errno instead of an SCE error.
template <Action (*F)(const uint64_t*, uint64_t*)>
Action PosixFile(const uint64_t* a, uint64_t* r) {
	const Action act = F(a, r);
	if (act == Action::Return) {
		*r = ToPosix(*r);
	}
	return act;
}
Action PosixPread(const uint64_t* a, uint64_t* r) {
	return ReadImpl(a[0], a[1], a[2], true, a[3], true, r);
}

// --- Asynchronous file requests (sceKernelAio*, src/libs/libKernel.cpp) ---
//
// As in KytyPS5, each request of a submission is a pread or a pwrite, with KytyPS5's ids (1 to
// 511, reused in turn), states, NOTIFIED mark and errors. A read from a file that stays in the
// picked folder goes to JavaScript in the background, 4 MiB at a time, and its submission stays
// PROCESSING (the request SUBMITTED) until the data is in; KytyPS5 reads before the submit
// returns. Every other request is done before the submit returns, as there.

constexpr int32_t  kAioSubmitted   = 1;
constexpr int32_t  kAioProcessing  = 2;
constexpr int32_t  kAioCompleted   = 3;
constexpr int32_t  kAioAborted     = 4;
constexpr int32_t  kAioNotified    = 0x10000;
constexpr int32_t  kAioMaxQueue    = 512;
constexpr int32_t  kAioMaxRequests = 128;
constexpr uint32_t kAioWaitAnd     = 1;
constexpr uint32_t kAioWaitOr      = 2;
constexpr uint64_t kAioReadChunk   = 4u << 20;
constexpr uint64_t kAioRequestSize = 40; // KernelAioRwRequest: offset, nbyte, buf, result*, fd
constexpr uint64_t kAioWaitKey     = 0xA10'0000'0000ull; // WaitTimedOut's key for the Aio waits

std::array<int32_t, kAioMaxQueue>  g_aio_state {};
std::array<uint32_t, kAioMaxQueue> g_aio_pending {};    // background reads a submission waits for
std::array<uint32_t, kAioMaxQueue> g_aio_generation {}; // submissions that had the id
uint32_t                           g_aio_sequence = 1;

int32_t AioError(uint64_t error) { // an SCE error code as the negative int KytyPS5 returns
	return static_cast<int32_t>(static_cast<uint32_t>(error));
}
// A request's KernelAioResult: {int64 return_value, uint32 state}.
void AioResult(uint64_t result, int64_t value) {
	Write64(result, static_cast<uint64_t>(value));
	Write32(result + 8, static_cast<uint32_t>(value < 0 ? kAioAborted : kAioCompleted));
}
// A file function's result (a size, or an SCE error in the low 32 bits) as the int64 KytyPS5's
// KernelPread and KernelPwrite return.
int64_t AioValue(uint64_t v) {
	return (v >> 31) == 1 ? static_cast<int64_t>(AioError(v)) : static_cast<int64_t>(v);
}
// One of a submission's background reads ended.
void AioReadDone(int32_t id, uint32_t generation) {
	if (g_aio_generation[id] != generation || g_aio_pending[id] == 0) {
		return;
	}
	if (--g_aio_pending[id] == 0 && g_aio_state[id] == kAioProcessing) {
		g_aio_state[id] = kAioCompleted;
	}
}
struct AioRead { // a read from a lazy file in progress
	int32_t     id         = 0;
	uint32_t    generation = 0;
	std::string path;
	uint64_t    offset = 0, length = 0, dest = 0, result = 0, done = 0;
};
void AioReadNext(AioRead rd) {
	if (rd.done >= rd.length) {
		AioResult(rd.result, static_cast<int64_t>(rd.done));
		AioReadDone(rd.id, rd.generation);
		return;
	}
	const uint64_t n = std::min(kAioReadChunk, rd.length - rd.done);
	StartBackgroundRead(rd.path, rd.offset + rd.done, n, rd.dest + rd.done, [rd, n](uint64_t got, int error) mutable {
		if (error != 0) {
			AioResult(rd.result, AioError(error == EFAULT ? kErrFault : 0x80020005u /* EIO */));
			AioReadDone(rd.id, rd.generation);
			return;
		}
		rd.done += got;
		if (got < n) {
			rd.length = rd.done; // the end of the file
		}
		AioReadNext(std::move(rd));
	});
}
// A read from the browser's file system, done at once: bytes read or an SCE error.
uint64_t AioReadHost(int32_t guest_fd, uint64_t buffer, uint64_t length, int64_t offset) {
	const int fd = HostFd(static_cast<uint64_t>(static_cast<int64_t>(guest_fd)));
	if (fd < 0) {
		return kErrBadf;
	}
	if (offset < 0) {
		return kErrInval;
	}
	std::vector<uint8_t> buf(length);
	const ssize_t n = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(offset));
	if (n < 0) {
		return KernelErrno(errno);
	}
	return n > 0 && kyty_cpu_write(buffer, buf.data(), static_cast<uint64_t>(n)) != 0 ? kErrInval
	                                                                                  : static_cast<uint64_t>(n);
}

// sceKernelAioSubmitReadCommands / WriteCommands (KernelAioRwRequest*, size, prio, int32* id)
Action AioSubmit(const uint64_t* a, uint64_t* r, bool write) {
	const int32_t size = static_cast<int32_t>(a[1]);
	if (a[0] == 0 || a[3] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (size <= 0 || size > kAioMaxRequests) {
		*r = kErrInval;
		return Action::Return;
	}
	const auto     id         = static_cast<int32_t>((g_aio_sequence++ - 1) % (kAioMaxQueue - 1) + 1);
	const uint32_t generation = ++g_aio_generation[id];
	g_aio_state[id]           = kAioProcessing;
	g_aio_pending[id]         = 0;
	for (int32_t i = 0; i < size; i++) {
		const uint64_t req    = a[0] + static_cast<uint64_t>(i) * kAioRequestSize;
		const auto     offset = static_cast<int64_t>(Read64(req));
		const uint64_t nbyte  = Read64(req + 8);
		const uint64_t buf    = Read64(req + 16);
		const uint64_t result = Read64(req + 24);
		const auto     fd     = static_cast<int32_t>(Read32(req + 32));
		if (result == 0) {
			g_aio_state[id] = kAioAborted;
			*r              = kErrFault;
			return Action::Return;
		}
		Write32(result + 8, kAioSubmitted);
		if (write) {
			const uint64_t v = offset < 0 ? kErrInval : WriteBuffers(static_cast<uint64_t>(static_cast<int64_t>(fd)), {{buf, nbyte}}, offset);
			AioResult(result, AioValue(v));
			continue;
		}
		auto lazy = g_lazy_fds.find(fd);
		if (lazy == g_lazy_fds.end() || offset < 0) {
			AioResult(result, AioValue(AioReadHost(fd, buf, nbyte, offset)));
			continue;
		}
		const uint64_t start = static_cast<uint64_t>(offset);
		AioRead rd;
		rd.id         = id;
		rd.generation = generation;
		rd.path       = lazy->second.path;
		rd.offset     = start;
		rd.length     = start >= lazy->second.size ? 0 : std::min(nbyte, lazy->second.size - start);
		rd.dest       = buf;
		rd.result     = result;
		if (rd.length == 0) {
			AioResult(result, 0);
			continue;
		}
		g_aio_pending[id]++;
		AioReadNext(std::move(rd));
	}
	if (g_aio_pending[id] == 0) {
		g_aio_state[id] = kAioCompleted;
	}
	Write32(a[3], static_cast<uint32_t>(id));
	*r = kOk;
	return Action::Return;
}
Action KernelAioSubmitReadCommands(const uint64_t* a, uint64_t* r) {
	return AioSubmit(a, r, false);
}
Action KernelAioSubmitWriteCommands(const uint64_t* a, uint64_t* r) {
	return AioSubmit(a, r, true);
}

// A submission's state; `notify` marks a finished one NOTIFIED, still reporting it unmarked.
int32_t AioState(int32_t id, bool notify) {
	if (id <= 0 || id >= kAioMaxQueue) {
		return AioError(kErrSrch);
	}
	const int32_t current = g_aio_state[id];
	if (notify && (current == kAioCompleted || current == kAioAborted)) {
		g_aio_state[id] = current | kAioNotified;
	}
	return current == 0 ? AioError(kErrSrch) : current;
}
Action KernelAioPollRequest(const uint64_t* a, uint64_t* r) { // (id, int32* state)
	if (a[1] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	Write32(a[1], static_cast<uint32_t>(AioState(static_cast<int32_t>(a[0]), true)));
	*r = kOk;
	return Action::Return;
}
Action KernelAioPollRequests(const uint64_t* a, uint64_t* r) { // (int32* ids, num, int32* states)
	const auto num = static_cast<int32_t>(a[1]);
	if (a[0] == 0 || a[2] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (num <= 0 || num > kAioMaxRequests) {
		*r = kErrInval;
		return Action::Return;
	}
	for (int32_t i = 0; i < num; i++) {
		const auto id = static_cast<int32_t>(Read32(a[0] + 4ull * static_cast<uint64_t>(i)));
		Write32(a[2] + 4ull * static_cast<uint64_t>(i), static_cast<uint32_t>(AioState(id, true)));
	}
	*r = kOk;
	return Action::Return;
}
// Waits until all (kAioWaitAnd) or one (kAioWaitOr) of the submissions finished, or the timeout
// (uint32 microseconds at `usec`, which then gets the time left; none if 0) passed.
Action AioWait(const std::vector<int32_t>& ids, uint64_t states, uint32_t mode, uint64_t usec, uint64_t* r) {
	const auto collect = [&](bool notify) {
		size_t finished = 0;
		bool   newly    = false;
		for (size_t i = 0; i < ids.size(); i++) {
			const int32_t state = AioState(ids[i], notify);
			Write32(states + 4 * i, static_cast<uint32_t>(state));
			finished += state != kAioProcessing ? 1 : 0;
			newly = newly || state == kAioCompleted || state == kAioAborted;
		}
		return finished == ids.size() || (mode == kAioWaitOr && newly);
	};
	const bool timed_out = WaitTimedOut(kAioWaitKey, usec);
	if (collect(false) || timed_out) {
		// Mark what finished as notified, as KytyPS5's second look does.
		if (collect(true)) {
			if (usec != 0) {
				const double left_us = std::max(0.0, (Cur().wait_deadline - NowMs()) * 1000.0);
				Write32(usec, static_cast<uint32_t>(std::min(left_us, static_cast<double>(Read32(usec)))));
			}
			WaitDone();
			*r = kOk;
			return Action::Return;
		}
		if (timed_out) {
			WaitDone();
			*r = kErrTimedout;
			return Action::Return;
		}
	}
	return Action::Block;
}
// (int32* ids, num, int32* states, mode, uint32* usec)
Action KernelAioWaitRequests(const uint64_t* a, uint64_t* r) {
	const auto     num  = static_cast<int32_t>(a[1]);
	const auto     mode = static_cast<uint32_t>(a[3]);
	if (a[0] == 0 || a[2] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (num <= 0 || num > kAioMaxRequests || (num != 1 && mode != kAioWaitAnd && mode != kAioWaitOr)) {
		*r = kErrInval;
		return Action::Return;
	}
	std::vector<int32_t> ids(static_cast<size_t>(num));
	for (size_t i = 0; i < ids.size(); i++) {
		ids[i] = static_cast<int32_t>(Read32(a[0] + 4 * i));
	}
	return AioWait(ids, a[2], mode, a[4], r);
}
Action KernelAioWaitRequest(const uint64_t* a, uint64_t* r) { // (id, int32* state, uint32* usec)
	if (a[1] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	return AioWait({static_cast<int32_t>(a[0])}, a[1], kAioWaitAnd, a[2], r);
}
// Frees a finished submission's id: 0, ESRCH or EBUSY in the int32 at `ret`.
uint32_t AioDelete(int32_t id) {
	if (id <= 0 || id >= kAioMaxQueue) {
		return static_cast<uint32_t>(kErrSrch);
	}
	const int32_t current = g_aio_state[id];
	const int32_t state   = current & ~kAioNotified;
	if (state != kAioCompleted && state != kAioAborted) {
		return static_cast<uint32_t>(current == 0 ? kErrSrch : kErrBusy);
	}
	g_aio_state[id] = 0;
	return 0;
}
Action KernelAioDeleteRequest(const uint64_t* a, uint64_t* r) { // (id, int32* ret)
	if (a[1] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	Write32(a[1], AioDelete(static_cast<int32_t>(a[0])));
	*r = kOk;
	return Action::Return;
}
Action KernelAioDeleteRequests(const uint64_t* a, uint64_t* r) { // (int32* ids, num, int32* rets)
	const auto num = static_cast<int32_t>(a[1]);
	if (a[0] == 0 || a[2] == 0) {
		*r = kErrFault;
		return Action::Return;
	}
	if (num <= 0 || num > kAioMaxRequests) {
		*r = kErrInval;
		return Action::Return;
	}
	for (int32_t i = 0; i < num; i++) {
		const auto id = static_cast<int32_t>(Read32(a[0] + 4ull * static_cast<uint64_t>(i)));
		Write32(a[2] + 4ull * static_cast<uint64_t>(i), AioDelete(id));
	}
	*r = kOk;
	return Action::Return;
}

// NID -> handler. NIDs and the functions they stand in for are from src/libs/libKernel.cpp.
const std::map<std::string, Handler>& Table() {
	static const std::map<std::string, Handler> table = {
	    // time
	    {"4J2sUJmuHZQ", GetProcessTime},           // sceKernelGetProcessTime
	    {"fgxnMeTNUtY", GetCounter},               // sceKernelGetProcessTimeCounter
	    {"BNowx2l588E", GetCounterFrequency},      // sceKernelGetProcessTimeCounterFrequency
	    {"-2IRUCO--PM", GetCounter},               // sceKernelReadTsc
	    {"1j3S3n-tTW4", GetCounterFrequency},      // sceKernelGetTscFrequency
	    {"QBi7HCK03hw", KernelClockGettime},       // sceKernelClockGettime
	    {"lLMT9vJAck0", PosixClockGettime},        // clock_gettime
	    {"ejekcaNQNq0", KernelGettimeofday},       // sceKernelGettimeofday
	    {"n88vx3C5nW8", PosixGettimeofday},        // gettimeofday
	    {"1jfXLRVzisc", KernelUsleep},                    // sceKernelUsleep
	    {"-ZR+hG7aDHw", KernelSleep},                    // sceKernelSleep
	    {"QvsZxomvUHs", Nanosleep},                    // sceKernelNanosleep
	    {"NhpspxdjEKU", Nanosleep},                    // nanosleep
	    // errno, TLS, process
	    {"9BcDykPmo1I", GetErrorAddr},             // __error
	    {"vNe1w4diLCs", TlsGetAddr},               // __tls_get_addr
	    {"959qrazPIrg", GetProcParam},             // sceKernelGetProcParam
	    {"GGeRJk1XdWc", GetCompiledSdkVersion},    // sceKernelGetProsperoCompiledSdkVersion
	    {"6Z83sYWFlA8", Exit},                     // exit
	    {"Tz4RNUCBbGI", ReturnZero},               // sceKernelRtldThreadAtexitIncrement
	    {"8OnWXlgQlvo", ReturnZero},               // sceKernelRtldThreadAtexitDecrement
	    {"jh+8XiK4LeE", ReturnZero},               // sceKernelIsAddressSanitizerEnabled
	    // threads
	    {"aI+OeCz8xrQ", PthreadSelf},              // scePthreadSelf
	    {"EI-5-jlq2dE", PthreadGetthreadid},       // scePthreadGetthreadid
	    {"cmo1RIYva9o", MutexInit},                // scePthreadMutexInit
	    {"9UK1vLZQft4", MutexLock},                // scePthreadMutexLock
	    {"tn3VlD0hG60", MutexUnlock},              // scePthreadMutexUnlock
	    {"upoVrzMHFeE", MutexTrylock},              // scePthreadMutexTrylock
	    {"2Of0f+3mhhE", DestroyHandle},            // scePthreadMutexDestroy
	    {"F8bUHwAG284", NewHandle},                // scePthreadMutexattrInit
	    {"iMp8QpE+XO4", ReturnZero},               // scePthreadMutexattrSettype
	    {"1FGvU0i9saQ", ReturnZero},               // scePthreadMutexattrSetprotocol
	    {"smWEktiyyG0", DestroyHandle},            // scePthreadMutexattrDestroy
	    {"7H0iTOciTLo", MutexLock},                // pthread_mutex_lock
	    {"2Z+PpY6CaJg", MutexUnlock},              // pthread_mutex_unlock
	    {"2Tb92quprl0", CondInit},                 // scePthreadCondInit
	    {"m5-2bsNfv7s", NewHandle},                // scePthreadCondattrInit
	    {"waPcxYiR3WA", DestroyHandle},            // scePthreadCondattrDestroy
	    {"kDh-NfxgMtE", CondSignal},               // scePthreadCondSignal
	    {"JGgj7Uvrl+A", CondBroadcast},              // scePthreadCondBroadcast
	    {"g+PZd2hiacg", DestroyHandle},            // scePthreadCondDestroy
	    {"6ULAa0fq4jA", MutexInit},                // scePthreadRwlockInit
	    {"Ox9i0c7L5w0", RwRdlock},                 // scePthreadRwlockRdlock
	    {"mqdNorrB+gI", RwWrlock},                 // scePthreadRwlockWrlock
	    {"+L98PIbGttk", RwUnlock},                 // scePthreadRwlockUnlock
	    {"nsYoNRywwNg", AttrInit},                 // scePthreadAttrInit
	    {"62KCwEMmzcM", DestroyHandle},            // scePthreadAttrDestroy
	    {"UTXzJbWhhTE", AttrSetstacksize},              // scePthreadAttrSetstacksize
	    {"-Wreprtu0Qs", AttrSetdetachstate},       // scePthreadAttrSetdetachstate
	    {"14bOACANTBo", PthreadOnce},              // scePthreadOnce
	    {"Z4QosVuAsA0", PthreadOnce},              // pthread_once
	    {"geDaqgH9lTg", PthreadKeyCreate},         // scePthreadKeyCreate
	    {"eoht7mQOCmo", PthreadGetspecific},       // scePthreadGetspecific
	    {"+BzXYkqYeLE", PthreadSetspecific},       // scePthreadSetspecific
	    {"T72hz6ffq08", Yield},                    // scePthreadYield
	    {"WKAXJ4XBPQ4", CondWait},                 // scePthreadCondWait
	    {"BmMjYxmew1w", CondTimedwait},            // scePthreadCondTimedwait
	    {"Op8TBGY5KHg", CondWait},                 // pthread_cond_wait
	    {"2MOy+rUfuhQ", CondSignal},               // pthread_cond_signal
	    {"mkx2fVhNMsg", CondBroadcast},            // pthread_cond_broadcast
	    {"IafI2PxcPnQ", MutexLock},                // scePthreadMutexTimedlock
	    {"Io9+nTKXZtA", MutexLock},                // pthread_mutex_timedlock
	    {"-fA+7ZlGDQs", AttrGetstacksize},         // scePthreadAttrGetstacksize
	    {"2Q0z6rnBrTE", PosixRet<AttrSetstacksize>}, // pthread_attr_setstacksize
	    {"6UgtwV+0zb4", PthreadCreate},            // scePthreadCreate
	    {"Jmi+9w9u0E4", PosixPthreadCreateName},   // pthread_create_name_np
	    {"onNY9Byn-W8", PthreadJoin},              // scePthreadJoin
	    {"4qGrR6eoP9Y", ReturnZero},               // scePthreadDetach
	    {"3kg7rT0NQIs", PthreadExit},              // scePthreadExit
	    {"EotR8a3ASf4", PthreadSelf},              // pthread_self
	    {"B5GmVDKwpn0", Yield},                    // pthread_yield
	    {"GBUY7ywdULE", PthreadRename},            // scePthreadRename
	    {"bt3CTBKmGyI", PthreadSetaffinity},       // scePthreadSetaffinity
	    {"W0Hpm2X0uPE", PthreadSetprio},           // scePthreadSetprio
	    {"3qxgM4ezETA", AttrSetaffinity},          // scePthreadAttrSetaffinity
	    {"DzES9hQF4f4", AttrSetschedparam},        // scePthreadAttrSetschedparam
	    {"eXbUSpEaTsA", AttrSetinheritsched},      // scePthreadAttrSetinheritsched
	    {"4+h9EzwKF4I", AttrSetschedpolicy},       // scePthreadAttrSetschedpolicy
	    {"El+cQ20DynU", AttrSetguardsize},         // scePthreadAttrSetguardsize
	    // semaphores, event flags, modules
	    {"188x57JYp0g", CreateSema},               // sceKernelCreateSema
	    {"R1Jvn8bSCW8", DeleteHandleValue},        // sceKernelDeleteSema
	    {"Zxa0VhQVTsk", WaitSema},                 // sceKernelWaitSema
	    {"12wOHk8ywb0", PollSema},                 // sceKernelPollSema
	    {"4czppHBiriw", SignalSema},               // sceKernelSignalSema
	    {"pDuPEf3m4fI", SemInit},                  // sem_init
	    {"cDW233RAwWo", DestroyHandle},            // sem_destroy
	    {"YCV5dGGBcCo", SemWait},                  // sem_wait
	    {"w5IHyvahg-o", SemTimedwait},             // sem_timedwait
	    {"WBWzsRifCEA", SemTrywait},               // sem_trywait
	    {"IKP8typ0QUk", SemPost},                  // sem_post
	    {"Bq+LRV-N6Hk", SemGetvalue},              // sem_getvalue
	    {"BpFoboUJoZU", CreateEventFlag},          // sceKernelCreateEventFlag
	    {"8mql9OcQnd4", DeleteHandleValue},        // sceKernelDeleteEventFlag
	    {"JTvBflhYazQ", WaitEventFlag},            // sceKernelWaitEventFlag
	    {"9lvj5DjHZiA", PollEventFlag},            // sceKernelPollEventFlag
	    {"IOnSvHzqu6A", SetEventFlag},             // sceKernelSetEventFlag
	    {"7uhBFWRAS60", ClearEventFlag},           // sceKernelClearEventFlag
	    {"PZku4ZrXJqg", CancelEventFlag},          // sceKernelCancelEventFlag
	    {"wzvqT4UqKX8", LoadStartModule},          // sceKernelLoadStartModule
	    {"RpQJJVKTiFM", GetModuleInfoForUnwind},   // sceKernelGetModuleInfoForUnwind
	    {"f7KBOafysXo", GetModuleInfoFromAddr},    // sceKernelGetModuleInfoFromAddr
	    {"kUpgrXIrz7Q", GetModuleInfo},            // sceKernelGetModuleInfo
	    {"IuxnUuXk6Bg", GetModuleList},            // sceKernelGetModuleList
	    {"LwG8g3niqwA", Dlsym},                    // sceKernelDlsym
	    // event queues
	    {"D0OdFMjp46I", CreateEqueue},             // sceKernelCreateEqueue
	    {"jpFjmgAC5AE", DeleteEqueue},             // sceKernelDeleteEqueue
	    {"fzyMKs9kim0", WaitEqueue},               // sceKernelWaitEqueue
	    {"4R6-OvI2cEA", AddUserEvent},             // sceKernelAddUserEvent
	    {"WDszmSbWuDk", AddUserEventEdge},         // sceKernelAddUserEventEdge
	    {"F6e0kwo4cnk", TriggerUserEvent},         // sceKernelTriggerUserEvent
	    {"LJDwdSNTnDg", DeleteUserEvent},          // sceKernelDeleteUserEvent
	    {"kwGyyjohI50", GetEventData},             // sceKernelGetEventData
	    {"mJ7aghmgvfc", GetEventId},               // sceKernelGetEventId
	    {"23CPPI1tyBY", GetEventFilter},           // sceKernelGetEventFilter
	    {"vz+pg2zdopI", GetEventUserData},         // sceKernelGetEventUserData
	    // AGC driver (GPU submits)
	    {"UglJIZjGssM", AgcDriverSubmitDcb},                 // sceAgcDriverSubmitDcb
	    {"6UzEidRZwkg", AgcDriverSubmitMultiDcbs},           // sceAgcDriverSubmitMultiDcbs
	    {"b4fpgH5ZXxQ", AgcDriverSubmitCommandBuffer},       // sceAgcDriverSubmitCommandBuffer
	    {"Fj7r9EHzF38", AgcDriverSubmitMultiCommandBuffers}, // sceAgcDriverSubmitMultiCommandBuffers
	    {"gSRnr79F8tQ", AgcDriverSubmitAcb},                 // sceAgcDriverSubmitAcb
	    {"w2rJhmD+dsE", AgcDriverAddEqEvent},                // sceAgcDriverAddEqEvent
	    {"5CdQTZIQPxM", AgcDriverGetEqEventType},            // sceAgcDriverGetEqEventType
	    {"DL2RXaXOy88", AgcDriverDeleteEqEvent},             // sceAgcDriverDeleteEqEvent
	    {"Ddwk4gLT5j0", ReturnZero},                         // sceAgcDriverIsCaptureInProgress
	    // AudioOut
	    {"JfEPXVxhFqA", ReturnZero},               // sceAudioOutInit
	    {"ekNvsT22rsY", AudioOutOpen},             // sceAudioOutOpen
	    {"s1--uE9mBFw", AudioOutClose},            // sceAudioOutClose
	    {"QOQtbeDqsT4", AudioOutOutput},           // sceAudioOutOutput
	    {"w3PdaSTSwGE", AudioOutOutputs},          // sceAudioOutOutputs
	    {"b+uAV89IlxE", AudioOutSetVolume},        // sceAudioOutSetVolume
	    {"GrQ9s4IrNaQ", AudioOutGetPortState},     // sceAudioOutGetPortState
	    {"R5hemoKKID8", AudioOutGetSystemState},   // sceAudioOutGetSystemState
	    // memory
	    {"pO96TwzOm5E", GetDirectMemorySize},        // sceKernelGetDirectMemorySize
	    {"rTXw65xmLIA", AllocateDirectMemory},       // sceKernelAllocateDirectMemory
	    {"B+vc2AO2Zrc", AllocateMainDirectMemory},   // sceKernelAllocateMainDirectMemory
	    {"C0f7TJcbfac", AvailableDirectMemorySize},  // sceKernelAvailableDirectMemorySize
	    {"MBuItvba6z8", ReleaseDirectMemory},        // sceKernelReleaseDirectMemory
	    {"hwVSPCmp5tM", CheckedReleaseDirectMemory}, // sceKernelCheckedReleaseDirectMemory
	    {"BHouLQzh0X0", DirectMemoryQuery},          // sceKernelDirectMemoryQuery
	    {"L-Q3LEjIbgA", MapDirect},                  // sceKernelMapDirectMemory
	    {"NcaWUxfMNIQ", MapNamedDirect},             // sceKernelMapNamedDirectMemory
	    {"BQQniolj9tQ", MapDirect2},                 // sceKernelMapDirectMemory2
	    {"mL8NDH86iQI", MapNamedFlexible},           // sceKernelMapNamedFlexibleMemory
	    {"IWIBBdTHit4", MapFlexible},                // sceKernelMapFlexibleMemory
	    {"4h6F1LLbTiw", MapFlexible},                // sceKernelMapFlexibleMemory
	    {"cQke9UuBQOk", Munmap},                     // sceKernelMunmap
	    {"UqDGjXA5yUM", PosixMunmap},                // munmap
	    {"vSMAm3cxYTY", Mprotect},                   // sceKernelMprotect
	    {"YQOfxL4QfeU", PosixMprotect},              // mprotect
	    {"9bfdLIyuwCY", Mtypeprotect},               // sceKernelMtypeprotect
	    {"7oxv3PPCumo", ReserveVirtualRange},        // sceKernelReserveVirtualRange
	    {"WFcfL2lzido", QueryMemoryProtection},      // sceKernelQueryMemoryProtection
	    {"rVjRvHJ0X6c", VirtualQuery},               // sceKernelVirtualQuery
	    {"DGMG3JshrZU", SetVirtualRangeName},        // sceKernelSetVirtualRangeName
	    {"mkgXxsoxWHg", ClearVirtualRangeName},      // sceKernelClearVirtualRangeName
	    {"yDBwVAolDgg", IsStack},                    // sceKernelIsStack
	    {"aNz11fnnzi4", AvailableFlexibleMemorySize},  // sceKernelAvailableFlexibleMemorySize
	    {"n1-v6FgU7MQ", ConfiguredFlexibleMemorySize}, // sceKernelConfiguredFlexibleMemorySize
	    {"2SKEx6bSq-4", BatchMap},                   // sceKernelBatchMap
	    {"kBJzF8x4SyE", BatchMap2},                  // sceKernelBatchMap2
	    {"qCSfqDILlns", MemoryPoolExpand},           // sceKernelMemoryPoolExpand
	    {"pU-QydtGcGY", MemoryPoolReserve},          // sceKernelMemoryPoolReserve
	    {"Vzl66WmfLvk", MemoryPoolCommit},           // sceKernelMemoryPoolCommit
	    {"LXo1tpFqJGs", MemoryPoolDecommit},         // sceKernelMemoryPoolDecommit
	    {"YN878uKRBbE", MemoryPoolBatch},            // sceKernelMemoryPoolBatch
	    {"bvD+95Q6asU", MemoryPoolGetBlockStats},    // sceKernelMemoryPoolGetBlockStats
	    {"tZ2yplY8MBY", GetPageTableStats},          // sceKernelGetPageTableStats
	    {"BohYr-F7-is", SetPrtAperture},             // sceKernelSetPrtAperture
	    {"L0v2Go5jOuM", GetPrtAperture},             // sceKernelGetPrtAperture
	    {"NWtTN10cJzE", LibcHeapGetTraceInfo},       // LibcHeapGetTraceInfo (libSceLibcInternalExt)
	    {"p5EcQeEeJAE", ReturnZero},                 // sceKernelRtldSetApplicationHeapAPI
	    // threads, more (src/kernel/pthread.cpp)
	    {"x1X76arYMxU", PthreadAttrGet},           // scePthreadAttrGet
	    {"Ucsu-OK+els", PosixRet<PthreadAttrGet>}, // pthread_attr_get_np
	    {"8+s5BzZjxSg", AttrGetaffinity},          // scePthreadAttrGetaffinity
	    {"JaRMy+QcpeU", AttrGetdetachstate},       // scePthreadAttrGetdetachstate
	    {"txHtngJ+eyc", AttrGetguardsize},         // scePthreadAttrGetguardsize
	    {"lpMP8HhkBbg", AttrGetinheritsched},      // scePthreadAttrGetinheritsched
	    {"FXPWHNk8Of0", AttrGetschedparam},        // scePthreadAttrGetschedparam
	    {"9RnL-m0+diQ", AttrGetsolosched},         // scePthreadAttrGetsolosched
	    {"-quPa4SEJUw", AttrGetstack},             // scePthreadAttrGetstack
	    {"Ru36fiTtJzA", AttrGetstackaddr},         // scePthreadAttrGetstackaddr
	    {"Dk6FC-TI+7Q", AttrSetsolosched},         // scePthreadAttrSetsolosched
	    {"Bvn74vj6oLo", AttrSetstack},             // scePthreadAttrSetstack
	    {"F+yfmduIBB8", AttrSetstackaddr},         // scePthreadAttrSetstackaddr
	    {"wtkt-teR1so", PosixRet<AttrInit>},       // pthread_attr_init
	    {"zHchY8ft5pk", DestroyHandle},            // pthread_attr_destroy
	    {"VUT1ZSrHT0I", PosixRet<AttrGetdetachstate>},  // pthread_attr_getdetachstate
	    {"E+tyo3lp5Lw", PosixRet<AttrSetdetachstate>},  // pthread_attr_setdetachstate
	    {"JNkVVsVDmOk", PosixRet<AttrGetguardsize>},    // pthread_attr_getguardsize
	    {"JKyG3SWyA10", PosixRet<AttrSetguardsize>},    // pthread_attr_setguardsize
	    {"qlk9pSLsUmM", PosixRet<AttrGetschedparam>},   // pthread_attr_getschedparam
	    {"euKRgm0Vn2M", PosixRet<AttrSetschedparam>},   // pthread_attr_setschedparam
	    {"RtLRV-pBTTY", PosixRet<AttrGetschedpolicy>},  // pthread_attr_getschedpolicy
	    {"JarMIy8kKEY", PosixRet<AttrSetschedpolicy>},  // pthread_attr_setschedpolicy
	    {"7ZlAakEf0Qg", PosixRet<AttrSetinheritsched>}, // pthread_attr_setinheritsched
	    {"vQm4fDEsWi8", PosixRet<AttrGetstack>},        // pthread_attr_getstack
	    {"-SrbXpGR1f0", PosixRet<AttrSetstack>},        // pthread_attr_setstack
	    {"0qOtCR-ZHck", PosixRet<AttrGetstacksize>},    // pthread_attr_getstacksize
	    {"2+pVfgiEd7A", PosixRet<AttrSetsolosched>},    // pthread_attr_setsolosched_np
	    {"OxhIB8LB-PQ", PosixRet<PosixPthreadCreate>},  // pthread_create
	    {"h9CcP3J0oVM", PosixRet<PthreadJoin>},    // pthread_join
	    {"+U1R4WtXvoc", ReturnZero},               // pthread_detach
	    {"FJrT5LuUBAU", PthreadExit},              // pthread_exit
	    {"qBDmpCyGssE", PthreadCancel},            // scePthreadCancel
	    {"OAmWq+OHSjw", PthreadSetcancelstate},    // scePthreadSetcancelstate
	    {"sCJd99Phct0", PthreadSetcancelstate},    // scePthreadSetcanceltype
	    {"lZzFeSxPl08", PthreadSetcancelstate},    // pthread_setcancelstate
	    {"3PtV6p3QNX4", PthreadEqual},             // scePthreadEqual
	    {"7Xl257M4VNI", PthreadEqual},             // pthread_equal
	    {"How7B8Oet6k", PthreadGetname},           // scePthreadGetname
	    {"9vyP6Z7bqzc", PosixRet<PthreadRename>},  // pthread_rename_np
	    {"1tKyG7RlMJo", PthreadGetprio},           // scePthreadGetprio
	    {"a2P9wYGeZvc", PosixRet<PthreadSetprio>}, // pthread_setprio
	    {"P41kTWUS3EI", PthreadGetschedparam},     // scePthreadGetschedparam
	    {"oIRFTjoILbg", PthreadSetschedparam},     // scePthreadSetschedparam
	    {"FIs3-UQT9sg", PosixRet<PthreadGetschedparam>}, // pthread_getschedparam
	    {"Xs9hdiD7sAA", PosixRet<PthreadSetschedparam>}, // pthread_setschedparam
	    {"rcrVFJsQWRY", PthreadGetaffinity},       // scePthreadGetaffinity
	    {"CBNtXOoef-E", SchedGetPriorityMax},      // sched_get_priority_max
	    {"m0iS6jNsXds", SchedGetPriorityMin},      // sched_get_priority_min
	    {"6XG4B33N09g", Yield},                    // sched_yield
	    {"PrdHuuDekhY", PthreadKeyDelete},         // scePthreadKeyDelete
	    {"6BpEZuDT7YI", PthreadKeyDelete},         // pthread_key_delete
	    {"mqULNdimTn0", PosixRet<PthreadKeyCreate>}, // pthread_key_create
	    {"0-KXaS70xy4", PthreadGetspecific},       // pthread_getspecific
	    {"WrOLvHU0yQM", PthreadSetspecific},       // pthread_setspecific
	    {"ttHNfU+qDBU", PosixRet<MutexInit>},      // pthread_mutex_init
	    {"ltCfaGr2JGE", DestroyHandle},            // pthread_mutex_destroy
	    {"K-jXhbt2gn4", PosixMutexTrylock},        // pthread_mutex_trylock
	    {"dQHWEsJtoE4", PosixRet<NewHandle>},      // pthread_mutexattr_init
	    {"HF7lK46xzjY", DestroyHandle},            // pthread_mutexattr_destroy
	    {"mDmgMOGVUqg", ReturnZero},               // pthread_mutexattr_settype
	    {"5txKfcMUAok", ReturnZero},               // pthread_mutexattr_setprotocol
	    {"0TyVk4MSLt0", PosixRet<CondInit>},       // pthread_cond_init
	    {"RXXqi4CtF8w", DestroyHandle},            // pthread_cond_destroy
	    {"27bAgiJmOh0", PosixRet<CondTimedwaitAbs>}, // pthread_cond_timedwait
	    {"mKoTx03HRWA", PosixRet<NewHandle>},      // pthread_condattr_init
	    {"dJcuQVn6-Iw", DestroyHandle},            // pthread_condattr_destroy
	    {"EjllaAqAPZo", ReturnZero},               // pthread_condattr_setclock
	    {"o69RpYO-Mu0", CondSignalto},             // scePthreadCondSignalto
	    // read/write locks
	    {"BB+kb08Tl9A", DestroyHandle},            // scePthreadRwlockDestroy
	    {"XD3mDeybCnk", RwTryrdlock},              // scePthreadRwlockTryrdlock
	    {"bIHoZCTomsI", RwTrywrlock},              // scePthreadRwlockTrywrlock
	    {"iPtZRWICjrM", RwTimedrdlock},            // scePthreadRwlockTimedrdlock
	    {"adh--6nIqTk", RwTimedwrlock},            // scePthreadRwlockTimedwrlock
	    {"yOfGg-I1ZII", NewHandle},                // scePthreadRwlockattrInit
	    {"i2ifZ3fS2fo", DestroyHandle},            // scePthreadRwlockattrDestroy
	    {"h-OifiouBd8", ReturnZero},               // scePthreadRwlockattrSettype
	    {"ytQULN-nhL4", PosixRet<MutexInit>},      // pthread_rwlock_init
	    {"1471ajPzxh0", DestroyHandle},            // pthread_rwlock_destroy
	    {"iGjsr1WAtI0", PosixRet<RwRdlock>},       // pthread_rwlock_rdlock
	    {"sIlRvQqsN2Y", PosixRet<RwWrlock>},       // pthread_rwlock_wrlock
	    {"SFxTMOfuCkE", PosixRet<RwTryrdlock>},    // pthread_rwlock_tryrdlock
	    {"XhWHn6P5R7U", PosixRet<RwTrywrlock>},    // pthread_rwlock_trywrlock
	    {"EgmLo6EWgso", PosixRet<RwUnlock>},       // pthread_rwlock_unlock
	    {"xFebsA4YsFI", PosixRet<NewHandle>},      // pthread_rwlockattr_init
	    {"qsdmgXjqSgk", DestroyHandle},            // pthread_rwlockattr_destroy
	    // semaphores and waiting on an address
	    {"GEnUkDZoUwY", PthreadSemInit},           // scePthreadSemInit
	    {"Vwc+L05e6oE", DestroyHandle},            // scePthreadSemDestroy
	    {"C36iRE0F5sE", PthreadSemWait},           // scePthreadSemWait
	    {"H2a+IN9TP0E", PthreadSemTrywait},        // scePthreadSemTrywait
	    {"fjN6NQHhK8k", PthreadSemTimedwait},      // scePthreadSemTimedwait
	    {"aishVAiFaYM", PthreadSemPost},           // scePthreadSemPost
	    {"DjpBvGlaWbQ", PthreadSemGetvalue},       // scePthreadSemGetvalue
	    {"4SbrhCozqQU", SemReltimedwait},          // sem_reltimedwait_np
	    {"4DM06U2BNEY", CancelSema},               // sceKernelCancelSema
	    {"Hc4CaR6JBL0", SyncOnAddressWait32},      // sceKernelSyncOnAddressWait
	    {"B2n8aDorSH4", SyncOnAddressWait32},      // sceKernelSyncOnAddressWait32
	    {"PZQhiiLXRFs", SyncOnAddressWait64},      // sceKernelSyncOnAddressWait64
	    {"q2y-wDIVWZA", SyncOnAddressWake},        // sceKernelSyncOnAddressWake
	    {"04AjkP0jO9U", UmtxOp},                   // _umtx_op
	    // timers and other events
	    {"57ZK+ODEXWY", AddTimerEvent},            // sceKernelAddTimerEvent
	    {"YWQFUyXIVdU", DeleteTimerEvent},         // sceKernelDeleteTimerEvent
	    {"R74tt43xP6k", AddHrTimerEvent},          // sceKernelAddHRTimerEvent
	    {"J+LF6LwObXU", DeleteHrTimerEvent},       // sceKernelDeleteHRTimerEvent
	    {"Uu-iDFC9aUc", GetEventError},            // sceKernelGetEventError
	    {"Q0qr9AyqJSk", GetEventFflags},           // sceKernelGetEventFflags
	    {"bBfz7kMF2Ho", AddAmprEvent},             // sceKernelAddAmprEvent
	    {"vuae5JPNt9A", AddAmprEvent},             // sceKernelAddAmprSystemEvent
	    {"bMmid3pfyjo", DeleteAmprEvent},          // sceKernelDeleteAmprEvent
	    {"Ij+ryuEClXQ", DeleteAmprEvent},          // sceKernelDeleteAmprSystemEvent
	    // process, time zone, CPU, exceptions (src/libs/libKernel.cpp)
	    {"wRYVA5Zolso", ClockGetres},              // sceKernelClockGetres
	    {"smIj7eqzZE8", PosixFile<ClockGetres>},   // clock_getres
	    {"kOcnerypnQA", Gettimezone},              // sceKernelGettimezone
	    {"0NTHN1NKONI", ConvertLocaltimeToUtc},    // sceKernelConvertLocaltimeToUtc
	    {"-o5uEDpN+oY", ConvertUtcToLocaltime},    // sceKernelConvertUtcToLocaltime
	    {"QcteRwbsnV0", KernelUsleep},             // usleep
	    {"yS8U2TGCe1A", Nanosleep},                // nanosleep
	    {"OMDRKKAZ8I4", DebugRaiseException},      // sceKernelDebugRaiseException
	    {"zE-wXIZjLoM", DebugRaiseException},      // sceKernelDebugRaiseExceptionOnReleaseMode
	    {"La9uyZv4Kvw", GetAvailableCpumask},      // sceKernelGetAvailableCpumask
	    {"g0VTBxfJyu0", GetCurrentCpu},            // sceKernelGetCurrentCpu
	    {"4oXYe9Xmk0Q", GetGpi},                   // sceKernelGetGPI
	    {"ca7v6Cxulzs", SetGpo},                   // sceKernelSetGPO
	    {"NH6xARDOVv8", GetOperationMode},         // sceKernelGetOperationMode
	    {"yu17wG8L5FI", ReturnZero},               // sceKernelIsTrinityHardware (not a Pro)
	    {"tU5e3f9gSiU", ReturnZero},               // sceKernelIsTrinityMode
	    {"py6L8jiVAN8", GetSanitizerReplace},      // sceKernelGetSanitizerMallocReplaceExternal
	    {"bnZxYgAFeA0", GetSanitizerReplace},      // sceKernelGetSanitizerNewReplaceExternal
	    {"WkwEd3N7w0Y", InstallExceptionHandler},  // sceKernelInstallExceptionHandler
	    {"Qhv5ARAoOEc", RemoveExceptionHandler},   // sceKernelRemoveExceptionHandler
	    {"il03nluKfMk", RaiseException},           // sceKernelRaiseException
	    {"crb5j7mkk1c", ReturnZero},               // sceKernelIsSignalReturn
	    {"pB-yGZ2nQ9o", ReturnZero},               // sceKernelSetThreadAtexitCount
	    {"WhCc1w3EhSI", ReturnZero},               // sceKernelSetThreadAtexitReport
	    {"rNhWz+lvOMU", ReturnZero},               // sceKernelSetThreadDtors
	    {"QKd0qM58Qes", ReturnZero},               // sceKernelStopUnloadModule
	    {"uvT2iYBBnkY", ReturnZero},               // sceKernelSync
	    {"Xjoosiw+XPI", UuidCreate},               // sceKernelUuidCreate
	    {"Fjc4-n1+y2g", ElfPhdrMatchAddr},         // elf_phdr_match_addr
	    {"iKJMWrAumPE", Getargc},                  // getargc
	    {"FJmglmTMdr4", Getargv},                  // getargv
	    {"HoLVWNanBBc", Getpid},                   // getpid
	    {"k+AXqu2-eBc", Getpagesize},              // getpagesize
	    {"kbw4UHHSYy0", ReturnZero},               // pthread_cxa_finalize
	    {"6xVpy0Fdq+I", ReturnZero},               // sigprocmask
	    {"Ou3iL1abvng", StackChkFail},             // __stack_chk_fail
	    {"cfwBSQyr5Ys", ReturnZero},               // cfwBSQyr5Ys
	    {"QgsKEUfkqMA", GetModuleInfo},            // sceKernelGetModuleInfo2
	    {"ZzzC3ZGVAkc", GetModuleList},            // sceKernelGetModuleList2
	    {"YFC3dBBipj8", ReturnZero},               // write throttling stub
	    {"al3JzFI9MQ0", ReturnZero},               // LibcHeapErrorReportForGame
	    {"qBS714-Jr3g", CxaThreadAtexit},          // LibcInternalExtCxaThreadAtexit
	    {"BPE9s9vQQXo", PosixMmap},                // mmap
	    // network: none in the browser
	    {"TU-d9PfIHPM", PosixSocket},              // socket
	    {"3e+4Iv7IJ8U", PosixSocket},              // accept
	    {"KuOmgKoqCdY", PosixSocket},              // bind
	    {"XVL8So3QJUk", PosixSocket},              // connect
	    {"pxnCmagrtao", PosixSocket},              // listen
	    {"RenI1lL1WFk", PosixSocket},              // getsockname
	    {"6O8EwYOgH9Y", PosixSocket},              // getsockopt
	    {"fFxGkxF2bVo", PosixSocket},              // setsockopt
	    {"Ez8xjo9UF4E", PosixSocket},              // recv
	    {"lUk6wrGXyMw", PosixSocket},              // recvfrom
	    {"fZOeZIOEmLw", PosixSocket},              // send
	    {"oBr313PppNE", PosixSocket},              // sendto
	    {"TUuiYS2kE8s", PosixSocket},              // shutdown
	    {"T8fER+tIGgk", ReturnZero},               // select: nothing ready
	    {"5jRCs2axtr4", InetNtop},                 // inet_ntop
	    {"4n51s0zEf0c", InetPton},                 // inet_pton
	    // files
	    {"1G3lF1Gg1k8", KernelOpen},               // sceKernelOpen
	    {"UK2Tl2DWUns", KernelClose},              // sceKernelClose
	    {"Cg4srZ6TKbU", KernelRead},               // sceKernelRead
	    {"4wSze92BhLI", KernelWrite},              // sceKernelWrite
	    {"FxVZqBAA7ks", PosixWrite},               // write
	    {"oib76F-12fk", KernelLseek},              // sceKernelLseek
	    {"eV9wAD2riIA", KernelStat},               // sceKernelStat
	    {"kBwCPsYX-m4", KernelFstat},              // sceKernelFstat
	    {"+r3rMFwItV4", KernelPread},              // sceKernelPread
	    {"1-LFLmRFxxM", KernelMkdir},              // sceKernelMkdir
	    {"6c3rCVE-fTU", PosixOpen},                // open
	    {"DRuBt2pvICk", PosixRead},                // read
	    {"AqBioC2vF3I", PosixRead},                // read (Posix library)
	    {"NNtFaKJbPt0", PosixClose},               // _close
	    {"bY-PO6JhzhQ", PosixClose},               // close
	    {"wuCroIGjt2g", PosixOpen},                // open
	    {"FN4gaPmuFV8", PosixWrite},               // write
	    {"Oy6IpwgtYOk", PosixFile<KernelLseek>},   // lseek
	    {"ezv-RSBNKqI", PosixPread},               // pread
	    {"E6ao34wPw+U", PosixFile<KernelStat>},    // stat
	    {"mqQMh1zPPT8", PosixFile<KernelFstat>},   // fstat
	    {"JGMio+21L4c", PosixFile<KernelMkdir>},   // mkdir
	    {"z0dtnPxYgtg", ReturnZero},               // chmod
	    {"8nY19bKoiZk", ReturnZero},               // fcntl
	    {"9eMlfusH4sU", ReturnZero},               // flock
	    {"AUXVxWeJU-A", KernelUnlink},             // sceKernelUnlink
	    {"VAzswvTOCzI", PosixFile<KernelUnlink>},  // unlink
	    {"52NcYU9+lEo", KernelRename},             // sceKernelRename
	    {"NN01qLRhiqU", PosixFile<KernelRename>},  // rename
	    {"naInUjYt3so", KernelRmdir},              // sceKernelRmdir
	    {"c7ZnT7V1B98", PosixFile<KernelRmdir>},   // rmdir
	    {"WlyEA-sLDf0", KernelTruncate},           // sceKernelTruncate
	    {"VW3TVZiM4-E", KernelFtruncate},          // sceKernelFtruncate
	    {"ih4CD9-gghM", PosixFile<KernelFtruncate>}, // ftruncate
	    {"fTx66l5iWIA", KernelFsync},              // sceKernelFsync
	    {"30Rh4ixbKy4", KernelFsync},              // sceKernelFdatasync
	    {"juWbTNM+8hw", PosixFile<KernelFsync>},   // fsync
	    {"j2AIqSqJP0w", Getdents},                 // sceKernelGetdents
	    {"taRWhTJFTgE", Getdirentries},            // sceKernelGetdirentries
	    {"nKWi-N2HBV4", KernelPwrite},             // sceKernelPwrite
	    {"C2kJ-byS5rM", PosixFile<KernelPwrite>},  // pwrite
	    {"kAt6VDbHmro", KernelWritev},             // sceKernelWritev
	    {"mBd4AfLP+u8", KernelPwritev},            // sceKernelPwritev
	    {"yTj62I7kw4s", KernelPreadv},             // sceKernelPreadv
	    {"vYU8P9Td2Zo", ReturnZero},               // sceKernelAioInitializeImpl
	    {"nu4a0-arQis", ReturnZero},               // sceKernelAioInitializeParam
	    {"HgX7+AORI58", KernelAioSubmitReadCommands},
	    {"XQ8C8y+de+E", KernelAioSubmitWriteCommands},
	    {"2pOuoWoCxdk", KernelAioPollRequest},
	    {"o7O4z3jwKzo", KernelAioPollRequests},
	    {"KOF-oJbQVvc", KernelAioWaitRequest},
	    {"lgK+oIWkJyA", KernelAioWaitRequests},
	    {"5TgME6AYty4", KernelAioDeleteRequest},
	    {"Ft3EtsZzAoY", KernelAioDeleteRequests},
	    {"uWyW3v98sU4", KernelCheckReachability},  // sceKernelCheckReachability
	};
	return table;
}

} // namespace

void Reset(const Context& ctx) {
	g_ctx         = ctx;
	g_calls       = 0;
	g_missing_paths.clear();
	g_next_object = kObjectHeap;
	g_object_mapped = kObjectHeap;
	g_free_objects.clear();
	g_vmas.clear();
	g_direct.clear();
	g_direct_free = {{0, kDirectMemorySize}};
	g_flexible_used = 0;
	g_pool_size = g_pool_committed = 0;
	g_prt_apertures = {};
	g_heap_trace_mask = g_heap_trace_table = 0;
	if (ctx.main_stack_size != 0) {
		RecordStack(ctx.main_stack, ctx.main_stack_size);
	}
	g_start_ms    = emscripten_get_now();
	g_specific.clear();
	g_next_key = 1;
	for (auto& [guest, host]: g_fds) {
		::close(host);
	}
	g_fds.clear();
	g_lazy_fds.clear();
	g_pending = {};
	g_reads.clear();
	g_aio_state      = {};
	g_aio_pending    = {};
	g_aio_generation = {};
	g_aio_sequence   = 1;
	g_next_fd = 3;

	g_equeues.clear();
	g_gpu_submits = g_gpu_packets = g_gpu_draws = g_gpu_dispatches = g_gpu_labels = g_gpu_unknown = 0;
	g_gpu_writes.clear();
	g_queue_regs.clear();
	g_regs = &g_queue_regs[0];
	g_gpu_queues.clear();
	g_gpu_queued = 0;
	g_gpu_waits = g_gpu_waits_timed_out = 0;
	g_draws.clear();
	g_gpu_events.clear();
	g_gpu_events_gone = 0;
	g_occlusion_counter = 0;
	g_draw_batch = g_draw_batch_done = 0;
	g_held_memory.clear();
	g_saved_cx.reset();
	for (auto& p: g_audio) {
		p = {};
	}
	for (auto& q: g_audio_queue) {
		q.clear();
	}
	g_audio_rate  = {};
	g_audio_stats = {};

	g_threads.clear();
	g_threads.emplace_back();
	g_threads[0].handle    = kSelfAddr;
	g_threads[0].tls_block = ctx.tls_block;
	g_threads[0].name      = "main";
	g_threads[0].stack_addr = ctx.main_stack;
	g_threads[0].stack_size = ctx.main_stack_size;
	g_cur                  = 0;
	g_next_stack           = kStacks;
	g_last_tsc             = 0;

	kyty_cpu_map(kObjects, kObjectsSize, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE);
	const uint64_t self = kSelfAddr;
	Write64(kSelfAddr, self);
	static const uint8_t kTrampoline[] = {
	    0x48, 0x83, 0xec, 0x08, // sub rsp, 8
	    0xff, 0xd7,             // call rdi
	    0x48, 0x83, 0xc4, 0x08, // add rsp, 8
	    0x31, 0xc0,             // xor eax, eax
	    0xc3,                   // ret
	};
	// Calls init(args, argp, 0) at r8, stores its result in *(int*)r9 if r9 isn't 0, and returns
	// rcx (the module handle).
	static const uint8_t kInitTrampoline[] = {
	    0x53,                   // push rbx
	    0x48, 0x89, 0xcb,       // mov rbx, rcx
	    0x4c, 0x89, 0xc0,       // mov rax, r8
	    0x41, 0x51,             // push r9
	    0x48, 0x83, 0xec, 0x08, // sub rsp, 8
	    0xff, 0xd0,             // call rax
	    0x48, 0x83, 0xc4, 0x08, // add rsp, 8
	    0x59,                   // pop rcx
	    0x48, 0x85, 0xc9,       // test rcx, rcx
	    0x74, 0x02,             // jz +2
	    0x89, 0x01,             // mov [rcx], eax
	    0x48, 0x89, 0xd8,       // mov rax, rbx
	    0x5b,                   // pop rbx
	    0xc3,                   // ret
	};
	// Calls r8 with rdi, rsi, rdx and rcx as they are, then returns r9 (CallGuestThenReturn).
	static const uint8_t kCallTrampoline[] = {
	    0x53,             // push rbx
	    0x4c, 0x89, 0xcb, // mov rbx, r9
	    0x41, 0xff, 0xd0, // call r8
	    0x48, 0x89, 0xd8, // mov rax, rbx
	    0x5b,             // pop rbx
	    0xc3,             // ret
	};
	kyty_cpu_map(kCode, 0x1000, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC);
	kyty_cpu_write(kCallVoidAndReturn0, kTrampoline, sizeof(kTrampoline));
	kyty_cpu_write(kCallInitReturnHandle, kInitTrampoline, sizeof(kInitTrampoline));
	kyty_cpu_write(kCallThenReturn, kCallTrampoline, sizeof(kCallTrampoline));
	static const uint8_t kRetryTrampoline[] = {
	    0x5f,       // pop rdi
	    0x5e,       // pop rsi
	    0x5a,       // pop rdx
	    0x59,       // pop rcx
	    0x41, 0x58, // pop r8
	    0x41, 0x59, // pop r9
	    0x41, 0x5b, // pop r11
	    0x41, 0x5a, // pop r10
	    0xc3,       // ret
	};
	kyty_cpu_write(kCallThenRetry, kRetryTrampoline, sizeof(kRetryTrampoline));
	g_retries.clear();
	g_mounts.clear();
	for (const char* dir: {"/ps5/download0", "/ps5/temp0", "/ps5/temp", "/ps5/data"}) {
		std::error_code ec;
		std::filesystem::create_directories(dir, ec);
	}
	ResetSystem();
	ResetAmpr();
	ResetAudio();
	ResetJson();
	ResetNp();
	ResetAgc();
	ResetVideoOut();
	ResetPad();
	ResetVideoDec();
	ResetIme();
	ResetFiber();
}

void NoteShaderProgram(uint64_t address, uint8_t type) {
	if (address != 0) g_shader_programs[address] = type;
}

void TakeDraws(std::vector<DrawRecord>* out) {
	out->swap(g_draws);
	g_draws.clear();
	g_draw_batch++;
	for (auto& e: g_gpu_events)
		if (e.batch == 0) e.batch = g_draw_batch;
}

uint32_t DrawBatch() { return g_draw_batch; }

void SetGpuFenceDeferral(bool enabled) {
	g_defer_fences = enabled;
	if (enabled) {
		g_draw_batch_done = g_draw_batch; // nobody said when the batches taken so far were done
		return;
	}
	for (auto& e: g_gpu_events) e.batch = std::max(e.batch, 1u);
	CompleteDrawBatch(UINT32_MAX);
}

void CompleteDrawBatch(uint32_t batch) {
	g_held_memory.clear(); // of a batch that failed
	while (!g_gpu_events.empty() && g_gpu_events.front().batch != 0 && g_gpu_events.front().batch <= batch) RunNextGpuEvent();
	g_draw_batch_done = std::max(g_draw_batch_done, std::min(batch, g_draw_batch));
	PumpGpu(); // submissions waiting on those labels
}

namespace {
// A memory operation still to be carried out, by its number.
GpuMemoryOp* PendingMemoryOp(uint32_t number) {
	const uint32_t i = number - g_gpu_events_gone;
	return i < g_gpu_events.size() && g_gpu_events[i].kind == GpuEvent::kMemory ? &g_gpu_events[i].memory : nullptr;
}
} // namespace

void RunGpuMemoryOp(uint32_t number, const uint8_t* bytes, size_t size) {
	GpuMemoryOp* op = PendingMemoryOp(number);
	if (op == nullptr) return;
	if (bytes != nullptr) {
		op->src   = 0;
		op->clock = false;
		op->data.assign(bytes, bytes + std::min<size_t>(size, op->size));
	}
	while (g_gpu_events_gone != number) RunNextGpuEvent();
	RunNextGpuEvent();
}

bool HoldGpuMemoryOp(uint32_t number) {
	GpuMemoryOp* op = PendingMemoryOp(number);
	if (op == nullptr) return false;
	std::vector<uint8_t> before(op->size), bytes;
	if (kyty_cpu_read(op->dst, before.data(), op->size) != 0) return false;
	if (op->src != 0 || op->clock) {
		bytes.resize(op->size);
		if (op->src == 0) GpuMemoryOpBytes(*op, 0, bytes.data(), op->size);
		else if (kyty_cpu_read(op->src, bytes.data(), op->size) != 0) return false;
		op->src   = 0;
		op->clock = false;
		op->data  = std::move(bytes);
	}
	g_held_memory.emplace_back(op->dst, std::move(before));
	WriteMemoryOp(*op);
	return true;
}

void ReleaseGpuMemoryOps() {
	for (; !g_held_memory.empty(); g_held_memory.pop_back()) {
		const auto& [address, before] = g_held_memory.back();
		kyty_cpu_write(address, before.data(), before.size());
	}
}

std::vector<uint8_t> GpuMemoryOpData(uint32_t number) {
	const GpuMemoryOp*   op = PendingMemoryOp(number);
	std::vector<uint8_t> bytes(op != nullptr ? op->size : 0);
	if (op != nullptr) GpuMemoryOpBytes(*op, 0, bytes.data(), op->size);
	return bytes;
}

GpuStats GetGpuStats() {
	return {g_gpu_submits, g_gpu_packets, g_gpu_draws, g_gpu_dispatches, g_gpu_labels};
}

void TakeAudio(std::vector<AudioChunk>* out) {
	out->clear();
	for (size_t i = 0; i < g_audio_queue.size(); i++) {
		if (g_audio_queue[i].empty()) {
			continue;
		}
		AudioChunk c;
		c.port = static_cast<int>(i + 1);
		c.rate = g_audio_rate[i];
		c.samples.swap(g_audio_queue[i]);
		out->push_back(std::move(c));
	}
}

AudioStats GetAudioStats() {
	AudioStats st = g_audio_stats;
	st.ports      = static_cast<int>(std::count_if(g_audio.begin(), g_audio.end(), [](const AudioPort& p) { return p.used; }));
	return st;
}

bool EnsureRunnable() {
	// The common case, without reading the clock: the current thread isn't sleeping.
	if (const Thread& t = Cur(); !t.finished && t.wake_ms == 0) {
		return true;
	}
	const int64_t next = PickNext(true);
	if (next < 0) {
		return false;
	}
	if (!Runnable(Cur(), NowMs())) {
		SwitchTo(static_cast<size_t>(next));
	}
	return true;
}

void Rotate() {
	const int64_t next = PickNext(false);
	if (next >= 0) {
		SwitchTo(static_cast<size_t>(next));
	}
}

void ExitCurrentThread(uint64_t retval) {
	Thread& t = Cur();
	if (!t.exiting) {
		t.exiting    = true;
		t.exit_value = retval;
		// Below whatever the thread was doing (and its red zone), aligned as after a call.
		t.exit_sp = ((kyty_cpu_get_sp() - 256) & ~15ull) - 8;
	}
	// The next __cxa_thread_atexit destructor (LibcInternalExt::RunThreadAtexitDestructors):
	// it returns to the exit stub, which comes back here. The main thread's end is the
	// program's, which doesn't run them.
	if (!t.atexit.empty() && g_cur != 0) {
		const auto [fn, object] = t.atexit.back();
		t.atexit.pop_back();
		Write64(t.exit_sp, g_ctx.thread_exit_stub);
		kyty_cpu_set_sp(t.exit_sp);
		kyty_cpu_set_args(object, 0, 0);
		kyty_cpu_set_ip(fn);
		return;
	}
	t.finished = true;
	t.retval   = t.exit_value;
}

bool CurrentIsMain() {
	return g_cur == 0;
}

bool HasMappedMemory(uint64_t addr) {
	const auto* v = VmaFind(addr);
	return v != nullptr && !v->second.prt &&
	       (v->second.kind == VmaKind::Flexible || v->second.kind == VmaKind::Direct ||
	        v->second.kind == VmaKind::Pooled || v->second.kind == VmaKind::Stack);
}

std::string CurrentThreadName() {
	return "thread " + std::to_string(g_cur + 1) + " of " + std::to_string(g_threads.size()) +
	       (Cur().name.empty() ? "" : " (" + Cur().name + ")");
}

void MarkBlocked(bool blocked) {
	Cur().blocked = blocked;
}

size_t CurrentThreadIndex() {
	return g_cur;
}

std::vector<ThreadInfo> GetThreadInfo() {
	std::vector<ThreadInfo> out;
	const double            now = NowMs();
	for (size_t i = 0; i < g_threads.size(); i++) {
		const Thread&  t = g_threads[i];
		KytyCpuContext live {};
		const auto*    ctx = &t.ctx;
		if (i == g_cur) { // the CPU holds the current thread's registers
			kyty_cpu_save(&live);
			ctx = &live;
		}
		ThreadInfo info;
		info.name       = t.name;
		info.current    = i == g_cur;
		info.state      = t.finished ? 3 : t.wake_ms > now ? 2 : t.blocked || t.cond != 0 ? 1 : 0;
		info.ip         = ctx->ip;
		info.sp         = ctx->gpr[4];
		info.args[0]    = ctx->gpr[7];
		info.args[1]    = ctx->gpr[6];
		info.args[2]    = ctx->gpr[2];
		info.sleep_ms   = t.wake_ms > now ? t.wake_ms - now : 0;
		info.cond       = t.cond;
		info.cond_mutex = t.cond_mutex;
		info.wait_key   = t.wait_key;
		info.sync_addr  = t.sync_addr;
		out.push_back(std::move(info));
	}
	return out;
}

int LiveThreads() {
	int n = 0;
	for (const auto& t: g_threads) {
		n += t.finished ? 0 : 1;
	}
	return n;
}

ThreadStats GetThreadStats() {
	ThreadStats st;
	const double now = NowMs();
	for (const auto& t: g_threads) {
		if (t.finished) {
			st.finished++;
		} else if (t.wake_ms > now) {
			st.sleeping++;
		} else if (t.blocked || t.cond != 0) {
			st.blocked++;
		} else {
			st.running++;
		}
	}
	return st;
}

void AddLazyFile(const std::string& path, uint64_t size) {
	g_lazy[path] = size;
}

void NoteCall(std::string note) {
	g_call_note = std::move(note);
}
void NoteMissingPath(const std::string& guest) {
	if (auto it = g_missing_paths.find(guest); it != g_missing_paths.end()) {
		it->second++;
	} else if (g_missing_paths.size() < kMaxMissingPaths) {
		g_missing_paths.emplace(guest, 1);
	}
}
std::vector<std::pair<std::string, uint64_t>> MissingPaths() {
	return {g_missing_paths.begin(), g_missing_paths.end()};
}
std::string TakeCallNote() {
	std::string note;
	note.swap(g_call_note);
	return note;
}

void ClearLazyFiles() {
	g_lazy.clear();
	g_app_paths_lower.clear();
	g_app_paths_built_for = SIZE_MAX;
}

bool PendingRead(std::string* path, uint64_t* offset, uint64_t* length, bool* whole) {
	if (!g_pending.active) {
		return false;
	}
	*path   = g_pending.fetch.empty() ? g_lazy_fds[g_pending.fd].path : g_pending.fetch;
	*offset = g_pending.offset;
	*length = g_pending.length;
	if (whole != nullptr) {
		*whole = !g_pending.fetch.empty();
	}
	return true;
}

// Writes a game file JavaScript read whole into the browser's file system, where the loader finds
// it; from then on it is an ordinary file there.
bool StoreFetchedFile(const std::string& path, const uint8_t* data, uint64_t size) {
	std::error_code ec;
	std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
	FILE* f = std::fopen(path.c_str(), "wb");
	if (f == nullptr) {
		return false;
	}
	const bool ok = std::fwrite(data, 1, size, f) == size;
	if (std::fclose(f) != 0 || !ok) {
		std::remove(path.c_str());
		return false;
	}
	g_lazy.erase(path);
	return true;
}

bool CompleteRead(const uint8_t* data, uint64_t size, bool* rerun) {
	*rerun = false;
	if (!g_pending.active) {
		return false;
	}
	const PendingIo io = std::move(g_pending);
	g_pending          = {};
	const uint64_t n   = std::min(size, io.length);
	if (!io.fetch.empty()) {
		if (!StoreFetchedFile(io.fetch, data, n)) {
			std::printf("Could not store %s (%llu bytes) for loading\n", io.fetch.c_str(),
			            static_cast<unsigned long long>(n));
			g_fetch_failed.insert(io.fetch); // the call runs again and reports the file missing
		}
		*rerun = true;
		return true;
	}
	uint64_t       result = n;
	if (n != 0 && kyty_cpu_write(io.buffer, data, n) != 0) {
		result = io.posix ? ToPosix(kErrInval) : kErrInval;
	} else if (!io.pread) {
		g_lazy_fds[io.fd].pos += n;
	}
	return kyty_cpu_return(result) == 0;
}

void StartBackgroundRead(const std::string& path, uint64_t offset, uint64_t length, uint64_t dest,
                         std::function<void(uint64_t read, int error)> done) {
	BackgroundRead rd;
	rd.id     = g_next_read++;
	rd.path   = path;
	rd.offset = offset;
	rd.length = length;
	rd.dest   = dest;
	rd.done   = std::move(done);
	g_reads.push_back(std::move(rd));
}

bool TakeBackgroundRead(uint32_t* id, std::string* path, uint64_t* offset, uint64_t* length) {
	for (auto& rd: g_reads) {
		if (!rd.taken) {
			rd.taken = true;
			*id      = rd.id;
			*path    = rd.path;
			*offset  = rd.offset;
			*length  = rd.length;
			return true;
		}
	}
	return false;
}

bool CompleteBackgroundRead(uint32_t id, const uint8_t* data, uint64_t size, bool ok) {
	auto it = std::find_if(g_reads.begin(), g_reads.end(), [&](const BackgroundRead& rd) { return rd.id == id; });
	if (it == g_reads.end()) {
		return false;
	}
	BackgroundRead rd = std::move(*it);
	g_reads.erase(it);
	const uint64_t n     = ok ? std::min(size, rd.length) : 0;
	int            error = 0;
	if (!ok) {
		error = EIO;
	} else if (n != 0 && !WriteBytes(rd.dest, data, n)) {
		error = EFAULT;
	}
	rd.done(n, error);
	return true;
}

Handler Find(const std::string& nid) {
	const auto& t  = Table();
	if (auto it = t.find(nid); it != t.end()) {
		return it->second;
	}
	for (const HandlerTable* table: {&SystemTable(), &AmprTable(), &AudioTable(), &JsonTable(), &NpTable(), &AgcTable(), &VideoOutTable(),
	                                  &PadTable(), &VideoDecTable(), &ImeTable(), &FiberTable()}) {
		if (auto it = table->find(nid); it != table->end()) {
			return it->second;
		}
	}
	return nullptr;
}

// --- For hle_system.cpp (hle_internal.h) ---

uint64_t AllocObject(uint64_t size) {
	return NewObject(size);
}
std::string GuestHostPath(const std::string& guest) {
	return HostPath(guest);
}
void MountGuestDir(const std::string& point, const std::string& host_dir) {
	g_mounts[point] = host_dir;
}
void UnmountGuestDir(const std::string& point) {
	g_mounts.erase(point);
}
uint64_t ElapsedUs() {
	return NowNs() / 1000;
}
void CallGuestThenReturn(uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t ret) {
	kyty_cpu_set_args(a0, a1, a2);
	kyty_cpu_set_reg(1, a3);  // rcx
	kyty_cpu_set_reg(8, fn);  // r8
	kyty_cpu_set_reg(9, ret); // r9
	kyty_cpu_set_ip(kCallThenReturn);
}
void CallGuestThenRetry(const uint64_t* args, uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2) {
	// The frame below the caller's return address: the callback returns into the trampoline, which
	// restores the arguments and r11 and returns to the stub. 80 bytes keep the callback's stack
	// aligned as a call would.
	const uint64_t sp     = kyty_cpu_get_sp();
	const uint64_t stub   = kyty_cpu_get_ip();
	const uint64_t cookie = 0x4b59545952540000ull | (++g_retry_cookie & 0xffffull);
	const uint64_t frame[10] = {kCallThenRetry, args[0], args[1], args[2], args[3], args[4], args[5], cookie, 0, stub};
	kyty_cpu_write(sp - sizeof(frame), frame, sizeof(frame));
	kyty_cpu_set_sp(sp - sizeof(frame));
	g_retries[sp] = {stub, cookie};
	kyty_cpu_set_args(a0, a1, a2);
	kyty_cpu_set_ip(fn);
}
bool TakeRetry(uint64_t* callback_result) {
	if (g_retries.empty()) {
		return false;
	}
	const auto it = g_retries.find(kyty_cpu_get_sp());
	if (it == g_retries.end() || it->second.stub != kyty_cpu_get_ip()) {
		return false;
	}
	KytyCpuContext ctx;
	kyty_cpu_save(&ctx);
	if (ctx.gpr[11] != it->second.cookie) {
		return false; // a new call from the same place: the callback never came back
	}
	g_retries.erase(it);
	*callback_result = ctx.gpr[0];
	return true;
}
Action LoadModuleThenReturn(const std::string& guest_path, uint64_t ret, uint64_t* result) {
	const std::string path = ModuleHostPath(guest_path);
	NoteCall(guest_path);
	if (FetchFirst(path)) {
		return Action::Wait;
	}
	uint64_t       init = 0, handle = 0;
	const uint64_t err  = g_ctx.load_module != nullptr ? g_ctx.load_module(path, &init, &handle) : kErrNoent;
	if (err != 0 || init == 0) {
		*result = err != 0 ? err : ret;
		return Action::Return;
	}
	CallGuestThenReturn(init, 0, 0, 0, 0, ret);
	return Action::Jumped;
}
const Context& HleContext() {
	return g_ctx;
}
void GpuSubmit(uint64_t addr, uint32_t num_dw, uint32_t driver_queue, bool compute) {
	GpuEnqueue(addr, num_dw, GpuQueueFor(driver_queue, compute));
}

std::vector<GpuWait> GetGpuWaits() {
	std::vector<GpuWait> out;
	for (const auto& [queue, list]: g_gpu_queues) {
		if (list.empty() || !list.front().blocked) continue;
		out.push_back(list.front().wait);
		out.back().queue   = queue;
		out.back().pending = static_cast<uint32_t>(list.size());
	}
	return out;
}

GpuQueueStats GetGpuQueueStats() {
	return {g_gpu_queued, g_gpu_waits, g_gpu_waits_timed_out};
}

void PumpGpu() {
	PumpGpuQueues();
}

void NoteGpuWrite(uint64_t addr, uint64_t size, const char* by) {
	constexpr uint64_t kNear = 4096;
	const uint64_t     end   = addr + size;
	// The range that starts at or before this write takes it in if it is near and of its kind,
	// and with it any range the grown one now reaches.
	auto it = g_gpu_writes.upper_bound(addr);
	if (it != g_gpu_writes.begin()) {
		auto& before = std::prev(it)->second;
		if (before.by == by && addr <= before.end + kNear) {
			before.end = std::max(before.end, end);
			before.count++;
			while (it != g_gpu_writes.end() && it->second.by == by && it->first <= before.end + kNear) {
				before.end = std::max(before.end, it->second.end);
				before.count += it->second.count;
				it = g_gpu_writes.erase(it);
			}
			return;
		}
	}
	if (it != g_gpu_writes.end() && it->second.by == by && it->first <= end + kNear) {
		GpuWrite grown = it->second;
		grown.start    = addr;
		grown.end      = std::max(grown.end, end);
		grown.count++;
		g_gpu_writes.erase(it);
		g_gpu_writes[addr] = grown;
		return;
	}
	if (g_gpu_writes.size() < 4096 && !g_gpu_writes.contains(addr)) {
		g_gpu_writes[addr] = {addr, end, 1, by};
	}
}

std::vector<GpuWrite> GetGpuWrites() {
	std::vector<GpuWrite> out;
	for (const auto& [start, w]: g_gpu_writes) {
		out.push_back(w);
	}
	return out;
}

double NowMsForReport() {
	return NowMs();
}
uint64_t PosixResult(uint64_t v) {
	return ToPosix(v);
}
bool LazyFileSize(const std::string& host_path, uint64_t* size) {
	auto it = g_lazy.find(host_path);
	if (it == g_lazy.end()) {
		return false;
	}
	*size = it->second;
	return true;
}
bool IsLazyDirectory(const std::string& host_path) {
	return IsLazyDir(host_path);
}
uint64_t StatHostPath(const std::string& host_path, uint64_t out) {
	struct stat st {};
	if (auto it = g_lazy.find(host_path); it != g_lazy.end()) {
		return WriteStat(false, static_cast<int64_t>(it->second), out);
	}
	if (::stat(host_path.c_str(), &st) == 0) {
		return WriteStat(S_ISDIR(st.st_mode), st.st_size, out);
	}
	return IsLazyDir(host_path) ? WriteStat(true, 0, out) : kErrNoent;
}
uint64_t TriggerAmprEvent(uint64_t eq, uint64_t ident, uint64_t data) {
	QueuedEvent* e = FindEvent(eq, kEvfiltAmpr, ident);
	if (e == nullptr) {
		return g_equeues.contains(eq) ? kErrNoent : kErrBadf;
	}
	if (e->triggered) {
		e->pending.push_back({data, 0}); // AmprEventTriggerFunc keeps each one
	} else {
		e->triggered = true;
		e->data      = data;
	}
	return kOk;
}

int AddVideoOutEvent(uint64_t eq, uint64_t ident, uint64_t udata, bool triggered, uint64_t payload) {
	QueuedEvent e {.ident = ident, .filter = kEvfiltVideoOut, .udata = udata};
	if (triggered) {
		e.triggered = true;
		e.fflags    = 1;
		e.data      = VideoOutEventData(0, payload);
	}
	return AddEvent(eq, e) == kOk ? 0 : -1;
}
int TriggerVideoOutEvent(uint64_t eq, uint64_t ident, uint64_t payload) {
	QueuedEvent* e = FindEvent(eq, kEvfiltVideoOut, ident);
	if (e == nullptr) {
		return g_equeues.contains(eq) ? -2 : -1;
	}
	e->fflags    = std::min(e->fflags + 1u, 0xfu); // TriggerVideoOutEvent
	e->data      = VideoOutEventData(e->data, payload);
	e->triggered = true;
	return 0;
}
int DeleteKernelEvent(uint64_t eq, int16_t filter, uint64_t ident) {
	const uint64_t result = DeleteEvent(eq, filter, ident);
	return result == kOk ? 0 : result == kErrBadf ? -1 : -2;
}

void SleepUntilUs(uint64_t elapsed_us) {
	Cur().wake_ms = g_start_ms + static_cast<double>(elapsed_us) / 1000.0;
}
void TriggerKernelUserEvent(uint64_t eq, uint64_t ident, uint64_t udata) {
	const uint64_t args[6] = {eq, ident, udata, 0, 0, 0};
	uint64_t       result  = 0;
	TriggerUserEvent(args, &result);
}
uint64_t OpenStereoAudioPort(int type, uint32_t frames, uint32_t freq) {
	const uint64_t args[6] = {0, static_cast<uint64_t>(type), 0, frames, freq, 4 /* float stereo */};
	uint64_t       handle  = 0;
	AudioOutOpen(args, &handle);
	return IsKernelError(handle) || (handle >> 31) != 0 ? 0 : handle;
}
void QueueStereoAudio(uint64_t handle, const float* samples, uint32_t frames) {
	AudioPort* p = AudioPortAt(handle);
	if (p == nullptr || frames == 0 || p->type == kAudioPortTypeVibration) {
		return;
	}
	const size_t port  = static_cast<size_t>(p - g_audio.data());
	auto&        queue = g_audio_queue[port];
	if (g_audio_rate[port] != p->freq) {
		queue.clear();
		g_audio_rate[port] = p->freq;
	}
	queue.insert(queue.end(), samples, samples + 2 * static_cast<size_t>(frames));
	if (queue.size() > kAudioQueueMax) {
		queue.erase(queue.begin(), queue.begin() + static_cast<ptrdiff_t>(queue.size() - kAudioQueueMax));
	}
	g_audio_stats.frames += frames;
	g_audio_stats.outputs++;
}
void CloseAudioPort(uint64_t handle) {
	if (AudioPort* p = AudioPortAt(handle); p != nullptr) {
		*p = {};
	}
}

// --- AMM mappings (src/kernel/memory.cpp) ---

constexpr uint64_t kAmmErrRegionNotFullyMapped = 0x81912011u;

bool IsAmmRange(uint64_t va, uint64_t size) {
	return size != 0 && ((va | size) & (kPage16k - 1)) == 0 && va >= kAmmBase && va < kAmmBase + kAmmSize &&
	       size <= kAmmBase + kAmmSize - va;
}
namespace {
// Fresh memory at `va`, replacing whatever was mapped there.
uint64_t MapFixedAt(uint64_t va, uint64_t size, int prot, uint64_t offset, int mtype) {
	if (kyty_cpu_map(va, size, CpuProt(prot)) != 0) {
		return kErrNomem;
	}
	Vma v;
	v.prot   = prot;
	v.kind   = VmaKind::Direct;
	v.offset = offset;
	v.mtype  = mtype;
	v.name   = "anon";
	VmaAdd(va, size, std::move(v));
	return kOk;
}
// Whether [va, va + size) is covered by mappings that all pass `ok`.
template <class F>
bool Covered(uint64_t va, uint64_t size, F ok) {
	uint64_t at = va;
	while (at < va + size) {
		const auto* v = VmaFind(at);
		if (v == nullptr || !ok(v->second)) {
			return false;
		}
		at = v->first + v->second.size;
	}
	return true;
}
} // namespace
uint64_t AmmMapAutomatic(uint64_t va, uint64_t size, int type, int prot, bool into_prt) {
	if (!IsAmmRange(va, size)) {
		return kErrInval;
	}
	if ((prot & 4) != 0) {
		return kErrAcces; // no CPU execute
	}
	if (into_prt && !Covered(va, size, [](const Vma& v) { return v.prt; })) {
		return kErrAcces;
	}
	return MapFixedAt(va, size, prot, 0, type);
}
uint64_t AmmMapDirect(uint64_t va, uint64_t dmem_offset, uint64_t size, int type, int prot) {
	if ((va & (kPage16k - 1)) != 0 || (size & (kPage16k - 1)) != 0 || size == 0 ||
	    (dmem_offset & (kPage16k - 1)) != 0) {
		return kErrInval;
	}
	return MapFixedAt(va, size, prot, dmem_offset, type);
}
uint64_t AmmMapPrt(uint64_t va, uint64_t size) {
	if (!IsAmmRange(va, size)) {
		return kErrInval;
	}
	if (kyty_cpu_map(va, size, 0) != 0) {
		return kErrNomem;
	}
	Vma v;
	v.kind = VmaKind::Reserved;
	v.prt  = true;
	v.name = "anon";
	VmaAdd(va, size, std::move(v));
	return kOk;
}
// The pages move: copied to the PRT addresses, then unmapped at the old ones.
uint64_t AmmRemapIntoPrt(uint64_t va, uint64_t old_va, uint64_t size, int prot) {
	if (!IsAmmRange(va, size) || !IsAmmRange(old_va, size)) {
		return kErrInval;
	}
	if (!Covered(va, size, [](const Vma& v) { return v.prt; })) {
		return kErrAcces;
	}
	if (!Covered(old_va, size, [](const Vma& v) { return v.kind == VmaKind::Direct; })) {
		return kAmmErrRegionNotFullyMapped;
	}
	const auto* old    = VmaFind(old_va);
	const uint64_t err = MapFixedAt(va, size, prot, old->second.offset, old->second.mtype);
	if (err != kOk) {
		return err;
	}
	std::vector<uint8_t> buf(std::min<uint64_t>(size, 1u << 20));
	for (uint64_t done = 0; done < size; done += buf.size()) {
		const uint64_t n = std::min<uint64_t>(buf.size(), size - done);
		kyty_cpu_read(old_va + done, buf.data(), n);
		kyty_cpu_write(va + done, buf.data(), n);
	}
	VmaRemove(old_va, size);
	kyty_cpu_unmap(old_va, size);
	return kOk;
}
uint64_t AmmUnmap(uint64_t va, uint64_t size) {
	if (!IsAmmRange(va, size)) {
		return kErrInval;
	}
	VmaRemove(va, size); // holes are fine, even a range with nothing mapped
	kyty_cpu_unmap(va, size);
	return kOk;
}
uint64_t AllocateDirect(uint64_t search_start, uint64_t search_end, uint64_t len, uint64_t align, int type,
                        uint64_t out) {
	return BadDirectRequest(search_start, search_end, len, align) || out == 0
	           ? kErrInval
	           : AllocatePhysical(search_start, search_end, len, align, type, out);
}

uint64_t CallCount() {
	return g_calls;
}

void CountCall() {
	g_calls++;
}

} // namespace WebHle

// For RDTSC, and for the core number of RDTSCP and RDPID (Blink's time.c, patched in CMakeLists.txt).
extern "C" uint64_t kyty_read_tsc() {
	return WebHle::ReadTsc();
}
extern "C" uint32_t kyty_current_core() {
	return WebHle::CurrentCore();
}
