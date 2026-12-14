// See hle_kernel.h. Each handler names the KytyPS5 function it stands in for.

#include "hle_kernel.h"

#include "guest_cpu.h"
#include "graphics/guest_gpu/pm4.h"

#include <emscripten.h>
#include <emscripten/html5.h>

#include <cerrno>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <map>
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
constexpr uint64_t kObjects     = 0x0000000010400000ull; // errno, thread and mutex objects (RW)
constexpr uint64_t kObjectsSize = 0x100000;
constexpr uint64_t kErrnoAddr   = kObjects;
constexpr uint64_t kSelfAddr    = kObjects + 0x100;
constexpr uint64_t kCode        = 0x0000000010500000ull; // trampolines (RX)
constexpr uint64_t kCallVoidAndReturn0 = kCode;          // sub rsp,8; call rdi; add rsp,8; xor eax,eax; ret

// Flexible and direct memory: virtual addresses are handed out from here, 16 KiB aligned. Blink
// only backs pages that are touched, so large reservations are cheap.
constexpr uint64_t kMapBase         = 0x0000001000000000ull;
constexpr uint64_t kDirectMemorySize = 0x140000000ull; // 5 GiB
constexpr uint64_t kPage16k          = 0x4000;

Context  g_ctx;
uint64_t g_calls       = 0;
uint64_t g_next_object = 0;
uint64_t g_next_phys   = 0;
double   g_start_ms    = 0;

std::unordered_map<uint64_t, uint64_t> g_specific; // pthread key -> value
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
};
PendingIo g_pending;

bool IsLazyDir(const std::string& path) {
	const std::string prefix = path.back() == '/' ? path : path + "/";
	auto it = g_lazy.lower_bound(prefix);
	return it != g_lazy.end() && it->first.rfind(prefix, 0) == 0;
}

uint64_t Read64(uint64_t addr) {
	uint64_t v = 0;
	kyty_cpu_read(addr, &v, sizeof(v));
	return v;
}
uint32_t Read32(uint64_t addr) {
	uint32_t v = 0;
	kyty_cpu_read(addr, &v, sizeof(v));
	return v;
}
bool Write64(uint64_t addr, uint64_t v) {
	return addr != 0 && kyty_cpu_write(addr, &v, sizeof(v)) == 0;
}
bool Write32(uint64_t addr, uint32_t v) {
	return addr != 0 && kyty_cpu_write(addr, &v, sizeof(v)) == 0;
}
std::string ReadString(uint64_t addr, size_t max = 1024) {
	std::string s;
	for (size_t i = 0; addr != 0 && i < max; i++) {
		char c = 0;
		if (kyty_cpu_read(addr + i, &c, 1) != 0 || c == 0) {
			break;
		}
		s += c;
	}
	return s;
}

uint64_t NewObject(uint64_t size = 64) {
	const uint64_t addr = g_next_object;
	if (addr + size > kObjects + kObjectsSize) {
		return 0;
	}
	g_next_object += (size + 15) & ~15ull;
	return addr;
}

uint64_t Align(uint64_t v, uint64_t a) {
	return (v + a - 1) & ~(a - 1);
}

uint64_t NowNs() {
	return static_cast<uint64_t>((emscripten_get_now() - g_start_ms) * 1e6);
}

void SetErrno(int e) {
	Write32(kErrnoAddr, static_cast<uint32_t>(e));
}

// --- Time (LibKernel time functions in src/kernel/pthread.cpp) ---

Action GetProcessTime(const uint64_t* /*a*/, uint64_t* r) { // sceKernelGetProcessTime: microseconds
	*r = NowNs() / 1000;
	return Action::Return;
}
Action GetCounter(const uint64_t* /*a*/, uint64_t* r) { // ProcessTimeCounter, ReadTsc
	*r = NowNs();
	return Action::Return;
}
Action GetCounterFrequency(const uint64_t* /*a*/, uint64_t* r) {
	*r = 1000000000ull;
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
	*r = kErrnoAddr;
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
Action PthreadKeyCreate(const uint64_t* a, uint64_t* r) {
	*r = Write32(a[0], static_cast<uint32_t>(g_next_key++)) ? kOk : kErrInval;
	return Action::Return;
}
Action PthreadGetspecific(const uint64_t* a, uint64_t* r) {
	auto it = g_specific.find(a[0] & 0xffffffffu);
	*r      = it == g_specific.end() ? 0 : it->second;
	return Action::Return;
}
Action PthreadSetspecific(const uint64_t* a, uint64_t* r) {
	g_specific[a[0] & 0xffffffffu] = a[1];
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
	// Condition variable wait in progress.
	uint64_t cond = 0, cond_mutex = 0, cond_count = 0;
	bool     cond_signaled = false;
	double   cond_deadline = 0;
	// Semaphore/event flag wait in progress (see WaitTimedOut).
	uint64_t wait_key      = 0;
	double   wait_deadline = 0;
	std::string name;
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
	const double now = NowMs();
	for (size_t k = 1; k <= g_threads.size(); k++) {
		const size_t i = (g_cur + k) % g_threads.size();
		if ((i != g_cur || include_current) && Runnable(g_threads[i], now)) {
			return static_cast<int64_t>(i);
		}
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
	if (h < kObjects || h >= kObjects + kObjectsSize) {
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

// Thread attributes: +0 stack size.
Action AttrInit(const uint64_t* a, uint64_t* r) {
	const uint64_t h = NewObject();
	*r = h != 0 && Write64(a[0], h) && Write64(h, kStackSize) ? kOk : kErrNomem;
	return Action::Return;
}
Action AttrSetstacksize(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	*r = h != 0 && Write64(h, a[1]) ? kOk : kErrInval;
	return Action::Return;
}
Action AttrGetstacksize(const uint64_t* a, uint64_t* r) {
	const uint64_t h = ObjectAt(a[0]);
	*r = h != 0 && Write64(a[1], Read64(h)) ? kOk : kErrInval;
	return Action::Return;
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
	uint64_t stack = kStackSize;
	if (attr != 0) {
		const uint64_t h = Read64(attr);
		if (h >= kObjects && h < kObjects + kObjectsSize && Read64(h) > stack) {
			stack = Align(Read64(h), 0x10000);
		}
	}
	Thread t;
	t.handle = NewObject();
	if (t.handle == 0) {
		*r = kErrNomem;
		return Action::Return;
	}
	Write64(t.handle, t.handle);
	t.name = ReadString(name, 64);

	const uint64_t stack_base = g_next_stack;
	g_next_stack += stack + 0x10000; // guard gap
	kyty_cpu_map(stack_base, stack, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE);
	RecordStack(stack_base, stack);
	uint64_t tcb = 0;
	t.tls_block  = NewTls(&tcb);

	kyty_cpu_save(&t.ctx); // flags and mxcsr from the creating thread
	std::memset(t.ctx.gpr, 0, sizeof(t.ctx.gpr));
	std::memset(t.ctx.xmm, 0, sizeof(t.ctx.xmm));
	const uint64_t sp = stack_base + stack - 64 - 8; // rsp + 8 aligned, as after a call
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
	Cur().finished = true;
	Cur().retval   = a[0];
	return Action::Jumped; // the loader switches to another thread
}
Action PthreadSelf(const uint64_t* /*a*/, uint64_t* r) {
	*r = Cur().handle;
	return Action::Return;
}
Action PthreadGetthreadid(const uint64_t* /*a*/, uint64_t* r) {
	*r = g_cur + 1;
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
Action TlsGetAddr(const uint64_t* a, uint64_t* r) { // __tls_get_addr({module, offset})
	*r = Cur().tls_block + Read64(a[0] + 8);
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
void WaitDone() {
	Cur().wait_key = 0;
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

// sceKernelLoadStartModule(path, args, argp, flags, opt, int* res): loads and links the module
// through the loader, then runs its initializer through a trampoline that stores the result in
// *res and returns the module handle.
Action LoadStartModule(const uint64_t* a, uint64_t* r) {
	uint64_t init = 0, handle = 0;
	const uint64_t err = g_ctx.load_module != nullptr
	                         ? g_ctx.load_module(HostPath(ReadString(a[0])), &init, &handle)
	                         : kErrNoent;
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
	const uint64_t addr = g_ctx.dlsym != nullptr ? g_ctx.dlsym(static_cast<uint32_t>(a[0]), ReadString(a[1])) : 0;
	if (a[2] != 0) {
		Write64(a[2], addr);
	}
	*r = addr != 0 ? kOk : kErrSrch;
	return Action::Return;
}

// --- Event queues (src/kernel/eventQueue.cpp) ---

constexpr int16_t kEvfiltUser     = -11;
constexpr int16_t kEvfiltVideoOut = -13;
constexpr uint64_t kVideoOutEventFlip   = 0;
constexpr uint64_t kVideoOutEventVblank = 1;

struct QueuedEvent {
	uint64_t ident  = 0;
	int16_t  filter = 0;
	uint64_t data   = 0;
	uint64_t udata  = 0;
	bool     triggered = false;
};
std::map<uint64_t, std::vector<QueuedEvent>> g_equeues; // handle -> events
double g_last_vblank_ms = 0;
uint64_t g_vblank_count = 0;

void TriggerEvents(int16_t filter, uint64_t ident, uint64_t data) {
	for (auto& [h, events]: g_equeues) {
		for (auto& e: events) {
			if (e.filter == filter && e.ident == ident) {
				e.triggered = true;
				e.data      = data;
			}
		}
	}
}

// Video out event data, as MakeVideoOutEventData builds it: time, a 4-bit counter and the payload.
uint64_t VideoOutEventData(uint64_t counter, uint64_t payload) {
	return (NowNs() / 1000 & 0xfffu) | ((counter & 0xfu) << 12u) | ((payload & 0x0000ffffffffffffull) << 16u);
}

void TickVblank() {
	const double now = NowMs();
	if (now - g_last_vblank_ms >= 1000.0 / 60.0) {
		g_last_vblank_ms = now;
		g_vblank_count++;
		TriggerEvents(kEvfiltVideoOut, kVideoOutEventVblank, VideoOutEventData(g_vblank_count, 0));
	}
}

Action CreateEqueue(const uint64_t* a, uint64_t* r) { // (eq*, name)
	const uint64_t h = NewObject(16);
	g_equeues[h];
	*r = h != 0 && Write64(a[0], h) ? kOk : kErrNomem;
	return Action::Return;
}
Action DeleteEqueue(const uint64_t* a, uint64_t* r) {
	g_equeues.erase(a[0]);
	*r = kOk;
	return Action::Return;
}
void AddEvent(uint64_t eq, int16_t filter, uint64_t ident, uint64_t udata) {
	auto& events = g_equeues[eq];
	for (auto& e: events) {
		if (e.filter == filter && e.ident == ident) {
			e.udata = udata;
			return;
		}
	}
	events.push_back({ident, filter, 0, udata, false});
}
Action AddUserEvent(const uint64_t* a, uint64_t* r) { // (eq, id)
	AddEvent(a[0], kEvfiltUser, static_cast<uint32_t>(a[1]), 0);
	*r = kOk;
	return Action::Return;
}
Action TriggerUserEvent(const uint64_t* a, uint64_t* r) { // (eq, id, udata)
	for (auto& e: g_equeues[a[0]]) {
		if (e.filter == kEvfiltUser && e.ident == static_cast<uint32_t>(a[1])) {
			e.triggered = true;
			e.udata     = a[2];
		}
	}
	*r = kOk;
	return Action::Return;
}
Action DeleteUserEvent(const uint64_t* a, uint64_t* r) {
	auto& events = g_equeues[a[0]];
	events.erase(std::remove_if(events.begin(), events.end(),
	                            [&](const QueuedEvent& e) {
		                            return e.filter == kEvfiltUser && e.ident == static_cast<uint32_t>(a[1]);
	                            }),
	             events.end());
	*r = kOk;
	return Action::Return;
}
// sceKernelWaitEqueue(eq, KernelEvent* out, int num, int* count, KernelUseconds* timeout)
Action WaitEqueue(const uint64_t* a, uint64_t* r) {
	TickVblank();
	auto it = g_equeues.find(a[0]);
	if (it == g_equeues.end()) {
		*r = kErrBadf;
		return Action::Return;
	}
	uint32_t n = 0;
	for (auto& e: it->second) {
		if (!e.triggered || n >= static_cast<uint32_t>(a[2])) {
			continue;
		}
		uint8_t ev[32] = {};
		std::memcpy(ev, &e.ident, 8);
		std::memcpy(ev + 8, &e.filter, 2);
		std::memcpy(ev + 16, &e.data, 8);
		std::memcpy(ev + 24, &e.udata, 8);
		kyty_cpu_write(a[1] + 32ull * n, ev, sizeof(ev));
		e.triggered = false; // all events here are edge/clear events
		n++;
	}
	if (n != 0 || (a[4] != 0 && Read32(a[4]) == 0)) {
		WaitDone();
		Write32(a[3], n);
		*r = kOk;
		return Action::Return;
	}
	if (WaitTimedOut(a[0] ^ 0x5157, a[4])) {
		WaitDone();
		Write32(a[3], 0);
		*r = kErrTimedout;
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

// --- VideoOut (src/graphics/presentation/videoOut.cpp) ---
//
// Buffers the program registers are shown on the page's canvas when it submits a flip, read
// straight from guest memory. That works for images the CPU drew in linear layout; GPU-rendered,
// tiled images need the GPU emulation this build doesn't have.

struct VideoBuffers {
	uint64_t addr[16] = {};
	uint32_t width = 0, height = 0, pitch = 0, tiling = 0;
	uint64_t format = 0;
};
VideoBuffers g_video[4]; // per set index
int          g_buffer_set[16] = {}; // buffer index -> set index
uint64_t     g_flip_count     = 0;
int64_t      g_flip_arg       = 0;
int          g_current_buffer = -1;
Frame        g_frame;
bool         g_frame_pending = false;

Action VideoOutOpen(const uint64_t* /*a*/, uint64_t* r) {
	*r = 1;
	return Action::Return;
}
// (handle, set_index, start, VideoOutBuffers*, num, attribute*, category, option)
Action VideoOutRegisterBuffers2(const uint64_t* a, uint64_t* r) {
	const uint32_t set = static_cast<uint32_t>(a[1]) & 3u, start = static_cast<uint32_t>(a[2]);
	const uint32_t num = static_cast<uint32_t>(a[4]);
	auto&          v   = g_video[set];
	const uint64_t attr = a[5];
	v.tiling = Read32(attr + 4);
	v.width  = Read32(attr + 12);
	v.height = Read32(attr + 16);
	v.pitch  = Read32(attr + 20);
	v.format = Read64(attr + 32);
	for (uint32_t i = 0; i < num && start + i < 16; i++) {
		v.addr[start + i]         = Read64(a[3] + 32ull * i);
		g_buffer_set[start + i] = static_cast<int>(set);
	}
	*r = static_cast<uint32_t>(a[1]);
	return Action::Return;
}
Action VideoOutSubmitFlip(const uint64_t* a, uint64_t* r) { // (handle, index, mode, arg)
	const int index = static_cast<int>(a[1]);
	g_flip_count++;
	g_flip_arg = static_cast<int64_t>(a[3]);
	if (index >= 0 && index < 16) {
		const auto& v = g_video[g_buffer_set[index]];
		g_current_buffer = index;
		g_frame          = {v.addr[index], v.width, v.height, v.pitch, v.format, v.tiling};
		g_frame_pending  = v.addr[index] != 0;
	}
	TriggerEvents(kEvfiltVideoOut, kVideoOutEventFlip, VideoOutEventData(g_flip_count, a[3]));
	*r = kOk;
	return Action::Return;
}
Action VideoOutGetFlipStatus(const uint64_t* a, uint64_t* r) { // (handle, VideoOutFlipStatus*)
	uint8_t st[128] = {};
	const uint64_t now = NowNs() / 1000;
	std::memcpy(st + 0, &g_flip_count, 8);
	std::memcpy(st + 8, &now, 8);
	std::memcpy(st + 24, &g_flip_arg, 8);
	std::memcpy(st + 56, &g_current_buffer, 4);
	*r = kyty_cpu_write(a[1], st, sizeof(st)) == 0 ? kOk : kErrInval;
	return Action::Return;
}
Action VideoOutGetVblankStatus(const uint64_t* a, uint64_t* r) { // (handle, status*)
	TickVblank();
	uint8_t st[32] = {};
	const uint64_t now = NowNs() / 1000;
	std::memcpy(st, &g_vblank_count, 8);
	std::memcpy(st + 8, &now, 8);
	*r = kyty_cpu_write(a[1], st, sizeof(st)) == 0 ? kOk : kErrInval;
	return Action::Return;
}
Action VideoOutAddFlipEvent(const uint64_t* a, uint64_t* r) { // (eq, handle, udata)
	AddEvent(a[0], kEvfiltVideoOut, kVideoOutEventFlip, a[2]);
	*r = kOk;
	return Action::Return;
}
Action VideoOutAddVblankEvent(const uint64_t* a, uint64_t* r) {
	AddEvent(a[0], kEvfiltVideoOut, kVideoOutEventVblank, a[2]);
	*r = kOk;
	return Action::Return;
}
Action VideoOutWaitVblank(const uint64_t* /*a*/, uint64_t* r) {
	const double next = g_last_vblank_ms + 1000.0 / 60.0;
	*r = 0;
	Cur().wake_ms = next;
	return Action::Yield;
}
Action VideoOutGetEventData(const uint64_t* a, uint64_t* r) { // (KernelEvent*, int64_t* data)
	const uint64_t raw = Read64(a[0] + 16);
	uint64_t       d   = raw >> 16u;
	if (Read64(a[0]) == kVideoOutEventFlip && (raw & 0x8000000000000000ull) != 0) {
		d |= 0xffff000000000000ull;
	}
	*r = Write64(a[1], d) ? kOk : kErrInval;
	return Action::Return;
}
Action VideoOutGetEventId(const uint64_t* a, uint64_t* r) {
	*r = Read64(a[0]);
	return Action::Return;
}

// --- Pad and UserService (src/libs/controller.cpp, libUserService.cpp) ---

PadState g_pad;

Action PadOpen(const uint64_t* /*a*/, uint64_t* r) {
	*r = 1;
	return Action::Return;
}
// ScePadData, 120 bytes (src/libs/padData.h).
bool WritePadData(uint64_t out) {
	uint8_t d[120] = {};
	std::memcpy(d, &g_pad.buttons, 4);
	d[4] = g_pad.lx;
	d[5] = g_pad.ly;
	d[6] = g_pad.rx;
	d[7] = g_pad.ry;
	d[8] = g_pad.l2;
	d[9] = g_pad.r2;
	const float w = 1.0f;
	std::memcpy(d + 24, &w, 4);     // orientation_w
	d[76]               = 1;        // connected
	const uint64_t ts   = NowNs() / 1000;
	std::memcpy(d + 80, &ts, 8);    // timestamp
	d[104]              = 1;        // connected_count
	return kyty_cpu_write(out, d, sizeof(d)) == 0;
}
Action PadReadState(const uint64_t* a, uint64_t* r) { // (handle, ScePadData*)
	*r = WritePadData(a[1]) ? kOk : kErrInval;
	return Action::Return;
}
Action PadRead(const uint64_t* a, uint64_t* r) { // (handle, ScePadData*, num) -> count
	*r = a[2] > 0 && WritePadData(a[1]) ? 1 : 0;
	return Action::Return;
}
Action UserServiceGetInitialUser(const uint64_t* a, uint64_t* r) {
	*r = Write32(a[0], 1) ? kOk : kErrInval;
	return Action::Return;
}
Action UserServiceGetLoginUserIdList(const uint64_t* a, uint64_t* r) {
	const int32_t ids[4] = {1, -1, -1, -1};
	*r = kyty_cpu_write(a[0], ids, sizeof(ids)) == 0 ? kOk : kErrInval;
	return Action::Return;
}
Action UserServiceGetUserName(const uint64_t* a, uint64_t* r) { // (id, char*, size)
	const char name[] = "Player";
	*r = a[2] >= sizeof(name) && kyty_cpu_write(a[1], name, sizeof(name)) == 0 ? kOk : kErrInval;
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
// Command buffers the program submits are walked packet by packet, as CommandProcessor does. The
// packets that touch memory the CPU can see are carried out here: WRITE_DATA, DMA_DATA copies and
// fills, and RELEASE_MEM / EVENT_WRITE_EOP labels and interrupts, so programs waiting on GPU fences
// carry on. Draws and dispatches are only counted: rendering them needs the WebGPU renderer.

constexpr int16_t kEvfiltGraphics = -14;

uint64_t g_gpu_submits = 0, g_gpu_packets = 0, g_gpu_draws = 0, g_gpu_dispatches = 0;
uint64_t g_gpu_labels = 0, g_gpu_unknown = 0;

void GpuReleaseMemNow(uint32_t data_sel, uint32_t int_sel, uint64_t addr, uint64_t data) {
	g_gpu_labels++;
	if (addr != 0 && int_sel != 4) {
		switch (data_sel) {
			case 1: Write32(addr, static_cast<uint32_t>(data)); break;
			case 3: data = NowNs() / 10; [[fallthrough]]; // 100 MHz reference clock
			case 2: Write64(addr, data); break;
			default: break;
		}
	}
	if (int_sel != 0 && int_sel != 3) {
		for (auto& [h, events]: g_equeues) {
			for (auto& e: events) {
				if (e.filter == kEvfiltGraphics) {
					e.triggered = true;
				}
			}
		}
	}
}

// Fences that wait for the browser GPU (SetGpuFenceDeferral): a RELEASE_MEM / EVENT_WRITE_EOP
// behind recorded draws is held until the page reports that batch finished, write-backs included.
struct DeferredRelease {
	uint32_t data_sel, int_sel;
	uint64_t addr, data;
	uint32_t batch; // 0 while its draws are still waiting to be taken
};
std::vector<DrawRecord>      g_draws;
bool                         g_defer_fences = false;
std::vector<DeferredRelease> g_deferred;
uint32_t                     g_draw_batch = 0;

void GpuReleaseMem(uint32_t data_sel, uint32_t int_sel, uint64_t addr, uint64_t data) {
	if (g_defer_fences && (!g_draws.empty() || !g_deferred.empty())) {
		g_deferred.push_back({data_sel, int_sel, addr, data, 0});
		return;
	}
	GpuReleaseMemNow(data_sel, int_sel, addr, data);
}

void GpuDmaData(const uint32_t* b) {
	const uint32_t control = b[0], control2 = b[5];
	const uint64_t src = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
	const uint64_t dst = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
	const uint32_t n   = control2 & 0x03ffffffu;
	const uint32_t dst_sel = ((control >> 20u) & 0x3u) | ((control2 >> 25u) & 0x4u) | ((control2 >> 26u) & 0x8u);
	const uint32_t src_sel = ((control >> 29u) & 0x3u) | ((control2 >> 24u) & 0x4u) | ((control2 >> 25u) & 0x8u);
	if (dst_sel != 0 || n == 0 || n > (64u << 20u)) {
		return; // only memory destinations
	}
	std::vector<uint8_t> buf(n);
	if (src_sel == 0) {
		kyty_cpu_read(src, buf.data(), n);
	} else if (src_sel == 2) { // fill with the 32-bit value in the source address field
		const uint32_t v = b[1];
		for (uint32_t i = 0; i + 4 <= n; i += 4) {
			std::memcpy(buf.data() + i, &v, 4);
		}
	} else {
		return;
	}
	kyty_cpu_write(dst, buf.data(), n);
}

// Register state for draws (pm4Handlers.cpp CpOpSetShaderReg / CpOpSetContextReg and friends).
struct GpuRegisters {
	std::array<uint32_t, 0x400>  sh {};
	std::array<uint32_t, 0x400>  cx {};
	std::array<bool, 0x400>      cx_set {}; // context registers written so far
	std::array<uint32_t, 0x1000> uc {};
	uint64_t index_base = 0;
	uint32_t index_type = 0, instances = 1;
};
GpuRegisters             g_regs;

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
	return g_regs.cx_set[reg] ? g_regs.cx[reg] : fallback;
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

void GpuRecordDraw(uint32_t vertex_count, uint64_t index_addr) {
	namespace P = Libs::Graphics::Pm4;
	if (g_draws.size() >= 4096) return;
	const auto& sh = g_regs.sh;
	const auto& cx = g_regs.cx;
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
	d.instance_count = std::max<uint32_t>(g_regs.instances, 1);
	d.index_addr     = index_addr;
	d.index_type     = g_regs.index_type & 3u;
	d.prim_type      = g_regs.uc[P::VGT_PRIMITIVE_TYPE] & 0x3fu;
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
	g_draws.push_back(d);
}

void GpuRecordDispatch(const uint32_t* b) {
	namespace P = Libs::Graphics::Pm4;
	if (g_draws.size() >= 4096) return;
	const auto& sh = g_regs.sh;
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
	g_draws.push_back(d);
}

void GpuProcess(uint64_t addr, uint32_t num_dw, int depth = 0) {
	if (addr == 0 || num_dw == 0 || num_dw > (16u << 20u) || depth > 8) {
		return;
	}
	std::vector<uint32_t> cmd(num_dw);
	if (kyty_cpu_read(addr, cmd.data(), num_dw * 4ull) != 0) {
		return;
	}
	for (uint32_t dw = 0; dw < num_dw;) {
		const uint32_t header = cmd[dw];
		const uint32_t type   = header >> 30u;
		uint32_t       size   = 1;
		if (type == 3) {
			size = Libs::Graphics::Pm4::PacketSizeDw(header);
			const uint32_t op = (header >> 8u) & 0xffu;
			const uint32_t* b  = cmd.data() + dw + 1;
			const uint32_t avail = num_dw - dw - 1;
			g_gpu_packets++;
			switch (op) {
				case 0x37: // WRITE_DATA: control, addr lo, addr hi, data...
					if (avail >= 3 && size >= 4) {
						const uint64_t dst = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
						kyty_cpu_write(dst, b + 3, (size - 4) * 4ull);
					}
					break;
				case 0x50: if (avail >= 6) GpuDmaData(b); break;
				case 0x49: // RELEASE_MEM
					if (avail >= 6) {
						GpuReleaseMem((b[1] >> 29u) & 7u, (b[1] >> 24u) & 7u,
						              (b[2] & ~3u) | (static_cast<uint64_t>(b[3]) << 32u),
						              b[4] | (static_cast<uint64_t>(b[5]) << 32u));
					}
					break;
				case 0x47: // EVENT_WRITE_EOP: event, addr lo, addr hi | sel, data lo, data hi
					if (avail >= 5) {
						GpuReleaseMem((b[2] >> 29u) & 7u, (b[2] >> 24u) & 3u,
						              (b[1] & ~3u) | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u),
						              b[3] | (static_cast<uint64_t>(b[4]) << 32u));
					}
					break;
				case 0x3F: // INDIRECT_BUFFER
				case 0x33:
					if (avail >= 3 && size == 4) {
						GpuProcess((b[0] & ~3u) | (static_cast<uint64_t>(b[1]) << 32u), b[2] & 0xfffffu,
						           depth + 1);
					}
					break;
				case 0x76: // SET_SH_REG
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs.sh.data(), 0x400, b[0] & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1));
					break;
				case 0x69: // SET_CONTEXT_REG
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs.cx.data(), 0x400, b[0] & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1), g_regs.cx_set.data());
					break;
				case 0x79: case 0x7A: // SET_UCONFIG_REG(_INDEX)
					if (avail >= 1 && size >= 2) GpuSetRegs(g_regs.uc.data(), 0x1000, b[0] & 0x0fffffffu & ~kRegSelectorMask, b + 1, std::min(size - 2, avail - 1));
					break;
				case 0x63: if (avail >= 4) GpuSetRegsIndirect(g_regs.sh.data(), 0x400, b); break; // SET_SH_REG_INDIRECT
				case 0x9F: if (avail >= 4) GpuSetRegsIndirect(g_regs.cx.data(), 0x400, b, g_regs.cx_set.data()); break; // SET_CONTEXT_REG_INDIRECT
				case 0x26: if (avail >= 2) g_regs.index_base = b[0] | (static_cast<uint64_t>(b[1]) << 32u); break; // INDEX_BASE
				case 0x2A: if (avail >= 1) g_regs.index_type = b[0]; break; // INDEX_TYPE
				case 0x2F: if (avail >= 1) g_regs.instances = b[0]; break; // NUM_INSTANCES
				case 0x2D: // DRAW_INDEX_AUTO: count, initiator
					g_gpu_draws++;
					if (avail >= 1) GpuRecordDraw(b[0], 0);
					break;
				case 0x27: // DRAW_INDEX_2: max, addr lo, addr hi, count, initiator
					g_gpu_draws++;
					if (avail >= 4) GpuRecordDraw(b[3], b[1] | (static_cast<uint64_t>(b[2]) << 32u));
					break;
				case 0x24: case 0x25: case 0x2C: case 0x35: case 0x38: case 0x3A:
					g_gpu_draws++;
					break;
				case 0x15: // DISPATCH_DIRECT: x, y, z, initiator
					g_gpu_dispatches++;
					if (avail >= 4) GpuRecordDispatch(b);
					break;
				case 0x16: case 0x8D: g_gpu_dispatches++; break;
				default: break;
			}
		} else if (type == 2) {
			size = 1; // filler
		} else {
			g_gpu_unknown++;
			size = 1;
		}
		dw += std::max<uint32_t>(size, 1);
	}
}

// Packet { uint32_t* addr; uint32_t dw_num; uint8_t flags; }
Action AgcDriverSubmitDcb(const uint64_t* a, uint64_t* r) {
	g_gpu_submits++;
	GpuProcess(Read64(a[0]), Read32(a[0] + 8));
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitMultiDcbs(const uint64_t* a, uint64_t* r) { // (addrs*, sizes*, count)
	for (uint32_t i = 0; i < static_cast<uint32_t>(a[2]); i++) {
		g_gpu_submits++;
		GpuProcess(Read64(a[0] + 8ull * i), Read32(a[1] + 4ull * i));
	}
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitCommandBuffer(const uint64_t* a, uint64_t* r) { // (queue_ctx, packet)
	g_gpu_submits++;
	GpuProcess(Read64(a[1]), Read32(a[1] + 8));
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitMultiCommandBuffers(const uint64_t* a, uint64_t* r) { // (ctx, addrs*, sizes*, n)
	for (uint32_t i = 0; i < static_cast<uint32_t>(a[3]); i++) {
		g_gpu_submits++;
		GpuProcess(Read64(a[1] + 8ull * i), Read32(a[2] + 4ull * i));
	}
	*r = kOk;
	return Action::Return;
}
Action AgcDriverSubmitAcb(const uint64_t* a, uint64_t* r) { // (queue, packet)
	if (a[1] != 0) {
		g_gpu_submits++;
		GpuProcess(Read64(a[1]), Read32(a[1] + 8));
	}
	*r = kOk;
	return Action::Return;
}
Action AgcDriverAddEqEvent(const uint64_t* a, uint64_t* r) { // (eq, id, udata)
	AddEvent(a[0], kEvfiltGraphics, static_cast<uint32_t>(a[1]), a[2]);
	for (auto& e: g_equeues[a[0]]) {
		if (e.filter == kEvfiltGraphics && e.ident == static_cast<uint32_t>(a[1])) {
			e.data = static_cast<uint32_t>(a[1]);
		}
	}
	*r = kOk;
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
	std::string name;
};
std::map<uint64_t, Vma> g_vmas;          // by start address; never overlapping
std::map<uint64_t, std::pair<uint64_t, int>> g_direct; // allocated direct memory: start -> (size, type)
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
// Direct memory is handed out from the bottom up; releasing only forgets the block.
uint64_t AllocatePhysical(uint64_t search_start, uint64_t search_end, uint64_t len, uint64_t alignment,
                          int type, uint64_t out) {
	const uint64_t a     = alignment > kPage16k ? alignment : kPage16k;
	const uint64_t start = Align(std::max(g_next_phys, search_start), a);
	if (len == 0 || out == 0 || start + len > std::min(search_end, kDirectMemorySize)) {
		return len == 0 || out == 0 ? kErrInval : kErrNomem;
	}
	g_next_phys = start + Align(len, kPage16k);
	g_direct[start] = {Align(len, kPage16k), type};
	return Write64(out, start) ? kOk : kErrInval;
}
Action AllocateDirectMemory(const uint64_t* a, uint64_t* r) { // (start, end, len, align, type, *out)
	*r = AllocatePhysical(a[0], a[1], a[2], a[3], static_cast<int>(a[4]), a[5]);
	return Action::Return;
}
Action AllocateMainDirectMemory(const uint64_t* a, uint64_t* r) { // (len, align, type, *out)
	*r = AllocatePhysical(0, kDirectMemorySize, a[0], a[1], static_cast<int>(a[2]), a[3]);
	return Action::Return;
}
Action AvailableDirectMemorySize(const uint64_t* a, uint64_t* r) { // (start, end, align, *addr, *size)
	const uint64_t start = Align(std::max(g_next_phys, a[0]), a[2] > kPage16k ? a[2] : kPage16k);
	const uint64_t end   = std::min(a[1], kDirectMemorySize);
	*r = Write64(a[3], start) && Write64(a[4], end > start ? end - start : 0) ? kOk : kErrInval;
	return Action::Return;
}
Action ReleaseDirectMemory(const uint64_t* a, uint64_t* r) { // (start, len)
	for (auto it = g_direct.lower_bound(a[0]); it != g_direct.end() && it->first < a[0] + a[1];) {
		it = g_direct.erase(it);
	}
	*r = kOk;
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
	if (a[2] == 0 || (a[2] & 0xffff) != 0 || a[4] == 0) {
		*r = kErrInval;
		return Action::Return;
	}
	*r = AllocatePhysical(a[0], a[1], a[2], a[3] != 0 ? a[3] : 0x10000, 0, a[4]);
	if (*r == kOk) {
		g_pool_size += a[2];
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

// --- Files, on the in-browser file system where the game folder is mounted at /app0 ---

std::string HostPath(const std::string& guest) {
	if (guest.rfind("/app0", 0) == 0) {
		return guest;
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
uint64_t KernelErrno(int e) {
	return 0x80020000u | static_cast<uint32_t>(e == ENOENT ? 2 : e == EBADF ? 9 : e == EACCES ? 13
	                                          : e == EEXIST ? 17 : e == ENOTDIR ? 20
	                                          : e == EISDIR ? 21 : 22);
}
uint64_t OpenImpl(const uint64_t* a) {
	const std::string path  = HostPath(ReadString(a[0]));
	const int         flags = OpenFlags(a[1]);
	if (auto it = g_lazy.find(path); it != g_lazy.end() && (flags & 3) == O_RDONLY) {
		g_lazy_fds[g_next_fd] = {path, it->second, 0};
		return static_cast<uint64_t>(g_next_fd++);
	}
	if ((flags & O_CREAT) != 0) {
		std::error_code ec;
		std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
	}
	const int fd = ::open(path.c_str(), flags, 0644);
	if (fd < 0) {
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
	if (g_lazy_fds.erase(static_cast<int>(a[0])) != 0) {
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
Action ReadImpl(uint64_t guest_fd, uint64_t buffer, uint64_t length, bool pread, uint64_t offset,
                bool posix, uint64_t* r) {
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
	const std::string path = HostPath(ReadString(a[0]));
	struct stat       st {};
	if (auto it = g_lazy.find(path); it != g_lazy.end()) {
		*r = WriteStat(false, static_cast<int64_t>(it->second), a[1]);
	} else if (::stat(path.c_str(), &st) == 0) {
		*r = WriteStat(S_ISDIR(st.st_mode), st.st_size, a[1]);
	} else if (IsLazyDir(path)) {
		*r = WriteStat(true, 0, a[1]);
	} else {
		*r = kErrNoent;
	}
	return Action::Return;
}
Action KernelFstat(const uint64_t* a, uint64_t* r) {
	if (auto it = g_lazy_fds.find(static_cast<int>(a[0])); it != g_lazy_fds.end()) {
		*r = WriteStat(false, static_cast<int64_t>(it->second.size), a[1]);
		return Action::Return;
	}
	struct stat st {};
	const int fd = HostFd(a[0]);
	*r = fd < 0 || ::fstat(fd, &st) != 0 ? kErrBadf : WriteStat(S_ISDIR(st.st_mode), st.st_size, a[1]);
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
	    {"2Of0f+3mhhE", ReturnZero},               // scePthreadMutexDestroy
	    {"F8bUHwAG284", NewHandle},                // scePthreadMutexattrInit
	    {"iMp8QpE+XO4", ReturnZero},               // scePthreadMutexattrSettype
	    {"1FGvU0i9saQ", ReturnZero},               // scePthreadMutexattrSetprotocol
	    {"smWEktiyyG0", ReturnZero},               // scePthreadMutexattrDestroy
	    {"7H0iTOciTLo", MutexLock},                // pthread_mutex_lock
	    {"2Z+PpY6CaJg", MutexUnlock},              // pthread_mutex_unlock
	    {"2Tb92quprl0", CondInit},                 // scePthreadCondInit
	    {"m5-2bsNfv7s", NewHandle},                // scePthreadCondattrInit
	    {"waPcxYiR3WA", ReturnZero},               // scePthreadCondattrDestroy
	    {"kDh-NfxgMtE", CondSignal},               // scePthreadCondSignal
	    {"JGgj7Uvrl+A", CondBroadcast},              // scePthreadCondBroadcast
	    {"g+PZd2hiacg", ReturnZero},               // scePthreadCondDestroy
	    {"6ULAa0fq4jA", MutexInit},                // scePthreadRwlockInit
	    {"Ox9i0c7L5w0", MutexLock},                // scePthreadRwlockRdlock
	    {"mqdNorrB+gI", MutexLock},                // scePthreadRwlockWrlock
	    {"+L98PIbGttk", MutexUnlock},              // scePthreadRwlockUnlock
	    {"nsYoNRywwNg", AttrInit},                 // scePthreadAttrInit
	    {"62KCwEMmzcM", ReturnZero},               // scePthreadAttrDestroy
	    {"UTXzJbWhhTE", AttrSetstacksize},              // scePthreadAttrSetstacksize
	    {"-Wreprtu0Qs", ReturnZero},               // scePthreadAttrSetdetachstate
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
	    {"2Q0z6rnBrTE", AttrSetstacksize},         // pthread_attr_setstacksize
	    {"6UgtwV+0zb4", PthreadCreate},            // scePthreadCreate
	    {"Jmi+9w9u0E4", PosixPthreadCreateName},   // pthread_create_name_np
	    {"onNY9Byn-W8", PthreadJoin},              // scePthreadJoin
	    {"4qGrR6eoP9Y", ReturnZero},               // scePthreadDetach
	    {"3kg7rT0NQIs", PthreadExit},              // scePthreadExit
	    {"EotR8a3ASf4", PthreadSelf},              // pthread_self
	    {"B5GmVDKwpn0", Yield},                    // pthread_yield
	    {"GBUY7ywdULE", ReturnZero},               // scePthreadRename
	    {"bt3CTBKmGyI", ReturnZero},               // scePthreadSetaffinity
	    {"W0Hpm2X0uPE", ReturnZero},               // scePthreadSetprio
	    {"3qxgM4ezETA", ReturnZero},               // scePthreadAttrSetaffinity
	    {"DzES9hQF4f4", ReturnZero},               // scePthreadAttrSetschedparam
	    {"eXbUSpEaTsA", ReturnZero},               // scePthreadAttrSetinheritsched
	    {"4+h9EzwKF4I", ReturnZero},               // scePthreadAttrSetschedpolicy
	    {"El+cQ20DynU", ReturnZero},               // scePthreadAttrSetguardsize
	    // semaphores, event flags, modules
	    {"188x57JYp0g", CreateSema},               // sceKernelCreateSema
	    {"R1Jvn8bSCW8", ReturnZero},               // sceKernelDeleteSema
	    {"Zxa0VhQVTsk", WaitSema},                 // sceKernelWaitSema
	    {"12wOHk8ywb0", PollSema},                 // sceKernelPollSema
	    {"4czppHBiriw", SignalSema},               // sceKernelSignalSema
	    {"pDuPEf3m4fI", SemInit},                  // sem_init
	    {"cDW233RAwWo", ReturnZero},               // sem_destroy
	    {"YCV5dGGBcCo", SemWait},                  // sem_wait
	    {"w5IHyvahg-o", SemWait},                  // sem_timedwait (waits without a timeout)
	    {"WBWzsRifCEA", SemTrywait},               // sem_trywait
	    {"IKP8typ0QUk", SemPost},                  // sem_post
	    {"Bq+LRV-N6Hk", SemGetvalue},              // sem_getvalue
	    {"BpFoboUJoZU", CreateEventFlag},          // sceKernelCreateEventFlag
	    {"8mql9OcQnd4", ReturnZero},               // sceKernelDeleteEventFlag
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
	    {"WDszmSbWuDk", AddUserEvent},             // sceKernelAddUserEventEdge
	    {"F6e0kwo4cnk", TriggerUserEvent},         // sceKernelTriggerUserEvent
	    {"LJDwdSNTnDg", DeleteUserEvent},          // sceKernelDeleteUserEvent
	    {"kwGyyjohI50", GetEventData},             // sceKernelGetEventData
	    {"mJ7aghmgvfc", GetEventId},               // sceKernelGetEventId
	    {"23CPPI1tyBY", GetEventFilter},           // sceKernelGetEventFilter
	    {"vz+pg2zdopI", GetEventUserData},         // sceKernelGetEventUserData
	    // VideoOut
	    {"Up36PTk687E", VideoOutOpen},             // sceVideoOutOpen
	    {"uquVH4-Du78", ReturnZero},               // sceVideoOutClose
	    {"rKBUtgRrtbk", VideoOutRegisterBuffers2}, // sceVideoOutRegisterBuffers2
	    {"N5KDtkIjjJ4", ReturnZero},               // sceVideoOutUnregisterBuffers
	    {"U46NwOiJpys", VideoOutSubmitFlip},       // sceVideoOutSubmitFlip
	    {"SbU3dwp80lQ", VideoOutGetFlipStatus},    // sceVideoOutGetFlipStatus
	    {"1FZBKy8HeNU", VideoOutGetVblankStatus},  // sceVideoOutGetVblankStatus
	    {"zgXifHT9ErY", ReturnZero},               // sceVideoOutIsFlipPending
	    {"CBiu4mCE1DA", ReturnZero},               // sceVideoOutSetFlipRate
	    {"HXzjK9yI30k", VideoOutAddFlipEvent},     // sceVideoOutAddFlipEvent
	    {"Xru92wHJRmg", VideoOutAddVblankEvent},   // sceVideoOutAddVblankEvent
	    {"j6RaAUlaLv0", VideoOutWaitVblank},       // sceVideoOutWaitVblank
	    {"rWUTcKdkUzQ", VideoOutGetEventData},     // sceVideoOutGetEventData
	    {"U2JJtSqNKZI", VideoOutGetEventId},       // sceVideoOutGetEventId
	    {"WkYtyOg30do", ReturnZero},               // sceVideoOutSetFlipMaster
	    {"MTxxrOCeSig", ReturnZero},               // sceVideoOutSetWindowModeMargins
	    {"pv9CI5VC+R0", ReturnZero},               // sceVideoOutAdjustColor
	    {"DYhhWbJSeRg", ReturnZero},               // sceVideoOutColorSettingsSetGamma
	    // AGC driver (GPU submits)
	    {"UglJIZjGssM", AgcDriverSubmitDcb},                 // sceAgcDriverSubmitDcb
	    {"6UzEidRZwkg", AgcDriverSubmitMultiDcbs},           // sceAgcDriverSubmitMultiDcbs
	    {"b4fpgH5ZXxQ", AgcDriverSubmitCommandBuffer},       // sceAgcDriverSubmitCommandBuffer
	    {"Fj7r9EHzF38", AgcDriverSubmitMultiCommandBuffers}, // sceAgcDriverSubmitMultiCommandBuffers
	    {"gSRnr79F8tQ", AgcDriverSubmitAcb},                 // sceAgcDriverSubmitAcb
	    {"w2rJhmD+dsE", AgcDriverAddEqEvent},                // sceAgcDriverAddEqEvent
	    {"5CdQTZIQPxM", AgcDriverGetEqEventType},            // sceAgcDriverGetEqEventType
	    {"DL2RXaXOy88", ReturnZero},                         // sceAgcDriverDeleteEqEvent
	    {"Ddwk4gLT5j0", ReturnZero},                         // sceAgcDriverIsCaptureInProgress
	    // Pad, UserService
	    {"hv1luiJrqQM", ReturnZero},               // scePadInit
	    {"xk0AcarP3V4", PadOpen},                  // scePadOpen
	    {"WFIiSfXGUq8", PadOpen},                  // scePadOpenExt
	    {"u1GRHp+oWoY", PadOpen},                  // scePadGetHandle
	    {"6ncge5+l5Qs", ReturnZero},               // scePadClose
	    {"YndgXqQVV7c", PadReadState},             // scePadReadState
	    {"q1cHNfGycLI", PadRead},                  // scePadRead
	    {"RR4novUEENY", ReturnZero},               // scePadSetLightBar
	    {"DscD1i9HX1w", ReturnZero},               // scePadResetLightBar
	    {"yFVnOdGxvZY", ReturnZero},               // scePadSetVibration
	    {"clVvL4ZDntw", ReturnZero},               // scePadSetMotionSensorState
	    {"rIZnR6eSpvk", ReturnZero},               // scePadResetOrientation
	    {"2JgFB2n9oUM", ReturnZero},               // scePadSetTriggerEffect
	    {"j3YMu1MVNNo", ReturnZero},               // sceUserServiceInitialize
	    {"az-0R6eviZ0", ReturnZero},               // sceUserServiceInitialize2
	    {"CdWp0oHWGr0", UserServiceGetInitialUser},     // sceUserServiceGetInitialUser
	    {"eNb53LQJmIM", UserServiceGetInitialUser},     // sceUserServiceGetForegroundUser
	    {"fPhymKNvK-A", UserServiceGetLoginUserIdList}, // sceUserServiceGetLoginUserIdList
	    {"1xxcMiGu2fo", UserServiceGetUserName},        // sceUserServiceGetUserName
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
	    {"hwVSPCmp5tM", ReleaseDirectMemory},        // sceKernelCheckedReleaseDirectMemory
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
	    {"NNtFaKJbPt0", PosixClose},               // close
	};
	return table;
}

} // namespace

void Reset(const Context& ctx) {
	g_ctx         = ctx;
	g_calls       = 0;
	g_next_object = kSelfAddr + 0x100;
	g_next_phys   = 0;
	g_vmas.clear();
	g_direct.clear();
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
	g_next_fd = 3;

	g_equeues.clear();
	g_gpu_submits = g_gpu_packets = g_gpu_draws = g_gpu_dispatches = g_gpu_labels = g_gpu_unknown = 0;
	g_regs = {};
	g_draws.clear();
	g_deferred.clear();
	g_draw_batch = 0;
	g_flip_count     = 0;
	g_vblank_count   = 0;
	g_current_buffer = -1;
	g_frame_pending  = false;
	g_pad            = {};
	for (auto& v: g_video) {
		v = {};
	}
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
	g_cur                  = 0;
	g_next_stack           = kStacks;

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
	kyty_cpu_map(kCode, 0x1000, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC);
	kyty_cpu_write(kCallVoidAndReturn0, kTrampoline, sizeof(kTrampoline));
	kyty_cpu_write(kCallInitReturnHandle, kInitTrampoline, sizeof(kInitTrampoline));
}

void TakeDraws(std::vector<DrawRecord>* out) {
	out->swap(g_draws);
	g_draws.clear();
	g_draw_batch++;
	for (auto& r: g_deferred)
		if (r.batch == 0) r.batch = g_draw_batch;
}

uint32_t DrawBatch() { return g_draw_batch; }

void SetGpuFenceDeferral(bool enabled) {
	g_defer_fences = enabled;
	if (!enabled) CompleteDrawBatch(UINT32_MAX);
}

void CompleteDrawBatch(uint32_t batch) {
	size_t done = 0;
	while (done < g_deferred.size() && g_deferred[done].batch != 0 && g_deferred[done].batch <= batch) {
		const auto& r = g_deferred[done++];
		GpuReleaseMemNow(r.data_sel, r.int_sel, r.addr, r.data);
	}
	g_deferred.erase(g_deferred.begin(), g_deferred.begin() + static_cast<ptrdiff_t>(done));
}

GpuStats GetGpuStats() {
	return {g_gpu_submits, g_gpu_packets, g_gpu_draws, g_gpu_dispatches, g_gpu_labels};
}

bool TakeFrame(Frame* out) {
	if (!g_frame_pending) {
		return false;
	}
	g_frame_pending = false;
	*out            = g_frame;
	return true;
}

void SetPad(const PadState& state) {
	g_pad = state;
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
	Cur().finished = true;
	Cur().retval   = retval;
}

bool CurrentIsMain() {
	return g_cur == 0;
}

std::string CurrentThreadName() {
	return "thread " + std::to_string(g_cur + 1) + " of " + std::to_string(g_threads.size()) +
	       (Cur().name.empty() ? "" : " (" + Cur().name + ")");
}

void MarkBlocked(bool blocked) {
	Cur().blocked = blocked;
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

void ClearLazyFiles() {
	g_lazy.clear();
}

bool PendingRead(std::string* path, uint64_t* offset, uint64_t* length) {
	if (!g_pending.active) {
		return false;
	}
	*path   = g_lazy_fds[g_pending.fd].path;
	*offset = g_pending.offset;
	*length = g_pending.length;
	return true;
}

bool CompleteRead(const uint8_t* data, uint64_t size) {
	if (!g_pending.active) {
		return false;
	}
	const PendingIo io = g_pending;
	g_pending          = {};
	const uint64_t n   = std::min(size, io.length);
	uint64_t       result = n;
	if (n != 0 && kyty_cpu_write(io.buffer, data, n) != 0) {
		result = io.posix ? ToPosix(kErrInval) : kErrInval;
	} else if (!io.pread) {
		g_lazy_fds[io.fd].pos += n;
	}
	return kyty_cpu_return(result) == 0;
}

Handler Find(const std::string& nid) {
	const auto& t  = Table();
	auto        it = t.find(nid);
	return it == t.end() ? nullptr : it->second;
}

uint64_t CallCount() {
	return g_calls;
}

void CountCall() {
	g_calls++;
}

} // namespace WebHle
