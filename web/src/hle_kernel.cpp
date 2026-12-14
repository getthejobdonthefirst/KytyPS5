// See hle_kernel.h. Each handler names the KytyPS5 function it stands in for.

#include "hle_kernel.h"

#include "guest_cpu.h"

#include <emscripten.h>
#include <emscripten/html5.h>

#include <cerrno>
#include <algorithm>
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
uint64_t g_next_map    = 0;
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
// The browser can't block the guest thread, so sleeps return at once.
Action Sleep(const uint64_t* /*a*/, uint64_t* r) {
	*r = 0;
	return Action::Return;
}

// --- errno, TLS, process (src/libs/libKernel.cpp) ---

Action GetErrorAddr(const uint64_t* /*a*/, uint64_t* r) { // __error
	*r = kErrnoAddr;
	return Action::Return;
}
Action TlsGetAddr(const uint64_t* a, uint64_t* r) { // __tls_get_addr({module, offset})
	*r = g_ctx.tls_block + Read64(a[0] + 8);
	return Action::Return;
}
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

Action PthreadSelf(const uint64_t* /*a*/, uint64_t* r) {
	*r = kSelfAddr;
	return Action::Return;
}
Action PthreadGetthreadid(const uint64_t* /*a*/, uint64_t* r) {
	*r = 1;
	return Action::Return;
}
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

// --- Memory (src/kernel/memory.cpp) ---

uint64_t Align(uint64_t v, uint64_t a) {
	return (v + a - 1) & ~(a - 1);
}

// Maps `len` bytes of fresh zeroed memory and stores the address at `addr_in_out`. With
// MAP_FIXED (0x10) the address the guest passed in is used.
uint64_t MapFresh(uint64_t addr_in_out, uint64_t len, uint64_t flags, uint64_t alignment) {
	if (len == 0 || addr_in_out == 0) {
		return kErrInval;
	}
	len             = Align(len, kPage16k);
	const uint64_t a = alignment > kPage16k ? alignment : kPage16k;
	uint64_t       addr = Read64(addr_in_out);
	if ((flags & 0x10u) == 0 || addr == 0) {
		addr       = Align(g_next_map, a);
		g_next_map = addr + len;
	}
	if (kyty_cpu_map(addr, len, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE | KYTY_CPU_PROT_EXEC) != 0) {
		return kErrNomem;
	}
	return Write64(addr_in_out, addr) ? kOk : kErrInval;
}
Action MapFlexible(const uint64_t* a, uint64_t* r) { // (void** addr, len, prot, flags[, name])
	*r = MapFresh(a[0], a[1], a[3], 0);
	return Action::Return;
}
Action MapDirect(const uint64_t* a, uint64_t* r) { // (void** addr, len, prot, flags, start, align)
	*r = MapFresh(a[0], a[1], a[3], a[5]);
	return Action::Return;
}
Action MapDirect2(const uint64_t* a, uint64_t* r) { // (void** addr, len, type, prot, flags, start, align)
	uint64_t align = 0;
	kyty_cpu_read(kyty_cpu_get_sp() + 8, &align, sizeof(align)); // 7th argument is on the stack
	*r = MapFresh(a[0], a[1], a[4], align);
	return Action::Return;
}
Action GetDirectMemorySize(const uint64_t* /*a*/, uint64_t* r) {
	*r = kDirectMemorySize;
	return Action::Return;
}
uint64_t AllocatePhysical(uint64_t len, uint64_t alignment, uint64_t out) {
	const uint64_t a     = alignment > kPage16k ? alignment : kPage16k;
	const uint64_t start = Align(g_next_phys, a);
	if (len == 0 || start + len > kDirectMemorySize) {
		return kErrNomem;
	}
	g_next_phys = start + Align(len, kPage16k);
	return Write64(out, start) ? kOk : kErrInval;
}
Action AllocateDirectMemory(const uint64_t* a, uint64_t* r) { // (start, end, len, align, type, *out)
	*r = AllocatePhysical(a[2], a[3], a[5]);
	return Action::Return;
}
Action AllocateMainDirectMemory(const uint64_t* a, uint64_t* r) { // (len, align, type, *out)
	*r = AllocatePhysical(a[0], a[1], a[3]);
	return Action::Return;
}
Action AvailableDirectMemorySize(const uint64_t* a, uint64_t* r) { // (start, end, align, *addr, *size)
	const uint64_t start = Align(g_next_phys, kPage16k);
	*r = Write64(a[3], start) && Write64(a[4], kDirectMemorySize - start) ? kOk : kErrInval;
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
	    {"1jfXLRVzisc", Sleep},                    // sceKernelUsleep
	    {"-ZR+hG7aDHw", Sleep},                    // sceKernelSleep
	    {"QvsZxomvUHs", Sleep},                    // sceKernelNanosleep
	    {"NhpspxdjEKU", Sleep},                    // nanosleep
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
	    {"cmo1RIYva9o", NewHandle},                // scePthreadMutexInit
	    {"9UK1vLZQft4", ReturnZero},               // scePthreadMutexLock
	    {"tn3VlD0hG60", ReturnZero},               // scePthreadMutexUnlock
	    {"upoVrzMHFeE", ReturnZero},               // scePthreadMutexTrylock
	    {"2Of0f+3mhhE", ReturnZero},               // scePthreadMutexDestroy
	    {"F8bUHwAG284", NewHandle},                // scePthreadMutexattrInit
	    {"iMp8QpE+XO4", ReturnZero},               // scePthreadMutexattrSettype
	    {"1FGvU0i9saQ", ReturnZero},               // scePthreadMutexattrSetprotocol
	    {"smWEktiyyG0", ReturnZero},               // scePthreadMutexattrDestroy
	    {"7H0iTOciTLo", ReturnZero},               // pthread_mutex_lock
	    {"2Z+PpY6CaJg", ReturnZero},               // pthread_mutex_unlock
	    {"2Tb92quprl0", NewHandle},                // scePthreadCondInit
	    {"m5-2bsNfv7s", NewHandle},                // scePthreadCondattrInit
	    {"waPcxYiR3WA", ReturnZero},               // scePthreadCondattrDestroy
	    {"kDh-NfxgMtE", ReturnZero},               // scePthreadCondSignal
	    {"JGgj7Uvrl+A", ReturnZero},               // scePthreadCondBroadcast
	    {"g+PZd2hiacg", ReturnZero},               // scePthreadCondDestroy
	    {"6ULAa0fq4jA", NewHandle},                // scePthreadRwlockInit
	    {"Ox9i0c7L5w0", ReturnZero},               // scePthreadRwlockRdlock
	    {"mqdNorrB+gI", ReturnZero},               // scePthreadRwlockWrlock
	    {"+L98PIbGttk", ReturnZero},               // scePthreadRwlockUnlock
	    {"nsYoNRywwNg", NewHandle},                // scePthreadAttrInit
	    {"62KCwEMmzcM", ReturnZero},               // scePthreadAttrDestroy
	    {"UTXzJbWhhTE", ReturnZero},               // scePthreadAttrSetstacksize
	    {"-Wreprtu0Qs", ReturnZero},               // scePthreadAttrSetdetachstate
	    {"14bOACANTBo", PthreadOnce},              // scePthreadOnce
	    {"Z4QosVuAsA0", PthreadOnce},              // pthread_once
	    {"geDaqgH9lTg", PthreadKeyCreate},         // scePthreadKeyCreate
	    {"eoht7mQOCmo", PthreadGetspecific},       // scePthreadGetspecific
	    {"+BzXYkqYeLE", PthreadSetspecific},       // scePthreadSetspecific
	    {"T72hz6ffq08", ReturnZero},               // scePthreadYield
	    // memory
	    {"pO96TwzOm5E", GetDirectMemorySize},      // sceKernelGetDirectMemorySize
	    {"rTXw65xmLIA", AllocateDirectMemory},     // sceKernelAllocateDirectMemory
	    {"B+vc2AO2Zrc", AllocateMainDirectMemory}, // sceKernelAllocateMainDirectMemory
	    {"C0f7TJcbfac", AvailableDirectMemorySize},// sceKernelAvailableDirectMemorySize
	    {"L-Q3LEjIbgA", MapDirect},                // sceKernelMapDirectMemory
	    {"NcaWUxfMNIQ", MapDirect},                // sceKernelMapNamedDirectMemory
	    {"BQQniolj9tQ", MapDirect2},               // sceKernelMapDirectMemory2
	    {"mL8NDH86iQI", MapFlexible},              // sceKernelMapNamedFlexibleMemory
	    {"IWIBBdTHit4", MapFlexible},              // sceKernelMapFlexibleMemory
	    {"4h6F1LLbTiw", MapFlexible},              // sceKernelMapFlexibleMemory
	    {"MBuItvba6z8", ReturnZero},               // sceKernelReleaseDirectMemory
	    {"hwVSPCmp5tM", ReturnZero},               // sceKernelCheckedReleaseDirectMemory
	    {"cQke9UuBQOk", ReturnZero},               // sceKernelMunmap
	    {"vSMAm3cxYTY", ReturnZero},               // sceKernelMprotect
	    {"DGMG3JshrZU", ReturnZero},               // sceKernelSetVirtualRangeName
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
	g_next_map    = kMapBase;
	g_next_phys   = 0;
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
	kyty_cpu_map(kCode, 0x1000, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC);
	kyty_cpu_write(kCallVoidAndReturn0, kTrampoline, sizeof(kTrampoline));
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
