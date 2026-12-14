// Helpers the HLE handler files share (hle_kernel.cpp, hle_system.cpp). Not part of the loader's
// interface; see hle_kernel.h for that.

#ifndef KYTY_WEB_HLE_INTERNAL_H_
#define KYTY_WEB_HLE_INTERNAL_H_

#include "hle_kernel.h"

#include "guest_cpu.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace WebHle {

// --- Guest memory ---

inline uint64_t Read64(uint64_t addr) {
	uint64_t v = 0;
	kyty_cpu_read(addr, &v, sizeof(v));
	return v;
}
inline uint32_t Read32(uint64_t addr) {
	uint32_t v = 0;
	kyty_cpu_read(addr, &v, sizeof(v));
	return v;
}
inline bool Write64(uint64_t addr, uint64_t v) {
	return addr != 0 && kyty_cpu_write(addr, &v, sizeof(v)) == 0;
}
inline bool Write32(uint64_t addr, uint32_t v) {
	return addr != 0 && kyty_cpu_write(addr, &v, sizeof(v)) == 0;
}
inline std::string ReadString(uint64_t addr, size_t max = 1024) {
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
// A guest struct copied in or out whole. False for a null or unmapped address.
template <class T>
bool ReadStruct(uint64_t addr, T* out) {
	return addr != 0 && kyty_cpu_read(addr, out, sizeof(T)) == 0;
}
template <class T>
bool WriteStruct(uint64_t addr, const T& v) {
	return addr != 0 && kyty_cpu_write(addr, &v, sizeof(T)) == 0;
}
inline bool WriteBytes(uint64_t addr, const void* data, uint64_t size) {
	return addr != 0 && (size == 0 || kyty_cpu_write(addr, data, size) == 0);
}

// --- Shared by the handler files (defined in hle_kernel.cpp) ---

// A zeroed guest object of at least `size` bytes, or 0 when the object area is full.
uint64_t AllocObject(uint64_t size);
// Where a guest path lives in the browser's file system (/app0 as is, the rest under /ps5).
std::string GuestHostPath(const std::string& guest);
// Mounts `host_dir` at the guest path `point` (like "/savedata0"), or removes the mount.
void MountGuestDir(const std::string& point, const std::string& host_dir);
void UnmountGuestDir(const std::string& point);
// Microseconds since the program started.
uint64_t ElapsedUs();
// Calls the guest function `fn` with up to four arguments, then returns `ret` to the caller of
// the import. The handler must return Action::Jumped afterwards.
void CallGuestThenReturn(uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t ret);
// Loads a module from the game folder at run time and runs its initializer, then returns `ret`
// to the caller (Action::Jumped), or returns an error right away (Action::Return).
Action LoadModuleThenReturn(const std::string& guest_path, uint64_t ret, uint64_t* result);
const Context& HleContext();

// --- The system libraries (hle_system.cpp) ---

using HandlerTable = std::unordered_map<std::string, Handler>;
const HandlerTable& SystemTable();
void                ResetSystem();

} // namespace WebHle

#endif // KYTY_WEB_HLE_INTERNAL_H_
