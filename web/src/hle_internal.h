// Helpers the HLE handler files share (hle_kernel.cpp, hle_system.cpp). Not part of the loader's
// interface; see hle_kernel.h for that.

#ifndef KYTY_WEB_HLE_INTERNAL_H_
#define KYTY_WEB_HLE_INTERNAL_H_

#include "hle_kernel.h"

#include "guest_cpu.h"

#include <cstdint>
#include <functional>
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
// Calls the guest function `fn` with three arguments, then runs the import the handler serves
// again with the arguments in `args` (the handler returns Action::Jumped). On that second call
// TakeRetry is true and gives the function's result (rax); any other call gets false.
void CallGuestThenRetry(const uint64_t* args, uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2);
bool TakeRetry(uint64_t* callback_result);
// Loads a module from the game folder at run time and runs its initializer, then returns `ret`
// to the caller (Action::Jumped), or returns an error right away (Action::Return).
Action LoadModuleThenReturn(const std::string& guest_path, uint64_t ret, uint64_t* result);
const Context& HleContext();
// -1 with the guest's errno set for an SCE error code (0x8002xxxx), else `v` (the POSIX flavour).
uint64_t PosixResult(uint64_t v);
// A game file that stays in the picked folder and is read on demand: its size, if `host_path`
// names one (see AddLazyFile), and whether `host_path` is a directory holding such files.
bool LazyFileSize(const std::string& host_path, uint64_t* size);
bool IsLazyDirectory(const std::string& host_path);
// Writes a FreeBSD struct stat for `host_path` (a lazy file, or one in the browser's file
// system). kOk or an SCE error.
uint64_t StatHostPath(const std::string& host_path, uint64_t out);
// Fires the AMPR event `ident` on the event queue `eq` (sceKernelAddAmprEvent) with `data`.
uint64_t TriggerAmprEvent(uint64_t eq, uint64_t ident, uint64_t data);
// Video-out events (filter EVFILT_VIDEO_OUT, ident their kind) on the event queue `eq`, as
// KytyPS5's videoOut.cpp makes them: each trigger counts in fflags (up to 15) and puts a counter
// and the payload in data (MakeVideoOutEventData); delivering the event clears both. Adding one
// that is there only changes its udata; `triggered` adds it fired once with `payload`.
// 0, -1 when there is no such queue, -2 when there is no such event.
int AddVideoOutEvent(uint64_t eq, uint64_t ident, uint64_t udata, bool triggered, uint64_t payload);
int TriggerVideoOutEvent(uint64_t eq, uint64_t ident, uint64_t payload);
// Removes an event of any kind (KernelDeleteEvent): 0, -1 or -2 as above.
int DeleteKernelEvent(uint64_t eq, int16_t filter, uint64_t ident);
// AMM mappings in the extended address range (src/kernel/memory.cpp MapAutomaticMemory,
// MapPrtMemory, RemapIntoPrtMemory, KernelMapDirectMemory2 with MAP_FIXED, UnmapAmmMemory).
constexpr uint64_t kAmmBase = 0x080000000000ull;
constexpr uint64_t kAmmSize = 512ull << 30;
bool     IsAmmRange(uint64_t va, uint64_t size);
uint64_t AmmMapAutomatic(uint64_t va, uint64_t size, int type, int prot, bool into_prt);
uint64_t AmmMapDirect(uint64_t va, uint64_t dmem_offset, uint64_t size, int type, int prot);
uint64_t AmmMapPrt(uint64_t va, uint64_t size);
uint64_t AmmRemapIntoPrt(uint64_t va, uint64_t old_va, uint64_t size, int prot);
uint64_t AmmUnmap(uint64_t va, uint64_t size);
// sceKernelAllocateDirectMemory: the offset goes to the guest address `out`.
uint64_t AllocateDirect(uint64_t search_start, uint64_t search_end, uint64_t len, uint64_t align,
                        int type, uint64_t out);

// Reads `length` bytes at `offset` of the lazy file `path` into guest memory at `dest` in the
// background: JavaScript takes the read with TakeBackgroundRead (hle_kernel.h) while the guest runs
// on. Then `done` gets the bytes read (fewer at the end of the file) and 0, EIO if JavaScript
// couldn't read the file, or EFAULT if `dest` isn't writable.
void StartBackgroundRead(const std::string& path, uint64_t offset, uint64_t length, uint64_t dest,
                         std::function<void(uint64_t read, int error)> done);
// Puts the current thread to sleep until `elapsed_us` (ElapsedUs time); the handler then
// returns Action::Yield with its result.
void SleepUntilUs(uint64_t elapsed_us);
// sceKernelTriggerUserEvent, for the libraries that report to a game's event queue.
void TriggerKernelUserEvent(uint64_t eq, uint64_t ident, uint64_t udata);
// sceAudioOut ports for the other audio libraries: one taking stereo float samples at `freq`,
// `frames` per buffer (a handle, or 0 when all ports are in use), samples queued for the page,
// and closing it.
uint64_t OpenStereoAudioPort(int type, uint32_t frames, uint32_t freq);
void     QueueStereoAudio(uint64_t handle, const float* samples, uint32_t frames);
void     CloseAudioPort(uint64_t handle);

// Runs a command buffer as AgcDriver's submit functions do; `compute` for an asynchronous
// compute queue (an ACB).
// A command buffer for a driver queue (0x20..0x57: compute; otherwise graphics, or the first
// compute queue when `compute`).
void GpuSubmit(uint64_t addr, uint32_t num_dw, uint32_t driver_queue, bool compute);
// sceAgcSuspendPoint: the graphics queue's registers go back to their defaults once it gets
// here. False while it hasn't got to the point before this one, which KytyPS5 waits for.
bool GpuSuspendPoint();
// A flip VideoOut has reserved: shown with VideoOutShowFlip once the draws submitted before it
// are drawn, which is at once when there are none. `gpu` for a flip a command buffer carries.
void QueueFlip(int handle, int index, int64_t arg, uint64_t generation, bool gpu);

// --- The system libraries (hle_system.cpp) ---

using HandlerTable = std::unordered_map<std::string, Handler>;
const HandlerTable& SystemTable();
void                ResetSystem();
// An integer field of the title's sce_sys/param.json (like "attribute3"), or `fallback`.
int32_t TitleParamInt(const std::string& key, int32_t fallback);

// --- Fiber (hle_fiber.cpp) ---

const HandlerTable& FiberTable();
void                ResetFiber();

// --- VideoOut (hle_videoout.cpp) ---

const HandlerTable& VideoOutTable();
void                ResetVideoOut();
// Runs the vblanks that are due on the page's clock, with their events.
void VideoOutTick();
// A flip a command buffer carries (Agc's flip block): reserved now, shown by QueueFlip.
void VideoOutFlipFromGpu(int handle, int index, int flip_mode, int64_t arg);
// Shows a flip QueueFlip held: the flip status, the flip events and, on the main port, the page.
void VideoOutShowFlip(int handle, int index, int64_t arg, uint64_t generation, bool gpu);
// The 16 flip labels (uint64_t each) of the VideoOut port `handle` and its bus type, or 0 if the
// port isn't open.
uint64_t VideoOutLabels(int handle, int* bus);

// --- Pad, Mouse and Keyboard (hle_pad.cpp); SetPad in hle_kernel.h feeds the Pad ---

const HandlerTable& PadTable();
void                ResetPad();

// --- Ampr and the libkernel Apr functions (hle_ampr.cpp) ---

const HandlerTable& AmprTable();
void                ResetAmpr();

// --- AudioOut2, Ajm, Audiodec, Voice, Acm and AudioIn (hle_audio.cpp) ---

const HandlerTable& AudioTable();
void                ResetAudio();

// --- Json2 (hle_json.cpp) ---

const HandlerTable& JsonTable();
void                ResetJson();
// The string member `key` of the JSON object `doc`: false if `doc` isn't an object or the member
// isn't a string.
bool JsonStringMember(const std::string& doc, const std::string& key, std::string* value);

// --- The PSN libraries (hle_np.cpp) ---

const HandlerTable& NpTable();
void                ResetNp();

// --- The Agc command-buffer library and Psml (hle_agc.cpp) ---

const HandlerTable& AgcTable();
void                ResetAgc();

// --- The video decoders, Vdecsw and Videodec2 (hle_videodec.cpp) ---

const HandlerTable& VideoDecTable();
void                ResetVideoDec();

// --- Ime, the on-screen and hardware keyboards (hle_ime.cpp) ---

const HandlerTable& ImeTable();
void                ResetIme();

} // namespace WebHle

#endif // KYTY_WEB_HLE_INTERNAL_H_
