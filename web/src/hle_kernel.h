// A few PS5 libkernel functions implemented directly against the web build's guest memory.
//
// KytyPS5's own versions in src/libs read and write guest pointers directly, which only works
// when guest and host addresses are the same. These run behind the loader's import traps and go
// through kyty_cpu_read/kyty_cpu_write instead. They follow the KytyPS5 implementations named in
// hle_kernel.cpp, simplified for a single guest thread.

#ifndef KYTY_WEB_HLE_KERNEL_H_
#define KYTY_WEB_HLE_KERNEL_H_

#include "draw_record.h"

#include <cstdint>
#include <string>
#include <vector>

namespace WebHle {

// What a handler did with the call.
enum class Action {
	Return, // return `result` to the caller
	Jumped, // the handler changed rip itself (tail call or exit); don't return
	Wait,   // a file read needs data from JavaScript; see PendingRead/CompleteRead
	Block,  // the call has to wait: rerun it when this thread next runs, run another thread now
	Yield,  // return `result`, then let other threads run (the thread may also be sleeping)
};

using Handler = Action (*)(const uint64_t args[6], uint64_t* result);

// A loaded executable or module as the module functions report it.
struct ModuleView {
	std::string name;       // file name, like "eboot.bin"
	uint64_t    handle = 0; // 1 for the program, then in load order
	uint64_t    start = 0, end = 0;             // lowest and highest loaded address
	uint64_t    eh_frame_hdr = 0, eh_frame_hdr_size = 0; // PT_GNU_EH_FRAME, 0 if none
	struct Segment {
		uint64_t addr = 0, size = 0;
		int      prot = 0; // 1 read, 2 write, 4 execute
	};
	std::vector<Segment> segments; // PT_LOAD segments in file order
	uint64_t tls_image = 0, tls_init_size = 0, tls_size = 0, tls_align = 1; // PT_TLS, if any
};

struct Context {
	uint64_t tls_block   = 0; // the main program's static TLS block
	uint64_t proc_param  = 0; // the main program's procparam, or 0
	uint64_t exit_stub   = 0; // address of the web EXIT stub
	uint64_t thread_exit_stub = 0; // where a thread's entry function returns to
	uint64_t fiber_exit_stub = 0;  // where a fiber's entry function returns to
	uint64_t tls_image = 0, tls_init_size = 0, tls_size = 0; // main program's PT_TLS
	// Loads and links a module at run time; returns 0 or an SCE error, and the module's
	// initializer (0 if none or already loaded) and handle.
	uint64_t (*load_module)(const std::string& path, uint64_t* init, uint64_t* handle) = nullptr;
	// The module holding `addr` (handle 0), or the module with `handle`. False if there is none.
	bool (*find_module)(uint64_t addr, uint64_t handle, ModuleView* out) = nullptr;
	// Number of loaded modules; their handles are 1 to this.
	uint64_t (*module_count)() = nullptr;
	// Address of `symbol` (a plain name like "sceFooBar") exported by module `handle`, or 0.
	uint64_t (*dlsym)(uint64_t handle, const std::string& symbol) = nullptr;
	uint64_t main_stack = 0, main_stack_size = 0; // the main thread's stack
	uint64_t argc = 0, argv = 0;                    // the program's arguments (argv is a char*[])
};

// Guest threads (see hle_kernel.cpp). Thread 0 is the main thread.
// Makes sure the CPU holds a thread that can run now; false if all are sleeping, waiting or done.
bool EnsureRunnable();
// Moves the CPU to the next runnable thread, if there is another.
void Rotate();
// The current thread's entry function returned (or it called pthread_exit).
void ExitCurrentThread(uint64_t retval);
// The current fiber's entry function returned (hle_fiber.cpp): back to the thread that ran it.
void FiberEntryReturned();
bool CurrentIsMain();
// The current thread's name and number (1 is the main thread), for crash reports.
std::string CurrentThreadName();
// Whether the program mapped memory at `addr` (flexible, direct, pooled or a thread stack), as
// opposed to a range it only reserved, for crash reports.
bool HasMappedMemory(uint64_t addr);
void MarkBlocked(bool blocked);
struct ThreadStats {
	int running = 0, blocked = 0, sleeping = 0, finished = 0;
};
ThreadStats GetThreadStats();
// Threads that haven't finished (running, waiting or sleeping).
int LiveThreads();
// The current thread's index (0 is the main thread).
size_t CurrentThreadIndex();
// Each thread's state, for the page's report of what the program is doing.
struct ThreadInfo {
	std::string name;
	int         state = 0; // 0 running, 1 waiting, 2 sleeping, 3 done
	bool        current = false;
	uint64_t    ip = 0, sp = 0;
	uint64_t    args[3] {};   // rdi, rsi, rdx
	double      sleep_ms = 0; // time left to sleep
	uint64_t    cond = 0, cond_mutex = 0; // condition variable wait
	uint64_t    wait_key = 0;             // semaphore, event flag or event queue wait
	uint64_t    sync_addr = 0;            // wait on an address
};
std::vector<ThreadInfo> GetThreadInfo();

// Sets up the guest pages the handlers use. Call after the loader has mapped the program.
void Reset(const Context& ctx);

// The handler for a NID, or nullptr.
Handler Find(const std::string& nid);

// The last buffer the program flipped to, for the page to show.
struct Frame {
	uint64_t addr = 0;
	uint32_t width = 0, height = 0, pitch = 0; // pitch in pixels
	uint64_t format = 0;                       // VideoOut pixel format
	uint32_t tiling = 0;
};
// Takes the frame submitted since the last call, if any.
bool TakeFrame(Frame* out);

// With deferral on, GPU fences (label writes and graphics events) and flips behind recorded draws
// wait for CompleteDrawBatch(n), n being DrawBatch() right after the TakeDraws that took those
// draws, and memory operations are recorded among the draws. The page carries each out when it
// gets there, or leaves it to CompleteDrawBatch.
void     SetGpuFenceDeferral(bool enabled);
uint32_t DrawBatch();
void     CompleteDrawBatch(uint32_t batch);
// Carries out memory operation `number` (DrawRecord::memory_op), and the fences and flips before
// it. With bytes, those are what it writes.
void RunGpuMemoryOp(uint32_t number, const uint8_t* bytes = nullptr, size_t size = 0);
// For an operation that has to wait for the results of shaders before it: puts what it writes in
// memory for the draws after it, until ReleaseGpuMemoryOps brings back what was there, before the
// program runs again. What it writes is settled here. False if it can't be done.
bool HoldGpuMemoryOp(uint32_t number);
void ReleaseGpuMemoryOps();
// What a held operation, or a fill, writes.
std::vector<uint8_t> GpuMemoryOpData(uint32_t number);
// Fills guest memory with a DWORD where a shader or the renderer would (`by`, for NoteGpuWrite), for
// good, or held as HoldGpuMemoryOp does. False if it can't be done.
bool FillGpuMemory(uint64_t address, uint32_t size, uint32_t value, bool hold, const char* by);

struct GpuStats {
	uint64_t submits = 0, packets = 0, draws = 0, dispatches = 0, labels = 0;
};
GpuStats GetGpuStats();

// A GPU queue's submission waiting on memory: WAIT_REG_MEM (value & mask compared with ref by
// func, as TestWaitRegMemValue), a MEM_SEMAPHORE wait (the counter at addr to be non-zero), a
// REWIND (the packet at addr to be marked valid) or a SET_PREDICATION on an occlusion query
// (the counters at addr to be ready).
struct GpuWait {
	enum Kind : uint8_t { kNone, kRegMem32, kRegMem64, kSemaphore, kRewind, kOcclusion };
	uint64_t addr = 0, ref = 0, mask = 0;
	uint32_t func  = 0;
	Kind     kind  = kNone;
	double   since = 0; // NowMs() when it began
	uint32_t queue = 0, pending = 0; // filled in by GetGpuWaits: the queue and its submissions
};
std::vector<GpuWait> GetGpuWaits();
struct GpuQueueStats {
	uint64_t queued = 0, waits = 0, waits_timed_out = 0;
};
GpuQueueStats GetGpuQueueStats();
// Runs GPU submissions whose wait is over (called whenever the guest calls a system function).
void PumpGpu();

// Guest memory the GPU changed, for the page's logs: which part, by what ("shaders", "DMA_DATA"
// and the like) and how often. Writes near each other count as one range.
struct GpuWrite {
	uint64_t    start = 0, end = 0, count = 0;
	const char* by = "";
};
void                  NoteGpuWrite(uint64_t addr, uint64_t size, const char* by);
std::vector<GpuWrite> GetGpuWrites();
double NowMsForReport(); // the clock GpuWait::since uses

// Controller state from the page (ScePadData fields; sticks 0..255 with 128 centered).
struct PadState {
	uint32_t buttons = 0;
	uint8_t  lx = 128, ly = 128, rx = 128, ry = 128, l2 = 0, r2 = 0;
};
void SetPad(const PadState& state);

// Sound output through sceAudioOut since the last call: per open port, its handle, sample rate
// and stereo float samples (interleaved, volume applied, more channels mixed down).
struct AudioChunk {
	int                port = 0;
	uint32_t           rate = 0;
	std::vector<float> samples;
};
void TakeAudio(std::vector<AudioChunk>* out);
struct AudioStats {
	uint64_t outputs = 0; // output calls
	uint64_t frames  = 0; // sample frames queued for the page
	int      ports   = 0; // ports open now
};
AudioStats GetAudioStats();

// Game files that stay in the folder the user picked and are read on demand by JavaScript
// (path like "/app0/data/level1.pak"). Kept across Reset.
void AddLazyFile(const std::string& path, uint64_t size);
void ClearLazyFiles();

// After a handler returned Action::Wait: the file, offset and length JavaScript must read.
// `whole` is set when the whole file is read so a module in it can be loaded (see CompleteRead).
bool PendingRead(std::string* path, uint64_t* offset, uint64_t* length, bool* whole = nullptr);
// Gives the pending read its data (at most the length asked for) and returns from the guest call.
// After a whole-file read the call doesn't return: `rerun` is set, and the caller runs the call
// again from its stub, now that the file is in the browser's file system.
bool CompleteRead(const uint8_t* data, uint64_t size, bool* rerun);

// A note on the call being served, for the log: the path or name it was given (NoteCall), taken
// once by the call history (TakeCallNote).
void        NoteCall(std::string note);
std::string TakeCallNote();

// Paths the program looked for (open, stat, Ampr) that aren't there, with how often, for the
// reports (at most 64 of them).
void                                          NoteMissingPath(const std::string& guest);
std::vector<std::pair<std::string, uint64_t>> MissingPaths();

// Reads from lazy files that don't hold up a guest call (Ampr command buffers, sceKernelAio):
// JavaScript takes each one, reads the slice and hands it back by id. Several can be in flight at
// once.
bool TakeBackgroundRead(uint32_t* id, std::string* path, uint64_t* offset, uint64_t* length);
// The data for read `id` (at most the length asked for), or with `ok` false, that the read
// failed. False for an id that is no longer waited for (the program was reset meanwhile).
bool CompleteBackgroundRead(uint32_t id, const uint8_t* data, uint64_t size, bool ok);
// Lets work that runs apart from the guest threads go on (Ampr command buffers waiting on an
// address or a counter). Called before each slice.
void PumpBackground();

// Number of calls the handlers have served since Reset, and counting one more.
uint64_t CallCount();
void     CountCall();

} // namespace WebHle

#endif // KYTY_WEB_HLE_KERNEL_H_
