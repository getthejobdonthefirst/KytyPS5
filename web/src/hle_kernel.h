// A few PS5 libkernel functions implemented directly against the web build's guest memory.
//
// KytyPS5's own versions in src/libs read and write guest pointers directly, which only works
// when guest and host addresses are the same. These run behind the loader's import traps and go
// through kyty_cpu_read/kyty_cpu_write instead. They follow the KytyPS5 implementations named in
// hle_kernel.cpp, simplified for a single guest thread.

#ifndef KYTY_WEB_HLE_KERNEL_H_
#define KYTY_WEB_HLE_KERNEL_H_

#include <cstdint>
#include <string>

namespace WebHle {

// What a handler did with the call.
enum class Action {
	Return, // return `result` to the caller
	Jumped, // the handler changed rip itself (tail call or exit); don't return
	Wait,   // a file read needs data from JavaScript; see PendingRead/CompleteRead
};

using Handler = Action (*)(const uint64_t args[6], uint64_t* result);

struct Context {
	uint64_t tls_block   = 0; // the main program's static TLS block
	uint64_t proc_param  = 0; // the main program's procparam, or 0
	uint64_t exit_stub   = 0; // address of the web EXIT stub
};

// Sets up the guest pages the handlers use. Call after the loader has mapped the program.
void Reset(const Context& ctx);

// The handler for a NID, or nullptr.
Handler Find(const std::string& nid);

// Game files that stay in the folder the user picked and are read on demand by JavaScript
// (path like "/app0/data/level1.pak"). Kept across Reset.
void AddLazyFile(const std::string& path, uint64_t size);
void ClearLazyFiles();

// After a handler returned Action::Wait: the file, offset and length JavaScript must read.
bool PendingRead(std::string* path, uint64_t* offset, uint64_t* length);
// Gives the pending read its data (at most the length asked for) and returns from the guest call.
bool CompleteRead(const uint8_t* data, uint64_t size);

// Number of calls the handlers have served since Reset, and counting one more.
uint64_t CallCount();
void     CountCall();

} // namespace WebHle

#endif // KYTY_WEB_HLE_KERNEL_H_
