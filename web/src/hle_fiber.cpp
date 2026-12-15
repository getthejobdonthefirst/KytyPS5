// Fiber (src/libs/libKernel.cpp, namespace Fiber): user-mode fibers that a thread runs and switches
// between, which some engines' job systems are built on.
//
// KytyPS5 switches the host CPU's registers and stack with a little assembly (FiberSaveContext /
// FiberRestoreContext). Here the guest CPU's state is the emulator's, so a switch saves the
// caller's registers as they will be when its call returns (rip from the stack, rax its result)
// and loads the other side's. A fiber that has never run starts at its entry function on its own
// stack (its context memory), called from the fiber exit stub: returning from the entry ends the
// fiber and goes back to the thread that ran it, as in KytyPS5's FiberStartTrampoline. The rules
// follow KytyPS5: sceFiberRun from a thread outside any fiber, sceFiberSwitch and
// sceFiberReturnToThread from inside one, a fiber runs only when idle, and sceFiberRun returns
// FIBER_ERROR_STATE once the fiber's entry has returned. Fiber state is kept here, keyed by the
// guest SceFiber's address; the SceFiber itself only gets KytyPS5's start magic and state words.

#include "hle_internal.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>

namespace WebHle {
namespace {

constexpr uint64_t kFiberErrorNull       = 0x80590001;
constexpr uint64_t kFiberErrorAlignment  = 0x80590002;
constexpr uint64_t kFiberErrorRange      = 0x80590003;
constexpr uint64_t kFiberErrorInvalid    = 0x80590004;
constexpr uint64_t kFiberErrorPermission = 0x80590005;
constexpr uint64_t kFiberErrorState      = 0x80590006;

constexpr uint32_t kMagicStart       = 0xdef1649c;
constexpr uint32_t kOptMagic         = 0xbb40e64d;
constexpr uint64_t kStackMagic       = 0x7149f2ca7149f2caull;
constexpr uint64_t kContextMinSize   = 512;
constexpr size_t   kMaxNameLength    = 31;
constexpr uint32_t kStateRunning     = 1;
constexpr uint32_t kStateIdle        = 2;
constexpr uint32_t kStateTerminated  = 3;
constexpr int      kRax = 0, kRsp = 4, kRsi = 6, kRdi = 7;

struct Fiber {
	uint64_t       entry = 0, arg_on_initialize = 0, addr_context = 0, size_context = 0;
	std::string    name;
	uint32_t       state = kStateIdle;
	bool           context_valid = false;
	KytyCpuContext saved {};          // where it resumes (its sceFiberSwitch or ReturnToThread returning)
	uint64_t       resume_out = 0;    // that call's output pointer, which gets arg_on_run
	uint64_t       arg_on_run = 0, arg_on_return = 0;
};

// A guest thread inside sceFiberRun.
struct FiberThread {
	uint64_t       current = 0;  // the fiber running on it
	KytyCpuContext thread {};    // where sceFiberRun returns
	uint64_t       run_out = 0;  // sceFiberRun's arg_on_return pointer
};

std::unordered_map<uint64_t, Fiber>     g_fibers;  // by guest SceFiber address
std::unordered_map<size_t, FiberThread> g_threads; // by guest thread index, while in sceFiberRun

Fiber* Find(uint64_t addr) {
	auto it = g_fibers.find(addr);
	return it != g_fibers.end() && Read32(addr) == kMagicStart ? &it->second : nullptr;
}

void SetState(uint64_t addr, Fiber& f, uint32_t state) {
	f.state = state;
	Write32(addr + 4, state);
}

// The registers the caller of the current import has once the call returns `result`.
KytyCpuContext ReturnContext(uint64_t result) {
	KytyCpuContext c {};
	kyty_cpu_save(&c);
	const uint64_t sp = c.gpr[kRsp];
	c.ip         = Read64(sp);
	c.gpr[kRsp]  = sp + 8;
	c.gpr[kRax]  = result;
	return c;
}

// Moves the CPU into fiber `addr`: where it last switched away, or its entry on its own stack.
bool Enter(uint64_t addr, Fiber& f) {
	if (f.context_valid) {
		if (f.resume_out != 0) Write64(f.resume_out, f.arg_on_run);
		kyty_cpu_load(&f.saved);
		return true;
	}
	if (f.addr_context == 0) return false;
	KytyCpuContext c {};
	kyty_cpu_save(&c);
	// As if called from the exit stub: 16-byte aligned stack with the return address below it.
	const uint64_t sp = ((f.addr_context + f.size_context) & ~uint64_t{15}) - 8;
	Write64(sp, HleContext().fiber_exit_stub);
	c.gpr[kRsp] = sp;
	c.gpr[kRdi] = f.arg_on_initialize;
	c.gpr[kRsi] = f.arg_on_run;
	c.ip        = f.entry;
	kyty_cpu_load(&c);
	return true;
}

// Back to the thread in sceFiberRun, which returns `code` and hands over `value`.
void LeaveToThread(FiberThread& t, uint64_t code, uint64_t value) {
	KytyCpuContext c = t.thread;
	c.gpr[kRax]      = code;
	if (t.run_out != 0) Write64(t.run_out, value);
	g_threads.erase(CurrentThreadIndex());
	kyty_cpu_load(&c);
}

uint64_t Initialize(uint64_t fiber, uint64_t name, uint64_t entry, uint64_t arg, uint64_t addr_context,
                    uint64_t size_context, uint64_t opt_param) {
	if (fiber == 0 || name == 0 || entry == 0) return kFiberErrorNull;
	if ((fiber & 7) != 0 || (addr_context & 15) != 0 || (opt_param & 7) != 0) return kFiberErrorAlignment;
	if (size_context != 0 && size_context < kContextMinSize) return kFiberErrorRange;
	if ((size_context & 15) != 0 || (addr_context == 0) != (size_context == 0) ||
	    (opt_param != 0 && Read32(opt_param) != kOptMagic))
		return kFiberErrorInvalid;
	Fiber f;
	f.name              = ReadString(name, kMaxNameLength);
	f.entry             = entry;
	f.arg_on_initialize = arg;
	f.addr_context      = addr_context;
	f.size_context      = size_context;
	Write32(fiber, kMagicStart);
	g_fibers[fiber] = f;
	SetState(fiber, g_fibers[fiber], kStateIdle);
	if (addr_context != 0) Write64(addr_context, kStackMagic);
	return 0;
}

// sceFiberInitialize(fiber, name, entry, arg_on_initialize, addr_context, size_context,
// opt_param, build_version): the last two on the stack.
Action FiberInitialize(const uint64_t* a, uint64_t* r) {
	*r = Initialize(a[0], a[1], a[2], a[3], a[4], a[5], Read64(kyty_cpu_get_sp() + 8));
	return Action::Return;
}

Action FiberOptParamInitialize(const uint64_t* a, uint64_t* r) {
	if (a[0] == 0) {
		*r = kFiberErrorNull;
	} else if ((a[0] & 7) != 0) {
		*r = kFiberErrorAlignment;
	} else {
		static const uint8_t zero[128] = {};
		WriteBytes(a[0], zero, sizeof(zero));
		Write32(a[0], kOptMagic);
		*r = 0;
	}
	return Action::Return;
}

Action FiberFinalize(const uint64_t* a, uint64_t* r) {
	Fiber* f = a[0] != 0 ? Find(a[0]) : nullptr;
	if (a[0] == 0) {
		*r = kFiberErrorNull;
	} else if (f == nullptr) {
		*r = kFiberErrorInvalid;
	} else if (f->state != kStateIdle) {
		*r = kFiberErrorState;
	} else {
		SetState(a[0], *f, kStateTerminated);
		*r = 0;
	}
	return Action::Return;
}

// sceFiberRun(fiber, arg_on_run, arg_on_return*): from a thread outside any fiber.
Action FiberRun(const uint64_t* a, uint64_t* r) {
	Fiber* f = Find(a[0]);
	if (f == nullptr) *r = kFiberErrorInvalid;
	else if (g_threads.count(CurrentThreadIndex()) != 0) *r = kFiberErrorPermission;
	else if (f->state != kStateIdle) *r = kFiberErrorState;
	else if (!f->context_valid && f->addr_context == 0) *r = kFiberErrorInvalid; // no stack to start on
	else {
		FiberThread t;
		t.thread  = ReturnContext(0);
		t.run_out = a[2];
		t.current = a[0];
		f->arg_on_run    = a[1];
		f->arg_on_return = 0;
		SetState(a[0], *f, kStateRunning);
		g_threads[CurrentThreadIndex()] = t;
		Enter(a[0], *f);
		return Action::Jumped;
	}
	return Action::Return;
}

// sceFiberSwitch(fiber, arg_on_run, arg_on_return*): from inside a fiber, to another.
Action FiberSwitch(const uint64_t* a, uint64_t* r) {
	Fiber* f = Find(a[0]);
	auto   t = g_threads.find(CurrentThreadIndex());
	if (f == nullptr) *r = kFiberErrorInvalid;
	else if (t == g_threads.end()) *r = kFiberErrorPermission;
	else if (f->state != kStateIdle) *r = kFiberErrorState;
	else if (!f->context_valid && f->addr_context == 0) *r = kFiberErrorInvalid;
	else {
		const uint64_t caller_addr = t->second.current;
		Fiber&         caller      = g_fibers[caller_addr];
		caller.saved         = ReturnContext(0);
		caller.context_valid = true;
		caller.resume_out    = a[2];
		SetState(caller_addr, caller, kStateIdle);
		f->arg_on_run    = a[1];
		f->arg_on_return = 0;
		SetState(a[0], *f, kStateRunning);
		t->second.current = a[0];
		Enter(a[0], *f);
		return Action::Jumped;
	}
	return Action::Return;
}

// sceFiberReturnToThread(arg_on_return, arg_on_run*): from inside a fiber, back to sceFiberRun.
Action FiberReturnToThread(const uint64_t* a, uint64_t* r) {
	auto t = g_threads.find(CurrentThreadIndex());
	if (t == g_threads.end()) {
		*r = kFiberErrorPermission;
		return Action::Return;
	}
	const uint64_t addr = t->second.current;
	Fiber&         f    = g_fibers[addr];
	f.arg_on_return = a[0];
	f.saved         = ReturnContext(0);
	f.context_valid = true;
	f.resume_out    = a[1];
	SetState(addr, f, kStateIdle);
	LeaveToThread(t->second, 0, f.arg_on_return);
	return Action::Jumped;
}

Action FiberGetSelf(const uint64_t* a, uint64_t* r) {
	if (a[0] == 0) {
		*r = kFiberErrorNull;
		return Action::Return;
	}
	auto t = g_threads.find(CurrentThreadIndex());
	Write64(a[0], t != g_threads.end() ? t->second.current : 0);
	*r = 0;
	return Action::Return;
}

// sceFiberGetInfo(fiber, info): KytyPS5's FiberInfo, 128 bytes.
Action FiberGetInfo(const uint64_t* a, uint64_t* r) {
	Fiber* f = a[0] != 0 ? Find(a[0]) : nullptr;
	if (a[0] == 0 || a[1] == 0) {
		*r = kFiberErrorNull;
	} else if (f == nullptr) {
		*r = kFiberErrorInvalid;
	} else {
		uint8_t info[128] = {};
		const uint64_t words[5] = {sizeof(info), f->entry, f->arg_on_initialize, f->addr_context, f->size_context};
		std::memcpy(info, words, sizeof(words));
		std::memcpy(info + 40, f->name.data(), std::min(f->name.size(), kMaxNameLength));
		WriteBytes(a[1], info, sizeof(info));
		*r = 0;
	}
	return Action::Return;
}

Action FiberRename(const uint64_t* a, uint64_t* r) {
	Fiber* f = a[0] != 0 ? Find(a[0]) : nullptr;
	if (a[0] == 0 || a[1] == 0) {
		*r = kFiberErrorNull;
	} else if (f == nullptr) {
		*r = kFiberErrorInvalid;
	} else {
		f->name = ReadString(a[1], kMaxNameLength);
		*r      = 0;
	}
	return Action::Return;
}

Action FiberGetThreadFramePointerAddress(const uint64_t* a, uint64_t* r) {
	*r = a[0] == 0 ? kFiberErrorNull : 0;
	if (a[0] != 0) Write64(a[0], 0);
	return Action::Return;
}

Action Ok(const uint64_t* /*a*/, uint64_t* r) {
	*r = 0;
	return Action::Return;
}

// sceFiberInitializeInternal (KytyPS5's FiberInitializeInternal) has flags and build_version after
// opt_param, also on the stack; the flags only matter for the FPU registers, which a new fiber
// takes from its thread here.
Action FiberInitializeInternal(const uint64_t* a, uint64_t* r) {
	return FiberInitialize(a, r);
}

} // namespace

void FiberEntryReturned() {
	auto t = g_threads.find(CurrentThreadIndex());
	if (t == g_threads.end()) {
		ExitCurrentThread(kyty_cpu_get_rax()); // not in a fiber: nothing to go back to
		return;
	}
	const uint64_t addr = t->second.current;
	Fiber&         f    = g_fibers[addr];
	f.context_valid = false;
	f.arg_on_return = 0;
	SetState(addr, f, kStateTerminated);
	LeaveToThread(t->second, kFiberErrorState, 0);
}

const HandlerTable& FiberTable() {
	static const HandlerTable table = {
	    {"hVYD7Ou2pCQ", FiberInitialize},
	    {"7+OJIpko9RY", FiberInitializeInternal},
	    {"asjUJJ+aa8s", FiberOptParamInitialize},
	    {"JeNX5F-NzQU", FiberFinalize},
	    {"a0LLrZWac0M", FiberRun},
	    {"PFT2S-tJ7Uk", FiberSwitch},
	    {"p+zLIOg27zU", FiberGetSelf},
	    {"B0ZX2hx9DMw", FiberReturnToThread},
	    {"avfGJ94g36Q", FiberRun},    // as KytyPS5 maps it
	    {"ZqhZFuzKT6U", FiberSwitch}, // as KytyPS5 maps it
	    {"uq2Y5BFz0PE", FiberGetInfo},
	    {"Lcqty+QNWFc", Ok},          // sceFiberStartContextSizeCheck
	    {"Kj4nXMpnM8Y", Ok},          // sceFiberStopContextSizeCheck
	    {"JzyT91ucGDc", FiberRename},
	    {"0dy4JtMUcMQ", FiberGetThreadFramePointerAddress},
	};
	return table;
}

void ResetFiber() {
	g_fibers.clear();
	g_threads.clear();
}

} // namespace WebHle
