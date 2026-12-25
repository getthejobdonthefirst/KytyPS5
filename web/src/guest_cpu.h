// Minimal C interface over the Blink x86-64 interpreter, used by the web build to run guest code.

#ifndef KYTY_WEB_GUEST_CPU_H_
#define KYTY_WEB_GUEST_CPU_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum KytyCpuProt {
	KYTY_CPU_PROT_READ  = 1,
	KYTY_CPU_PROT_WRITE = 2,
	KYTY_CPU_PROT_EXEC  = 4,
};

enum KytyCpuStatus {
	KYTY_CPU_BUDGET_USED = 0, // ran the requested number of instructions
	KYTY_CPU_HLE_CALL    = 1, // reached a trap stub; see kyty_cpu_hle_index()
	KYTY_CPU_FAULT       = 2, // the guest faulted; see kyty_cpu_fault_*()
	// Not returned by kyty_cpu_run: guest_loader.cpp uses it for a file read waiting on JavaScript.
	KYTY_CPU_IO_WAIT     = 3,
	// Also only from guest_loader.cpp: the program flipped to a new frame; see getFrame().
	KYTY_CPU_PRESENT     = 4,
};

// Creates the guest machine. Returns 0 on success.
int kyty_cpu_init(void);

// Maps zero-filled guest memory at a fixed, page-aligned address, replacing whatever was there.
// prot 0 reserves the range: any access faults. Returns 0 on success.
int kyty_cpu_map(uint64_t vaddr, uint64_t size, int prot);
// Unmaps a page-aligned range (unmapped pages in it are fine). Returns 0 on success.
int kyty_cpu_unmap(uint64_t vaddr, uint64_t size);
// Changes the protection of mapped pages. Returns 0 on success.
int kyty_cpu_protect(uint64_t vaddr, uint64_t size, int prot);
// How the page holding vaddr is mapped: KYTY_CPU_PROT_* bits, or -1 if it isn't.
int kyty_cpu_query(uint64_t vaddr);

int kyty_cpu_write(uint64_t vaddr, const void* src, uint64_t size);
int kyty_cpu_read(uint64_t vaddr, void* dst, uint64_t size);

// Sets the region whose addresses are treated as HLE trap stubs.
void kyty_cpu_set_stubs(uint64_t base, uint64_t stride, uint32_t count);

void     kyty_cpu_set_ip(uint64_t ip);
uint64_t kyty_cpu_get_ip(void);
uint64_t kyty_cpu_get_sp(void);
uint64_t kyty_cpu_get_rax(void);
void     kyty_cpu_set_sp(uint64_t sp);

// System V argument registers (index 0..5 = rdi, rsi, rdx, rcx, r8, r9).
// The per-thread part of the CPU state, for switching between guest threads.
typedef struct KytyCpuContext {
	uint64_t gpr[16];
	uint64_t ip;
	uint64_t flags;
	uint64_t fs_base;
	uint8_t  xmm[16][16];
	uint32_t mxcsr;
} KytyCpuContext;
void kyty_cpu_save(KytyCpuContext* ctx);
void kyty_cpu_load(const KytyCpuContext* ctx);

// Sets the first three System V integer arguments (rdi, rsi, rdx).
void kyty_cpu_set_args(uint64_t a0, uint64_t a1, uint64_t a2);
// Sets general register `index` (0 = rax, 1 = rcx, ... 8 = r8).
void kyty_cpu_set_reg(int index, uint64_t value);
// Sets the fs segment base, which guest code uses to reach its thread control block.
void kyty_cpu_set_fs_base(uint64_t base);
uint64_t kyty_cpu_arg(int index);

// Completes an HLE call: sets rax to `result` and returns to the caller.
int kyty_cpu_return(uint64_t result);

// Runs up to `max_instructions`. Returns a KytyCpuStatus.
int kyty_cpu_run(uint64_t max_instructions, uint64_t* executed);

uint32_t kyty_cpu_hle_index(void);

// Turns the x86-64 to WebAssembly translator on or off (on by default).
void kyty_cpu_set_jit(int enabled);
// Copies rax..r15, rip, flags, xmm0..15 as 64-bit halves, then the upper halves of ymm0..15 as
// 64-bit halves (82 values) for testing.
void kyty_cpu_get_state(uint64_t* out);
// Number of translated blocks.
uint32_t kyty_cpu_jit_blocks(void);
// Instructions run in translated blocks and by the interpreter since the translator was turned on.
void     kyty_cpu_jit_counts(uint64_t* translated, uint64_t* interpreted);
// Milliseconds spent translating code so far, and the bytes of WebAssembly it made.
double   kyty_cpu_jit_compile_ms(void);
double   kyty_jit_code_bytes(void);
// Calls from the run loop into translated regions so far.
double   kyty_cpu_jit_calls(void);
// Counters of why regions returned (Jit::ExitKind order), kept while kyty_jit_set_exit_stats(1)
// was on when they were translated.
uint64_t* kyty_jit_exit_stats(void);
void      kyty_jit_set_exit_stats(int on);
// While on, a pause instruction (a spin-wait) ends kyty_cpu_run early, as if its budget ran out,
// so the loader can give another thread its turn. The loader turns it on while several threads
// take turns.
void      kyty_cpu_set_pause_yield(int on);
uint32_t  kyty_jit_pause_address(void);
// Whether regions copy in small functions they call that another region holds (default on).
void      kyty_jit_set_inline_calls(int on);
// Whether indirect jumps and calls branch inside their region to the targets they went to before,
// and regions are translated again to take in targets they lacked (default on).
void      kyty_jit_set_indirect_dispatch(int on);
// The `max` instructions that the translator could not translate and the interpreter ran most
// often: their addresses and counts, most frequent first. Returns how many it filled in.
uint32_t kyty_cpu_jit_profile(uint64_t* ips, uint32_t* counts, uint32_t max);

// Used by translated code (web/src/jit/translator.cpp).
void     kyty_jit_layout(uint32_t* regs, uint32_t* ip, uint32_t* flags, uint32_t* tlb,
                         uint32_t* xmm, uint32_t* ymmh, uint32_t* fs_base, uint32_t* mxcsr);
uint32_t kyty_jit_translate(uint64_t addr, uint32_t size, uint32_t write);
// Translates the code at `ip` into a region; returns its function (0 on failure) and the block
// to start it at in *entry. The region's other blocks become entries too (kyty_jit_add_entry).
int      kyty_jit_compile(uint64_t ip, int32_t* entry);
// Lets the run loop enter region `fn` at block `entry` when it reaches `ip`.
void     kyty_jit_add_entry(uint64_t ip, int32_t fn, int32_t entry);
// Whether translated code was made from guest memory in [addr, addr + size) (64 KiB pieces), and
// forgetting that once every translation is dropped.
int      kyty_jit_code_in(uint64_t addr, uint64_t size);
void     kyty_jit_forget_code(void);
// Whether some region can already be entered at `ip`.
int      kyty_jit_has_entry(uint64_t ip);
// The region that can be entered at `ip`, or 0.
int32_t  kyty_jit_entry_fn(uint64_t ip);
// Lets the run loop enter region `fn` at block `entry` at `ip` in place of region `old_fn` (or
// where no region can be entered yet).
void     kyty_jit_replace_entry(uint64_t ip, int32_t old_fn, int32_t fn, int32_t entry);
// Translates a new region at `start` that may take over blocks of region `fn` (whose indirect
// jump or call keeps leaving it), with the targets the region's indirect jumps and calls went to
// (kyty_jit_indirect_targets). The run loop then enters the new region at `start` and where it
// entered `fn` at the blocks the new region took. Returns the new region, or 0.
int32_t  kyty_jit_retranslate(int32_t fn, uint64_t start);
// Up to `max` targets the indirect jump or call at `site` went to, most frequent first. Returns
// how many it filled in.
uint32_t kyty_jit_indirect_targets(uint64_t site, uint64_t* out, uint32_t max);
// Where translated code writes the address of an indirect jump or call that leaves its region.
uint32_t kyty_jit_ind_exit_address(void);
// Limits translated blocks to n instructions (1..64); for narrowing down translator bugs.
void     kyty_jit_set_max_block(uint32_t n);
// Makes translated code compute every flag result (for comparing it with the interpreter).
void     kyty_jit_set_precise_flags(int on);
// Keeps guest registers and flags in WebAssembly locals inside translated code (default on).
void     kyty_jit_set_register_cache(int on);
// Lets translated code call the interpreter in place for instructions it doesn't translate
// (default on); off, a region ends before such an instruction.
void     kyty_jit_set_inline_interp(int on);
// Limits a translated region to `blocks` basic blocks and `insns` instructions (default 48, 1024).
void     kyty_jit_set_region_limits(uint32_t blocks, uint32_t insns);
// Leaves the code from `start` to `end` to the interpreter, for tests of it.
void     kyty_jit_set_exclude(uint64_t start, uint64_t end);
// Called by translated code to run the instruction at rip with the interpreter, in place.
struct Machine;
int      kyty_jit_interp(struct Machine* m);
// The length of the instruction at `ip` if translated code may hand it to kyty_jit_interp, else 0
// (instructions that stop the machine or enter the kernel, such as hlt and syscall).
uint32_t kyty_cpu_interp_length(uint64_t ip);
// Disassembles the instruction at `vaddr` (Blink's disassembler) into `out`. Returns 0 on success.
int      kyty_cpu_disasm(uint64_t vaddr, char* out, uint32_t size);
// The length of the instruction at vaddr (0 if it can't be read or decoded); *is_call tells
// whether it is a near call (e8, or ff /2).
uint32_t kyty_cpu_insn_length(uint64_t vaddr, int* is_call);
// What the instruction at vaddr refers to relative to itself: 1 and the target of a relative jump
// or call, 2 and the address of a RIP-relative operand, or 0.
int      kyty_cpu_insn_reference(uint64_t vaddr, uint64_t* address);
int      kyty_cpu_fault_code(void);
uint64_t kyty_cpu_fault_addr(void);

#ifdef __cplusplus
}
#endif

#endif /* KYTY_WEB_GUEST_CPU_H_ */
