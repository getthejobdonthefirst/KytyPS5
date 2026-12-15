// Runs x86-64 guest code with the Blink interpreter (web/third_party/blink).
//
// Blink is normally a Linux user-mode emulator with its own loader and system calls. Here only its
// CPU and software page tables are used: the KytyPS5 web loader maps memory, copies segments and
// handles imports itself. Imported functions resolve to "trap stubs" holding a `hlt` instruction.
// In user mode `hlt` raises a fault, which arrives in TerminateSignal() below; if the faulting
// address is a stub, the run loop reports an HLE call so the host can service it and return.
// This keeps the hot loop free of per-instruction checks.

#include "guest_cpu.h"

#include "blink/bus.h"
#include "blink/dis.h"
#include "blink/high.h"
#include "blink/endian.h"
#include "blink/flag.h"
#include "blink/log.h"
#include "blink/machine.h"
#include "blink/map.h"
#include "blink/signal.h"
#include "blink/x86.h"

#include <stddef.h>
#include <stdio.h>

#include <setjmp.h>
#include <sys/mman.h>
#include <string.h>

// Statuses passed through m->onhalt.
#define KYTY_HALT_FAULT 0x4b59
#define KYTY_HALT_HLE   0x4b5a

static struct Machine* g_cpu;
static uint64_t        g_stub_base;
static uint64_t        g_stub_stride;
static uint32_t        g_stub_count;
static uint32_t        g_hle_index;
static int             g_fault_signal;
static uint64_t        g_fault_addr;

// Translated code cache, keyed by guest address. `fn` is a function table index: 0 = not compiled
// yet, -1 = can't be translated.
#define KYTY_JIT_CACHE_SIZE 65536
#define KYTY_JIT_HOT        32
struct JitEntry {
	uint64_t ip;
	int32_t  fn;
	uint32_t hits;
	uint32_t interpreted; // times the interpreter ran the instruction here (for the profile)
};
typedef int (*JitFn)(struct Machine*);
static struct JitEntry g_jit_cache[KYTY_JIT_CACHE_SIZE];
static int             g_jit_enabled = 1;
static uint32_t        g_jit_blocks;
// Instructions run in translated blocks and by the interpreter while the translator was on.
static uint64_t g_jit_translated, g_jit_interpreted;

// Guest page -> host page TLB read by translated code. Tags are page number + 1 so a zeroed
// entry never matches.
struct JitTlbEntry {
	uint64_t tag;
	uint32_t host;
	uint32_t writable;
};
static struct JitTlbEntry g_jit_tlb[4096];

// Blink calls this when a guest signal would kill the process. The desktop Blink binary defines it
// in blink.c, which the web build leaves out; here it stops the run loop instead.
static int IsStub(uint64_t ip, uint32_t* index);

void TerminateSignal(struct Machine* m, int sig, int code) {
	(void)code;
	uint32_t index;
	if (IsStub(m->ip, &index)) {
		g_hle_index = index;
		siglongjmp(m->onhalt, KYTY_HALT_HLE);
	}
	g_fault_signal = sig;
	g_fault_addr   = (uint64_t)m->faultaddr;
	siglongjmp(m->onhalt, KYTY_HALT_FAULT);
}

int kyty_cpu_init(void) {
	if (g_cpu != NULL) {
		return 0;
	}
	WriteErrorInit();
	InitMap();
	// WebAssembly can't map guest addresses onto host addresses, so always use Blink's software
	// page tables.
	FLAG_nolinear = true;
	InitBus();
	g_cpu = NewMachine(NewSystem(XED_MACHINE_MODE_LONG), 0);
	return g_cpu != NULL ? 0 : -1;
}

static void JitFlush(void) {
	memset(g_jit_tlb, 0, sizeof(g_jit_tlb));
	memset(g_jit_cache, 0, sizeof(g_jit_cache));
	g_jit_translated  = 0;
	g_jit_interpreted = 0;
}

void kyty_cpu_set_jit(int enabled) {
	g_jit_enabled = enabled;
	JitFlush();
}

uint32_t kyty_cpu_jit_blocks(void) {
	return g_jit_blocks;
}

void kyty_cpu_jit_counts(uint64_t* translated, uint64_t* interpreted) {
	*translated  = g_jit_translated;
	*interpreted = g_jit_interpreted;
}

uint32_t kyty_cpu_jit_profile(uint64_t* ips, uint32_t* counts, uint32_t max) {
	// The instructions the translator couldn't start a block with that the interpreter ran most
	// often, from the translation cache (an entry lost to a collision loses its count).
	uint32_t n = 0;
	for (uint32_t i = 0; i < KYTY_JIT_CACHE_SIZE; i++) {
		const struct JitEntry* e = &g_jit_cache[i];
		if (e->fn >= 0 || e->interpreted == 0) {
			continue;
		}
		uint32_t at = n < max ? n++ : max;
		if (at == max && (max == 0 || counts[max - 1] >= e->interpreted)) {
			continue;
		}
		if (at == max) {
			at = max - 1;
		}
		while (at > 0 && counts[at - 1] < e->interpreted) {
			ips[at]    = ips[at - 1];
			counts[at] = counts[at - 1];
			at--;
		}
		ips[at]    = e->ip;
		counts[at] = e->interpreted;
	}
	return n;
}

void kyty_cpu_get_state(uint64_t* out) {
	for (int i = 0; i < 16; i++) {
		out[i] = Get64(g_cpu->weg[i]);
	}
	out[16] = g_cpu->ip;
	out[17] = g_cpu->flags;
	for (int i = 0; i < 16; i++) {
		out[18 + i * 2]     = Get64(g_cpu->xmm[i]);
		out[18 + i * 2 + 1] = Get64(g_cpu->xmm[i] + 8);
		out[50 + i * 2]     = Get64(g_cpu->ymmh[i]);
		out[50 + i * 2 + 1] = Get64(g_cpu->ymmh[i] + 8);
	}
}

void kyty_jit_layout(uint32_t* regs, uint32_t* ip, uint32_t* flags, uint32_t* tlb,
                     uint32_t* xmm, uint32_t* ymmh, uint32_t* fs_base) {
	// Translated code addresses the machine through its pointer plus these offsets; the TLB is
	// a fixed address in linear memory.
	*regs    = (uint32_t)offsetof(struct Machine, weg);
	*ip      = (uint32_t)offsetof(struct Machine, ip);
	*flags   = (uint32_t)offsetof(struct Machine, flags);
	*tlb     = (uint32_t)(uintptr_t)g_jit_tlb;
	*xmm     = (uint32_t)offsetof(struct Machine, xmm);
	*ymmh    = (uint32_t)offsetof(struct Machine, ymmh);
	*fs_base = (uint32_t)offsetof(struct Machine, fs.base);
}

uint32_t kyty_jit_translate(uint64_t addr, uint32_t size, uint32_t write) {
	if ((addr & 4095) + size > 4096) {
		return 0; // page-crossing access: let the interpreter do it
	}
	uint64_t need = write ? (PAGE_U | PAGE_RW) : PAGE_U;
	u8*      host = LookupAddress2(g_cpu, (i64)addr, need, need);
	if (host == NULL) {
		return 0;
	}
	struct JitTlbEntry* e = &g_jit_tlb[(addr >> 12) & 4095];
	if (e->tag != (addr >> 12) + 1 || e->host != (uint32_t)(uintptr_t)(host - (addr & 4095))) {
		e->writable = 0;
	}
	e->tag  = (addr >> 12) + 1;
	e->host = (uint32_t)(uintptr_t)(host - (addr & 4095));
	e->writable |= write ? 1u : 0u;
	return (uint32_t)(uintptr_t)host;
}

static int HostProt(int prot) {
	return ((prot & KYTY_CPU_PROT_READ) ? PROT_READ : 0) |
	       ((prot & KYTY_CPU_PROT_WRITE) ? PROT_WRITE : 0) |
	       ((prot & KYTY_CPU_PROT_EXEC) ? PROT_EXEC : 0);
}

int kyty_cpu_map(uint64_t vaddr, uint64_t size, int prot) {
	JitFlush();
	return ReserveVirtual(g_cpu->system, (i64)vaddr, (i64)size, SetProtection(HostProt(prot)), -1,
	                      0, false, false) == (i64)vaddr
	           ? 0
	           : -1;
}

int kyty_cpu_unmap(uint64_t vaddr, uint64_t size) {
	JitFlush();
	return FreeVirtual(g_cpu->system, (i64)vaddr, (i64)size) == 0 ? 0 : -1;
}

int kyty_cpu_protect(uint64_t vaddr, uint64_t size, int prot) {
	JitFlush();
	return ProtectVirtual(g_cpu->system, (i64)vaddr, (i64)size, HostProt(prot), false) == 0 ? 0
	                                                                                        : -1;
}

int kyty_cpu_query(uint64_t vaddr) {
	if (g_cpu == NULL || !IsValidMemory(g_cpu, (i64)vaddr, 1, PROT_READ)) return -1;
	return KYTY_CPU_PROT_READ | (IsValidMemory(g_cpu, (i64)vaddr, 1, PROT_WRITE) ? KYTY_CPU_PROT_WRITE : 0) |
	       (IsValidMemory(g_cpu, (i64)vaddr, 1, PROT_EXEC) ? KYTY_CPU_PROT_EXEC : 0);
}

int kyty_cpu_write(uint64_t vaddr, const void* src, uint64_t size) {
	return CopyToUser(g_cpu, (i64)vaddr, (void*)src, size);
}

int kyty_cpu_read(uint64_t vaddr, void* dst, uint64_t size) {
	if (g_cpu == NULL) return -1;
	return CopyFromUser(g_cpu, dst, (i64)vaddr, size);
}

void kyty_cpu_set_stubs(uint64_t base, uint64_t stride, uint32_t count) {
	g_stub_base   = base;
	g_stub_stride = stride;
	g_stub_count  = count;
}

void kyty_cpu_set_ip(uint64_t ip) {
	g_cpu->ip = ip;
}

uint64_t kyty_cpu_get_ip(void) {
	return g_cpu->ip;
}

uint64_t kyty_cpu_get_sp(void) {
	return Get64(g_cpu->sp);
}

void kyty_cpu_set_sp(uint64_t sp) {
	Put64(g_cpu->sp, sp);
}

void kyty_cpu_save(KytyCpuContext* ctx) {
	for (int i = 0; i < 16; i++) {
		ctx->gpr[i] = Get64(g_cpu->weg[i]);
	}
	ctx->ip      = g_cpu->ip;
	ctx->flags   = g_cpu->flags;
	ctx->fs_base = g_cpu->fs.base;
	memcpy(ctx->xmm, g_cpu->xmm, sizeof(ctx->xmm));
	ctx->mxcsr = g_cpu->mxcsr;
}

void kyty_cpu_load(const KytyCpuContext* ctx) {
	for (int i = 0; i < 16; i++) {
		Put64(g_cpu->weg[i], ctx->gpr[i]);
	}
	g_cpu->ip      = ctx->ip;
	g_cpu->flags   = ctx->flags;
	g_cpu->fs.base = ctx->fs_base;
	memcpy(g_cpu->xmm, ctx->xmm, sizeof(ctx->xmm));
	g_cpu->mxcsr = ctx->mxcsr;
}

void kyty_cpu_set_args(uint64_t a0, uint64_t a1, uint64_t a2) {
	Put64(g_cpu->di, a0);
	Put64(g_cpu->si, a1);
	Put64(g_cpu->dx, a2);
}

void kyty_cpu_set_reg(int index, uint64_t value) {
	Put64(g_cpu->weg[index & 15], value);
}

void kyty_cpu_set_fs_base(uint64_t base) {
	g_cpu->fs.base = base;
}

uint64_t kyty_cpu_get_rax(void) {
	return Get64(g_cpu->ax);
}

uint64_t kyty_cpu_arg(int index) {
	switch (index) {
		case 0: return Get64(g_cpu->di);
		case 1: return Get64(g_cpu->si);
		case 2: return Get64(g_cpu->dx);
		case 3: return Get64(g_cpu->cx);
		case 4: return Get64(g_cpu->r8);
		case 5: return Get64(g_cpu->r9);
		default: return 0;
	}
}

int kyty_cpu_return(uint64_t result) {
	uint8_t  buf[8];
	uint64_t sp = Get64(g_cpu->sp);
	if (CopyFromUser(g_cpu, buf, (i64)sp, sizeof(buf)) != 0) {
		return -1;
	}
	Put64(g_cpu->ax, result);
	Put64(g_cpu->sp, sp + 8);
	g_cpu->ip = Get64(buf);
	return 0;
}

static int IsStub(uint64_t ip, uint32_t* index) {
	if (ip < g_stub_base || g_stub_stride == 0) {
		return 0;
	}
	uint64_t off = ip - g_stub_base;
	if (off % g_stub_stride != 0 || off / g_stub_stride >= g_stub_count) {
		return 0;
	}
	*index = (uint32_t)(off / g_stub_stride);
	return 1;
}

int kyty_cpu_run(uint64_t max_instructions, uint64_t* executed) {
	struct Machine* m = g_cpu;
	// volatile: modified between sigsetjmp and a possible siglongjmp.
	volatile uint64_t count = 0;
	int               rc;

	if ((rc = sigsetjmp(m->onhalt, 1)) != 0) {
		m->sysdepth = 0;
		m->sigdepth = 0;
		m->canhalt  = false;
		m->nofault  = false;
		m->insyscall = false;
		CollectPageLocks(m);
		if (rc == KYTY_HALT_HLE || rc == KYTY_HALT_FAULT) {
			if (executed != NULL) {
				*executed = count;
			}
			return rc == KYTY_HALT_HLE ? KYTY_CPU_HLE_CALL : KYTY_CPU_FAULT;
		}
		// Any other halt (e.g. a signal delivered to a guest handler) just resumes.
	}
	m->canhalt = true;
	while (count < max_instructions) {
		if (g_jit_enabled) {
			uint64_t         ip = m->ip;
			struct JitEntry* e  = &g_jit_cache[(ip ^ (ip >> 16)) & (KYTY_JIT_CACHE_SIZE - 1)];
			if (e->ip == ip) {
				if (e->fn > 0) {
					int r = ((JitFn)(uintptr_t)e->fn)(m);
					count            = count + (uint64_t)(r >> 1);
					g_jit_translated += (uint64_t)(r >> 1);
					if ((r & 1) != 0) {
						// The block stopped at an instruction it couldn't finish (TLB miss that
						// faults or crosses a page); the interpreter runs it precisely.
						g_jit_interpreted++;
						ExecuteInstruction(m);
						count = count + 1;
					}
					continue;
				}
				if (e->fn == 0 && ++e->hits >= KYTY_JIT_HOT) {
					e->fn = kyty_jit_compile(ip);
					if (e->fn > 0) {
						g_jit_blocks++;
						continue;
					}
					e->fn = -1;
				}
				e->interpreted++;
			} else {
				e->ip          = ip;
				e->fn          = 0;
				e->hits        = 1;
				e->interpreted = 1;
			}
			g_jit_interpreted++;
		}
		ExecuteInstruction(m);
		count = count + 1;
	}
	m->canhalt = false;
	if (executed != NULL) {
		*executed = count;
	}
	return KYTY_CPU_BUDGET_USED;
}

uint32_t kyty_cpu_hle_index(void) {
	return g_hle_index;
}

int kyty_cpu_disasm(uint64_t vaddr, char* out, uint32_t size) {
	struct Dis d;
	int        rc = -1;
	memset(&d, 0, sizeof(d));
	d.noraw          = true;
	d.notab          = true;
	g_high.enabled   = false; // no terminal colours
	if (Dis(&d, g_cpu, (i64)vaddr, (i64)vaddr, 1) != -1 && d.ops.i > 0) {
		// The line starts with the address column ("  00401174    bound ..."): drop it.
		const char* line = DisGetLine(&d, g_cpu, d.ops.i - 1);
		const char* p    = line;
		while (*p == ' ') p++;
		const char* hex = p;
		while ((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || (*p >= 'A' && *p <= 'F')) p++;
		if (p > hex && *p == ' ') {
			while (*p == ' ') p++;
			line = p;
		}
		snprintf(out, size, "%s", line);
		rc = 0;
	}
	DisFree(&d);
	return rc;
}

int kyty_cpu_fault_code(void) {
	return g_fault_signal;
}

uint64_t kyty_cpu_fault_addr(void) {
	return g_fault_addr;
}
