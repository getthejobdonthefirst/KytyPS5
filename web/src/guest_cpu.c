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
#include "blink/endian.h"
#include "blink/flag.h"
#include "blink/log.h"
#include "blink/machine.h"
#include "blink/map.h"
#include "blink/signal.h"
#include "blink/x86.h"

#include <setjmp.h>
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

int kyty_cpu_map(uint64_t vaddr, uint64_t size, int prot) {
	uint64_t key = PAGE_U;
	if ((prot & KYTY_CPU_PROT_WRITE) != 0) {
		key |= PAGE_RW;
	}
	if ((prot & KYTY_CPU_PROT_EXEC) == 0) {
		key |= PAGE_XD;
	}
	return ReserveVirtual(g_cpu->system, (i64)vaddr, (i64)size, key, -1, 0, false, false) ==
	               (i64)vaddr
	           ? 0
	           : -1;
}

int kyty_cpu_write(uint64_t vaddr, const void* src, uint64_t size) {
	return CopyToUser(g_cpu, (i64)vaddr, (void*)src, size);
}

int kyty_cpu_read(uint64_t vaddr, void* dst, uint64_t size) {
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

void kyty_cpu_set_sp(uint64_t sp) {
	Put64(g_cpu->sp, sp);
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

int kyty_cpu_fault_code(void) {
	return g_fault_signal;
}

uint64_t kyty_cpu_fault_addr(void) {
	return g_fault_addr;
}
