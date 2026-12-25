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
#include "blink/modrm.h"
#include "blink/signal.h"
#include "blink/rde.h"
#include "blink/x86.h"

#include <emscripten.h>
#include <stddef.h>
#include <stdlib.h>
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
static uint64_t        g_stub_span; // g_stub_stride * g_stub_count: ip - g_stub_base below it may be a stub
static uint32_t        g_hle_index;
static int             g_fault_signal;
static uint64_t        g_fault_addr;

// A hash map from guest addresses (never 0) to two 32-bit values: open addressing, linear probing,
// at most half full.
struct AddrMapSlot {
	uint64_t key; // 0: free
	int32_t  a;
	int32_t  b;
};
struct AddrMap {
	struct AddrMapSlot* slots;
	uint32_t            mask; // size - 1
	uint32_t            used;
};

static uint32_t AddrHash(uint64_t key) {
	return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 32);
}

static struct AddrMapSlot* AddrMapFind(const struct AddrMap* m, uint64_t key) {
	if (m->slots == NULL || key == 0) {
		return NULL;
	}
	for (uint32_t i = AddrHash(key) & m->mask;; i = (i + 1) & m->mask) {
		struct AddrMapSlot* s = &m->slots[i];
		if (s->key == key) {
			return s;
		}
		if (s->key == 0) {
			return NULL;
		}
	}
}

// The slot for key, added with zero values if it isn't there; NULL for key 0 or without memory.
static struct AddrMapSlot* AddrMapAdd(struct AddrMap* m, uint64_t key) {
	struct AddrMapSlot* found = AddrMapFind(m, key);
	if (found != NULL || key == 0) {
		return found;
	}
	if (m->slots == NULL || (m->used + 1) * 2 > m->mask + 1) {
		const uint32_t      old_size = m->slots == NULL ? 0 : m->mask + 1;
		const uint32_t      size     = old_size == 0 ? 4096 : old_size * 2;
		struct AddrMapSlot* slots    = (struct AddrMapSlot*)calloc(size, sizeof(*slots));
		if (slots == NULL) {
			return NULL;
		}
		for (uint32_t k = 0; k < old_size; k++) {
			if (m->slots[k].key != 0) {
				uint32_t i = AddrHash(m->slots[k].key) & (size - 1);
				while (slots[i].key != 0) {
					i = (i + 1) & (size - 1);
				}
				slots[i] = m->slots[k];
			}
		}
		free(m->slots);
		m->slots = slots;
		m->mask  = size - 1;
	}
	uint32_t i = AddrHash(key) & m->mask;
	while (m->slots[i].key != 0) {
		i = (i + 1) & m->mask;
	}
	m->slots[i].key = key;
	m->slots[i].a   = 0;
	m->slots[i].b   = 0;
	m->used++;
	return &m->slots[i];
}

static void AddrMapClear(struct AddrMap* m) {
	free(m->slots);
	m->slots = NULL;
	m->mask  = 0;
	m->used  = 0;
}

// Translated code cache, keyed by guest address. `fn` is a function table index: 0 = not compiled
// yet, -1 = can't be translated. Two entries per set: the newer first.
#define KYTY_JIT_CACHE_SETS 131072
#define KYTY_JIT_HOT        32
struct JitEntry {
	uint64_t ip;
	int32_t  fn;
	int32_t  entry;       // the block of region `fn` that starts at ip
	uint32_t hits;
	uint32_t interpreted; // times the interpreter ran the instruction here (for the profile)
};
typedef int (*JitFn)(struct Machine*, int32_t);
static struct JitEntry g_jit_cache[KYTY_JIT_CACHE_SETS][2];
// The cache is a window onto this index: every address translated code can be entered at (fn, entry),
// and every address the translator couldn't start a region at (-1). An address that lost its cache
// entry to others is found here when it comes back, instead of being translated again into a new
// region (regions are never freed).
static struct AddrMap g_jit_index;
static int             g_jit_enabled = 1;
static uint32_t        g_jit_blocks;
// Instructions run in translated blocks and by the interpreter while the translator was on.
static uint64_t g_jit_translated, g_jit_interpreted;
// Time spent translating (building and compiling WebAssembly modules), and calls into regions.
static double   g_jit_compile_ms;
static uint64_t g_jit_calls;
// Why regions returned, by kind, counted by translated code when kyty_jit_set_exit_stats is on.
static uint64_t g_jit_exit_stats[8];
// Spin-waits (kyty_cpu_set_pause_yield): while `yield` is set, a pause ends kyty_cpu_run, so the
// loader hands the CPU to another thread. Translated code reads `yield` and sets `hit`.
static struct {
	int32_t yield;
	int32_t hit;
} g_pause;
// Instructions translated code handed to the interpreter in place (kyty_jit_interp): counted in
// g_jit_translated by the region, but run by the interpreter.
static uint64_t g_jit_inline;
// The instructions kyty_jit_interp ran most, by address (direct-mapped; a collision restarts the count).
#define KYTY_JIT_INLINE_PROFILE 1024
static struct {
	uint64_t ip;
	uint32_t count;
} g_jit_inline_profile[KYTY_JIT_INLINE_PROFILE];

// Indirect jumps and calls (jmp/call r/m64), by the branch's address: where they went, while
// the interpreter ran them or when they left a region. The translator puts targets seen in the
// branch's region and branches to them there (a switch's jump table, a virtual call); a region
// whose branch keeps leaving for targets it lacks is translated again with them
// (kyty_jit_retranslate). Direct-mapped; a collision starts the site afresh. Targets past the first
// KYTY_JIT_IND_TARGETS aren't kept.
#define KYTY_JIT_IND_SITES     8192
#define KYTY_JIT_IND_TARGETS   16
#define KYTY_JIT_IND_RETRANSLATE 64 // exits from one branch that get its region translated again
#define KYTY_JIT_IND_REBUILDS    2  // regions translated for one branch at most
struct JitIndirect {
	uint64_t site;
	uint64_t targets[KYTY_JIT_IND_TARGETS];
	uint32_t counts[KYTY_JIT_IND_TARGETS];
	uint32_t exits;    // times it left its region since the region was translated
};
static struct JitIndirect g_jit_ind[KYTY_JIT_IND_SITES];
// Regions translated for each branch so far (in `a`), kept apart from the table above so that a
// collision there doesn't let a branch get its region translated again and again.
static struct AddrMap g_jit_rebuilt;
// Set by translated code when an indirect jump or call leaves the region: the branch's address,
// and for a call its return address (0 for a jump).
static struct {
	uint64_t site;
	uint64_t ret;
} g_jit_ind_exit;

static struct JitIndirect* IndirectSlot(uint64_t site) {
	return &g_jit_ind[(site ^ (site >> 11)) & (KYTY_JIT_IND_SITES - 1)];
}

static struct JitIndirect* RecordIndirect(uint64_t site, uint64_t target) {
	struct JitIndirect* s = IndirectSlot(site);
	if (s->site != site) {
		memset(s, 0, sizeof(*s));
		s->site = site;
	}
	for (int i = 0; i < KYTY_JIT_IND_TARGETS; i++) {
		if (s->counts[i] != 0 && s->targets[i] == target) {
			s->counts[i]++;
			break;
		}
		if (s->counts[i] == 0) {
			s->targets[i] = target;
			s->counts[i]  = 1;
			break;
		}
	}
	return s;
}

static void ProfileInsert(uint64_t* ips, uint32_t* counts, uint32_t* n, uint32_t max, uint64_t ip, uint32_t count);

uint32_t kyty_jit_indirect_targets(uint64_t site, uint64_t* out, uint32_t max) {
	const struct JitIndirect* s = IndirectSlot(site);
	if (s->site != site) {
		return 0;
	}
	uint32_t counts[KYTY_JIT_IND_TARGETS];
	uint32_t n = 0;
	for (int i = 0; i < KYTY_JIT_IND_TARGETS && s->counts[i] != 0; i++) {
		ProfileInsert(out, counts, &n, max < KYTY_JIT_IND_TARGETS ? max : KYTY_JIT_IND_TARGETS, s->targets[i],
		              s->counts[i]); // most frequent first
	}
	return n;
}

uint32_t kyty_jit_ind_exit_address(void) {
	return (uint32_t)(uintptr_t)&g_jit_ind_exit;
}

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
	memset(g_jit_inline_profile, 0, sizeof(g_jit_inline_profile));
	memset(g_jit_ind, 0, sizeof(g_jit_ind));
	AddrMapClear(&g_jit_index);
	AddrMapClear(&g_jit_rebuilt);
	g_jit_ind_exit.site = 0;
	g_jit_translated  = 0;
	g_jit_interpreted = 0;
	g_jit_inline      = 0;
	kyty_jit_forget_code();
}

// The memory map changed in [vaddr, vaddr + size): host pages may have moved, so the TLB starts
// over, but translations are only dropped when some were made from that range. Mapping fresh
// memory, which games do all the time, keeps them.
static void JitMemoryChanged(uint64_t vaddr, uint64_t size) {
	memset(g_jit_tlb, 0, sizeof(g_jit_tlb));
	if (kyty_jit_code_in(vaddr, size)) {
		JitFlush();
	}
}

void kyty_cpu_set_jit(int enabled) {
	g_jit_enabled = enabled;
	JitFlush();
}

uint32_t kyty_cpu_jit_blocks(void) {
	return g_jit_blocks;
}

double kyty_cpu_jit_compile_ms(void) {
	return g_jit_compile_ms;
}

double kyty_cpu_jit_calls(void) {
	return (double)g_jit_calls;
}

uint64_t* kyty_jit_exit_stats(void) {
	return g_jit_exit_stats;
}

uint32_t kyty_jit_pause_address(void) {
	return (uint32_t)(uintptr_t)&g_pause;
}

void kyty_cpu_set_pause_yield(int on) {
	g_pause.yield = on;
}

// pause (f3 90), as Blink decoded it.
static int IsPause(uint64_t rde) {
	return Mopcode(rde) == 0x090 && !Rexb(rde) && Rep(rde) == 3;
}

void kyty_cpu_jit_counts(uint64_t* translated, uint64_t* interpreted) {
	// A region whose instruction faulted inside kyty_jit_interp loses its count; keep the sum sane.
	const uint64_t inline_ = g_jit_inline < g_jit_translated ? g_jit_inline : g_jit_translated;
	*translated  = g_jit_translated - inline_;
	*interpreted = g_jit_interpreted + inline_;
}

// Adds (ip, count) to the descending top-`max` list in ips/counts holding *n entries.
static void ProfileInsert(uint64_t* ips, uint32_t* counts, uint32_t* n, uint32_t max, uint64_t ip, uint32_t count) {
	uint32_t at = *n < max ? (*n)++ : max;
	if (at == max && (max == 0 || counts[max - 1] >= count)) {
		return;
	}
	if (at == max) {
		at = max - 1;
	}
	while (at > 0 && counts[at - 1] < count) {
		ips[at]    = ips[at - 1];
		counts[at] = counts[at - 1];
		at--;
	}
	ips[at]    = ip;
	counts[at] = count;
}

uint32_t kyty_cpu_jit_profile(uint64_t* ips, uint32_t* counts, uint32_t max) {
	// The instructions the interpreter ran most often while the translator was on: those the
	// translator couldn't start a region with (from the translation cache, where an entry lost to
	// a collision loses its count) and those translated code handed to it in place.
	uint32_t n = 0;
	for (uint32_t i = 0; i < KYTY_JIT_CACHE_SETS * 2; i++) {
		const struct JitEntry* e = &g_jit_cache[i / 2][i % 2];
		if (e->fn < 0 && e->interpreted != 0) {
			ProfileInsert(ips, counts, &n, max, e->ip, e->interpreted);
		}
	}
	for (uint32_t i = 0; i < KYTY_JIT_INLINE_PROFILE; i++) {
		if (g_jit_inline_profile[i].count != 0) {
			ProfileInsert(ips, counts, &n, max, g_jit_inline_profile[i].ip, g_jit_inline_profile[i].count);
		}
	}
	return n;
}

static struct JitEntry* JitSet(uint64_t ip) {
	return g_jit_cache[(ip ^ (ip >> 17)) & (KYTY_JIT_CACHE_SETS - 1)];
}

// The cache entry for ip, or NULL.
static struct JitEntry* JitFind(uint64_t ip) {
	struct JitEntry* s = JitSet(ip);
	return s[0].ip == ip ? &s[0] : s[1].ip == ip ? &s[1] : NULL;
}

// A cache entry for ip, which isn't cached: from the index if it was translated before (or found
// untranslatable), else a fresh count. The set's older entry gives way.
static struct JitEntry* JitTake(uint64_t ip) {
	struct JitEntry*          s = JitSet(ip);
	const struct AddrMapSlot* x = AddrMapFind(&g_jit_index, ip);
	s[1]                        = s[0];
	s[0].ip                     = ip;
	s[0].fn                     = x != NULL ? x->a : 0;
	s[0].entry                  = x != NULL ? x->b : 0;
	s[0].hits                   = 0;
	s[0].interpreted            = 0;
	return &s[0];
}

// The index and, if ip is cached, its entry say fn/entry when `take` accepts what they hold now.
static void JitSetEntry(uint64_t ip, int32_t fn, int32_t entry, int32_t old_fn) {
	// old_fn 0: only where no region is. Otherwise also over region old_fn.
	struct AddrMapSlot* x = AddrMapAdd(&g_jit_index, ip);
	if (x != NULL && (x->a <= 0 || (old_fn != 0 && x->a == old_fn))) {
		x->a = fn;
		x->b = entry;
	}
	struct JitEntry* e = JitFind(ip);
	if (e != NULL && (e->fn <= 0 || (old_fn != 0 && e->fn == old_fn))) {
		e->fn          = fn;
		e->entry       = entry;
		e->hits        = 0;
		e->interpreted = 0;
	}
}

void kyty_jit_add_entry(uint64_t ip, int32_t fn, int32_t entry) {
	JitSetEntry(ip, fn, entry, 0); // another region's entry stays
}

int32_t kyty_jit_entry_fn(uint64_t ip) {
	const struct JitEntry* e = JitFind(ip);
	if (e != NULL && e->fn > 0) {
		return e->fn;
	}
	const struct AddrMapSlot* x = AddrMapFind(&g_jit_index, ip);
	return x != NULL && x->a > 0 ? x->a : 0;
}

int kyty_jit_has_entry(uint64_t ip) {
	return kyty_jit_entry_fn(ip) != 0;
}

void kyty_jit_replace_entry(uint64_t ip, int32_t old_fn, int32_t fn, int32_t entry) {
	JitSetEntry(ip, fn, entry, old_fn);
}

int kyty_jit_interp(struct Machine* m) {
	const uint64_t ip   = m->ip;
	const uint32_t slot = (uint32_t)(ip ^ (ip >> 16)) & (KYTY_JIT_INLINE_PROFILE - 1);
	if (g_jit_inline_profile[slot].ip != ip) {
		g_jit_inline_profile[slot].ip    = ip;
		g_jit_inline_profile[slot].count = 0;
	}
	g_jit_inline_profile[slot].count++;
	g_jit_inline++;
	ExecuteInstruction(m);
	return 0;
}

// Decodes the instruction at ip from as many of the next 15 bytes as are mapped: those on its
// page, then the next page's.
static int DecodeAt(uint64_t ip, struct XedDecodedInst* x) {
	uint8_t        buf[15];
	uint32_t       n     = 0;
	const uint32_t left  = 4096 - (uint32_t)(ip & 4095);
	const uint32_t first = left < sizeof(buf) ? left : (uint32_t)sizeof(buf);
	if (CopyFromUser(g_cpu, buf, (i64)ip, first) == 0) {
		n = first;
		if (n < sizeof(buf) && CopyFromUser(g_cpu, buf + n, (i64)(ip + n), sizeof(buf) - n) == 0) {
			n = sizeof(buf);
		}
	}
	return n != 0 && DecodeInstruction(x, buf, n, XED_MODE_LONG) == 0 ? 0 : -1;
}

uint32_t kyty_cpu_insn_length(uint64_t ip, int* is_call) {
	struct XedDecodedInst x;
	if (DecodeAt(ip, &x) != 0) {
		return 0;
	}
	if (is_call != NULL) {
		const uint64_t rde = x.op.rde;
		*is_call = Mopcode(rde) == 0x0e8 || (Mopcode(rde) == 0x0ff && ModrmReg(rde) == 2);
	}
	return x.length;
}

int kyty_cpu_insn_reference(uint64_t ip, uint64_t* address) {
	struct XedDecodedInst x;
	if (DecodeAt(ip, &x) != 0) {
		return 0;
	}
	const uint64_t rde = x.op.rde;
	const uint32_t op  = Mopcode(rde);
	*address           = ip + x.length + (uint64_t)x.op.disp;
	if (op == 0x0e8 || op == 0x0e9 || op == 0x0eb || (op >= 0x0e0 && op <= 0x0e3) || (op >= 0x070 && op <= 0x07f) ||
	    (op >= 0x180 && op <= 0x18f)) {
		return 1;
	}
	return IsRipRelative(rde) ? 2 : 0;
}

uint32_t kyty_cpu_interp_length(uint64_t ip) {
	struct XedDecodedInst x;
	if (DecodeAt(ip, &x) != 0) {
		return 0;
	}
	switch (Mopcode(x.op.rde)) {
		case 0x0f4:                                     // hlt (HLE stubs trap with it)
		case 0x0cc: case 0x0cd: case 0x0ce: case 0x0f1: // int3, int, into, int1
		case 0x09a: case 0x0ea: case 0x0ca: case 0x0cb: case 0x0cf: // far call, jmp, ret; iret
		case 0x105: case 0x107: case 0x134: case 0x135: // syscall, sysret, sysenter, sysexit
		case 0x10b: case 0x1b9: case 0x1ff:             // ud2, ud1, ud0
			return 0;
		default: return x.length;
	}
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
                     uint32_t* xmm, uint32_t* ymmh, uint32_t* fs_base, uint32_t* mxcsr) {
	// Translated code addresses the machine through its pointer plus these offsets; the TLB is
	// a fixed address in linear memory.
	*regs    = (uint32_t)offsetof(struct Machine, weg);
	*ip      = (uint32_t)offsetof(struct Machine, ip);
	*flags   = (uint32_t)offsetof(struct Machine, flags);
	*tlb     = (uint32_t)(uintptr_t)g_jit_tlb;
	*xmm     = (uint32_t)offsetof(struct Machine, xmm);
	*ymmh    = (uint32_t)offsetof(struct Machine, ymmh);
	*fs_base = (uint32_t)offsetof(struct Machine, fs.base);
	*mxcsr   = (uint32_t)offsetof(struct Machine, mxcsr);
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
	JitMemoryChanged(vaddr, size);
	return ReserveVirtual(g_cpu->system, (i64)vaddr, (i64)size, SetProtection(HostProt(prot)), -1,
	                      0, false, false) == (i64)vaddr
	           ? 0
	           : -1;
}

int kyty_cpu_unmap(uint64_t vaddr, uint64_t size) {
	JitMemoryChanged(vaddr, size);
	return FreeVirtual(g_cpu->system, (i64)vaddr, (i64)size) == 0 ? 0 : -1;
}

int kyty_cpu_protect(uint64_t vaddr, uint64_t size, int prot) {
	JitMemoryChanged(vaddr, size);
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
	g_stub_span   = stride * count;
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
		// A call into a system function lands on its stub: hand it to the caller right away,
		// instead of executing the stub's hlt and unwinding from the fault it raises.
		if (m->ip - g_stub_base < g_stub_span) {
			uint32_t index;
			if (IsStub(m->ip, &index)) {
				g_hle_index = index;
				m->canhalt  = false;
				if (executed != NULL) {
					*executed = count;
				}
				return KYTY_CPU_HLE_CALL;
			}
		}
		if (g_jit_enabled) {
			const uint64_t   ip = m->ip;
			struct JitEntry* e  = JitFind(ip);
			if (e == NULL) {
				e = JitTake(ip);
			}
			if (e->fn > 0) {
				const int32_t fn = e->fn;
				int           r  = ((JitFn)(uintptr_t)fn)(m, e->entry);
				g_jit_calls++;
				count            = count + (uint64_t)(r >> 1);
				g_jit_translated += (uint64_t)(r >> 1);
				if (g_jit_ind_exit.site != 0) {
					// An indirect jump or call left the region: remember where it went. Once
					// it keeps leaving, translate a new region around it with the targets it
					// went to, from where it continues (the call's return address, or the
					// jump's target), taking over this region's blocks there.
					const uint64_t      site = g_jit_ind_exit.site;
					struct JitIndirect* s    = RecordIndirect(site, m->ip);
					const uint64_t      from = g_jit_ind_exit.ret != 0 ? g_jit_ind_exit.ret : m->ip;
					g_jit_ind_exit.site      = 0;
					struct AddrMapSlot* built = NULL;
					if (++s->exits == KYTY_JIT_IND_RETRANSLATE &&
					    (built = AddrMapAdd(&g_jit_rebuilt, site)) != NULL && built->a < KYTY_JIT_IND_REBUILDS) {
						s->exits = 0;
						built->a++;
						const double t0 = emscripten_get_now();
						if (kyty_jit_retranslate(fn, from)) {
							g_jit_blocks++;
						}
						g_jit_compile_ms += emscripten_get_now() - t0;
					}
				}
				if (g_pause.hit) { // a spin-wait: another thread's turn
					g_pause.hit = 0;
					break;
				}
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
				const double  t0    = emscripten_get_now();
				int32_t       entry = 0;
				const int32_t fn    = kyty_jit_compile(ip, &entry);
				g_jit_compile_ms += emscripten_get_now() - t0;
				// Translating changes cache entries in place, so e is still ip's. The region's start
				// is its own: had another region an entry here, the index would have given it.
				e->fn    = fn > 0 ? fn : -1;
				e->entry = fn > 0 ? entry : 0;
				struct AddrMapSlot* x = AddrMapAdd(&g_jit_index, ip);
				if (x != NULL) {
					x->a = e->fn;
					x->b = e->entry;
				}
				if (fn > 0) {
					g_jit_blocks++;
					continue;
				}
			}
			e->interpreted++;
			g_jit_interpreted++;
		}
		const uint64_t at = m->ip;
		ExecuteInstruction(m);
		count = count + 1;
		const uint64_t rde = m->xedd->op.rde;
		if (Mopcode(rde) == 0x0FF && (ModrmReg(rde) == 2 || ModrmReg(rde) == 4)) {
			RecordIndirect(at, m->ip); // jmp/call r/m64: for the region that will hold it
		} else if (g_pause.yield && IsPause(rde)) {
			break; // a spin-wait: another thread's turn
		}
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
