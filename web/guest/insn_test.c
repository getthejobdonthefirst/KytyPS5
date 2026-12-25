// Runs every case make_insn_test.py writes and prints a hash of what it left in the registers, the
// flags and memory. The same program built for Linux (build_insn_test.sh) runs on a real CPU, and
// tests/insn_test.mjs compares the two, with the interpreter and with the translator.
//
// Each case runs ROUNDS times with other values: enough that the translator, which leaves code to
// the interpreter for its first 32 visits, runs most of them. In every fourth round the memory
// operand lies across a page boundary.

typedef unsigned char      u8;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          s64;

#ifdef NATIVE
#include <stdio.h>
#include <stdlib.h>
static void Print(const char* s) { fputs(s, stdout); }
#else
#include "hle_abi.h"
struct Imports {
	void (*print)(const char*);
	void* present;
	void* get_time;
	void* buttons;
	void (*exit)(int);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)
static void Print(const char* s) { IMPORTS->print(s); }
#endif

#define ROUNDS 80

// How a case wants each register filled: the constants of make_insn_test.py.
enum Fill { RND, ADDR, INDEX, SINDEX, COUNT, SHIFT, ADDR32, BITOFF, ZERO, ALIGNED, DIVISOR };

struct Case {
	u32            code;  // offset from case_code
	unsigned short mask;  // the flags that the CPU defines
	u8             div;   // for div and idiv: the operand width, with bit 7 set for idiv
	u8             fp;    // 1: f32 results, 2: f64 results (NaNs are all equal)
	u64            fills; // 4 bits of enum Fill for each register
	int            disp;  // the displacement of the memory operand
	int            pad;
};
extern const struct Case case_table[];
extern const u8          case_code[], case_code_end[];
extern const u32         case_count;

struct State {
	u64 gpr[16]; // [4], rsp: how far the case moved it
	u64 flags, pad;
	u64 ymm[16][4];
};
struct State case_in __attribute__((aligned(32))), case_out __attribute__((aligned(32)));
u64          case_flags, case_target, case_rsp;

// Two pages at 0x700000 (insn_test.ld): the cases use it as an absolute address too.
extern u8 scratch[8192];
__asm__(".section .scratch,\"aw\",@nobits\n.globl scratch\n.p2align 5\nscratch: .zero 8192\n.text\n");

// Loads case_in, calls case_target and stores case_out.
void RunCase(void);
#define LOAD_GPR(i, reg)  "mov case_in+8*" #i "(%rip), %" #reg "\n"
#define STORE_GPR(i, reg) "mov %" #reg ", case_out+8*" #i "(%rip)\n"
#define LOAD_YMM(i)       "vmovdqu case_in+144+32*" #i "(%rip), %ymm" #i "\n"
#define STORE_YMM(i)      "vmovdqu %ymm" #i ", case_out+144+32*" #i "(%rip)\n"
#define ALL_GPRS(F)                                                                                    \
	F(0, rax) F(1, rcx) F(2, rdx) F(3, rbx) F(5, rbp) F(6, rsi) F(7, rdi) F(8, r8) F(9, r9) F(10, r10) \
	F(11, r11) F(12, r12) F(13, r13) F(14, r14) F(15, r15)
#define ALL_YMMS(F) \
	F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
__asm__(".globl RunCase\nRunCase:\n"
        "push %rbx\npush %rbp\npush %r12\npush %r13\npush %r14\npush %r15\nmov %rsp, case_rsp(%rip)\n"
        ALL_YMMS(LOAD_YMM)
        "pushq case_in+128(%rip)\npopfq\n"
        ALL_GPRS(LOAD_GPR)
        "call *case_target(%rip)\n"
        ALL_GPRS(STORE_GPR)
        "cld\nmov %rsp, %rax\nsub case_rsp(%rip), %rax\nmov %rax, case_out+32(%rip)\n"
        ALL_YMMS(STORE_YMM)
        "mov case_rsp(%rip), %rsp\npop %r15\npop %r14\npop %r13\npop %r12\npop %rbp\npop %rbx\nret\n");

static u64 g_seed;
static u64 Random(void) {
	g_seed ^= g_seed << 13;
	g_seed ^= g_seed >> 7;
	g_seed ^= g_seed << 17;
	return g_seed * 0x2545f4914f6cdd1dull;
}

// Values at the edges of the operand widths, small ones of both signs, and any others.
static u64 Interesting(void) {
	static const u64 k[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x10000,
	                        0x7fffffff, 0x80000000, 0xffffffff, 0x100000000ull, 0x7fffffffffffffffull,
	                        0x8000000000000000ull, 0xffffffffffffffffull, 0xfffffffffffffffeull,
	                        0xffffffff80000000ull, 0x8080808080808080ull, 0x7f7f7f7f7f7f7f7full};
	const u64        r   = Random();
	const u64        v   = k[(r >> 8) % (sizeof(k) / 8)];
	switch (r & 7) {
		case 0:
		case 1:
		case 2: return v;
		case 3: return Random() >> ((r >> 8) & 63);
		case 4: return (u64)((s64)Random() >> ((r >> 8) & 63));
		case 5: return (Random() & 0xffffffff00000000ull) | (u32)v;
		default: return Random();
	}
}

static char g_line[512];
static int  g_length;
static void Put(const char* s) {
	while (*s && g_length < 500) {
		g_line[g_length++] = *s++;
	}
	g_line[g_length] = 0;
}
static void PutHex(u64 v, int digits) {
	char b[17];
	for (int i = digits - 1; i >= 0; i--, v >>= 4) {
		b[i] = "0123456789abcdef"[v & 15];
	}
	b[digits] = 0;
	Put(b);
}
static void Flush(void) {
	Print(g_line);
	g_length  = 0;
	g_line[0] = 0;
}

static u64  g_hash;
static void Hash(const void* p, int size) {
	const u64* q = p;
	for (int i = 0; i < size / 8; i++) {
		g_hash ^= q[i];
		g_hash *= 0x9fb21c651e98df25ull;
		g_hash ^= g_hash >> 32;
	}
}

// The parts of scratch that cases can reach: its first bytes and around both addresses below.
#define NEAR_SIZE  64
#define FAR_OFFSET 1024
#define FAR_SIZE   4096

static u64 Ones(int width) { return width == 64 ? ~0ull : (1ull << width) - 1; }
static s64 SignExtend(u64 v, int width) { return (s64)(v << (64 - width)) >> (64 - width); }
static void SetPart(u64* r, int width, u64 v) { *r = (*r & ~Ones(width)) | (v & Ones(width)); }

// A dividend whose quotient fits: the high half is below the divisor (half of its magnitude when
// signed).
static void SetDividend(const struct Case* c, int divisor) {
	const int width = c->div & 127, is_signed = c->div >> 7;
	u64       d = case_in.gpr[divisor] & Ones(width);
	if (d == 0) {
		d = 1 + (Random() & 7);
		SetPart(&case_in.gpr[divisor], width, d);
	}
	u64 hi, lo = Interesting() & Ones(width);
	if (!is_signed) {
		hi = Random() % d;
	} else {
		const s64 sd        = SignExtend(d, width);
		const u64 magnitude = sd < 0 ? 0 - (u64)sd : (u64)sd;
		if (magnitude < 8 || (Random() & 1)) {
			hi = SignExtend(lo, width) < 0 ? ~0ull : 0;
		} else {
			hi = Random() % (magnitude / 2 - 1);
			if (Random() & 1) {
				hi = ~hi;
			}
		}
		if (sd == -1 && lo == 1ull << (width - 1)) {
			lo = 5, hi = 0;
		}
	}
	if (width == 8) {
		SetPart(&case_in.gpr[0], 16, (hi << 8 & 0xff00) | lo);
	} else {
		SetPart(&case_in.gpr[0], width, lo);
		SetPart(&case_in.gpr[2], width, hi);
	}
}

static void Prepare(const struct Case* c, int crossing) {
	const u64 base  = (u64)scratch + (crossing ? 4096 - 40 - c->disp : 2048);
	u64*      words = (u64*)(scratch + FAR_OFFSET);
	for (int i = 0; i < NEAR_SIZE / 8; i++) {
		((u64*)scratch)[i] = Random();
	}
	for (int i = 0; i < FAR_SIZE / 8; i++) {
		words[i] = Random();
	}
	for (int i = 0; i < 80; i++) {
		words[Random() % (FAR_SIZE / 8)] = Interesting();
	}
	int divisor = -1;
	for (int i = 0; i < 16; i++) {
		u64 v = Interesting();
		switch ((c->fills >> (4 * i)) & 15) {
			case ADDR: v = base + (Random() & 63); break;
			case ALIGNED: v = (u64)scratch + 2048 + (Random() & 3) * 32; break;
			case ADDR32: v = (base + (Random() & 63)) | (Random() << 32); break;
			case INDEX: v = Random() & 15; break;
			case SINDEX: v = (Random() & 31) - 16; break;
			case COUNT: v = Random() % 21; break;
			case SHIFT: v = (Interesting() & ~255ull) | (Random() & 255); break;
			case BITOFF: v = (Random() & 4095) - 2048; break;
			case ZERO: v = 0; break;
			case DIVISOR: divisor = i; break;
			default: break;
		}
		case_in.gpr[i] = v;
	}
	case_in.flags = 0x202 | (Random() & 0x8d5);
	for (int i = 0; i < 16 * 4; i++) {
		u64 v = Random();
		switch (Random() & 3) {
			case 1: v = (v & 0x807fffff807fffffull) | 0x3f0000003f000000ull; break; // floats around 1
			case 2: v = (v & 0x800fffffffffffffull) | 0x3fe0000000000000ull; break; // a double around 1
			default: break;
		}
		case_in.ymm[i / 4][i % 4] = v;
	}
	if (divisor >= 0) {
		SetDividend(c, divisor);
	}
}

// NaNs carry a sign and a payload that a translation to WebAssembly can't keep.
static void MergeNans(struct State* s, int kind) {
	if (kind == 1) {
		u32* p = (u32*)s->ymm;
		for (int i = 0; i < 128; i++) {
			if ((p[i] & 0x7fffffff) > 0x7f800000) {
				p[i] = 0x7fc00000;
			}
		}
	} else if (kind == 2) {
		u64* p = (u64*)s->ymm;
		for (int i = 0; i < 64; i++) {
			if ((p[i] & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
				p[i] = 0x7ff8000000000000ull;
			}
		}
	}
}

// Set to a case's number (writeGuest, or an argument natively) to print each round of it.
volatile int g_only = -1;

static void Dump(const char* what, const struct State* s) {
	Put(what);
	for (int i = 0; i < 16; i++) {
		Put(" ");
		PutHex(s->gpr[i], 16);
	}
	Put(" ");
	PutHex(s->flags, 4);
	Put("\n");
	Flush();
}

static void RunAll(void) {
	Put("code ");
	PutHex((u64)case_code, 8);
	Put(" ");
	PutHex((u64)case_code_end, 8);
	Put(" only ");
	PutHex((u64)&g_only, 8);
	Put("\n");
	Flush();
	for (u32 i = 0; i < case_count; i++) {
		const struct Case* c = &case_table[i];
		if (g_only >= 0 && i != (u32)g_only) {
			continue;
		}
		g_hash      = 1;
		g_seed      = (i + 1) * 0x9e3779b97f4a7c15ull;
		case_target = (u64)case_code + c->code;
		for (int round = 0; round < ROUNDS; round++) {
			Prepare(c, (round & 3) == 3);
			RunCase();
			case_out.flags = case_flags & c->mask;
			case_out.pad   = 0;
			MergeNans(&case_out, c->fp);
			if (g_only >= 0) {
				Dump("in ", &case_in);
				Dump("out", &case_out);
				g_hash = 1;
				Hash(case_out.ymm, sizeof(case_out.ymm));
				Put("vectors ");
				PutHex(g_hash, 16);
				g_hash = 1;
			}
			Hash(&case_out, sizeof(case_out));
			Hash(scratch, NEAR_SIZE);
			Hash(scratch + FAR_OFFSET, FAR_SIZE);
			if (g_only >= 0) {
				Put(" with memory ");
				PutHex(g_hash, 16);
				Put("\n");
				Flush();
			}
		}
		PutHex(g_hash, 16);
		Put("\n");
		Flush();
	}
}

#ifdef NATIVE
int main(int argc, char** argv) {
	if (argc > 1) {
		g_only = atoi(argv[1]);
	}
	RunAll();
	return 0;
}
#else
void _start(void) {
	// Touch the second page first: the two then aren't neighbours in the emulator's own memory.
	((volatile u8*)scratch)[4096] = 1;
	((volatile u8*)scratch)[0]    = 1;
	RunAll();
	IMPORTS->exit(0);
	for (;;) {
	}
}
#endif
