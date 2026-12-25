// Instruction test for the KytyPS5 web proof of concept. It runs the instructions Blink lacked
// (web/blink_overrides/kyty_ops.c: MOVBE, BMI1, F16C, AES-NI, SHA, SSE4a, XSAVEC, CLZERO,
// MONITORX, MWAITX) on fixed and pseudo-random inputs and prints the results, one line per
// instruction form.
//
// Built for the guest (build_demo.sh) it prints through the web import table; built natively with
// -DNATIVE on a CPU that has these instructions, it writes the expected output,
// tests/cpu_ext_expected.txt. tests/cpu_ext_test.mjs compares the two.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

#ifdef NATIVE
#include <stdio.h>
#else
#include "hle_abi.h"
struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)
#endif

// --- Output ---

static char g_out[16384];
static int  g_len;

static void Put(const char* s) {
	while (*s && g_len < (int)sizeof(g_out) - 1) g_out[g_len++] = *s++;
	g_out[g_len] = 0;
}
static void PutHex(u64 v, int digits) {
	char b[17];
	for (int i = digits - 1; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
	b[digits] = 0;
	Put(b);
}
static void Flush(void) {
#ifdef NATIVE
	fputs(g_out, stdout);
#else
	IMPORTS->print(g_out);
#endif
	g_len    = 0;
	g_out[0] = 0;
}
static void Bytes(const char* name, const void* p, int n) {
	Put(name);
	Put(":");
	for (int i = 0; i < n; i++) {
		if (i % 8 == 0) Put(" ");
		PutHex(((const u8*)p)[i], 2);
	}
	Put("\n");
	Flush();
}

static u64 g_hash;
static void Hash(const void* p, int n) {
	for (int i = 0; i < n; i++) {
		g_hash ^= ((const u8*)p)[i];
		g_hash *= 0x100000001b3ull;
	}
}
static void HashStart(void) {
	g_hash = 0xcbf29ce484222325ull;
}
static void HashLine(const char* name) {
	Put(name);
	Put(": ");
	PutHex(g_hash, 16);
	Put("\n");
	Flush();
}

static u64 g_seed = 0x2545f4914f6cdd1dull;
static u64 Random(void) {
	g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
	return g_seed ^ (g_seed >> 29);
}

static void Copy(void* d, const void* s, int n) {
	for (int i = 0; i < n; i++) ((u8*)d)[i] = ((const u8*)s)[i];
}

// Flags the instructions define: CF, ZF, SF, OF.
#define FLAGS_DEFINED 0x8c1ull

// --- MOVBE ---

static void TestMovbe(void) {
	static u8 src[24];
	static u8 dst[24];
	u64       r[3] = {0xaaaaaaaaaaaaaaaaull, 0xaaaaaaaaaaaaaaaaull, 0};
	for (int i = 0; i < 24; i++) src[i] = (u8)(0x11 * (i + 1) + i);
	asm volatile("movbe %1, %w0" : "+r"(r[0]) : "m"(*(u16*)(src + 1)));
	asm volatile("movbe %1, %k0" : "+r"(r[1]) : "m"(*(u32*)(src + 3)));
	asm volatile("movbe %1, %0" : "=r"(r[2]) : "m"(*(u64*)(src + 9)));
	Bytes("movbe load", r, sizeof(r));
	u64 v = 0x0123456789abcdefull;
	asm volatile("movbe %w1, %0" : "=m"(*(u16*)(dst + 1)) : "r"(v));
	asm volatile("movbe %k1, %0" : "=m"(*(u32*)(dst + 5)) : "r"(v));
	asm volatile("movbe %1, %0" : "=m"(*(u64*)(dst + 13)) : "r"(v));
	Bytes("movbe store", dst, sizeof(dst));
}

// --- BMI1 ---

static const u64 kEdge[] = {
    0, 1, 2, 3, 0x80, 0xff, 0x100, 0x7fffffff, 0x80000000, 0xffffffff, 0x100000000ull,
    0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull, 0x5555555555555555ull,
    0xaaaaaaaaaaaaaaaaull, 0x8000000080000000ull, 0x00000000fffffffeull,
};
#define EDGES ((int)(sizeof(kEdge) / sizeof(kEdge[0])))

static u64 Value(int i) {
	return i < EDGES ? kEdge[i] : Random() >> (Random() & 63);
}

static void TestAndn(void) {
	u64 rr[2] = {0}, mm[2] = {0};
	HashStart();
	for (int i = 0; i < 40; i++) {
		for (int j = 0; j < 40; j++) {
			u64 a = Value(i), b = Value(j), r, f;
			asm volatile("andn %3, %2, %0\n\tpushfq\n\tpopq %1" : "=&r"(r), "=&r"(f) : "r"(a), "r"(b) : "cc");
			rr[0] = r, rr[1] = f & FLAGS_DEFINED;
			Hash(rr, 16);
			u32 r32;
			asm volatile("andnl %3, %k2, %k0\n\tpushfq\n\tpopq %1" : "=&r"(r32), "=&r"(f) : "r"(a), "m"(*(u32*)&b) : "cc");
			mm[0] = r32, mm[1] = f & FLAGS_DEFINED;
			Hash(mm, 16);
		}
	}
	HashLine("andn");
}

#define BLS(insn, name)                                                                            \
	static void Test_##insn(void) {                                                                \
		HashStart();                                                                               \
		for (int i = 0; i < 300; i++) {                                                            \
			u64 x = Value(i), out[4];                                                              \
			u32 x32 = (u32)x, r32;                                                                 \
			asm volatile(#insn "q %2, %0\n\tpushfq\n\tpopq %1" : "=&r"(out[0]), "=&r"(out[1]) : "r"(x) : "cc"); \
			asm volatile(#insn "l %2, %k0\n\tpushfq\n\tpopq %1" : "=&r"(r32), "=&r"(out[3]) : "m"(x32) : "cc"); \
			out[1] &= FLAGS_DEFINED, out[2] = r32, out[3] &= FLAGS_DEFINED;                         \
			Hash(out, sizeof(out));                                                                \
		}                                                                                          \
		HashLine(name);                                                                            \
	}
BLS(blsr, "blsr")
BLS(blsmsk, "blsmsk")
BLS(blsi, "blsi")

static void TestBextr(void) {
	static const u32 kStart[] = {0, 1, 7, 31, 32, 33, 63, 64, 100, 255};
	static const u32 kLen[]   = {0, 1, 8, 31, 32, 33, 63, 64, 65, 255};
	HashStart();
	for (int i = 0; i < 30; i++) {
		u64 x = Value(i);
		for (int s = 0; s < 10; s++) {
			for (int l = 0; l < 10; l++) {
				u64 ctl = kStart[s] | kLen[l] << 8 | 0xabcd0000ull, out[4];
				u32 r32;
				asm volatile("bextrq %3, %2, %0\n\tpushfq\n\tpopq %1" : "=&r"(out[0]), "=&r"(out[1]) : "r"(x), "r"(ctl) : "cc");
				asm volatile("bextrl %k3, %2, %k0\n\tpushfq\n\tpopq %1" : "=&r"(r32), "=&r"(out[3]) : "m"(*(u32*)&x), "r"(ctl) : "cc");
				out[1] &= 0x841, out[2] = r32, out[3] &= 0x841; // CF, ZF, OF
				Hash(out, sizeof(out));
			}
		}
	}
	HashLine("bextr");
}

// --- F16C ---

static void TestHalfToFloat(void) {
	static u16 in[8];
	static u32 out[8];
	static u8  wide[32];
	HashStart();
	for (u32 h = 0; h < 65536; h += 8) {
		for (int i = 0; i < 8; i++) in[i] = (u16)(h + i);
		asm volatile("vcvtph2ps %1, %%ymm1\n\tvmovdqu %%ymm1, %0" : "=m"(out) : "m"(in) : "xmm1");
		Hash(out, 32);
	}
	HashLine("vcvtph2ps ymm, m128 (every half)");
	HashStart();
	for (u32 h = 0; h < 65536; h += 4) {
		for (int i = 0; i < 4; i++) in[i] = (u16)(h * 7 + i * 13);
		asm volatile("vpcmpeqd %%ymm1, %%ymm1, %%ymm1\n\tmovq %1, %%xmm2\n\tvcvtph2ps %%xmm2, %%xmm1\n\tvmovdqu %%ymm1, %0"
		             : "=m"(wide) : "m"(in) : "xmm1", "xmm2");
		Hash(wide, 32);
	}
	HashLine("vcvtph2ps xmm, xmm");
	asm volatile("vzeroupper");
}

static u32 BitsOfHalf(u32 h) {
	// The float a half stands for, without F16C: for picking inputs next to halves.
	u32 sign = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff;
	if (e == 0) {
		if (m == 0) return sign;
		int n = 0;
		while (!(m & 0x400)) m <<= 1, n++;
		return sign | (u32)(113 - n) << 23 | (m & 0x3ff) << 13;
	}
	if (e == 31) return sign | 0x7f800000 | m << 13;
	return sign | (e + 112) << 23 | m << 13;
}

static void FloatToHalf(const char* name, int imm, u32 mxcsr) {
	static u32 in[8];
	static u16 out[8];
	static u32 csr, saved;
	csr = mxcsr;
	asm volatile("stmxcsr %0\n\tldmxcsr %1" : "=m"(saved) : "m"(csr));
	HashStart();
	int n = 0;
	// Floats next to each half's value: exact, the bits rounding looks at, and either side of
	// halfway; then every float bit pattern at a stride.
	static const u32 kNear[] = {0, 1, 0xfff, 0x1000, 0x1001, 0x1fff, 0x0800, 0x17ff};
	for (u32 h = 0; h < 0x7c00; h += 3) {
		for (int k = 0; k < 8; k++) {
			u32 f = BitsOfHalf(h) + kNear[k];
			in[n++] = (h & 1) ? f | 0x80000000u : f;
			if (n == 8) {
				switch (imm) {
#define CVT(i) case i: asm volatile("vmovdqu %1, %%ymm1\n\tvcvtps2ph $" #i ", %%ymm1, %0" : "=m"(out) : "m"(in) : "xmm1"); break;
					CVT(0) CVT(1) CVT(2) CVT(3) CVT(4)
				}
				Hash(out, 16);
				n = 0;
			}
		}
	}
	for (u64 bits = 0; bits < 0x100000000ull; bits += 0x10003 * 8) {
		for (int i = 0; i < 8; i++) in[i] = (u32)(bits + 0x10003ull * i);
		switch (imm) { CVT(0) CVT(1) CVT(2) CVT(3) CVT(4) }
		Hash(out, 16);
	}
	asm volatile("ldmxcsr %0\n\tvzeroupper" : : "m"(saved));
	HashLine(name);
}

static void TestFloatToHalfEdges(void) {
	static const u32 kIn[] = {
	    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001,
	    0xffbfffff, 0x7fffe000, 0x477fe000, 0x477fefff, 0x477ff000, 0x477fffff, 0x47800000, 0x7f7fffff,
	    0x38800000, 0x387fffff, 0x33800000, 0x33000000, 0x33000001, 0x32ffffff, 0x00000001, 0x80000001,
	    0x3c000001, 0x3c001000, 0x3c003000, 0x3c002fff, 0xc77ff000, 0xc7800000, 0x34000000, 0x337fffff,
	};
	static u16 out[8];
	static u8  wide[32];
	for (int imm = 0; imm < 4; imm++) {
		u16 all[32];
		for (int i = 0; i < 32; i += 8) {
			const u32* p = kIn + i;
			switch (imm) {
				case 0: asm volatile("vmovdqu %1, %%ymm1\n\tvcvtps2ph $0, %%ymm1, %0" : "=m"(out) : "m"(*(const u32(*)[8])p) : "xmm1"); break;
				case 1: asm volatile("vmovdqu %1, %%ymm1\n\tvcvtps2ph $1, %%ymm1, %0" : "=m"(out) : "m"(*(const u32(*)[8])p) : "xmm1"); break;
				case 2: asm volatile("vmovdqu %1, %%ymm1\n\tvcvtps2ph $2, %%ymm1, %0" : "=m"(out) : "m"(*(const u32(*)[8])p) : "xmm1"); break;
				case 3: asm volatile("vmovdqu %1, %%ymm1\n\tvcvtps2ph $3, %%ymm1, %0" : "=m"(out) : "m"(*(const u32(*)[8])p) : "xmm1"); break;
			}
			Copy(all + i, out, 16);
		}
		char name[] = "vcvtps2ph edges, rounding 0";
		name[sizeof(name) - 2] = (char)('0' + imm);
		Bytes(name, all, 64);
	}
	// The 128-bit register form zeroes the rest of the destination register.
	asm volatile("vpcmpeqd %%ymm2, %%ymm2, %%ymm2\n\tvmovdqu %1, %%xmm1\n\tvcvtps2ph $0, %%xmm1, %%xmm2\n\tvmovdqu %%ymm2, %0\n\tvzeroupper"
	             : "=m"(wide) : "m"(*(const u32(*)[4])kIn) : "xmm1", "xmm2");
	Bytes("vcvtps2ph xmm, xmm", wide, 32);
}

// --- AES ---

static void TestAes(void) {
	static u8 a[16], b[16], c[32], out[32];
	HashStart();
	for (int i = 0; i < 64; i++) {
		for (int k = 0; k < 16; k++) a[k] = (u8)Random(), b[k] = (u8)Random();
		for (int k = 0; k < 32; k++) c[k] = (u8)Random();
#define AES2(insn)                                                                                     \
	asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\t" insn " %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" \
	             : "=m"(*(u8(*)[16])out) : "m"(a), "m"(b) : "xmm1", "xmm2");                            \
	Hash(out, 16);                                                                                       \
	asm volatile("movdqu %1, %%xmm1\n\t" insn " %2, %%xmm1\n\tmovdqu %%xmm1, %0"                         \
	             : "=m"(*(u8(*)[16])out) : "m"(a), "m"(b) : "xmm1");                                     \
	Hash(out, 16);                                                                                       \
	asm volatile("vpcmpeqd %%ymm3, %%ymm3, %%ymm3\n\tvmovdqu %1, %%xmm1\n\tvmovdqu %2, %%xmm2\n\tv" insn \
	             " %%xmm2, %%xmm1, %%xmm3\n\tvmovdqu %%ymm3, %0"                                         \
	             : "=m"(out) : "m"(a), "m"(b) : "xmm1", "xmm2", "xmm3");                                 \
	Hash(out, 32);                                                                                       \
	asm volatile("vmovdqu %1, %%ymm1\n\tv" insn " %2, %%ymm1, %%ymm3\n\tvmovdqu %%ymm3, %0"              \
	             : "=m"(out) : "m"(c), "m"(c) : "xmm1", "xmm3");                                         \
	Hash(out, 32);
		AES2("aesenc")
		AES2("aesenclast")
		AES2("aesdec")
		AES2("aesdeclast")
		asm volatile("aesimc %1, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(*(u8(*)[16])out) : "m"(a) : "xmm1");
		Hash(out, 16);
		asm volatile("vpcmpeqd %%ymm3, %%ymm3, %%ymm3\n\tvaesimc %1, %%xmm3\n\tvmovdqu %%ymm3, %0" : "=m"(out) : "m"(b) : "xmm3");
		Hash(out, 32);
		asm volatile("aeskeygenassist $0x01, %1, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(*(u8(*)[16])out) : "m"(a) : "xmm1");
		Hash(out, 16);
		asm volatile("aeskeygenassist $0x1b, %1, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(*(u8(*)[16])out) : "m"(b) : "xmm1");
		Hash(out, 16);
		asm volatile("vmovdqu %1, %%xmm2\n\tvaeskeygenassist $0xff, %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(*(u8(*)[16])out) : "m"(a) : "xmm1", "xmm2");
		Hash(out, 16);
	}
	asm volatile("vzeroupper");
	HashLine("aes");
	// FIPS-197 appendix C.1: one AES-128 round with the cipher's first round key, by hand.
	static const u8 kState[16] = {0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
	                              0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0};
	static const u8 kKey[16]   = {0xd6, 0xaa, 0x74, 0xfd, 0xd2, 0xaf, 0x72, 0xfa,
	                              0xda, 0xa6, 0x78, 0xf1, 0xd6, 0xab, 0x76, 0xfe};
	asm volatile("movdqu %1, %%xmm1\n\taesenc %2, %%xmm1\n\tmovdqu %%xmm1, %0"
	             : "=m"(*(u8(*)[16])out) : "m"(kState), "m"(kKey) : "xmm1");
	Bytes("aesenc fips-197 round 1", out, 16);
}

// --- SHA ---

static void TestSha(void) {
	static u8 a[16], b[16], w[16], out[16];
	HashStart();
	for (int i = 0; i < 64; i++) {
		for (int k = 0; k < 16; k++) a[k] = (u8)Random(), b[k] = (u8)Random(), w[k] = (u8)Random();
#define SHA(insn)                                                                                        \
	asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\t" insn " %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" \
	             : "=m"(out) : "m"(a), "m"(b) : "xmm1", "xmm2");                                           \
	Hash(out, 16);
		SHA("sha1nexte") SHA("sha1msg1") SHA("sha1msg2") SHA("sha256msg1") SHA("sha256msg2")
		asm volatile("movdqu %1, %%xmm1\n\tsha1nexte %2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(out) : "m"(a), "m"(b) : "xmm1");
		Hash(out, 16);
		asm volatile("movdqu %1, %%xmm1\n\tsha1rnds4 $0, %2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(out) : "m"(a), "m"(b) : "xmm1");
		Hash(out, 16);
		asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\tsha1rnds4 $1, %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(out) : "m"(a), "m"(b) : "xmm1", "xmm2");
		Hash(out, 16);
		asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\tsha1rnds4 $2, %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(out) : "m"(a), "m"(b) : "xmm1", "xmm2");
		Hash(out, 16);
		asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\tsha1rnds4 $3, %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0" : "=m"(out) : "m"(a), "m"(b) : "xmm1", "xmm2");
		Hash(out, 16);
		asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\tmovdqu %3, %%xmm0\n\tsha256rnds2 %%xmm0, %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0"
		             : "=m"(out) : "m"(a), "m"(b), "m"(w) : "xmm0", "xmm1", "xmm2");
		Hash(out, 16);
	}
	HashLine("sha");
}

// --- SSE4a: EXTRQ, INSERTQ (AMD only; the native run computes the AMD-documented result) ---

static u64 FieldMask(int len) {
	return len >= 64 ? ~0ull : (1ull << len) - 1;
}
static u64 ModelExtrq(u64 v, int len, int idx) {
	len &= 63, idx &= 63;
	return (v >> idx) & FieldMask(len ? len : 64);
}
static u64 ModelInsertq(u64 d, u64 s, int len, int idx) {
	len &= 63, idx &= 63;
	const u64 mask = FieldMask(len ? len : 64) << idx;
	return (d & ~mask) | ((s << idx) & mask);
}

// Fields with len + idx <= 64 (the rest are undefined on the CPU).
static const int kFields[][2] = {{0, 0}, {8, 0}, {8, 8}, {16, 40}, {1, 63}, {63, 1}, {32, 32}, {5, 3}};

#ifdef NATIVE
#define EXTRQ_IMM(L, I, v) ModelExtrq(v, L, I)
#define INSERTQ_IMM(L, I, d, s) ModelInsertq(d, s, L, I)
#else
#define EXTRQ_IMM(L, I, v)                                                                         \
	({                                                                                             \
		u64 r_[2] = {v, 0};                                                                        \
		asm volatile("movdqu %0, %%xmm1\n\textrq $" #I ", $" #L ", %%xmm1\n\tmovdqu %%xmm1, %0" \
		             : "+m"(r_) : : "xmm1");                                                       \
		r_[0];                                                                                     \
	})
#define INSERTQ_IMM(L, I, d, s)                                                                    \
	({                                                                                             \
		u64 r_[2] = {d, 0}, s_[2] = {s, 0};                                                        \
		asm volatile("movdqu %0, %%xmm1\n\tmovdqu %1, %%xmm2\n\tinsertq $" #I ", $" #L          \
		             ", %%xmm2, %%xmm1\n\tmovdqu %%xmm1, %0"                                      \
		             : "+m"(r_) : "m"(s_) : "xmm1", "xmm2");                                       \
		r_[0];                                                                                     \
	})
#endif

static void TestSse4a(void) {
	HashStart();
	for (int k = 0; k < 64; k++) {
		const u64 a = Random(), b = Random();
		u64 r[8] = {EXTRQ_IMM(0, 0, a),  EXTRQ_IMM(8, 0, a),  EXTRQ_IMM(8, 8, a),  EXTRQ_IMM(16, 40, a),
		            EXTRQ_IMM(1, 63, a), EXTRQ_IMM(63, 1, a), EXTRQ_IMM(32, 32, a), EXTRQ_IMM(5, 3, a)};
		Hash(r, sizeof(r));
		u64 q[8] = {INSERTQ_IMM(0, 0, a, b),  INSERTQ_IMM(8, 0, a, b),  INSERTQ_IMM(8, 8, a, b),
		            INSERTQ_IMM(16, 40, a, b), INSERTQ_IMM(1, 63, a, b), INSERTQ_IMM(63, 1, a, b),
		            INSERTQ_IMM(32, 32, a, b), INSERTQ_IMM(5, 3, a, b)};
		Hash(q, sizeof(q));
	}
	HashLine("extrq insertq (immediate)");
	HashStart();
	for (int k = 0; k < 64; k++) {
		const u64 a = Random(), b = Random();
		for (int f = 0; f < 8; f++) {
			const int len = kFields[f][0], idx = kFields[f][1];
			u64 out[2];
#ifdef NATIVE
			out[0] = ModelExtrq(a, len, idx);
			out[1] = ModelInsertq(a, b, len, idx);
#else
			u64 x[2] = {a, 0}, ctl[2] = {(u64)len | (u64)idx << 8, 0}, src[2] = {b, (u64)len | (u64)idx << 8};
			asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\textrq %%xmm2, %%xmm1\n\tmovq %%xmm1, %0"
			             : "=m"(out[0]) : "m"(x), "m"(ctl) : "xmm1", "xmm2");
			asm volatile("movdqu %1, %%xmm1\n\tmovdqu %2, %%xmm2\n\tinsertq %%xmm2, %%xmm1\n\tmovq %%xmm1, %0"
			             : "=m"(out[1]) : "m"(x), "m"(src) : "xmm1", "xmm2");
#endif
			Hash(out, sizeof(out));
		}
	}
	HashLine("extrq insertq (register)");
}

// --- XSAVEC, then XRSTOR from its compacted area ---

#define YMM_ALL(op, base)                                                                          \
	op "0+" base ", %%ymm0\n\t" op "32+" base ", %%ymm1\n\t" op "64+" base ", %%ymm2\n\t" op "96+" base \
	   ", %%ymm3\n\t" op "128+" base ", %%ymm4\n\t" op "160+" base ", %%ymm5\n\t" op "192+" base         \
	   ", %%ymm6\n\t" op "224+" base ", %%ymm7\n\t" op "256+" base ", %%ymm8\n\t" op "288+" base         \
	   ", %%ymm9\n\t" op "320+" base ", %%ymm10\n\t" op "352+" base ", %%ymm11\n\t" op "384+" base       \
	   ", %%ymm12\n\t" op "416+" base ", %%ymm13\n\t" op "448+" base ", %%ymm14\n\t" op "480+" base     \
	   ", %%ymm15\n\t"
#define YMM_STORE(base)                                                                            \
	"vmovdqu %%ymm0, 0+" base "\n\tvmovdqu %%ymm1, 32+" base "\n\tvmovdqu %%ymm2, 64+" base             \
	"\n\tvmovdqu %%ymm3, 96+" base "\n\tvmovdqu %%ymm4, 128+" base "\n\tvmovdqu %%ymm5, 160+" base       \
	"\n\tvmovdqu %%ymm6, 192+" base "\n\tvmovdqu %%ymm7, 224+" base "\n\tvmovdqu %%ymm8, 256+" base     \
	"\n\tvmovdqu %%ymm9, 288+" base "\n\tvmovdqu %%ymm10, 320+" base "\n\tvmovdqu %%ymm11, 352+" base   \
	"\n\tvmovdqu %%ymm12, 384+" base "\n\tvmovdqu %%ymm13, 416+" base "\n\tvmovdqu %%ymm14, 448+" base \
	"\n\tvmovdqu %%ymm15, 480+" base "\n\t"

static void TestXsavec(void) {
	static u8 area[1024] __attribute__((aligned(64)));
	static u8 pattern[512], out[512];
	for (int i = 0; i < 512; i++) pattern[i] = (u8)(Random() >> 24);
	for (int i = 0; i < 1024; i++) area[i] = 0;
	asm volatile(YMM_ALL("vmovdqu ", "%2")
	             "mov $7, %%eax\n\txor %%edx, %%edx\n\txsavec %0\n\t"
	             "vpcmpeqd %%ymm0, %%ymm0, %%ymm0\n\tvpxor %%ymm1, %%ymm1, %%ymm1\n\tvmovdqa %%ymm0, %%ymm9\n\t"
	             "vmovdqa %%ymm0, %%ymm15\n\t"
	             "mov $7, %%eax\n\txor %%edx, %%edx\n\txrstor %0\n\t" YMM_STORE("%1")
	             : "+m"(area), "=m"(out)
	             : "m"(pattern)
	             : "rax", "rdx", "memory", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
	               "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
	int same = 1;
	for (int i = 0; i < 512; i++) same &= out[i] == pattern[i];
	u64 comp = 0;
	Copy(&comp, area + 520, 8);
	Put(same ? "xsavec xrstor: registers restored" : "xsavec xrstor: registers differ");
	Put(", xcomp_bv ");
	PutHex(comp, 16);
	Put("\n");
	Flush();
}

// --- AMD only: CLZERO, MONITORX, MWAITX (the native run can't execute them) ---

static void TestAmd(void) {
#ifdef NATIVE
	Put("clzero monitorx mwaitx: ok\n");
	Flush();
#else
	static u8 buf[256] __attribute__((aligned(64)));
	for (int i = 0; i < 256; i++) buf[i] = 0xaa;
	void* p = buf + 64 + 17;
	asm volatile("clzero" : : "a"(p) : "memory");
	int ok = 1;
	for (int i = 0; i < 256; i++) ok &= buf[i] == ((i >= 64 && i < 128) ? 0 : 0xaa);
	asm volatile("monitorx" : : "a"(buf), "c"(0), "d"(0));
	asm volatile("mwaitx" : : "a"(0), "b"(0), "c"(0));
	Put(ok ? "clzero monitorx mwaitx: ok\n" : "clzero monitorx mwaitx: wrong bytes\n");
	Flush();
#endif
}

// --- Instructions games run hot, in loops long enough for the translator to take them over ---

// movbe of every width, as loads and stores.
static void TestMovbeLoop(void) {
	static u8 m[32];
	g_seed = 0x2545f4914f6cdd1dull + 0; // the same inputs however many tests ran before
	HashStart();
	for (int i = 0; i < 64; i++) {
		const u64 v = Random();
		u64       r[4] = {Random(), Random(), 0, 0};
		Copy(m, &v, 8);
		asm volatile("movbe %1, %w0" : "+r"(r[0]) : "m"(*(u16*)(m + 1)));
		asm volatile("movbe %1, %k0" : "+r"(r[1]) : "m"(*(u32*)(m + 2)));
		asm volatile("movbe %1, %0" : "=r"(r[2]) : "m"(*(u64*)m));
		asm volatile("movbe %w1, %0" : "=m"(*(u16*)(m + 9)) : "r"(v));
		asm volatile("movbe %k1, %0" : "=m"(*(u32*)(m + 12)) : "r"(v));
		asm volatile("movbe %1, %0" : "=m"(*(u64*)(m + 17)) : "r"(v));
		Hash(r, sizeof(r));
		Hash(m, sizeof(m));
	}
	HashLine("movbe in a loop");
}

// movzx and movsx from ah, ch, dh and bh.
static void TestHighBytes(void) {
	g_seed = 0x2545f4914f6cdd1dull + 1; // the same inputs however many tests ran before
	HashStart();
	for (int i = 0; i < 64; i++) {
		const u64 a = Value(i), c = Random(), d = Value(i + 3), b = Random();
		u64       r[6] = {Random(), Random(), Random(), Random(), Random(), Random()};
		asm volatile("movzbl %%ch, %%eax" : "=a"(r[0]) : "c"(c));
		asm volatile("movzbl %%ah, %%ecx" : "=c"(r[1]) : "a"(a));
		asm volatile("movsbl %%dh, %%esi" : "=S"(r[2]) : "d"(d));
		asm volatile("movsbl %%bh, %%edi" : "=D"(r[3]) : "b"(b));
		asm volatile("movzbw %%bh, %%si" : "+S"(r[4]) : "b"(d));
		asm volatile("movsbw %%ah, %%di" : "+D"(r[5]) : "a"(b));
		Hash(r, sizeof(r));
	}
	HashLine("movzx movsx from ah ch dh bh");
}

// cmpxchg16b that matches and that doesn't, from flags with and without ZF: ZF alone changes.
static void TestCmpxchg16b(void) {
	static u64 m[2] __attribute__((aligned(16)));
	g_seed = 0x2545f4914f6cdd1dull + 2; // the same inputs however many tests ran before
	HashStart();
	for (int i = 0; i < 64; i++) {
		const int match = (i % 3) != 0;
		m[0]            = Random();
		m[1]            = Random();
		u64 lo = match ? m[0] : m[0] ^ ((u64)1 << (i & 63)), hi = m[1];
		if (i % 5 == 0) hi ^= 0x100;
		const u64 nlo = Random(), nhi = Random();
		const u64 init = (i & 1) != 0 ? 0x895 : 0x840; // CF PF AF SF OF, or ZF OF
		u64       fl   = 0;
		asm volatile("pushq %[init]\n\tpopfq\n\tlock cmpxchg16b %[m]\n\tpushfq\n\tpopq %[f]"
		             : [m] "+m"(*(u64(*)[2])m), "+a"(lo), "+d"(hi), [f] "=&r"(fl)
		             : [init] "r"(init), "b"(nlo), "c"(nhi)
		             : "cc");
		const u64 out[5] = {m[0], m[1], lo, hi, fl & 0x8d5};
		Hash(out, sizeof(out));
	}
	HashLine("cmpxchg16b");
}

// vtestps and vtestpd on xmm and ymm registers and memory: ZF and CF from the sign bits, the
// other arithmetic flags cleared.
static void TestVtest(void) {
	static u32 a[8] __attribute__((aligned(32))), b[8] __attribute__((aligned(32)));
	g_seed = 0x2545f4914f6cdd1dull + 3; // the same inputs however many tests ran before
	HashStart();
	for (int i = 0; i < 64; i++) {
		for (int k = 0; k < 8; k++) {
			const u64 r = Random();
			// Sign bits that often agree or don't, over random lower bits.
			a[k] = (u32)r & 0x7fffffffu;
			b[k] = (u32)(r >> 32) & 0x7fffffffu;
			if ((r >> (k + 3)) & (i & 1 ? 1 : 3)) a[k] |= 0x80000000u;
			if ((r >> (k + 13)) & (i & 2 ? 1 : 3)) b[k] |= 0x80000000u;
		}
		u64 fl[6];
		asm volatile("vmovdqu %[a], %%ymm0\n\tvmovdqu %[b], %%ymm1\n\t"
		             "vtestps %%xmm1, %%xmm0\n\tpushfq\n\tpopq %[f0]\n\t"
		             "vtestps %%ymm1, %%ymm0\n\tpushfq\n\tpopq %[f1]\n\t"
		             "vtestpd %%xmm1, %%xmm0\n\tpushfq\n\tpopq %[f2]\n\t"
		             "vtestpd %%ymm1, %%ymm0\n\tpushfq\n\tpopq %[f3]\n\t"
		             "vtestps %[b], %%ymm0\n\tpushfq\n\tpopq %[f4]\n\t"
		             "vtestps %%xmm0, %%xmm0\n\tpushfq\n\tpopq %[f5]\n\tvzeroupper"
		             : [f0] "=&r"(fl[0]), [f1] "=&r"(fl[1]), [f2] "=&r"(fl[2]), [f3] "=&r"(fl[3]), [f4] "=&r"(fl[4]),
		               [f5] "=&r"(fl[5])
		             : [a] "m"(*(u32(*)[8])a), [b] "m"(*(u32(*)[8])b)
		             : "xmm0", "xmm1", "cc");
		for (int k = 0; k < 6; k++) fl[k] &= 0x8d5;
		Hash(fl, sizeof(fl));
	}
	HashLine("vtestps vtestpd");
}

// movntdqa and vmovntdqa (xmm, which clears the upper half of the ymm, and ymm).
static void TestMovntdqa(void) {
	static u8 m[32] __attribute__((aligned(32)));
	static u8 out[96];
	g_seed = 0x2545f4914f6cdd1dull + 4; // the same inputs however many tests ran before
	HashStart();
	for (int i = 0; i < 64; i++) {
		for (int k = 0; k < 32; k++) m[k] = (u8)Random();
		asm volatile("vpcmpeqd %%ymm3, %%ymm3, %%ymm3\n\tvmovntdqa %[m], %%xmm3\n\tvmovdqu %%ymm3, %[o]"
		             : [o] "=m"(*(u8(*)[32])out) : [m] "m"(*(u8(*)[16])m) : "xmm3");
		asm volatile("vmovntdqa %[m], %%ymm4\n\tvmovdqu %%ymm4, %[o]\n\tvzeroupper"
		             : [o] "=m"(*(u8(*)[32])(out + 32)) : [m] "m"(*(u8(*)[32])m) : "xmm4");
		asm volatile("movntdqa %[m], %%xmm5\n\tmovdqu %%xmm5, %[o]"
		             : [o] "=m"(*(u8(*)[16])(out + 64)) : [m] "m"(*(u8(*)[16])(m + 16)) : "xmm5");
		Hash(out, 80);
	}
	HashLine("movntdqa vmovntdqa");
}

static void RunAll(void) {
	TestMovbe();
	TestAndn();
	Test_blsr();
	Test_blsmsk();
	Test_blsi();
	TestBextr();
	TestHalfToFloat();
	FloatToHalf("vcvtps2ph rounding 0 (nearest)", 0, 0x1f80);
	FloatToHalf("vcvtps2ph rounding 1 (down)", 1, 0x1f80);
	FloatToHalf("vcvtps2ph rounding 2 (up)", 2, 0x1f80);
	FloatToHalf("vcvtps2ph rounding 3 (toward zero)", 3, 0x1f80);
	FloatToHalf("vcvtps2ph rounding from mxcsr (up)", 4, 0x1f80 | 0x4000);
	FloatToHalf("vcvtps2ph rounding from mxcsr (toward zero)", 4, 0x1f80 | 0x6000);
	TestFloatToHalfEdges();
	TestAes();
	TestSha();
	TestSse4a();
	TestXsavec();
	TestAmd();
	TestMovbeLoop();
	TestHighBytes();
	TestCmpxchg16b();
	TestVtest();
	TestMovntdqa();
	Put("done\n");
	Flush();
}

#ifdef NATIVE
int main(void) {
	RunAll();
	return 0;
}
#else
void _start(void) {
	RunAll();
	IMPORTS->exit(0);
	for (;;) {
	}
}
#endif
