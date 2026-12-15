// Translator benchmark for the KytyPS5 web proof of concept: kernels typical of game code, built
// the way PS5 code is (clang -O2 -march=znver2), so the compiler uses VEX (AVX) encodings for all
// vector and float code, BMI instructions, and lock-prefixed atomics. Each kernel prints a line
// "name checksum time_us". tests/jit_bench.mjs runs it with the translator and with the
// interpreter alone, checks that the checksums agree, and reports the speed and which
// instructions the translator left to the interpreter.
#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef int                i32;
typedef long long          i64;

#ifdef NATIVE
// For the expected checksums on a real CPU with the same extensions:
//   clang -O2 -march=znver2 -DNATIVE web/guest/jit_bench.c -o /tmp/jit_bench && /tmp/jit_bench
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static void Print(const char* s) { fputs(s, stdout); }
static u64  TimeUs(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (u64)t.tv_sec * 1000000 + (u64)t.tv_nsec / 1000;
}
static void Exit(int code) { exit(code); }
#define _start main
#else
static void** Imports(void) { return (void**)KYTY_WEB_IMPORT_TABLE_ADDR; }
static void   Print(const char* s) { ((void (*)(const char*))Imports()[KYTY_WEB_HLE_PRINT])(s); }
static u64    TimeUs(void) { return ((u64(*)(void))Imports()[KYTY_WEB_HLE_GET_TIME_US])(); }
static void   Exit(int code) { ((void (*)(int))Imports()[KYTY_WEB_HLE_EXIT])(code); }
#endif

// The compiler may call these for struct copies.
void* memcpy(void* dst, const void* src, u64 n) {
	typedef u8 V __attribute__((vector_size(32), aligned(1)));
	u8*       d = dst;
	const u8* s = src;
	for (; n >= 32; n -= 32, d += 32, s += 32) *(V*)d = *(const V*)s;
	while (n--) *d++ = *s++;
	return dst;
}
void* memset(void* dst, int c, u64 n) {
	typedef u8 V __attribute__((vector_size(32), aligned(1)));
	u8* d = dst;
	V   v = (V){} + (u8)c;
	for (; n >= 32; n -= 32, d += 32) *(V*)d = v;
	while (n--) *d++ = (u8)c;
	return dst;
}

static char* Hex(char* p, u64 v) {
	for (int i = 15; i >= 0; i--) *p++ = "0123456789abcdef"[(v >> (i * 4)) & 15];
	return p;
}
static char* Dec(char* p, u64 v) {
	char t[24];
	int  n = 0;
	do t[n++] = (char)('0' + v % 10); while ((v /= 10) != 0);
	while (n) *p++ = t[--n];
	return p;
}
static void Report(const char* name, u64 sum, u64 t0) {
	char  line[96];
	char* p = line;
	while (*name) *p++ = *name++;
	*p++ = ' ';
	p    = Hex(p, sum);
	*p++ = ' ';
	p    = Dec(p, TimeUs() - t0);
	*p++ = '\n';
	*p   = 0;
	Print(line);
}

static u32 g_seed = 12345;
static u32 Rand(void) {
	g_seed = g_seed * 1664525u + 1013904223u;
	return g_seed >> 8;
}

static u8 g_text[1 << 17];
static u8 g_packed[(1 << 17) + (1 << 12)];
static u8 g_unpacked[1 << 17];

// Words from a small vocabulary, like the text and JSON in game data.
static void MakeText(void) {
	static const char* words[] = {"player", "goal", "puck", "team", "{\"id\":", "score", "\"name\":",
	                              "period", "skate", "arena", "0.25", "true", "false", ",\n", "  "};
	u64 n = 0;
	while (n < sizeof(g_text)) {
		const char* w = words[Rand() % (sizeof(words) / sizeof(words[0]))];
		while (*w && n < sizeof(g_text)) g_text[n++] = (u8)*w++;
		if (n < sizeof(g_text)) g_text[n++] = ' ';
	}
}

// A small LZ77 codec in the style of LZ4: tokens of literal length and match length, 16-bit
// offsets, a hash table of recent positions.
static u64 LzCompress(const u8* in, u64 n, u8* out) {
	static u32 table[1 << 13];
	memset(table, 0, sizeof(table));
	u64 ip = 0, op = 0, anchor = 0;
	while (ip + 8 < n) {
		u32 seq = (u32)in[ip] | (u32)in[ip + 1] << 8 | (u32)in[ip + 2] << 16 | (u32)in[ip + 3] << 24;
		u32 h   = (seq * 2654435761u) >> 19;
		u64 ref = table[h];
		table[h] = (u32)ip;
		if (ref == 0 || ip - ref > 65535 || in[ref] != in[ip] || in[ref + 1] != in[ip + 1] ||
		    in[ref + 2] != in[ip + 2] || in[ref + 3] != in[ip + 3]) {
			ip++;
			continue;
		}
		u64 len = 4;
		while (ip + len < n && in[ref + len] == in[ip + len] && len < 255 + 15) len++;
		u64 lit = ip - anchor;
		u8* token = &out[op++];
		*token    = (u8)((lit < 15 ? lit : 15) << 4);
		if (lit >= 15) {
			u64 r = lit - 15;
			for (; r >= 255; r -= 255) out[op++] = 255;
			out[op++] = (u8)r;
		}
		for (u64 i = 0; i < lit; i++) out[op++] = in[anchor + i];
		u64 off   = ip - ref;
		out[op++] = (u8)off;
		out[op++] = (u8)(off >> 8);
		u64 ml    = len - 4;
		*token |= (u8)(ml < 15 ? ml : 15);
		if (ml >= 15) out[op++] = (u8)(ml - 15);
		ip += len;
		anchor = ip;
	}
	u64 lit   = n - anchor;
	out[op++] = (u8)((lit < 15 ? lit : 15) << 4);
	if (lit >= 15) {
		u64 r = lit - 15;
		for (; r >= 255; r -= 255) out[op++] = 255;
		out[op++] = (u8)r;
	}
	for (u64 i = 0; i < lit; i++) out[op++] = in[anchor + i];
	return op;
}

static u64 LzDecompress(const u8* in, u64 n, u8* out) {
	u64 ip = 0, op = 0;
	while (ip < n) {
		u8  token = in[ip++];
		u64 lit   = token >> 4;
		if (lit == 15) {
			u8 b;
			do lit += (b = in[ip++]); while (b == 255);
		}
		for (u64 i = 0; i < lit; i++) out[op + i] = in[ip + i];
		op += lit;
		ip += lit;
		if (ip >= n) break;
		u64 off = in[ip] | (u64)in[ip + 1] << 8;
		ip += 2;
		u64 ml = (token & 15u) + 4;
		if ((token & 15u) == 15) ml += in[ip++];
		const u8* ref = out + op - off;
		for (u64 i = 0; i < ml; i++) out[op + i] = ref[i];
		op += ml;
	}
	return op;
}

static u32 Rotl(u32 v, int s) { return (v << s) | (v >> (32 - s)); }

static u32 XxHash32(const u8* p, u64 n, u32 seed) {
	const u32 p1 = 2654435761u, p2 = 2246822519u, p3 = 3266489917u, p4 = 668265263u, p5 = 374761393u;
	u64       i  = 0;
	u32       h;
	if (n >= 16) {
		u32 v1 = seed + p1 + p2, v2 = seed + p2, v3 = seed, v4 = seed - p1;
		for (; i + 16 <= n; i += 16) {
			const u32* q = (const u32*)(p + i);
			v1           = Rotl(v1 + q[0] * p2, 13) * p1;
			v2           = Rotl(v2 + q[1] * p2, 13) * p1;
			v3           = Rotl(v3 + q[2] * p2, 13) * p1;
			v4           = Rotl(v4 + q[3] * p2, 13) * p1;
		}
		h = Rotl(v1, 1) + Rotl(v2, 7) + Rotl(v3, 12) + Rotl(v4, 18);
	} else {
		h = seed + p5;
	}
	h += (u32)n;
	for (; i < n; i++) h = Rotl(h + p[i] * p5, 11) * p1;
	h ^= h >> 15;
	h *= p2;
	h ^= h >> 13;
	h *= p3;
	h ^= h >> 16;
	return h ^ p4;
}

static u32 g_crc_table[256];
static u32 Crc32(const u8* p, u64 n) {
	u32 c = 0xffffffffu;
	for (u64 i = 0; i < n; i++) c = g_crc_table[(c ^ p[i]) & 0xff] ^ (c >> 8);
	return ~c;
}

// Particles: positions and velocities with gravity and a floor, vectorized by the compiler.
#define kParticles 2048
static float g_px[kParticles], g_py[kParticles], g_pz[kParticles];
static float g_vx[kParticles], g_vy[kParticles], g_vz[kParticles];
static u64   Particles(int steps) {
	for (int i = 0; i < kParticles; i++) {
		g_px[i] = (float)(Rand() % 1000) * 0.01f;
		g_py[i] = (float)(Rand() % 1000) * 0.01f + 1.0f;
		g_pz[i] = (float)(Rand() % 1000) * 0.01f;
		g_vx[i] = (float)((i32)(Rand() % 200) - 100) * 0.01f;
		g_vy[i] = 0;
		g_vz[i] = (float)((i32)(Rand() % 200) - 100) * 0.01f;
	}
	const float dt = 1.0f / 60.0f, g = -9.8f;
	for (int s = 0; s < steps; s++) {
		for (int i = 0; i < kParticles; i++) {
			g_vy[i] += g * dt;
			g_px[i] += g_vx[i] * dt;
			g_py[i] += g_vy[i] * dt;
			g_pz[i] += g_vz[i] * dt;
			if (g_py[i] < 0.0f) {
				g_py[i] = -g_py[i];
				g_vy[i] = -g_vy[i] * 0.8f;
			}
		}
	}
	u64 sum = 0;
	for (int i = 0; i < kParticles; i++) sum = sum * 31 + (u64)(i64)(g_px[i] * 1000.0f + g_py[i] * 100.0f);
	return sum;
}

// Vertices through a 4x4 matrix, the way a skinning or culling pass would.
typedef struct {
	float x, y, z, w;
} Vec4;
static Vec4 g_verts[4096], g_out[4096];
static u64  Transform(int rounds) {
	float m[16];
	for (int i = 0; i < 16; i++) m[i] = (float)(i % 5) * 0.5f - 1.0f;
	for (int i = 0; i < 4096; i++) g_verts[i] = (Vec4){(float)(i & 63), (float)(i >> 6), (float)(i % 7), 1.0f};
	double acc = 0;
	for (int r = 0; r < rounds; r++) {
		for (int i = 0; i < 4096; i++) {
			Vec4 v   = g_verts[i];
			g_out[i] = (Vec4){m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12] * v.w,
			                  m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13] * v.w,
			                  m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
			                  m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w};
		}
		for (int i = 0; i < 4096; i += 64) acc += g_out[i].x + g_out[i].w * 0.5;
		m[3] += 0.125f;
	}
	return (u64)(i64)(acc * 16.0);
}

// Quicksort with a comparison callback, as qsort would.
typedef int (*CompareFn)(const void*, const void*);
static int CompareInt(const void* a, const void* b) {
	i32 x = *(const i32*)a, y = *(const i32*)b;
	return (x > y) - (x < y);
}
static void Swap(i32* a, i32* b) {
	i32 t = *a;
	*a    = *b;
	*b    = t;
}
static void Sort(i32* v, i64 n, CompareFn cmp) {
	while (n > 16) {
		i32 pivot = v[n / 2];
		i64 i = 0, j = n - 1;
		for (;;) {
			while (cmp(&v[i], &pivot) < 0) i++;
			while (cmp(&v[j], &pivot) > 0) j--;
			if (i >= j) break;
			Swap(&v[i++], &v[j--]);
		}
		Sort(v, j + 1, cmp);
		v += j + 1;
		n -= j + 1;
	}
	for (i64 i = 1; i < n; i++) {
		i32 x = v[i];
		i64 j = i - 1;
		for (; j >= 0 && cmp(&v[j], &x) > 0; j--) v[j + 1] = v[j];
		v[j + 1] = x;
	}
}
static i32 g_ints[8192];
static u64 SortBench(int rounds) {
	u64 sum = 0;
	for (int r = 0; r < rounds; r++) {
		for (int i = 0; i < 8192; i++) g_ints[i] = (i32)(Rand() % 100000) - 50000;
		Sort(g_ints, 8192, CompareInt);
		for (int i = 0; i < 8192; i += 97) sum = sum * 33 + (u32)g_ints[i];
	}
	return sum;
}

// Strings: length, compare, search and hash, byte by byte.
static u64 Strlen(const char* s) {
	const char* p = s;
	while (*p) p++;
	return (u64)(p - s);
}
static int Strcmp(const char* a, const char* b) {
	while (*a && *a == *b) a++, b++;
	return (u8)*a - (u8)*b;
}
static const char* Strchr(const char* s, int c) {
	for (; *s; s++)
		if (*s == (char)c) return s;
	return 0;
}
static u64 Fnv1a(const char* s) {
	u64 h = 14695981039346656037ull;
	while (*s) h = (h ^ (u8)*s++) * 1099511628211ull;
	return h;
}
static char g_names[512][32];
static u64  StringBench(int rounds) {
	for (int i = 0; i < 512; i++) {
		int n = 4 + (int)(Rand() % 24);
		for (int k = 0; k < n; k++) g_names[i][k] = (char)('a' + Rand() % 26);
		g_names[i][n] = 0;
	}
	u64 sum = 0;
	for (int r = 0; r < rounds; r++) {
		for (int i = 0; i < 512; i++) {
			const char* s = g_names[i];
			sum += Strlen(s);
			sum ^= Fnv1a(s);
			sum += (u64)(i64)Strcmp(s, g_names[(i * 7 + r) & 511]);
			const char* q = Strchr(s, 'e');
			sum += q ? (u64)(q - s) : 99;
		}
	}
	return sum;
}

// An open-addressing hash map with 64-bit keys, and a modulo by a prime for the bucket.
#define kBuckets 16411
static u64 g_keys[kBuckets];
static u32 g_vals[kBuckets];
static u64 HashMapBench(int rounds) {
	u64 sum = 0;
	for (int r = 0; r < rounds; r++) {
		memset(g_keys, 0, sizeof(g_keys));
		for (u32 i = 1; i <= 8000; i++) {
			u64 key = (u64)i * 0x9e3779b97f4a7c15ull ^ (u64)r;
			u64 b   = key % kBuckets;
			while (g_keys[b] != 0 && g_keys[b] != key) b = b + 1 == kBuckets ? 0 : b + 1;
			g_keys[b] = key;
			g_vals[b] = i;
		}
		for (u32 i = 1; i <= 16000; i++) {
			u64 key = (u64)i * 0x9e3779b97f4a7c15ull ^ (u64)r;
			u64 b   = key % kBuckets;
			while (g_keys[b] != 0 && g_keys[b] != key) b = b + 1 == kBuckets ? 0 : b + 1;
			sum += g_keys[b] == key ? g_vals[b] : 1;
		}
	}
	return sum;
}

// Reference counts, a spin lock and a job counter, as an engine's job system uses them.
static volatile u32 g_lock;
static u64          g_counter;
static u32          g_refs[64];
static u64          AtomicBench(int n) {
	u64 sum = 0;
	for (int i = 0; i < n; i++) {
		while (__atomic_exchange_n(&g_lock, 1, __ATOMIC_ACQUIRE) != 0) __builtin_ia32_pause();
		g_counter += (u64)i;
		__atomic_store_n(&g_lock, 0, __ATOMIC_RELEASE);
		u32 old = __atomic_fetch_add(&g_refs[i & 63], 1, __ATOMIC_ACQ_REL);
		if (__atomic_sub_fetch(&g_refs[(i + 32) & 63], old & 1, __ATOMIC_ACQ_REL) == 0) sum++;
		u64 expected = __atomic_load_n(&g_counter, __ATOMIC_RELAXED);
		while (!__atomic_compare_exchange_n(&g_counter, &expected, expected + 3, 0, __ATOMIC_SEQ_CST,
		                                    __ATOMIC_RELAXED)) {
		}
		sum += __atomic_fetch_or(&g_refs[i & 7], 1u << (i & 31), __ATOMIC_RELAXED) & 1;
	}
	return sum + g_counter;
}

// Bit manipulation: population counts, bit scans, byte swaps, variable shifts and 128-bit
// products, which BMI, LZCNT and POPCNT instructions do on the PS5.
static u64 BitBench(int n) {
	u64 x = 0x123456789abcdefull, sum = 0;
	for (int i = 0; i < n; i++) {
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		sum += (u64)__builtin_popcountll(x);
		sum += (u64)__builtin_ctzll(x | 1ull << 63);
		sum += (u64)__builtin_clzll(x | 1);
		sum ^= __builtin_bswap64(x);
		sum += (x >> (i & 63)) ^ (x << ((i * 7) & 63));
		sum += (u64)(((unsigned __int128)x * 0x9e3779b97f4a7c15ull) >> 64);
		sum += x / (u64)(i | 1) + (u64)((i64)x % 1000);
		sum += (u32)(x & (x - 1)) + (u32)(x & -x);
	}
	return sum;
}

// A bytecode interpreter: a dense switch that becomes a jump table.
static u64 VmBench(int n) {
	static u8 code[256];
	for (int i = 0; i < 256; i++) code[i] = (u8)(Rand() % 12);
	u64 acc = 1, b = 7, sum = 0;
	for (int i = 0; i < n; i++) {
		switch (code[i & 255]) {
			case 0: acc += b; break;
			case 1: acc -= b * 3; break;
			case 2: acc ^= acc >> 5; break;
			case 3: b = acc & 0xff; break;
			case 4: acc *= 3; break;
			case 5: acc = (acc << 1) | (acc >> 63); break;
			case 6: sum += acc; break;
			case 7: b += 11; break;
			case 8: acc = ~acc; break;
			case 9: sum ^= b; break;
			case 10: acc += (u64)i; break;
			default: b ^= acc; break;
		}
	}
	return sum + acc + b;
}

// Objects with a table of virtual functions, like C++ classes.
typedef struct Shape Shape;
typedef struct {
	float (*area)(const Shape*);
	float (*perimeter)(const Shape*);
} ShapeVtbl;
struct Shape {
	const ShapeVtbl* vtbl;
	float            a, b;
};
static float RectArea(const Shape* s) { return s->a * s->b; }
static float RectPerimeter(const Shape* s) { return 2.0f * (s->a + s->b); }
static float CircleArea(const Shape* s) { return 3.14159f * s->a * s->a; }
static float CirclePerimeter(const Shape* s) { return 2.0f * 3.14159f * s->a; }
static const ShapeVtbl kRect = {RectArea, RectPerimeter}, kCircle = {CircleArea, CirclePerimeter};
static Shape           g_shapes[1024];
static u64             VirtualBench(int rounds) {
	for (int i = 0; i < 1024; i++) {
		g_shapes[i] = (Shape){(i % 3) ? &kRect : &kCircle, (float)(i % 17) + 0.5f, (float)(i % 5) + 1.0f};
	}
	double total = 0;
	for (int r = 0; r < rounds; r++) {
		for (int i = 0; i < 1024; i++) {
			const Shape* s = &g_shapes[i];
			total += s->vtbl->area(s) - s->vtbl->perimeter(s) * 0.25f;
		}
	}
	return (u64)(i64)total;
}

// Big copies and fills, as asset loading does.
static u8  g_big_a[1 << 18], g_big_b[1 << 18];
static u64 CopyBench(int rounds) {
	u64 sum = 0;
	for (int r = 0; r < rounds; r++) {
		memset(g_big_a, r, sizeof(g_big_a));
		g_big_a[r * 131 % sizeof(g_big_a)] = 7;
		memcpy(g_big_b + (r & 31), g_big_a, sizeof(g_big_a) - 64);
		sum += g_big_b[(r * 977) % sizeof(g_big_b)] + g_big_b[r * 131 % sizeof(g_big_a) + (r & 31)];
	}
	return sum;
}

// Fixed-point and 16-bit work, as audio mixing does: samples scaled, clamped and summed.
static short g_pcm[4096];
static u64   MixBench(int rounds) {
	for (int i = 0; i < 4096; i++) g_pcm[i] = (short)((i32)(Rand() & 0xffff) - 32768);
	i64 sum = 0;
	for (int r = 0; r < rounds; r++) {
		int vol = 100 + r;
		for (int i = 0; i < 4096; i++) {
			int v = (g_pcm[i] * vol) >> 7;
			v     = v > 32767 ? 32767 : (v < -32768 ? -32768 : v);
			g_pcm[i] = (short)v;
			sum += v;
		}
	}
	return (u64)sum;
}

void _start(void) {
	u64 t, total = TimeUs();
	for (u32 i = 0; i < 256; i++) {
		u32 c = i;
		for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
		g_crc_table[i] = c;
	}
	MakeText();

	t       = TimeUs();
	u64 len = LzCompress(g_text, sizeof(g_text), g_packed);
	Report("lz_compress", len ^ XxHash32(g_packed, len, 0), t);

	t       = TimeUs();
	u64 sum = 0;
	for (int i = 0; i < 4; i++) {
		u64 n = LzDecompress(g_packed, len, g_unpacked);
		sum += n + g_unpacked[i * 1000];
	}
	for (u64 i = 0; i < sizeof(g_text); i++) {
		if (g_unpacked[i] != g_text[i]) {
			sum = 0xbad;
			break;
		}
	}
	Report("lz_decompress", sum, t);

	t = TimeUs();
	Report("xxhash32", XxHash32(g_text, sizeof(g_text), 1) ^ (u64)XxHash32(g_text + 3, 1000, 2) << 32, t);
	t = TimeUs();
	Report("crc32", Crc32(g_text, sizeof(g_text) / 2), t);
	t = TimeUs();
	Report("particles", Particles(30), t);
	t = TimeUs();
	Report("transform", Transform(20), t);
	t = TimeUs();
	Report("sort", SortBench(2), t);
	t = TimeUs();
	Report("strings", StringBench(20), t);
	t = TimeUs();
	Report("hashmap", HashMapBench(2), t);
	t = TimeUs();
	Report("atomics", AtomicBench(20000), t);
	t = TimeUs();
	Report("bits", BitBench(20000), t);
	t = TimeUs();
	Report("vm", VmBench(200000), t);
	t = TimeUs();
	Report("virtual", VirtualBench(40), t);
	t = TimeUs();
	Report("copy", CopyBench(8), t);
	t = TimeUs();
	Report("mix", MixBench(20), t);
	Report("total", 0, total);
	Print("done\n");
	Exit(0);
}
