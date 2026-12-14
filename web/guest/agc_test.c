// Agc library test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h). It checks every
// packet the command-buffer builders write against the encodings in KytyPS5's src/libs/agc.cpp
// (worked out by hand from that code), the helpers that patch packets, shaders, primitive state,
// interpolant mappings, register defaults and the AgcDriver functions; a command buffer's grow
// callback, which runs in the guest (also from inside another one) while the builder waits; and
// command buffers the GPU emulator runs: WRITE_DATA, branches, COND_EXEC, the driver's blocks,
// flips on both queues, and waits (WAIT_REG_MEM, MEM_SEMAPHORE, REWIND) that hold their queue.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs agc_test.elf). Every check prints
// a line only when it fails; the program ends with "N checks, F failed" and "done".

#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
	void* (*resolve)(const char* nid);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

void* memset(void* d, int c, unsigned long n) {
	u8* p = (u8*)d;
	while (n--) *p++ = (u8)c;
	return d;
}
void* memcpy(void* d, const void* s, unsigned long n) {
	u8*       p = (u8*)d;
	const u8* q = (const u8*)s;
	while (n--) *p++ = *q++;
	return d;
}

// --- Output ---

static char g_out[4096];
static int  g_len;
static void Put(const char* s) {
	while (*s && g_len < (int)sizeof(g_out) - 1) g_out[g_len++] = *s++;
	g_out[g_len] = 0;
}
static void PutHex(u64 v) {
	char b[17];
	for (int i = 15; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
	b[16] = 0;
	Put(b);
}
static void PutDec(u64 v) {
	char b[21];
	int  i = 20;
	b[i]   = 0;
	do {
		b[--i] = (char)('0' + v % 10);
		v /= 10;
	} while (v);
	Put(b + i);
}
static void Flush(void) {
	IMPORTS->print(g_out);
	g_len    = 0;
	g_out[0] = 0;
}

static int g_checks, g_failed;
static void Check(int ok, const char* name, u64 got) {
	g_checks++;
	if (!ok) {
		g_failed++;
		Put("FAIL ");
		Put(name);
		Put(": got 0x");
		PutHex(got);
		Put("\n");
		Flush();
	}
}
#define EXPECT(name, cond)          Check((cond) != 0, name, 0)
#define EXPECT_EQ(name, got, want)  do { u64 g_ = (u64)(got); Check(g_ == (u64)(want), name, g_); } while (0)
#define EXPECT_INT(name, got, want) do { int g_ = (int)(got); Check(g_ == (int)(want), name, (u32)g_); } while (0)

// Compares the dwords of a packet with the ones expected.
static void ExpectWords(const char* name, const u32* got, const u32* want, u32 n) {
	g_checks++;
	if (got == 0) {
		g_failed++;
		Put("FAIL ");
		Put(name);
		Put(": no packet\n");
		Flush();
		return;
	}
	for (u32 i = 0; i < n; i++) {
		if (got[i] != want[i]) {
			g_failed++;
			Put("FAIL ");
			Put(name);
			Put(": dword ");
			PutDec(i);
			Put(" is 0x");
			PutHex(got[i]);
			Put(", want 0x");
			PutHex(want[i]);
			Put("\n");
			Flush();
			return;
		}
	}
}
#define EXPECT_WORDS(name, got, ...)                                                                \
	do {                                                                                            \
		const u32 w_[] = {__VA_ARGS__};                                                             \
		ExpectWords(name, (const u32*)(u64)(got), w_, (u32)(sizeof(w_) / 4));                       \
	} while (0)

// --- Calling functions by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define A(x) ((u64)(x))
#define C0(n)                    K(n)(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)                 K(n)(A(a), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)              K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)           K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d)        K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0, 0, 0, 0, 0)
#define C5(n, a, b, c, d, e)     K(n)(A(a), A(b), A(c), A(d), A(e), 0, 0, 0, 0, 0, 0, 0)
#define C6(n, a, b, c, d, e, f)  K(n)(A(a), A(b), A(c), A(d), A(e), A(f), 0, 0, 0, 0, 0, 0)
#define C7(n, a, b, c, d, e, f, g) K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), 0, 0, 0, 0, 0)
#define C8(n, a, b, c, d, e, f, g, h)                                                               \
	K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), A(h), 0, 0, 0, 0)
#define C9(n, a, b, c, d, e, f, g, h, i)                                                            \
	K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), A(h), A(i), 0, 0, 0)
#define C10(n, a, b, c, d, e, f, g, h, i, j)                                                        \
	K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), A(h), A(i), A(j), 0, 0)
#define C12(n, a, b, c, d, e, f, g, h, i, j, k, l)                                                  \
	K(n)(A(a), A(b), A(c), A(d), A(e), A(f), A(g), A(h), A(i), A(j), A(k), A(l))

// --- PM4 ---

#define PM4(len, op, r)                                                                             \
	(0xC0000000u | (((((u32)(len)) - 2u) & 0x3fffu) << 16u) | ((((u32)(op)) & 0xffu) << 8u) |     \
	 ((((u32)(r)) & 0x3fu) << 2u))
#define LO(x) ((u32)(u64)(x))
#define HI(x) ((u32)((u64)(x) >> 32u))

#define IT_NOP                       0x10
#define IT_SET_BASE                  0x11
#define IT_INDEX_BUFFER_SIZE         0x13
#define IT_DISPATCH_DIRECT           0x15
#define IT_DISPATCH_INDIRECT         0x16
#define IT_ATOMIC_MEM                0x1E
#define IT_SET_PREDICATION           0x20
#define IT_COND_EXEC                 0x22
#define IT_DRAW_INDIRECT             0x24
#define IT_DRAW_INDEX_INDIRECT       0x25
#define IT_INDEX_BASE                0x26
#define IT_DRAW_INDEX_2              0x27
#define IT_DRAW_INDIRECT_MULTI       0x2C
#define IT_DRAW_INDEX_AUTO           0x2D
#define IT_NUM_INSTANCES             0x2F
#define IT_DRAW_INDEX_OFFSET_2       0x35
#define IT_WRITE_DATA                0x37
#define IT_DRAW_INDEX_INDIRECT_MULTI 0x38
#define IT_MEM_SEMAPHORE             0x39
#define IT_DRAW_INDEX_MULTI_INST     0x3A
#define IT_WAIT_REG_MEM              0x3C
#define IT_INDIRECT_BUFFER           0x3F
#define IT_COPY_DATA                 0x40
#define IT_PFP_SYNC_ME               0x42
#define IT_EVENT_WRITE               0x46
#define IT_RELEASE_MEM               0x49
#define IT_DMA_DATA                  0x50
#define IT_ACQUIRE_MEM               0x58
#define IT_REWIND                    0x59
#define IT_PRIME_UTCL2               0x5D
#define IT_SET_SH_REG_INDIRECT       0x63
#define IT_SET_UCONFIG_REG_INDIRECT  0x64
#define IT_SET_CONTEXT_REG           0x69
#define IT_SET_SH_REG                0x76
#define IT_SET_UCONFIG_REG           0x79
#define IT_SET_UCONFIG_REG_INDEX     0x7A
#define IT_GET_LOD_STATS             0x8E
#define IT_WAIT_REG_MEM_64           0x93
#define IT_SET_CONTEXT_REG_INDIRECT  0x9F
#define USERDATA_2                   0x342u

// --- The functions ---

#define AGC_INIT                      "23LRUSvYu1M"
#define GET_DEFAULTS                  "2JtWUUiYBXs"
#define GET_DEFAULTS_INTERNAL         "wRbq6ZjNop4"
#define CREATE_SHADER                 "f3dg2CSgRKY"
#define GET_FUSED_SHADER_SIZE         "dolOmWH+huQ"
#define FUSE_SHADER_HALVES_0200       "fd5Bp5tGTgo"
#define FUSE_SHADER_HALVES            "nApJjpKNBl4"
#define CX_INDIRECT_SET_ADDRESS       "vcmNN+AAXnY"
#define SH_INDIRECT_SET_ADDRESS       "Qrj4c+61z4A"
#define UC_INDIRECT_SET_ADDRESS       "6lNcCp+fxi4"
#define CX_INDIRECT_SET_COUNT         "whb1RL7K4Ss"
#define SH_INDIRECT_SET_COUNT         "nCUgItdN2ms"
#define UC_INDIRECT_SET_COUNT         "fRG-JOH5+sI"
#define CX_INDIRECT_ADD               "d-6uF9sZDIU"
#define SH_INDIRECT_ADD               "z2duB-hHQSM"
#define UC_INDIRECT_ADD               "vRoArM9zaIk"
#define CREATE_PRIM_STATE             "D9sr1xGUriE"
#define UPDATE_PRIM_STATE             "Y3ymLfZ1384"
#define GET_GS_OVERSUBSCRIPTION       "NKIzURsgV7I"
#define CREATE_INTERPOLANT_MAPPING    "HV4j+E0MBHE"
#define CREATE_INTERPOLANT_MAPPING2   "dbOlWdppb4o"
#define PAYLOAD_ADDRESS               "V++UgBtQhn0"
#define PAYLOAD_RANGE                 "s+VGAMDQ0AQ"
#define WRITE_DATA_PATCH              "fPSCdQxgpSw"
#define JUMP_PATCH                    "2BS4EtAaF28"
#define JUMP_PATCH_0300               "Ikfdt-rIqCE"
#define SUSPEND_POINT                 "h9z6+0hEydk"
#define DCB_CONTEXT_STATE_OP          "qj7QZpgr9Uw"
#define DCB_CONTEXT_STATE_OP_SIZE     "H6vHS5cidSA"
#define GET_IS_TRINITY_MODE           "BfBDZGbti7A"
#define CB_NOP                        "LtTouSCZjHM"
#define CB_NOP_SIZE                   "t7PlZ9nt5Lc"
#define CB_DISPATCH                   "k3GhuSNmBLU"
#define CB_BRANCH                     "w1KFAHVqpaU"
#define BRANCH_PATCH                  "7Wa3aeJgeVU"
#define CB_SH_RANGE                   "n2fD4A+pb+g"
#define CB_SH_REGS                    "UZbQjYAwwXM"
#define CB_UC_REGS                    "03RZmELWWzw"
#define CB_RELEASE_MEM                "wr23dPKyWc0"
#define DEBUG_RAISE_EXCEPTION         "T6xuVw0KUJo"
#define ACB_RESET_QUEUE               "JrtiDtKeS38"
#define ACB_EVENT_WRITE               "cFazmnXpJOE"
#define ACB_ACQUIRE_MEM               "KT-hTp-Ch14"
#define ACB_COND_EXEC                 "qyM2bxYFPAk"
#define ACB_JUMP                      "e1DFTg+Sd8U"
#define ACB_REWIND                    "DwICrVxerkY"
#define ACB_WAIT_REG_MEM              "htn36gPnBk4"
#define ACB_MEM_SEMAPHORE             "q4VuU-QsLOE"
#define ACB_PRIME_UTCL2               "szG7hz2yEhA"
#define ACB_DMA_DATA                  "-RnpfpxIhec"
#define ACB_COPY_DATA                 "qzMN2XKGA4k"
#define ACB_DISPATCH_INDIRECT         "j3EtxFkSIhQ"
#define ACB_WRITE_DATA                "eZ4+17OQz4Q"
#define ACB_SET_MARKER                "xAeBOa0A3kk"
#define ACB_PUSH_MARKER               "cpCILPya5Zk"
#define ACB_POP_MARKER                "6mFxkVqdmbQ"
#define DCB_RESET_QUEUE               "TRO721eVt4g"
#define DCB_WAIT_UNTIL_SAFE           "MWiElSNE8j8"
#define DCB_WORKLOADS_ACTIVE          "LFSPFmGc9Hg"
#define DCB_WORKLOAD_COMPLETE         "hEK26Wdny6s"
#define ACB_WORKLOADS_ACTIVE          "rVOmPz2RBlg"
#define ACB_WORKLOAD_COMPLETE         "opR1JeJZCBU"
#define DCB_SET_MARKER                "QhCbS4X9Rl8"
#define DCB_SH_REG                    "pFLArOT53+w"
#define DCB_CX_REG                    "LHFXRrlTPD8"
#define DCB_UC_REG                    "w4-d0n60hdo"
#define DCB_CX_INDIRECT               "ZvwO9euwYzc"
#define DCB_SH_INDIRECT               "-HOOCn0JY48"
#define DCB_UC_INDIRECT               "hvUfkUIQcOE"
#define DCB_INDEX_SIZE                "GIIW2J37e70"
#define DCB_INDEX_SIZE_0600           "-KRzWekV120"
#define DCB_INDEX_BUFFER              "l4fM9K-Lyks"
#define DCB_INDEX_COUNT               "8N2tmT3jmC8"
#define DCB_NUM_INSTANCES             "tSBxhAPyytQ"
#define DCB_DRAW_INDEX                "q88lQ+GP5Yk"
#define DCB_DRAW_INDEX_MULTI_INST     "Rlx+bykm0r0"
#define DCB_DRAW_INDEX_AUTO           "Yw0jKSqop+E"
#define DCB_DRAW_INDEX_OFFSET         "B+aG9DUnTKA"
#define DCB_SET_BASE_INDIRECT_ARGS    "RmaJwLtc8rY"
#define DCB_DRAW_INDIRECT             "1q1titRBL6o"
#define DCB_DRAW_INDIRECT_MULTI       "kUlvghKs-mA"
#define DCB_DRAW_INDEX_INDIRECT       "t1vNu082-jM"
#define DCB_DRAW_INDEX_INDIRECT_MULTI "ypVBz4uPKcQ"
#define DCB_DISPATCH_INDIRECT         "CtB+A9-VxO0"
#define DCB_EVENT_WRITE               "aJf+j5yntiU"
#define DCB_EVENT_WRITE_SIZE          "C4l9fB17t8w"
#define DCB_ACQUIRE_MEM               "57labkp+rSQ"
#define ACQUIRE_MEM_SET_ENGINE        "W0WEyog0f74"
#define DCB_COPY_DATA                 "1rZSWUv1IRc"
#define DCB_DMA_DATA                  "WmAc2MEj6Io"
#define DCB_JUMP                      "xSAR0LTcRKM"
#define DCB_REWIND                    "zfcxg-ewMK8"
#define DCB_COND_EXEC                 "BIPexNBSGog"
#define DCB_SET_PREDICATION           "bbFueFP+J4k"
#define DMA_PATCH_DST                 "IxYiarKlXxM"
#define DMA_PATCH_SRC                 "cdDRpqcFGbU"
#define GET_PACKET_SIZE               "Lkf86B98qPc"
#define SET_PACKET_PREDICATION        "w6Dj1VJt5qY"
#define SET_RANGE_PREDICATION         "n8vgpaQg6dA"
#define SET_NOP                       "K2mciNVxUCE"
#define DCB_WRITE_DATA                "i1jyy49AjXU"
#define DCB_WRITE_DATA_SIZE           "p9tI+yTvx68"
#define DCB_GET_LOD_STATS             "vuSXe69VILM"
#define DCB_WAIT_REG_MEM              "VmW0Tdpy420"
#define DCB_MEM_SEMAPHORE             "G0jrLdvEqDw"
#define DCB_PUSH_MARKER               "+kSrjIVxKFE"
#define DCB_POP_MARKER                "H7uZqCoNuWk"
#define DCB_STALL_PARSER              "u2T2DiA5hRI"
#define DCB_PRIME_UTCL2               "jt3pl7EN17o"
#define WAIT_PATCH_ADDRESS            "3KDcnM3lrcU"
#define WAIT_PATCH_REFERENCE          "7nOoijNPvEU"
#define WAIT_PATCH_COMPARE            "n485EBnIWmk"
#define EOP_PATCH_ADDRESS             "0fWWK5uG9rQ"
#define EOP_PATCH_DATA                "MlEw1feXcjg"
#define COND_EXEC_PATCH_END           "ORWsxIbk4TE"
#define COND_EXEC_PATCH_ADDRESS       "YWTKOju587o"
#define ASYNC_COND_EXEC_PATCH_END     "k-JpyR2dYAM"
#define ASYNC_COND_EXEC_PATCH_ADDRESS "3ZWa3AoyWZQ"
#define REWIND_PATCH                  "ziVA3whp3p4"
#define ASYNC_REWIND_PATCH            "eWaWyFegzgQ"
#define DCB_SET_FLIP                  "YUeqkyT7mEQ"
#define ACB_SET_FLIP                  "ebixW91gpPw"
// AgcDriver
#define SUBMIT_DCB                    "UglJIZjGssM"
#define SUBMIT_ACB                    "gSRnr79F8tQ"
#define SUBMIT_MULTI_ACBS             "HF3YllT3mXU"
#define AGR_SUBMIT_DCB                "AhGvpITrf4M"
#define AGR_SUBMIT_MULTI_DCBS         "+T8Xo6LtFJI"
#define GET_EQ_CONTEXT_ID             "Zw7uUVPulbw"
#define SET_TF_RING                   "XlNp7jzGiPo"
#define SET_HS_OFFCHIP_PARAM          "MM4IZSEYytQ"
#define REGISTER_WORKLOAD_STREAM      "3AyTaWcF-H8"
#define QUERY_REGISTRATION_MEMORY     "AOLcoIkQDgM"
// VideoOut
#define VIDEO_OUT_OPEN                "Up36PTk687E"
#define VIDEO_OUT_GET_FLIP_STATUS     "SbU3dwp80lQ"
#define SET_BUFFER_ATTRIBUTE2         "PjS5uASwcV8"
#define REGISTER_BUFFERS2             "rKBUtgRrtbk"

#define AGC_ERROR_INVALID_SHADER_PROGRAM 0x8a6c0005
#define AGC_ERROR_INVALID_SHADER_HALVES  0x8a6c0008
#define AGC_ERROR_INVALID_PACKET         0x8a6c000c
#define AGC_DRIVER_ERROR_INVALID_VALUE   0x8a6c0033
#define AGC_DRIVER_ERROR_INVALID_ARG     0x8a6c0035
#define AGC_DRIVER_ERROR_FAILED          0x8a6d0003
#define AGC_DRIVER_ERROR_EMPTY_SUBMIT    0x8a6d0109
#define NO_RESOURCE_REGISTRATION         0x8a6c9018
#define KERNEL_EINVAL                    0x80020016

// --- Command buffers ---

struct Cb {
	u32* bottom;
	u32* top;
	u32* up;
	u32* down;
	_Bool (*callback)(struct Cb* cb, u32 num_dw, void* user);
	void* user;
	u32   reserved;
	u32   pad;
};
static void CbInit(struct Cb* cb, u32* mem, u32 dw) {
	memset(cb, 0, sizeof(*cb));
	cb->bottom = cb->up = mem;
	cb->top = cb->down = mem + dw;
}
static u32 Used(const struct Cb* cb) {
	return (u32)(cb->up - cb->bottom);
}
static void Fill(u32* p, u32 n, u32 v) {
	for (u32 i = 0; i < n; i++) p[i] = v;
}

// The packets of most tests go one after another into this buffer.
static u32       g_mem[16384];
static struct Cb g_cb;

// A builder's packet: where it went (at the cursor), its dwords and how far the cursor moved.
#define PACKET_N(name, total, call, ...)                                                            \
	do {                                                                                            \
		u32* at_  = g_cb.up;                                                                        \
		u64  got_ = (u64)(call);                                                                    \
		EXPECT_EQ(name " (address)", got_, (u64)at_);                                               \
		EXPECT_WORDS(name, got_, __VA_ARGS__);                                                      \
		EXPECT_EQ(name " (size)", (u64)(g_cb.up - at_), (u64)(total));                              \
	} while (0)
#define PACKET(name, call, ...) PACKET_N(name, sizeof((const u32[]) {__VA_ARGS__}) / 4, call, __VA_ARGS__)

// Arbitrary addresses for packets that only record them.
#define ADDR_A 0x0000123400005679ull
#define ADDR_B 0x00000abcdef01237ull
#define ADDR_C 0x0000000100000008ull

static void TestBasics(void) {
	struct Cb cb;
	u32       mem[64];
	Fill(mem, 64, 0xaaaaaaaau);
	CbInit(&cb, mem, 64);
	EXPECT_EQ("nop at the cursor", C2(CB_NOP, &cb, 4), (u64)mem);
	EXPECT_EQ("nop header", mem[0], PM4(4, IT_NOP, 0));
	EXPECT_EQ("nop body untouched", mem[1], 0xaaaaaaaau);
	EXPECT_EQ("nop moves the cursor", Used(&cb), 4);
	EXPECT_EQ("empty nop", C2(CB_NOP, &cb, 0), 0);
	EXPECT_EQ("nop without a buffer", C2(CB_NOP, 0, 4), 0);
	EXPECT_EQ("nop too long, no callback", C2(CB_NOP, &cb, 61), 0);
	EXPECT_EQ("cursor kept", Used(&cb), 4);
	EXPECT_EQ("nop that fills it", C2(CB_NOP, &cb, 60), (u64)(mem + 4));
	EXPECT_EQ("full", C2(CB_NOP, &cb, 1), 0);
	EXPECT_EQ("dispatch without a buffer", C5(CB_DISPATCH, 0, 1, 1, 1, 0), 0);
	EXPECT_INT("init", C2(AGC_INIT, 0, 13), 0);
	EXPECT_INT("suspend point", C0(SUSPEND_POINT), 0);
	u8 trinity = 0xff;
	C1(GET_IS_TRINITY_MODE, &trinity);
	EXPECT_EQ("not a PS5 Pro", trinity, 0);
	EXPECT_INT("debug exception", C1(DEBUG_RAISE_EXCEPTION, 1), AGC_DRIVER_ERROR_FAILED);

	// Every size the GetSize functions report.
	static const struct {
		const char* nid;
		u64         arg;
		u64         size;
	} sizes[] = {
	    {"t7PlZ9nt5Lc", 4, 16},   {"Abendgtz+3o", 0, 20},  {"uZW-mqsxkrM", 0, 56},  {"bxGoVxpdSPQ", 3, 20},
	    {"yUBESvCCJ4I", 4, 48},   {"hL7C0IRpWZI", 0, 32},  {"da1Sm8-QDoU", 0, 36},  {"hcIxS8pmXF4", 0, 44},
	    {"Y-5vneiBtzk", 0, 8},    {"ewobAQeMo5k", 0, 32},  {"ozKzBP4aki4", 0, 20},  {"b-oySn+G2tE", 0, 16},
	    {"0ZOG0jc9nRg", 0, 8},    {"eCjKaqeeQ5s", 0, 20},  {"idlaArvdXEs", 0, 56},  {"idlaArvdXEs", 1, 64},
	    {"idlaArvdXEs", 2, 0},    {"idlaArvdXEs", 0x100, 56}, {"M0ttm8h7SKA", 0, 28}, {"CbQh3DKMSno", 0, 24},
	    {"PxKWV2fVAps", 0, 16},   {"QhPDD513V0w", 0, 12},  {"1DeUNpRIDDA", 0, 12},  {"aP1Ki9G3++4", 0, 12},
	    {"GBCh3zCihoU", 0, 20},   {"nNlUtdDDvZ0", 0, 20},  {"ca4KPvp0qLQ", 0, 12},  {"j4emHHndCPY", 0, 12},
	    {"mljzuGDZRQ4", 0, 8},    {"6DFuRKT4C9w", 0, 8},   {"6ee9Hd3EWXQ", 0, 24},  {"mR9j7+SfM34", 0, 60},
	    {"WrdP9Zxx3lQ", 0, 12},   {"qMlfB1ZhMDc", 0, 20},  {"cxPZ4Wgvdj8", 0, 20},  {"pYoKs3lPy88", 0, 64},
	    {"mStuvI0zOtc", 0, 20},   {"r98I08t+LOg", 0, 64},  {"w8HVkEeXPv8", 0, 12},  {"C4l9fB17t8w", 0x38, 16},
	    {"C4l9fB17t8w", 0x39, 16}, {"C4l9fB17t8w", 7, 8},  {"-vnlTPPXPrw", 0, 32},  {"oz6zQq1JwCE", 0, 36},
	    {"1tB0xkLNjcw", 0, 44},   {"b5u0Jzm8TF8", 0, 24},  {"VEGu4dixjUg", 0, 16},  {"QIXCsbipds0", 0, 8},
	    {"ou16V5hh5sg", 0, 20},   {"p9tI+yTvx68", 3, 28},  {"rUuVjyR+Rd4", 0, 20},  {"43WJ08sSugE", 0, 56},
	    {"43WJ08sSugE", 1, 64},   {"43WJ08sSugE", 5, 0},   {"+u6dKSLWM2o", 0, 8},   {"KjPeVduz6jU", 0, 20},
	    {"H6vHS5cidSA", 0, 20},   {"H6vHS5cidSA", 1, 108}, {"H6vHS5cidSA", 2, 108}, {"H6vHS5cidSA", 3, 128},
	    {"H6vHS5cidSA", 4, 0},
	};
	for (u32 i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
		const u64 got = C1(sizes[i].nid, sizes[i].arg);
		if (got != sizes[i].size) {
			Put("size of ");
			Put(sizes[i].nid);
			Put(": ");
			PutDec(got);
			Put("\n");
		}
		EXPECT_EQ("a GetSize function", got, sizes[i].size);
	}
}

// --- The Cb builders ---

static u32* g_branch;
static u32* g_release[3];

static void TestCb(void) {
	PACKET("dispatch", C5(CB_DISPATCH, &g_cb, 7, 8, 9, 0xffff), PM4(5, IT_DISPATCH_DIRECT, 0), 7, 8, 9, 0xa079);

	g_branch = g_cb.up;
	PACKET("branch",
	       C12(CB_BRANCH, &g_cb, 2, 3, 0x000000120000000full, 0x1122334455667788ull, 0x99aabbccddeeff00ull, 1, ADDR_B,
	           0x12345, 2, 0x0000000d00000107ull, 7),
	       PM4(14, IT_INDIRECT_BUFFER, 0), 0x302, 0x8, 0x12, 0x55667788, 0x11223344, 0xddeeff00, 0x99aabbcc, 0xdef01234,
	       0xabc, 0x10012345, 0x104, 0xd, 0x20000007);
	PACKET("branch without targets", C12(CB_BRANCH, &g_cb, 0, 0, 0, 0, 0, 1, 0, 5, 1, 0, 5),
	       PM4(14, IT_INDIRECT_BUFFER, 0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
	EXPECT_INT("branch then target", C4(BRANCH_PATCH, g_branch, 3, ADDR_C, 5), 0);
	EXPECT_WORDS("patched branch", g_branch + 8, 0x8, 0x1, 0x30000005, 0x104, 0xd, 0x20000007);

	u32 values[3] = {1, 2, 3};
	PACKET("sh range", C4(CB_SH_RANGE, &g_cb, 0x10234, values, 3), PM4(5, IT_SET_SH_REG, 0), 0x234, 1, 2, 3);
	Fill(g_cb.up, 8, 0xdddddddd);
	PACKET_N("sh range without values", 5, C4(CB_SH_RANGE, &g_cb, 0x40, 0, 3), PM4(5, IT_SET_SH_REG, 0), 0x40,
	         0xdddddddd);

	const u32 regs[8] = {0x10, 1, 0x11, 2, 0x20, 3, 0x21, 4};
	PACKET("sh registers in two runs", C3(CB_SH_REGS, &g_cb, regs, 4), PM4(4, IT_SET_SH_REG, 0), 0x10, 1, 2,
	       PM4(4, IT_SET_SH_REG, 0), 0x20, 3, 4);
	const u32 uc[2] = {0x5, 9};
	PACKET("uc register", C3(CB_UC_REGS, &g_cb, uc, 1), PM4(3, IT_SET_UCONFIG_REG, 0), 5, 9);
	EXPECT_EQ("no registers", C3(CB_SH_REGS, &g_cb, regs, 0), 0);

	g_release[0] = g_cb.up;
	PACKET("release mem",
	       C12(CB_RELEASE_MEM, &g_cb, 0x14, 0x100, 1, 2, ADDR_A, 2, 0x1122334455667788ull, 0, 0, 0, 0xfabcdef1),
	       PM4(8, IT_RELEASE_MEM, 0), 0x04300514, 0x40010000, 0x5678, 0x1234, 0x55667788, 0x11223344, 0x02bcdef1);
	g_release[1] = g_cb.up;
	PACKET("release mem, gds data", C12(CB_RELEASE_MEM, &g_cb, 0x30, 0x200, 0, 0, ADDR_A, 5, 0xdead, 0x1234, 0x5678, 2, 7),
	       PM4(8, IT_RELEASE_MEM, 0), 0x00200630, 0xa2000000, 0x5678, 0x1234, 0x56781234, 0, 7);
	g_release[2] = g_cb.up;
	PACKET("release mem, interrupt context only", C12(CB_RELEASE_MEM, &g_cb, 0x28, 0, 0, 0, ADDR_A, 1, 0x99, 0, 0, 4, 0),
	       PM4(8, IT_RELEASE_MEM, 0), 0x528, 0x24000000, 0, 0, 0, 0, 0);

	// Patching the releases.
	EXPECT_INT("eop address", C2(EOP_PATCH_ADDRESS, g_release[0], 0x0000004200001001ull), 0);
	EXPECT_INT("eop data", C2(EOP_PATCH_DATA, g_release[0], 0x123456789abcdef0ull), 0);
	EXPECT_WORDS("patched release", g_release[0] + 3, 0x1000, 0x42, 0x9abcdef0, 0x12345678);
	EXPECT_INT("eop data, gds", C2(EOP_PATCH_DATA, g_release[1], 1), 0);
	EXPECT_INT("eop address, gds", C2(EOP_PATCH_ADDRESS, g_release[1], 0x2000), 0);
	EXPECT_WORDS("gds release keeps its data", g_release[1] + 3, 0x2000, 0, 0x56781234, 0);
	EXPECT_INT("eop address, interrupt only", C2(EOP_PATCH_ADDRESS, g_release[2], 0x3000), 0);
	EXPECT_INT("eop data, interrupt only", C2(EOP_PATCH_DATA, g_release[2], 3), 0);
	EXPECT_WORDS("interrupt release unchanged", g_release[2] + 3, 0, 0, 0, 0);
	EXPECT_INT("eop patch on a branch", C2(EOP_PATCH_DATA, g_branch, 3), AGC_ERROR_INVALID_PACKET);
}

// --- Registers, indices and draws ---

static void TestDraws(void) {
	PACKET("sh register", C2(DCB_SH_REG, &g_cb, 0xdeadbeef00012345ull), PM4(3, IT_SET_SH_REG, 0), 0x2345, 0xdeadbeef);
	PACKET("cx register", C2(DCB_CX_REG, &g_cb, 0x0000000700000290ull), PM4(3, IT_SET_CONTEXT_REG, 0), 0x290, 7);
	PACKET("uc register", C2(DCB_UC_REG, &g_cb, 0x0000000500000242ull), PM4(3, IT_SET_UCONFIG_REG, 0), 0x242, 5);

	u32* cx = g_cb.up;
	PACKET("cx indirect", C3(DCB_CX_INDIRECT, &g_cb, 0x0000001234567893ull, 0x12345), PM4(5, IT_SET_CONTEXT_REG_INDIRECT, 0),
	       0x34567890, 0x12, 0x80000000, 0x2345);
	u32* sh = g_cb.up;
	PACKET("sh indirect", C3(DCB_SH_INDIRECT, &g_cb, 0x40, 2), PM4(5, IT_SET_SH_REG_INDIRECT, 0), 0x40, 0, 0x80000000, 2);
	u32* uc = g_cb.up;
	PACKET("uc indirect", C3(DCB_UC_INDIRECT, &g_cb, 0x80, 3), PM4(5, IT_SET_UCONFIG_REG_INDIRECT, 0), 0x80, 0, 0x80000000, 3);
	EXPECT_INT("cx address", C2(CX_INDIRECT_SET_ADDRESS, cx, 0x0000005600000004ull), 0);
	EXPECT_INT("cx count", C2(CX_INDIRECT_SET_COUNT, cx, 0x10), 0);
	EXPECT_WORDS("patched cx", cx + 1, 4, 0x56, 0x80000000, 0x10);
	EXPECT_INT("cx add", C2(CX_INDIRECT_ADD, cx, 0x3ff5), 0);
	EXPECT_EQ("cx count wraps", cx[4], 5);
	EXPECT_INT("sh address", C2(SH_INDIRECT_SET_ADDRESS, sh, 0x0000000100000103ull), 0);
	EXPECT_INT("sh count", C2(SH_INDIRECT_SET_COUNT, sh, 9), 0);
	EXPECT_INT("sh add", C2(SH_INDIRECT_ADD, sh, 1), 0);
	EXPECT_WORDS("patched sh", sh + 1, 0x100, 1, 0x80000000, 10);
	EXPECT_INT("uc address", C2(UC_INDIRECT_SET_ADDRESS, uc, 0x200), 0);
	EXPECT_INT("uc count", C2(UC_INDIRECT_SET_COUNT, uc, 1), 0);
	EXPECT_INT("uc add", C2(UC_INDIRECT_ADD, uc, 2), 0);
	EXPECT_WORDS("patched uc", uc + 1, 0x200, 0, 0x80000000, 3);
	EXPECT_INT("uc patch on a cx packet", C2(UC_INDIRECT_SET_ADDRESS, cx, 0x200), AGC_ERROR_INVALID_PACKET);
	EXPECT_INT("sh count on a cx packet", C2(SH_INDIRECT_SET_COUNT, cx, 1), AGC_ERROR_INVALID_PACKET);
	EXPECT_INT("cx add on a uc packet", C2(CX_INDIRECT_ADD, uc, 1), AGC_ERROR_INVALID_PACKET);

	PACKET("index size", C3(DCB_INDEX_SIZE, &g_cb, 1, 3), PM4(3, IT_SET_UCONFIG_REG_INDEX, 0), 0x20000243, 0x4c1);
	PACKET("index size (0600)", C4(DCB_INDEX_SIZE_0600, &g_cb, 2, 1, 1), 0xc0017a00, 0x20000243, 0x4442);
	PACKET("index buffer", C2(DCB_INDEX_BUFFER, &g_cb, 0x0000001122334456ull), PM4(3, IT_INDEX_BASE, 0), 0x22334456, 0x11);
	PACKET("index count 0", C2(DCB_INDEX_COUNT, &g_cb, 0), PM4(2, IT_INDEX_BUFFER_SIZE, 0), 1);
	PACKET("index count", C2(DCB_INDEX_COUNT, &g_cb, 77), PM4(2, IT_INDEX_BUFFER_SIZE, 0), 77);
	PACKET("instances", C2(DCB_NUM_INSTANCES, &g_cb, 5), PM4(2, IT_NUM_INSTANCES, 0), 5);

	PACKET("draw index", C4(DCB_DRAW_INDEX, &g_cb, 0, 0x0000000500000010ull, 0x100), PM4(6, IT_DRAW_INDEX_2, 0), 1, 0x10,
	       5, 0, 0x20);
	PACKET("draw index, flag in the high half", C4(DCB_DRAW_INDEX, &g_cb, 6, 0x10, 0x0000000100000100ull),
	       PM4(6, IT_DRAW_INDEX_2, 0), 6, 0x10, 0, 6, 0);
	PACKET("multi-instanced draw", C6(DCB_DRAW_INDEX_MULTI_INST, &g_cb, 3, ADDR_A, ADDR_B, 9, 0x100),
	       PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000006, PM4(9, IT_DRAW_INDEX_MULTI_INST, 0), 3, LO(ADDR_A),
	       HI(ADDR_A), 9, LO(ADDR_B), HI(ADDR_B), 9, 0xa0, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000000);
	PACKET("draw auto", C3(DCB_DRAW_INDEX_AUTO, &g_cb, 33, 0), PM4(3, IT_DRAW_INDEX_AUTO, 0), 33, 2);
	PACKET("draw offset", C4(DCB_DRAW_INDEX_OFFSET, &g_cb, 10, 0, 0x100), PM4(5, IT_DRAW_INDEX_OFFSET_2, 0), 1, 10, 0, 0x20);
	PACKET("indirect args", C3(DCB_SET_BASE_INDIRECT_ARGS, &g_cb, 1, 0x0000000700000017ull), PM4(4, IT_SET_BASE, 0) | 2, 1,
	       0x10, 7);

	const u64 modifier = 0x60394607ull; // all three offsets, stage 3
	PACKET("indexed indirect draw", C3(DCB_DRAW_INDEX_INDIRECT, &g_cb, 0x40, modifier), PM4(5, IT_DRAW_INDEX_INDIRECT, 0),
	       0x40, 0x0111010f, 0x10000113, 0);
	PACKET("indirect draw", C3(DCB_DRAW_INDIRECT, &g_cb, 0x40, modifier), PM4(5, IT_DRAW_INDIRECT, 0), 0x40, 0x10f, 0x113,
	       2);
	PACKET("multi indirect draw", C7(DCB_DRAW_INDIRECT_MULTI, &g_cb, 0x80, 1, 10, 0x0000000900000007ull, 16, 0x04000519),
	       PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000008, PM4(10, IT_DRAW_INDIRECT_MULTI, 0), 0x80, 0x8e, 0x280,
	       0xc8000090, 10, 4, 9, 16, 0x22, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000000);
	PACKET("multi indexed indirect draw",
	       C7(DCB_DRAW_INDEX_INDIRECT_MULTI, &g_cb, 0x80, 0, 10, 0x0000000900000007ull, 16, 0xa0018002ull),
	       PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000005, PM4(10, IT_DRAW_INDEX_INDIRECT_MULTI, 0), 0x80,
	       0x01120280, 0x280, 0x10000280, 10, 4, 9, 16, 0, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc6000000);
	PACKET("dcb dispatch indirect", C3(DCB_DISPATCH_INDIRECT, &g_cb, 0x20, 0xffff), PM4(3, IT_DISPATCH_INDIRECT, 0), 0x20,
	       0xa079);
	PACKET("acb dispatch indirect", C3(ACB_DISPATCH_INDIRECT, &g_cb, 0x0000000300000040ull, 8),
	       PM4(4, IT_DISPATCH_INDIRECT, 0), 0x40, 3, 0x49);
}

// --- Synchronization ---

static void TestSync(void) {
	PACKET("addressed event", C3(DCB_EVENT_WRITE, &g_cb, 0x38, 0x000000010000000full), PM4(4, IT_EVENT_WRITE, 0), 0x138, 8,
	       1);
	PACKET("event 7", C3(DCB_EVENT_WRITE, &g_cb, 7, 0), PM4(2, IT_EVENT_WRITE, 0), 0x407);
	PACKET("event 0x14", C3(DCB_EVENT_WRITE, &g_cb, 0x14, 0), PM4(2, IT_EVENT_WRITE, 0), 0x14);
	PACKET("acb event 7", C3(ACB_EVENT_WRITE, &g_cb, 7, 0), PM4(2, IT_EVENT_WRITE, 0), 0x407);
	PACKET("acb event 0x2a", C3(ACB_EVENT_WRITE, &g_cb, 0x2a, ADDR_A), PM4(2, IT_EVENT_WRITE, 0), 0x2a);

	u32* acquire = g_cb.up;
	PACKET("acquire mem", C7(DCB_ACQUIRE_MEM, &g_cb, 1, 0, 0x4000, 0x0000001234567801ull, 0x1000, 0x100),
	       PM4(8, IT_ACQUIRE_MEM, 0), 0x80000000, 0x11, 0, 0x12345678, 0, 0x10, 0xc000);
	PACKET("acquire mem, db flush", C7(DCB_ACQUIRE_MEM, &g_cb, 0, 0x04000040, 0x100b, ADDR_A, 0x10, 0x200000),
	       PM4(8, IT_ACQUIRE_MEM, 0), 0x04004040, 0xfffffffe, 0xff, 1, 0, 0xffff, 1);
	PACKET("acb acquire mem", C5(ACB_ACQUIRE_MEM, &g_cb, 5, 0x1000, 0x100, 0x40), PM4(8, IT_ACQUIRE_MEM, 0), 0, 1, 0, 0x10,
	       0, 4, 5);
	EXPECT_INT("acquire engine", C2(ACQUIRE_MEM_SET_ENGINE, acquire, 0), 0);
	EXPECT_EQ("engine cleared", acquire[1], 0);
	EXPECT_INT("acquire engine on a branch", C2(ACQUIRE_MEM_SET_ENGINE, g_branch, 1), AGC_ERROR_INVALID_PACKET);

	u32* cond = g_cb.up;
	PACKET("cond exec", C3(DCB_COND_EXEC, &g_cb, 0x0000000200000013ull, 0x4005), PM4(5, IT_COND_EXEC, 0), 0x10, 2, 0, 5);
	PACKET("acb cond exec", C3(ACB_COND_EXEC, &g_cb, 0x40, 3), PM4(5, IT_COND_EXEC, 0), 0x40, 0, 0, 3);
	EXPECT_INT("cond exec end", C2(COND_EXEC_PATCH_END, cond, cond + 12), 0);
	EXPECT_EQ("skips to the end", cond[4], 7);
	EXPECT_INT("cond exec address", C2(COND_EXEC_PATCH_ADDRESS, cond, 0x0000000a00000020ull), 0);
	EXPECT_WORDS("patched cond exec", cond + 1, 0x20, 0xa, 0, 7);
	EXPECT_INT("async cond exec end", C2(ASYNC_COND_EXEC_PATCH_END, cond, cond + 6), 0);
	EXPECT_INT("async cond exec address", C2(ASYNC_COND_EXEC_PATCH_ADDRESS, cond, 0x44), 0);
	EXPECT_WORDS("async patched cond exec", cond + 1, 0x44, 0, 0, 1);
	EXPECT_INT("cond exec end on a branch", C2(COND_EXEC_PATCH_END, g_branch, g_branch), AGC_ERROR_INVALID_PACKET);

	PACKET("acb jump", C4(ACB_JUMP, &g_cb, 2, 0x0000000b00000105ull, 0x123456), PM4(4, IT_INDIRECT_BUFFER, 0), 0x104, 0xb,
	       0x2f923456);
	u32* jump = g_cb.up;
	PACKET("dcb jump", C5(DCB_JUMP, &g_cb, 1, 1, 0x0000000b00000105ull, 0x10), PM4(4, IT_INDIRECT_BUFFER, 0), 0x104, 0xb,
	       0x1f300010);
	EXPECT_INT("jump target", C3(JUMP_PATCH, jump, 0x0000000c00000200ull, 0x77), 0);
	EXPECT_WORDS("patched jump", jump + 1, 0x200, 0xc, 0x1f300077);
	EXPECT_INT("jump target (0300)", C6(JUMP_PATCH_0300, jump, 3, 0x0000000d00000300ull, 0x99, 0, 0), 0);
	EXPECT_WORDS("patched jump (0300)", jump + 1, 0x300, 0xd, 0x3f300099);
	EXPECT_INT("jump patch on a nop", C3(JUMP_PATCH, g_release[0], 0, 0), AGC_ERROR_INVALID_PACKET);

	u32* rewind = g_cb.up;
	PACKET("dcb rewind", C2(DCB_REWIND, &g_cb, 1), PM4(2, IT_REWIND, 0), 0x80000000);
	PACKET("acb rewind", C3(ACB_REWIND, &g_cb, 0, 1), PM4(2, IT_REWIND, 0), 0x01000000);
	EXPECT_INT("rewind state", C2(REWIND_PATCH, rewind + 2, 1), 0);
	EXPECT_EQ("rewind set", rewind[3], 0x81000000);
	EXPECT_INT("async rewind state", C2(ASYNC_REWIND_PATCH, rewind, 0), 0);
	EXPECT_EQ("rewind cleared", rewind[1], 0);
	EXPECT_INT("rewind patch on a jump", C2(REWIND_PATCH, jump, 1), AGC_ERROR_INVALID_PACKET);

	PACKET_N("semaphore signal", 11, C5(DCB_MEM_SEMAPHORE, &g_cb, ADDR_A, 1, 1, 6), PM4(4, IT_SET_UCONFIG_REG, 0),
	         USERDATA_2, 0xc9011234, 0x5679, PM4(3, IT_NOP, 0));
	EXPECT_WORDS("semaphore signal packet", g_cb.up - 4, PM4(4, IT_MEM_SEMAPHORE, 0), 0x5678, 0x1234, 0xc0110000);
	PACKET("acb semaphore wait", C5(ACB_MEM_SEMAPHORE, &g_cb, ADDR_A, 0, 0, 7), PM4(4, IT_SET_UCONFIG_REG, 0), USERDATA_2,
	       0xc9021234, 0x5679, PM4(4, IT_MEM_SEMAPHORE, 0), 0x5678, 0x1234, 0xe0000000, PM4(3, IT_SET_UCONFIG_REG, 0),
	       USERDATA_2, 0xc9000000);
	PACKET("dcb semaphore wait", C5(DCB_MEM_SEMAPHORE, &g_cb, ADDR_A, 0, 0, 7), PM4(4, IT_SET_UCONFIG_REG, 0), USERDATA_2,
	       0xc9021234, 0x5679, PM4(4, IT_MEM_SEMAPHORE, 0), 0x5678, 0x1234, 0xe0000000, PM4(3, IT_SET_UCONFIG_REG, 1),
	       USERDATA_2, 0xc9000000);
	EXPECT_EQ("semaphore with another op", C5(DCB_MEM_SEMAPHORE, &g_cb, ADDR_A, 0, 0, 5), 0);

	u32* wait = g_cb.up;
	PACKET("dcb wait", C9(DCB_WAIT_REG_MEM, &g_cb, 0, 3, 1, 2, ADDR_A, 0x1111222233334444ull, 0xffff0000ffff0000ull, 0x123),
	       PM4(4, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc8011234, 0x5679, PM4(7, IT_WAIT_REG_MEM, 0), 0x04000113, 0x5678,
	       0x1234, 0x33334444, 0xffff0000, 0x12, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc8000000);
	u32* wait64 = g_cb.up;
	PACKET("acb wait, 64-bit",
	       C8(ACB_WAIT_REG_MEM, &g_cb, 1, 5, 1, ADDR_A, 0x1111222233334444ull, 0xffff0000ffff0000ull, 0x200000),
	       PM4(4, IT_SET_UCONFIG_REG, 0), USERDATA_2, 0xc8021234, 0x5679, PM4(9, IT_WAIT_REG_MEM_64, 0), 0x02000015, 0x5678,
	       0x1234, 0x33334444, 0x11112222, 0xffff0000, 0xffff0000, 0xffff, PM4(3, IT_SET_UCONFIG_REG, 0), USERDATA_2,
	       0xc8000000);
	EXPECT_EQ("wait of another size", C9(DCB_WAIT_REG_MEM, &g_cb, 2, 3, 0, 0, ADDR_A, 0, 0, 0), 0);
	EXPECT_INT("wait address", C2(WAIT_PATCH_ADDRESS, wait, 0x0000555500009999ull), 0);
	EXPECT_INT("wait reference", C2(WAIT_PATCH_REFERENCE, wait, 0x7700000077ull), 0);
	EXPECT_INT("wait compare", C2(WAIT_PATCH_COMPARE, wait, 6), 0);
	EXPECT_WORDS("patched wait", wait, PM4(4, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc8015555, 0x9999,
	             PM4(7, IT_WAIT_REG_MEM, 0), 0x04000116, 0x9998, 0x5555, 0x77, 0xffff0000, 0x12);
	EXPECT_INT("64-bit wait address", C2(WAIT_PATCH_ADDRESS, wait64, 0x0000000100000014ull), 0);
	EXPECT_INT("64-bit wait reference", C2(WAIT_PATCH_REFERENCE, wait64, 0x5555555566666666ull), 0);
	EXPECT_WORDS("patched 64-bit wait", wait64 + 2, 0xc8020001, 0x14, PM4(9, IT_WAIT_REG_MEM_64, 0), 0x02000015, 0x10, 1,
	             0x66666666, 0x11112222);
	EXPECT_INT("wait patch on a semaphore", C2(WAIT_PATCH_ADDRESS, wait - 11, 0), AGC_ERROR_INVALID_PACKET);
	EXPECT_INT("wait patch on a jump", C2(WAIT_PATCH_COMPARE, jump, 1), AGC_ERROR_INVALID_PACKET);

	PACKET("predication", C6(DCB_SET_PREDICATION, &g_cb, 1, 5, 1, 0x000000010000001full, 0), PM4(4, IT_SET_PREDICATION, 0),
	       0x51100, 0x10, 1);
	PACKET("stall the parser", C1(DCB_STALL_PARSER, &g_cb), PM4(2, IT_PFP_SYNC_ME, 0), 0);
}

// --- Moving data ---

static void TestData(void) {
	PACKET("dcb prime utcl2", C5(DCB_PRIME_UTCL2, &g_cb, 5, 1, 0x000000010000c123ull, 0x4001), PM4(5, IT_PRIME_UTCL2, 0),
	       0x4000000d, 0xc000, 1, 1);
	PACKET("acb prime utcl2", C5(ACB_PRIME_UTCL2, &g_cb, 5, 1, 0x000000010000c123ull, 2), PM4(5, IT_PRIME_UTCL2, 0), 0xd,
	       0xc000, 1, 2);

	PACKET("acb dma", C10(ACB_DMA_DATA, &g_cb, 1, 2, 0x0000000300000400ull, 0x14, 1, 0x1234, 0x123, 1, 1),
	       PM4(7, IT_DMA_DATA, 0), 0x04102000, 0x30174, 0, 0x400, 3, 0xc4000123);
	u32* dma = g_cb.up;
	PACKET("dcb dma", C12(DCB_DMA_DATA, &g_cb, 1, 0xc, 3, 0x0000000400000800ull, 0x64, 2, 0x1234, 0x0fffffff, 0, 1, 1),
	       PM4(7, IT_DMA_DATA, 0), 0x86004001, 0x30158, 0, 0x800, 4, 0xafffffff);
	PACKET("dcb dma from memory", C12(DCB_DMA_DATA, &g_cb, 0, 0, 0, 0x10, 0, 0, 0x0000000500000020ull, 4, 1, 0, 0),
	       PM4(7, IT_DMA_DATA, 0), 0, 0x20, 5, 0x10, 0, 0x40000004);
	EXPECT_INT("dma destination", C2(DMA_PATCH_DST, dma, 0x0000000500000900ull), 0);
	EXPECT_INT("dma source", C2(DMA_PATCH_SRC, dma, 0x0000000600000a00ull), 0);
	EXPECT_WORDS("patched dma", dma + 2, 0xa00, 6, 0x900, 5);
	EXPECT_INT("dma patch on a jump", C2(DMA_PATCH_DST, g_branch, 0), AGC_ERROR_INVALID_PACKET);

	PACKET("acb copy", C9(ACB_COPY_DATA, &g_cb, 5, 1, 0x0000000600000010ull, 4, 2, 0x0000000700000020ull, 1, 1),
	       PM4(6, IT_COPY_DATA, 0), 0x02114504, 0x20, 7, 0x10, 6);
	PACKET("dcb copy", C9(DCB_COPY_DATA, &g_cb, 0xb, 0, 0x10, 9, 0, 0x20, 0, 0), PM4(6, IT_COPY_DATA, 0), 0x40000504, 0x20,
	       0, 0x10, 0);

	const u32 data[3] = {0x11, 0x22, 0x33};
	PACKET("acb write", C8(ACB_WRITE_DATA, &g_cb, 5, 1, 0x0000000800000033ull, data, 3, 1, 1), PM4(7, IT_WRITE_DATA, 0),
	       0x02110500, 0x33, 8, 0x11, 0x22, 0x33);
	PACKET("acb write to a register", C8(ACB_WRITE_DATA, &g_cb, 0, 0, 0x50, data, 1, 0, 1), PM4(5, IT_WRITE_DATA, 0), 0,
	       0x50, 0, 0x11);
	EXPECT_EQ("acb write, nothing", C8(ACB_WRITE_DATA, &g_cb, 5, 0, 0x50, data, 0, 0, 0), 0);
	EXPECT_EQ("acb write, too much", C8(ACB_WRITE_DATA, &g_cb, 5, 0, 0x50, data, 0x3ffe, 0, 0), 0);
	EXPECT_EQ("acb write, no data", C8(ACB_WRITE_DATA, &g_cb, 5, 0, 0x50, 0, 1, 0, 0), 0);
	u32* write = g_cb.up;
	PACKET("dcb write", C8(DCB_WRITE_DATA, &g_cb, 5, 2, 0x0000000900000047ull, data, 2, 0, 1), PM4(6, IT_WRITE_DATA, 0),
	       0x44100200, 0x44, 9, 0x11, 0x22);
	EXPECT_EQ("dcb write, too much", C8(DCB_WRITE_DATA, &g_cb, 5, 0, 0x50, data, 0x3ffe, 0, 0), 0);
	EXPECT_EQ("dcb write, far too much", C8(DCB_WRITE_DATA, &g_cb, 5, 0, 0x50, data, 0xffffffffu, 0, 0), 0);
	EXPECT_INT("write address", C2(WRITE_DATA_PATCH, write, 0x0000000a00000050ull), 0);
	EXPECT_WORDS("patched write", write + 2, 0x50, 0xa);
	EXPECT_INT("write patch on a jump", C2(WRITE_DATA_PATCH, g_branch, 0), AGC_ERROR_INVALID_PACKET);

	PACKET("lod stats", C8(DCB_GET_LOD_STATS, &g_cb, 2, 0x0000000100000047ull, 0x1000, 0x1ff, 1, 1, 0x1ab),
	       PM4(5, IT_GET_LOD_STATS, 0), 0x1000, 0x40, 1, 0x200ffeac);

	PACKET("push marker", C3(DCB_PUSH_MARKER, &g_cb, "abcdefg", 0), PM4(3, IT_NOP, 0xb), 0x64636261, 0x00676665);
	PACKET("set marker", C3(DCB_SET_MARKER, &g_cb, "abc", 0), PM4(2, IT_NOP, 0xb), 0x00636261);
	PACKET("acb push marker", C3(ACB_PUSH_MARKER, &g_cb, "abcd", 0), PM4(3, IT_NOP, 0xb), 0x64636261, 0);
	PACKET("acb set marker", C3(ACB_SET_MARKER, &g_cb, 0, 0), PM4(2, IT_NOP, 0xb), 0);
	PACKET("pop marker", C1(DCB_POP_MARKER, &g_cb), PM4(2, IT_NOP, 0xc), 0);
	PACKET("acb pop marker", C1(ACB_POP_MARKER, &g_cb), PM4(2, IT_NOP, 0xc), 0);
}

// --- Packet helpers ---

static void TestPacketHelpers(void) {
	u32 p[16];
	Fill(p, 16, 0);
	p[0] = PM4(5, IT_SET_SH_REG, 0);
	EXPECT_EQ("packet size", C1(GET_PACKET_SIZE, p), 5);
	p[0] = 0xffff1000u; // a NOP whose count is 0x3fff
	EXPECT_EQ("one-dword nop", C1(GET_PACKET_SIZE, p), 1);
	p[0] = PM4(5, IT_SET_SH_REG, 3);
	EXPECT_INT("predicate", C2(SET_PACKET_PREDICATION, p, 1), 0);
	EXPECT_EQ("predicated", p[0], PM4(5, IT_SET_SH_REG, 3) | 1);
	EXPECT_INT("set nop", C1(SET_NOP, p), 0);
	EXPECT_EQ("a nop now", p[0], 0xc0031001u);
	C2(SET_PACKET_PREDICATION, p, 2);
	EXPECT_EQ("not predicated", p[0], 0xc0031000u);

	p[0] = PM4(2, IT_NOP, 0);
	p[2] = PM4(3, IT_NOP, 0);
	p[5] = PM4(4, IT_NOP, 0);
	p[9] = PM4(2, IT_NOP, 0);
	EXPECT_INT("range predication", C3(SET_RANGE_PREDICATION, p, p + 9, 1), 0);
	EXPECT(
	    "range predicated", p[0] == (PM4(2, IT_NOP, 0) | 1) && p[2] == (PM4(3, IT_NOP, 0) | 1) &&
	                            p[5] == (PM4(4, IT_NOP, 0) | 1) && p[9] == PM4(2, IT_NOP, 0) && p[1] == 0);
	EXPECT_INT("empty range", C3(SET_RANGE_PREDICATION, p + 9, p, 1), 0);
	EXPECT_EQ("empty range untouched", p[9], PM4(2, IT_NOP, 0));
	C3(SET_RANGE_PREDICATION, p, p + 9, 0);
	EXPECT_EQ("range cleared", p[5], PM4(4, IT_NOP, 0));

	u64 addr      = 1;
	u64 range[2]  = {1, 1};
	p[0]          = PM4(6, IT_NOP, 0);
	EXPECT_INT("payload address", C3(PAYLOAD_ADDRESS, &addr, p, 1), 0);
	EXPECT_EQ("payload after two dwords", addr, (u64)(p + 2));
	C3(PAYLOAD_ADDRESS, &addr, p, 0);
	EXPECT_EQ("payload after the header", addr, (u64)(p + 1));
	EXPECT_INT("payload range", C3(PAYLOAD_RANGE, range, p, 1), 0);
	EXPECT(
	    "range after two dwords", range[0] == (u64)(p + 2) && range[1] == 16);
	C3(PAYLOAD_RANGE, range, p, 0);
	EXPECT("range after the header", range[0] == (u64)(p + 1) && range[1] == 20);
	p[0] = 0xffff1000u;
	C3(PAYLOAD_ADDRESS, &addr, p, 0);
	EXPECT_EQ("no payload", addr, 0);
	C3(PAYLOAD_RANGE, range, p, 0);
	EXPECT("no range", range[0] == 0 && range[1] == 0);
}

// --- Queues: resets, context state, workloads, flips ---

static u64 g_stream_desc[4];

static void TestQueue(void) {
	PACKET("acb reset", C2(ACB_RESET_QUEUE, &g_cb, 0x2), PM4(3, IT_SET_UCONFIG_REG, 0), USERDATA_2, 0xce000002);
	PACKET("acb reset with a flush", C2(ACB_RESET_QUEUE, &g_cb, 0x40), PM4(3, IT_SET_UCONFIG_REG, 0), USERDATA_2, 0xce000040,
	       PM4(8, IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0xc1);
	PACKET("acb reset with a full flush", C2(ACB_RESET_QUEUE, &g_cb, 0x100), PM4(3, IT_SET_UCONFIG_REG, 0), USERDATA_2,
	       0xce000100, PM4(8, IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0xc3a1);
	PACKET("dcb reset", C3(DCB_RESET_QUEUE, &g_cb, 0x7f, 0), PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xce00007f,
	       PM4(2, IT_NUM_INSTANCES, 0), 1, PM4(3, IT_SET_UCONFIG_REG_INDEX, 0), 0x20000243, 0x480, PM4(3, IT_INDEX_BASE, 0),
	       0, 0, PM4(2, IT_INDEX_BUFFER_SIZE, 0), 0xffffffff, PM4(4, IT_SET_BASE, 0) | 2, 1, 0, 0, PM4(4, IT_SET_BASE, 0), 1,
	       0, 0, PM4(8, IT_ACQUIRE_MEM, 0), 0x86007fc0, 0xfffffffe, 0xff, 1, 0, 0x19, 0xc3e1);
	PACKET("dcb reset, pop", C3(DCB_RESET_QUEUE, &g_cb, 0x400, 0), PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xce000400);

	const u32 op_hdr = PM4(5, IT_NOP, 0x1a), nop8 = PM4(8, IT_NOP, 0), nop9 = PM4(9, IT_NOP, 0);
	PACKET("context clear", C2(DCB_CONTEXT_STATE_OP, &g_cb, 0), op_hdr, 0, 0, 0, 0);
	PACKET("context push", C2(DCB_CONTEXT_STATE_OP, &g_cb, 1), op_hdr, 1, 0, 0, 0, nop8, 0, 0, 0, 0, 0, 0, 0, nop9, 0, 0,
	       0, 0, 0, 0, 0, 0, PM4(3, IT_NOP, 0), 0, 0, PM4(2, IT_NOP, 0), 0);
	PACKET("context pop", C2(DCB_CONTEXT_STATE_OP, &g_cb, 2), PM4(3, IT_NOP, 0x1a), 2, 0, PM4(5, IT_NOP, 0), 0, 0, 0, 0,
	       nop8, 0, 0, 0, 0, 0, 0, 0, nop9, 0, 0, 0, 0, 0, 0, 0, 0, PM4(2, IT_NOP, 0), 0);
	PACKET_N("context push and clear", 32, C2(DCB_CONTEXT_STATE_OP, &g_cb, 3), op_hdr, 3);
	EXPECT_WORDS("context push and clear's clear", g_cb.up - 5, PM4(5, IT_NOP, 0), 0, 0, 0, 0);
	EXPECT_EQ("unknown context op", C2(DCB_CONTEXT_STATE_OP, &g_cb, 4), 0);

	// Workload streams.
	EXPECT_INT("stream 0", C2(REGISTER_WORKLOAD_STREAM, 0, g_stream_desc), AGC_DRIVER_ERROR_INVALID_VALUE);
	EXPECT_INT("stream 32", C2(REGISTER_WORKLOAD_STREAM, 32, g_stream_desc), AGC_DRIVER_ERROR_INVALID_VALUE);
	EXPECT_INT("stream without a description", C2(REGISTER_WORKLOAD_STREAM, 3, 0), AGC_DRIVER_ERROR_INVALID_ARG);
	EXPECT_INT("stream 3", C2(REGISTER_WORKLOAD_STREAM, 3, g_stream_desc), 0);
	EXPECT_INT("stream 3 again", C2(REGISTER_WORKLOAD_STREAM, 3, g_stream_desc), AGC_DRIVER_ERROR_INVALID_VALUE);
	EXPECT_INT("stream 4", C2(REGISTER_WORKLOAD_STREAM, 4, g_stream_desc), 0);

	const u32 ids[2] = {1, 40};
	u32*      active = g_cb.up;
	PACKET_N("workloads active", 18, C4(DCB_WORKLOADS_ACTIVE, &g_cb, 3, ids, 2), PM4(4, IT_SET_UCONFIG_REG, 1), USERDATA_2,
	         0xcc000003, 2, PM4(5, IT_WRITE_DATA, 1), 0x06010000, 0xc343, 0, 0x100, PM4(9, IT_ATOMIC_MEM, 0), 0x40000267);
	EXPECT_WORDS("workloads active, mask", active + 13, 2, 0x100, 0, 0, 0);
	const u64 slot3 = active[11] | ((u64)active[12] << 32);
	EXPECT("workload slot", slot3 != 0 && (slot3 & 7) == 0);
	u32* complete = g_cb.up;
	PACKET_N("workload complete", 12, C3(DCB_WORKLOAD_COMPLETE, &g_cb, 3, 40), PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2,
	         0xcd000503, PM4(9, IT_ATOMIC_MEM, 0), 0x40000275, LO(slot3), HI(slot3), 0xffffffff, 0xfffffeff, 0, 0, 0);
	(void)complete;
	u32* acb_active = g_cb.up;
	PACKET_N("acb workloads active", 18, C4(ACB_WORKLOADS_ACTIVE, &g_cb, 4, ids, 1), PM4(4, IT_SET_UCONFIG_REG, 0),
	         USERDATA_2, 0xcc000004, 2, PM4(5, IT_WRITE_DATA, 0), 0x06010000, 0xc343, 0, 0, PM4(9, IT_ATOMIC_MEM, 0),
	         0x00000267, LO(slot3 + 8), HI(slot3 + 8), 2, 0);
	(void)acb_active;
	PACKET("acb workload complete", C3(ACB_WORKLOAD_COMPLETE, &g_cb, 4, 0), PM4(3, IT_SET_UCONFIG_REG, 0), USERDATA_2,
	       0xcd000004, PM4(9, IT_ATOMIC_MEM, 0), 0x00000275, LO(slot3 + 8), HI(slot3 + 8), 0xfffffffe, 0xffffffff, 0, 0, 0);
	const u32 twice[2] = {5, 5}, big[1] = {64};
	EXPECT_EQ("unregistered stream", C4(DCB_WORKLOADS_ACTIVE, &g_cb, 5, ids, 1), 0);
	EXPECT_EQ("a workload twice", C4(DCB_WORKLOADS_ACTIVE, &g_cb, 3, twice, 2), 0);
	EXPECT_EQ("workload 64", C4(DCB_WORKLOADS_ACTIVE, &g_cb, 3, big, 1), 0);
	EXPECT_EQ("no workloads", C4(DCB_WORKLOADS_ACTIVE, &g_cb, 3, ids, 0), 0);
	EXPECT_EQ("complete workload 64", C3(DCB_WORKLOAD_COMPLETE, &g_cb, 3, 64), 0);
	EXPECT_EQ("complete on an unregistered stream", C3(DCB_WORKLOAD_COMPLETE, &g_cb, 6, 1), 0);

	// Flips need an open VideoOut port; waiting for a buffer nobody shows doesn't.
	EXPECT_EQ("flip without a port", C5(DCB_SET_FLIP, &g_cb, 1, 0, 1, 0), 0);
	PACKET_N("wait for no buffer", 32, C3(DCB_WAIT_UNTIL_SAFE, &g_cb, 1, -1), PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2,
	         0xcb00001f, PM4(9, IT_NOP, 0));
	EXPECT_WORDS("wait for no buffer, end", g_cb.up - 20, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xcb00003f,
	             PM4(17, IT_NOP, 0));
	EXPECT_EQ("wait for a buffer without a port", C3(DCB_WAIT_UNTIL_SAFE, &g_cb, 1, 0), 0);
}

// --- Shaders ---

struct Reg {
	u32 offset;
	u32 value;
};
struct Specials {
	struct Reg ge_cntl;
	struct Reg stages;
	u32        dispatch_modifier;
	u16        user_data_start, user_data_end;
	u32        draw_modifier[2];
	struct Reg out_prim;
	struct Reg user_vgpr;
};
struct UserData {
	u16* direct;
	void* sharp[4];
	u16  eud, srt, direct_count;
	u16  sharp_count[4];
	u16  pad;
};
struct Shader {
	u32              file_header, version;
	struct UserData* user_data;
	const void*      code;
	struct Reg*      cx;
	struct Reg*      sh;
	struct Specials* specials;
	u32*             in;
	u32*             out;
	u32              header_size, shader_size, ecb, target, num_in;
	u16              scratch, num_out, special_sizes;
	u8               type, num_cx, num_sh, pad[3];
};
// A shader as it is in the file: pointers relative to where they are.
struct ShaderFile {
	struct Shader   h;
	struct UserData ud;
	u16             direct[2];
	struct Reg      sh[3];
	struct Reg      cx[1];
	struct Specials sp;
	u32             in[2];
	u32             out[1];
};
#define REL(field, target) ((void*)((u64)(target) - (u64)&(field)))

static struct ShaderFile g_file;
static struct Shader     g_gs, g_hs, g_front, g_back, g_fused;
static struct Specials   g_gs_sp, g_hs_sp, g_front_sp, g_back_sp;
static struct Reg        g_gs_cx[5], g_front_sh[4], g_back_sh[6], g_scratch[6];
static u32               g_ps_in[4], g_gs_out[3];

static void MakeFile(u8 type) {
	memset(&g_file, 0, sizeof(g_file));
	struct ShaderFile* f = &g_file;
	f->h.file_header     = 0x34333231;
	f->h.version         = 0x18;
	f->h.type            = type;
	f->h.user_data       = REL(f->h.user_data, &f->ud);
	f->h.cx              = REL(f->h.cx, f->cx);
	f->h.sh              = REL(f->h.sh, f->sh);
	f->h.specials        = REL(f->h.specials, &f->sp);
	f->h.in              = REL(f->h.in, f->in);
	f->h.out             = REL(f->h.out, f->out);
	f->h.num_cx          = 1;
	f->h.num_sh          = 3;
	f->h.num_in          = 2;
	f->h.num_out         = 1;
	f->ud.direct         = REL(f->ud.direct, f->direct);
	f->ud.direct_count   = 2;
	f->sh[0]             = (struct Reg) {0x8, 0x10};       // SPI_SHADER_PGM_LO_PS: 0x1000 past the code
	f->sh[1]             = (struct Reg) {0x9, 0xab000000}; // SPI_SHADER_PGM_HI_PS
	f->sh[2]             = (struct Reg) {0xa, 5};
}

static void TestShaders(void) {
	struct Shader* dst = 0;
	MakeFile(1); // kPs
	EXPECT_INT("create shader", C3(CREATE_SHADER, &dst, &g_file.h, 0x0000001234000000ull), 0);
	EXPECT_EQ("the shader is its header", (u64)dst, (u64)&g_file.h);
	EXPECT_EQ("code", (u64)g_file.h.code, 0x0000001234000000ull);
	EXPECT_EQ("user data", (u64)g_file.h.user_data, (u64)&g_file.ud);
	EXPECT_EQ("cx registers", (u64)g_file.h.cx, (u64)g_file.cx);
	EXPECT_EQ("sh registers", (u64)g_file.h.sh, (u64)g_file.sh);
	EXPECT_EQ("specials", (u64)g_file.h.specials, (u64)&g_file.sp);
	EXPECT_EQ("input semantics", (u64)g_file.h.in, (u64)g_file.in);
	EXPECT_EQ("output semantics", (u64)g_file.h.out, (u64)g_file.out);
	EXPECT_EQ("direct resources", (u64)g_file.ud.direct, (u64)g_file.direct);
	EXPECT_EQ("no sharps", (u64)g_file.ud.sharp[0], 0);
	EXPECT_WORDS("program address", g_file.sh, 0x8, 0x12340010, 0x9, 0xab000000, 0xa, 5);
	MakeFile(1);
	C3(CREATE_SHADER, &dst, &g_file.h, 0x0000010000000000ull);
	EXPECT_WORDS("program address, high byte", g_file.sh, 0x8, 0x00000010, 0x9, 0xab000001);
	MakeFile(0); // kCs has its address in COMPUTE_PGM_LO
	EXPECT_INT("compute shader without its address", C3(CREATE_SHADER, &dst, &g_file.h, 0x1000), AGC_ERROR_INVALID_SHADER_PROGRAM);
	MakeFile(1);
	g_file.sh[1].offset = 0x20;
	EXPECT_INT("program address without its high half", C3(CREATE_SHADER, &dst, &g_file.h, 0x1000), AGC_ERROR_INVALID_SHADER_PROGRAM);
	MakeFile(4); // kGsFront: no program address to patch
	EXPECT_INT("front half", C3(CREATE_SHADER, &dst, &g_file.h, 0x1000), 0);
	EXPECT_EQ("front half's registers", g_file.sh[0].value, 0x10);

	// Fusing a geometry shader's halves.
	memset(&g_front, 0, sizeof(g_front));
	memset(&g_back, 0, sizeof(g_back));
	g_front.type     = 4; // kGsFront
	g_back.type      = 6; // kGsBack
	g_front.specials = &g_front_sp;
	g_back.specials  = &g_back_sp;
	g_front_sp.stages = (struct Reg) {0x2d5, 0x00400000};
	g_back_sp.stages  = (struct Reg) {0x2d5, 0x00400000};
	g_front.code      = (const void*)0x0000002000003400ull;
	g_back.code       = (const void*)0x0000002000005600ull;
	g_front.user_data = (struct UserData*)0x1234;
	g_front.sh        = g_front_sh;
	g_front.num_sh    = 4;
	g_back.sh         = g_back_sh;
	g_back.num_sh     = 6;
	const struct Reg front_sh[4] = {{0x80, 0x1111}, {0x80, 0x3333}, {0x8a, 0x40000005}, {0x8b, 0xf0050002}};
	const struct Reg back_sh[6]  = {{0x80, 0x2222}, {0xc8, 0x77}, {0xc9, 0x12345677}, {0x80, 0x4444}, {0x8a, 0x20000003},
	                                {0x8b, 0x10020000}};
	memcpy(g_front_sh, front_sh, sizeof(front_sh));
	memcpy(g_back_sh, back_sh, sizeof(back_sh));
	u64 size_align[2] = {0, 0};
	EXPECT_INT("fused size", C3(GET_FUSED_SHADER_SIZE, size_align, &g_front, &g_back), 0);
	EXPECT("fused size and alignment", size_align[0] == 48 && size_align[1] == 4);
	g_file.h.type = 1; // kPs
	EXPECT_INT("fused size of a pixel shader", C3(GET_FUSED_SHADER_SIZE, size_align, &g_file.h, &g_back),
	           AGC_ERROR_INVALID_SHADER_HALVES);

	EXPECT_INT("fuse into scratch", C4(FUSE_SHADER_HALVES, &g_fused, &g_front, &g_back, g_scratch), 0);
	EXPECT_EQ("fused type", g_fused.type, 2);
	EXPECT_EQ("fused registers in scratch", (u64)g_fused.sh, (u64)g_scratch);
	EXPECT_EQ("fused code is the back half's", (u64)g_fused.code, 0x0000002000005600ull);
	EXPECT_EQ("fused user data is the front half's", (u64)g_fused.user_data, 0x1234);
	EXPECT_WORDS("fused registers", g_scratch, 0x80, 0x1111, 0xc8, 0x20000034, 0xc9, 0x12345600, 0x80, 0x3333, 0x8a,
	             0x40000005, 0x8b, 0xf0060002);
	EXPECT_EQ("back half untouched", g_back_sh[5].value, 0x10020000);
	EXPECT_INT("fuse in place (0200)", C4(FUSE_SHADER_HALVES_0200, &g_fused, &g_front, &g_back, 0), 0);
	EXPECT_EQ("fused in place", (u64)g_fused.sh, (u64)g_back_sh);
	EXPECT_EQ("0200: no user data", (u64)g_fused.user_data, 0);
	EXPECT_WORDS("fused registers (0200)", g_back_sh, 0x80, 0x1111, 0xc8, 0x20000034, 0xc9, 0x12345600, 0x80, 0x3333, 0x8a,
	             0x40000005, 0x8b, 0x10060002);
	g_back_sp.stages.value = 0;
	EXPECT_INT("halves that disagree", C4(FUSE_SHADER_HALVES, &g_fused, &g_front, &g_back, g_scratch),
	           AGC_ERROR_INVALID_SHADER_HALVES);
	EXPECT_INT("halves of different kinds", C4(FUSE_SHADER_HALVES, &g_fused, &g_back, &g_back, g_scratch),
	           AGC_ERROR_INVALID_SHADER_HALVES);

	// Primitive state.
	memset(&g_gs, 0, sizeof(g_gs));
	memset(&g_hs, 0, sizeof(g_hs));
	g_gs.type     = 2;
	g_gs.specials = &g_gs_sp;
	g_hs.type     = 3;
	g_hs.specials = &g_hs_sp;
	g_gs_sp.ge_cntl   = (struct Reg) {0x25b, 0x1234};
	g_gs_sp.stages    = (struct Reg) {0x2d5, 0x00400000};
	g_gs_sp.out_prim  = (struct Reg) {0x29b, 7};
	g_gs_sp.user_vgpr = (struct Reg) {0x262, 5};
	g_hs_sp.stages    = (struct Reg) {0x2d5, 0x10};
	g_hs_sp.out_prim  = (struct Reg) {0x29b, 2};
	g_hs_sp.user_vgpr = (struct Reg) {0x262, 9};
	struct Reg cx[2], uc[3];
	EXPECT_INT("prim state", C5(CREATE_PRIM_STATE, cx, uc, 0, &g_gs, 3), 0);
	EXPECT_WORDS("prim state cx", cx, 0x2d5, 0x00400000, 0x29b, 1);
	EXPECT_WORDS("prim state uc", uc, 0x25b, 0x1234, 0x262, 5, 0x242, 3);
	C5(CREATE_PRIM_STATE, cx, uc, 0, &g_gs, 17);
	EXPECT_EQ("legacy rect list", cx[1].value, 4);
	C5(CREATE_PRIM_STATE, cx, uc, 0, &g_gs, 1);
	EXPECT_EQ("point list", cx[1].value, 0);
	C5(CREATE_PRIM_STATE, cx, uc, &g_hs, &g_gs, 4);
	EXPECT_WORDS("prim state with hull shader", cx, 0x2d5, 0x00400010, 0x29b, 2);
	EXPECT_EQ("hull shader's user vgprs", uc[1].value, 9);
	g_gs_sp.stages.value = 0x00400020;
	C5(CREATE_PRIM_STATE, cx, uc, 0, &g_gs, 3);
	EXPECT_EQ("geometry shader's own primitive", cx[1].value, 7);
	EXPECT_INT("no registers", C5(CREATE_PRIM_STATE, 0, 0, 0, 0, 3), 0);
	cx[0] = (struct Reg) {0x2d5, 0x00400000};
	cx[1] = (struct Reg) {0x29b, 1};
	uc[2] = (struct Reg) {0x242, 3};
	EXPECT_INT("update prim state", C3(UPDATE_PRIM_STATE, cx, uc, 7), 0);
	EXPECT("updated", cx[1].value == 3 && uc[2].value == 7);
	cx[0].value = 4;
	C3(UPDATE_PRIM_STATE, cx, uc, 1);
	EXPECT("kept with a tessellation stage", cx[1].value == 3 && uc[2].value == 1);

	// Oversubscription, with the factor in xmm0.
	typedef u64 (*FnF)(u64, u64, u64, float);
	const FnF  over = (FnF)K(GET_GS_OVERSUBSCRIPTION);
	struct Reg regs[2];
	g_gs.cx       = g_gs_cx;
	g_gs.num_cx   = 5;
	g_gs_sp.stages.value = 0x00400000;
	g_gs_cx[0]    = (struct Reg) {0x291, 4u << 11u}; // VGT_GS_ONCHIP_CNTL
	g_gs_cx[1]    = (struct Reg) {0x2d3, 8};         // GE_NGG_SUBGRP_CNTL
	g_gs_cx[2]    = (struct Reg) {0x1b1, 3u << 2u};  // SPI_VS_OUT_CONFIG
	g_gs_cx[3]    = (struct Reg) {0x207, 1u << 21u}; // PA_CL_VS_OUT_CNTL
	g_gs_cx[4]    = (struct Reg) {0x1ff, 64};        // GE_MAX_OUTPUT_PER_SUBGROUP
	EXPECT_INT("no budget", over((u64)regs, (u64)&g_gs, 0, 0.5f), 0);
	EXPECT_WORDS("no oversubscription", regs, 0x260, 0, 0x81, 0);
	over((u64)regs, (u64)&g_gs, 0xffffffffu, 0.5f);
	EXPECT_WORDS("full oversubscription", regs, 0x260, 0x7ff, 0x81, 0x007f0000);
	over((u64)regs, (u64)&g_gs, 0x10000, 0.5f);
	EXPECT_WORDS("oversubscribed exports", regs, 0x260, 0x7ff, 0x81, 0x00200000);
	g_gs_cx[2].value = 7u << 2u;
	over((u64)regs, (u64)&g_gs, 0x10000, 0.5f);
	EXPECT_WORDS("oversubscribed vertices", regs, 0x260, 0x3ff, 0x81, 0x007f0000);
	over((u64)regs, (u64)&g_gs, 0x10000, 0.0f);
	EXPECT_WORDS("no factor", regs, 0x260, 0, 0x81, 0);
	g_gs_cx[4].value = 0;
	EXPECT_INT("no output per subgroup", over((u64)regs, (u64)&g_gs, 0x10000, 0.5f), 0);
	g_gs_cx[4].value = 64;
	over((u64)regs, (u64)&g_gs, 0x10000, -100.0f);
	EXPECT_WORDS("a negative factor", regs, 0x260, 0, 0x81, 0);

	// Interpolants: flat, missing, f16 and f16 with high defaults.
	struct Shader ps;
	memset(&ps, 0, sizeof(ps));
	ps.type      = 1;
	ps.in        = g_ps_in;
	ps.num_in    = 4;
	g_ps_in[0]   = 0x20400005;
	g_ps_in[1]   = 9;
	g_ps_in[2]   = 0x00100007;
	g_ps_in[3]   = 0x40200008;
	g_gs.out     = g_gs_out;
	g_gs.num_out = 3;
	g_gs_out[0]  = 0x00000305;
	g_gs_out[1]  = 0x00100407;
	g_gs_out[2]  = 0x00200508;
	struct Reg map[32];
	EXPECT_INT("interpolants", C3(CREATE_INTERPOLANT_MAPPING, map, &g_gs, &ps), 0);
	EXPECT_WORDS("interpolants", map, 0x191, 0x603, 0x192, 0x20, 0x193, 0x01180004, 0x194, 0x02280025, 0x195, 4);
	EXPECT_WORDS("identity after them", map + 31, 0x1b0, 31);
	EXPECT_INT("interpolants 2", C3(CREATE_INTERPOLANT_MAPPING2, map, &g_gs, &ps), 0);
	EXPECT_WORDS("interpolants 2", map, 0x191, 0x603, 0x192, 0x20, 0x193, 0x01180004, 0x194, 0x02280105, 0x195, 4);
	EXPECT_INT("no pixel shader", C3(CREATE_INTERPOLANT_MAPPING, map, &g_gs, 0), 0);
	EXPECT_WORDS("identity", map, 0x191, 0, 0x192, 1);
}

// --- Register defaults ---

struct Defaults {
	struct Reg** tbl[4];
	u32          count_regs[4];
	u32*         types;
	u32          count;
	u32          pad;
};

static void TestDefaults(void) {
	struct Defaults* i0 = (struct Defaults*)C1(GET_DEFAULTS_INTERNAL, 0);
	EXPECT("internal defaults", i0 != 0);
	if (i0 == 0) return;
	EXPECT("internal v0 counts", i0->count_regs[0] == 1 && i0->count_regs[1] == 12 && i0->count_regs[2] == 0 &&
	                                 i0->count_regs[3] == 4 && i0->count == 15);
	EXPECT_EQ("internal v0 has no table 2", (u64)i0->tbl[2], 0);
	EXPECT("internal v0 first register", i0->tbl[0][0]->offset == 0x1b5 && i0->tbl[0][0]->value == 1);
	EXPECT("internal v0 table 1", i0->tbl[1][4]->offset == 0x27d && i0->tbl[1][4]->value == 0x4ff);
	EXPECT_EQ("internal v0 table 3", i0->tbl[3][1]->offset, 0x26e);
	EXPECT("internal v0 types", i0->types[0] == 0xf58fea31 && i0->types[42] == 0x929fd95d && i0->types[43] == 0x00040c07 &&
	                                i0->types[44] == 0);
	EXPECT_EQ("the same again", C1(GET_DEFAULTS_INTERNAL, 0), (u64)i0);
	struct Defaults* i1 = (struct Defaults*)C1(GET_DEFAULTS_INTERNAL, 1);
	EXPECT("version 1 has its own", i1 != 0 && i1 != i0 && i1->tbl[0][0] == i0->tbl[0][0]);
	struct Defaults* i13 = (struct Defaults*)C1(GET_DEFAULTS_INTERNAL, 13);
	EXPECT("internal v13", i13 != 0 && i13 != i0 && i13->count == 24 && i13->count_regs[0] == 8);
	EXPECT_EQ("versions past 13", C1(GET_DEFAULTS_INTERNAL, 99), (u64)i13);

	struct Defaults* p0 = (struct Defaults*)C1(GET_DEFAULTS, 0);
	EXPECT("public defaults", p0 != 0 && p0 != i0);
	if (p0 == 0) return;
	EXPECT("public v0 counts", p0->count_regs[0] == 523 && p0->count_regs[1] == 161 && p0->count_regs[2] == 43 &&
	                               p0->count_regs[3] == 0 && p0->tbl[3] == 0 && p0->count == 150);
	EXPECT("public v0 registers", p0->tbl[0][0]->offset == 0x202 && p0->tbl[0][0]->value == 0x00cc0010 &&
	                                  p0->tbl[0][1]->offset == 0x109 && p0->tbl[0][1]->value == 8);
	EXPECT_EQ("public v0 types", p0->types[0], 0xe24f806d);
	struct Defaults* p11 = (struct Defaults*)C1(GET_DEFAULTS, 11);
	struct Defaults* p13 = (struct Defaults*)C1(GET_DEFAULTS, 13);
	EXPECT("public v13 is v11's", p11 && p13 && p11 != p13 && p13->count == 137 && p13->count_regs[0] == 488 &&
	                                  p13->tbl[0][0] == p11->tbl[0][0] && p13->types == p11->types);
}

// --- AgcDriver ---

struct KernelEvent {
	u64   ident;
	short filter;
	u16   flags;
	u32   fflags;
	i64   data;
	void* udata;
};

static void TestDriver(void) {
	EXPECT_INT("agr submit", C1(AGR_SUBMIT_DCB, 0), AGC_DRIVER_ERROR_FAILED);
	EXPECT_INT("agr multi submit", C3(AGR_SUBMIT_MULTI_DCBS, 0, 0, 0), AGC_DRIVER_ERROR_FAILED);
	u32 sizes[1] = {4};
	u64 acbs[1]  = {0};
	EXPECT_INT("empty acb submit", C4(SUBMIT_MULTI_ACBS, 0x20, acbs, sizes, 0), AGC_DRIVER_ERROR_EMPTY_SUBMIT);
	EXPECT_INT("acb submit without buffers", C4(SUBMIT_MULTI_ACBS, 0x20, 0, sizes, 1), KERNEL_EINVAL);
	EXPECT_INT("acb submit of nothing", C4(SUBMIT_MULTI_ACBS, 0x20, acbs, sizes, 1), 0);
	struct KernelEvent ev;
	memset(&ev, 0, sizeof(ev));
	ev.data = 0x123456789ll;
	EXPECT_EQ("eq context id", C1(GET_EQ_CONTEXT_ID, &ev), 0x12345);
	EXPECT_INT("tf ring", C2(SET_TF_RING, 0x1000, 0x2000), 0);
	EXPECT_INT("hs offchip", C3(SET_HS_OFFCHIP_PARAM, 1, 2, 3), 0);
	static const char* const registration[] = {"U9ueyEhSkF4", "F0ZXt5q0ZTA", "F0Y42t-3e18", "uJziRsODk1c",
	                                           "X-Nm5KLREeg", "W5z4eZrjEas", "ZLJk9r2+2Aw", "pWLG7WOpVcw"};
	for (u32 i = 0; i < 8; i++) {
		EXPECT_EQ("resource registration", (u32)C1(registration[i], 0), NO_RESOURCE_REGISTRATION);
	}
	u64 need = 5;
	EXPECT_EQ("registration memory", (u32)C1(QUERY_REGISTRATION_MEMORY, &need), NO_RESOURCE_REGISTRATION);
	EXPECT_EQ("needs none", need, 0);
}

// --- Grow callbacks ---

struct Grow {
	int        mode; // 0 moves to `next`, 1 fails, 2 says yes without room, 3 builds a nop in `nested`, then moves
	int        calls;
	u32        asked;
	void*      user;
	u32*       next;
	u32        next_dw;
	struct Cb* nested;
	u64        nested_packet;
};
static _Bool GrowCallback(struct Cb* cb, u32 num_dw, void* user) {
	struct Grow* g = (struct Grow*)user;
	g->calls++;
	g->asked = num_dw;
	g->user  = user;
	if (g->mode == 1) return 0;
	if (g->mode == 2) return 1;
	if (g->mode == 3) g->nested_packet = C2(CB_NOP, g->nested, 6);
	cb->bottom = cb->up = g->next;
	cb->top = cb->down = g->next + g->next_dw;
	return 1;
}

static u32 g_small[64], g_big[1024], g_small2[16], g_big2[256];

static void GrowInit(struct Cb* cb, struct Grow* g, u32 room) {
	CbInit(cb, g_small, room);
	cb->callback = GrowCallback;
	cb->user     = g;
}

static void TestGrow(void) {
	struct Grow g;
	struct Cb   cb;
	memset(&g, 0, sizeof(g));
	g.next    = g_big;
	g.next_dw = 1024;
	GrowInit(&cb, &g, 16);
	EXPECT_EQ("fits", C2(CB_NOP, &cb, 10), (u64)g_small);
	EXPECT_EQ("no call yet", g.calls, 0);
	const u64 wait =
	    C9(DCB_WAIT_REG_MEM, &cb, 0, 3, 1, 2, ADDR_A, 0x1111222233334444ull, 0xffff0000ffff0000ull, 0x123);
	EXPECT_EQ("grown: called once", g.calls, 1);
	EXPECT_EQ("asked for the packet", g.asked, 14);
	EXPECT_EQ("with its user data", (u64)g.user, (u64)&g);
	EXPECT_EQ("packet in the new buffer", wait, (u64)g_big);
	EXPECT_EQ("cursor after it", (u64)cb.up, (u64)(g_big + 14));
	EXPECT_WORDS("the wait, after growing", wait, PM4(4, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc8011234, 0x5679,
	             PM4(7, IT_WAIT_REG_MEM, 0), 0x04000113, 0x5678, 0x1234, 0x33334444, 0xffff0000, 0x12,
	             PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc8000000);

	// Twelve arguments, six on the stack, survive the callback.
	g.next = g_big + 100;
	GrowInit(&cb, &g, 4);
	const u64 release =
	    C12(CB_RELEASE_MEM, &cb, 0x14, 0x100, 1, 2, ADDR_A, 2, 0x1122334455667788ull, 0, 0, 0, 0xfabcdef1);
	EXPECT_EQ("release, grown", release, (u64)(g_big + 100));
	EXPECT_WORDS("release, after growing", release, PM4(8, IT_RELEASE_MEM, 0), 0x04300514, 0x40010000, 0x5678, 0x1234,
	             0x55667788, 0x11223344, 0x02bcdef1);
	g.next = g_big + 120;
	GrowInit(&cb, &g, 4);
	const u64 branch = C12(CB_BRANCH, &cb, 2, 3, 0x000000120000000full, 0x1122334455667788ull, 0x99aabbccddeeff00ull, 1,
	                       ADDR_B, 0x12345, 2, 0x0000000d00000107ull, 7);
	EXPECT_EQ("branch, grown", branch, (u64)(g_big + 120));
	EXPECT_WORDS("branch, after growing", branch, PM4(14, IT_INDIRECT_BUFFER, 0), 0x302, 0x8, 0x12, 0x55667788, 0x11223344,
	             0xddeeff00, 0x99aabbcc, 0xdef01234, 0xabc, 0x10012345, 0x104, 0xd, 0x20000007);

	// A callback that fails, and one that makes no room.
	g.mode = 1;
	GrowInit(&cb, &g, 4);
	int calls = g.calls;
	EXPECT_EQ("growth fails", C2(CB_NOP, &cb, 8), 0);
	EXPECT_EQ("called", g.calls, calls + 1);
	EXPECT_EQ("cursor kept", (u64)cb.up, (u64)g_small);
	g.mode = 2;
	EXPECT_EQ("no room made", C2(CB_NOP, &cb, 8), 0);
	EXPECT_EQ("called again", g.calls, calls + 2);
	EXPECT_EQ("asked", g.asked, 8);

	// Reserved dwords are kept free.
	g.mode = 0;
	g.next = g_big + 200;
	GrowInit(&cb, &g, 10);
	cb.reserved = 3;
	EXPECT_EQ("fits beside the reserve", C2(CB_NOP, &cb, 7), (u64)g_small);
	calls = g.calls;
	EXPECT_EQ("into the reserve: grows", C2(CB_NOP, &cb, 1), (u64)(g_big + 200));
	EXPECT_EQ("asked with the reserve", g.asked, 4);
	EXPECT_EQ("once", g.calls, calls + 1);

	// No callback.
	CbInit(&cb, g_small, 4);
	EXPECT_EQ("no callback", C2(CB_NOP, &cb, 5), 0);

	// A callback that builds a packet in a buffer that grows too.
	struct Grow g2;
	struct Cb   nested;
	memset(&g2, 0, sizeof(g2));
	g2.next    = g_big2;
	g2.next_dw = 256;
	CbInit(&nested, g_small2, 4);
	nested.callback = GrowCallback;
	nested.user     = &g2;
	g.mode          = 3;
	g.nested        = &nested;
	g.next          = g_big + 300;
	GrowInit(&cb, &g, 2);
	const u64 dispatch = C5(CB_DISPATCH, &cb, 1, 2, 3, 0);
	EXPECT_EQ("nested: outer packet", dispatch, (u64)(g_big + 300));
	EXPECT_WORDS("nested: dispatch", dispatch, PM4(5, IT_DISPATCH_DIRECT, 0), 1, 2, 3, 0x41);
	EXPECT_EQ("nested: inner callback ran", g2.calls, 1);
	EXPECT_EQ("nested: inner packet", g.nested_packet, (u64)g_big2);
	EXPECT_EQ("nested: inner header", g_big2[0], PM4(6, IT_NOP, 0));
	g.mode = 0;
}

// --- Running command buffers ---

struct Packet {
	u32* addr;
	u32  dw;
	u32  flags;
};
static u32 g_t[16];
static u8  g_attr[80];         // a VideoOutBufferAttribute2
static u64 g_bufs[16];         // four VideoOutBuffers: data, metadata, reserved[2]
static u32 g_fb[4][64 * 64];   // what they show
static u64 g_value;
static u32 g_cond;
static u32 g_run[1024], g_then[64], g_else[64];

static void Submit(const struct Cb* cb) {
	struct Packet p = {cb->bottom, Used(cb), 0};
	EXPECT_INT("submit", C1(SUBMIT_DCB, &p), 0);
}
static void FlipStatus(u64* count, i64* arg, int* buffer) {
	u8 st[128];
	memset(st, 0, sizeof(st));
	C2(VIDEO_OUT_GET_FLIP_STATUS, 1, st);
	memcpy(count, st, 8);
	memcpy(arg, st + 24, 8);
	memcpy(buffer, st + 56, 4);
}

static void TestRun(void) {
	struct Cb cb;
	const u32 a[2] = {0xa1, 0xa2}, b[2] = {0xb1, 0xb2}, code[1] = {0xc0de};
	CbInit(&cb, g_run, 1024);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[0], a, 2, 0, 0);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[2], b, 2, 1, 0); // both to one address
	Submit(&cb);
	EXPECT("write data", g_t[0] == 0xa1 && g_t[1] == 0xa2);
	EXPECT("write data to one address", g_t[2] == 0xb2 && g_t[3] == 0);

	// A branch picks a buffer by a compare.
	struct Cb then_cb, else_cb;
	const u32 seven[1] = {0x7e57}, eleven[1] = {0xe15e};
	CbInit(&then_cb, g_then, 64);
	C8(DCB_WRITE_DATA, &then_cb, 5, 0, &g_t[4], seven, 1, 0, 0);
	CbInit(&else_cb, g_else, 64);
	C8(DCB_WRITE_DATA, &else_cb, 5, 0, &g_t[5], eleven, 1, 0, 0);
	CbInit(&cb, g_run, 1024);
	g_value = 1;
	C12(CB_BRANCH, &cb, 2, 3, &g_value, ~0ull, 1, 0, g_then, Used(&then_cb), 0, g_else, Used(&else_cb));
	Submit(&cb);
	EXPECT("branch: then", g_t[4] == 0x7e57 && g_t[5] == 0);
	g_t[4]  = 0;
	g_value = 0;
	Submit(&cb);
	EXPECT("branch: else", g_t[4] == 0 && g_t[5] == 0xe15e);
	g_t[5] = 0;
	CbInit(&cb, g_run, 1024);
	C12(CB_BRANCH, &cb, 1, 3, &g_value, ~0ull, 1, 0, g_then, Used(&then_cb), 0, g_else, Used(&else_cb));
	Submit(&cb);
	EXPECT("branch without an else", g_t[4] == 0 && g_t[5] == 0);

	// COND_EXEC skips what follows while its dword is 0.
	g_cond = 0;
	CbInit(&cb, g_run, 1024);
	C3(DCB_COND_EXEC, &cb, &g_cond, 5);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[6], code, 1, 0, 0);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[7], code, 1, 0, 0);
	Submit(&cb);
	EXPECT("cond exec skips", g_t[6] == 0 && g_t[7] == 0xc0de);
	g_cond = 1;
	g_t[7] = 0;
	Submit(&cb);
	EXPECT("cond exec runs", g_t[6] == 0xc0de && g_t[7] == 0xc0de);

	// The driver's blocks are skipped whole.
	CbInit(&cb, g_run, 1024);
	const u32 ids[1] = {2};
	C2(DCB_CONTEXT_STATE_OP, &cb, 1);
	C2(DCB_CONTEXT_STATE_OP, &cb, 2);
	C2(DCB_CONTEXT_STATE_OP, &cb, 3);
	C2(DCB_CONTEXT_STATE_OP, &cb, 2);
	C3(DCB_RESET_QUEUE, &cb, 0x47f, 0);
	C4(DCB_WORKLOADS_ACTIVE, &cb, 3, ids, 1);
	C3(DCB_WORKLOAD_COMPLETE, &cb, 3, 2);
	C3(DCB_WAIT_UNTIL_SAFE, &cb, 1, -1);
	C5(DCB_MEM_SEMAPHORE, &cb, &g_value, 0, 0, 6);
	C3(DCB_PUSH_MARKER, &cb, "marker", 0);
	C1(DCB_POP_MARKER, &cb);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[8], code, 1, 0, 0);
	Submit(&cb);
	EXPECT_EQ("after the driver's blocks", g_t[8], 0xc0de);

	// Flips, on both queues, to buffers registered on the main port.
	u64 count0 = 0, count = 0;
	i64 arg    = 0;
	int buffer = -5;
	EXPECT_INT("video out", C4(VIDEO_OUT_OPEN, 255, 0, 0, 0), 1);
	C8(SET_BUFFER_ATTRIBUTE2, g_attr, 0x80000000u, 0, 64, 64, 0, 0, 0);
	for (u32 i = 0; i < 4; i++) g_bufs[i * 4] = (u64)g_fb[i];
	EXPECT_INT("display buffers", C8(REGISTER_BUFFERS2, 1, 0, 0, g_bufs, 4, g_attr, 0, 0), 0);
	FlipStatus(&count0, &arg, &buffer);
	EXPECT("no flips yet", count0 == 0 && arg == -1 && buffer == -1);
	CbInit(&cb, g_run, 1024);
	u32* flip = cb.up;
	EXPECT_EQ("flip", C5(DCB_SET_FLIP, &cb, 1, 2, 1, 0xf11f), (u64)flip);
	EXPECT_EQ("flip size", Used(&cb), 64);
	const u64 label = flip[13] | ((u64)flip[14] << 32);
	EXPECT_WORDS("flip packet", flip, PM4(4, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xc7010117, 0, PM4(6, IT_WRITE_DATA, 1),
	             0x06010000, 0xc343, 0, 0xf11f, 0, PM4(8, IT_RELEASE_MEM, 0), 0x06200504, 0x42010000, LO(label), HI(label), 1,
	             0, 1, PM4(46, IT_NOP, 0));
	EXPECT("flip label", label != 0 && (label & 7) == 0 && *(volatile u64*)label == 0);
	u32* safe = cb.up;
	C3(DCB_WAIT_UNTIL_SAFE, &cb, 1, 2);
	EXPECT_WORDS("wait until safe", safe, PM4(3, IT_SET_UCONFIG_REG, 1), USERDATA_2, 0xcb000002, PM4(9, IT_WAIT_REG_MEM_64, 0),
	             0x06000113, LO(label), HI(label), 0, 0, 0xffffffff, 0xffffffff, 0x40, PM4(3, IT_SET_UCONFIG_REG, 1),
	             USERDATA_2, 0xcb000022, PM4(17, IT_NOP, 0));
	EXPECT_EQ("wait until safe size", Used(&cb), 96);
	u32* flip3 = cb.up;
	C5(DCB_SET_FLIP, &cb, 1, 3, 1, -2);
	EXPECT_EQ("buffer 3's label", flip3[13] | ((u64)flip3[14] << 32), label + 8);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_t[9], code, 1, 0, 0);
	EXPECT_EQ("flip 16", C5(DCB_SET_FLIP, &cb, 1, 16, 0, 0), 0);
	EXPECT_EQ("flip -3", C5(DCB_SET_FLIP, &cb, 1, -3, 0, 0), 0);
	EXPECT_EQ("flip on port 2", C5(DCB_SET_FLIP, &cb, 2, 0, 0, 0), 0);
	Submit(&cb);
	FlipStatus(&count, &arg, &buffer);
	EXPECT_EQ("two flips", count, count0 + 2);
	EXPECT_EQ("the last flip's argument", (u64)arg, (u64)-2);
	EXPECT_INT("showing buffer 3", buffer, 3);
	EXPECT_EQ("and what follows runs", g_t[9], 0xc0de);

	CbInit(&cb, g_run, 1024);
	EXPECT_WORDS("compute flip", C5(ACB_SET_FLIP, &cb, 1, -1, 1, 7), PM4(4, IT_SET_UCONFIG_REG, 0), USERDATA_2, 0xc70101ff,
	             0, PM4(6, IT_WRITE_DATA, 0), 0x06010000, 0xc343, 0, 7, 0, PM4(8, IT_RELEASE_MEM, 0), 0x0620062f, 0x02010000,
	             0, 0, 0, 0, 1, PM4(46, IT_NOP, 0));
	C8(ACB_WRITE_DATA, &cb, 5, 0, &g_t[10], code, 1, 0, 0);
	struct Packet p = {cb.bottom, Used(&cb), 0};
	EXPECT_INT("acb submit", C2(SUBMIT_ACB, 0x20, &p), 0);
	FlipStatus(&count, &arg, &buffer);
	EXPECT_EQ("compute flip shown", count, count0 + 3);
	EXPECT_EQ("its argument", (u64)arg, 7);
	EXPECT_INT("showing none", buffer, -1);
	EXPECT_EQ("compute write", g_t[10], 0xc0de);
	u64 acbs[1]  = {(u64)cb.bottom};
	u32 sizes[1] = {Used(&cb)};
	g_t[10]      = 0;
	EXPECT_INT("multi acb submit", C4(SUBMIT_MULTI_ACBS, 0x21, acbs, sizes, 1), 0);
	FlipStatus(&count, &arg, &buffer);
	EXPECT("multi acb submit ran", count == count0 + 4 && g_t[10] == 0xc0de);

	// A flip grows its buffer like any packet.
	struct Grow g;
	memset(&g, 0, sizeof(g));
	g.next    = g_big + 400;
	g.next_dw = 128;
	GrowInit(&cb, &g, 16);
	EXPECT_EQ("flip, grown", C5(DCB_SET_FLIP, &cb, 1, 0, 0, 0), (u64)(g_big + 400));
	EXPECT_EQ("asked for the flip", g.asked, 64);
}

// --- GPU waits: WAIT_REG_MEM, MEM_SEMAPHORE and REWIND hold their submission and their queue ---

#define USLEEP "1jfXLRVzisc"
static volatile u64 g_label64, g_sem;
static volatile u32 g_label32, g_w[8];
static u32 g_wait_cb[256], g_wait_cb2[64], g_wait_acb[64];

static void TestWaits(void) {
	struct Cb cb, cb2, acb;
	const u32 code[1] = {0xc0de};
	// A 64-bit wait for a label the CPU writes later: what follows it, and the queue's next
	// submission, run only once the label matches. Any system call lets the GPU look again.
	g_label64 = 0;
	CbInit(&cb, g_wait_cb, 256);
	C9(DCB_WAIT_REG_MEM, &cb, 1, 3, 0, 0, &g_label64, 5, ~0ull, 0x10);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_w[0], code, 1, 0, 0);
	Submit(&cb);
	EXPECT_EQ("a wait holds what follows it", g_w[0], 0);
	CbInit(&cb2, g_wait_cb2, 64);
	C8(DCB_WRITE_DATA, &cb2, 5, 0, &g_w[1], code, 1, 0, 0);
	Submit(&cb2);
	EXPECT_EQ("and the queue's next submission", g_w[1], 0);
	CbInit(&acb, g_wait_acb, 64);
	C8(ACB_WRITE_DATA, &acb, 5, 0, &g_w[2], code, 1, 0, 0);
	struct Packet p = {acb.bottom, Used(&acb), 0};
	EXPECT_INT("acb submit", C2(SUBMIT_ACB, 0x20, &p), 0);
	EXPECT_EQ("a compute queue runs meanwhile", g_w[2], 0xc0de);
	g_label64 = 4;
	C1(USLEEP, 0);
	EXPECT_EQ("a value that doesn't match", g_w[0], 0);
	g_label64 = 5;
	C1(USLEEP, 0);
	EXPECT_EQ("the wait is over", g_w[0], 0xc0de);
	EXPECT_EQ("the next submission ran", g_w[1], 0xc0de);

	// 32 bits, through a mask, with >=.
	g_label32 = 0x100;
	CbInit(&cb, g_wait_cb, 256);
	C9(DCB_WAIT_REG_MEM, &cb, 0, 5, 0, 0, &g_label32, 3, 0xff, 0x10);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_w[3], code, 1, 0, 0);
	Submit(&cb);
	EXPECT_EQ("masked wait holds", g_w[3], 0);
	g_label32 = 0x203;
	C1(USLEEP, 0);
	EXPECT_EQ("masked wait passes", g_w[3], 0xc0de);

	// A semaphore wait on the graphics queue, signalled from a compute queue.
	g_sem = 0;
	CbInit(&cb, g_wait_cb, 256);
	C5(DCB_MEM_SEMAPHORE, &cb, &g_sem, 0, 0, 7);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_w[4], code, 1, 0, 0);
	Submit(&cb);
	EXPECT_EQ("semaphore wait holds", g_w[4], 0);
	CbInit(&acb, g_wait_acb, 64);
	C5(ACB_MEM_SEMAPHORE, &acb, &g_sem, 0, 0, 6);
	p.addr = acb.bottom;
	p.dw   = Used(&acb);
	EXPECT_INT("signal submit", C2(SUBMIT_ACB, 0x21, &p), 0);
	EXPECT_EQ("signalled: the wait is over", g_w[4], 0xc0de);
	EXPECT_EQ("and took the count", g_sem, 0);

	// REWIND waits until the CPU marks it valid.
	CbInit(&cb, g_wait_cb, 256);
	u32* rewind = cb.up;
	C2(DCB_REWIND, &cb, 0);
	C8(DCB_WRITE_DATA, &cb, 5, 0, &g_w[5], code, 1, 0, 0);
	Submit(&cb);
	EXPECT_EQ("rewind holds", g_w[5], 0);
	EXPECT_INT("rewind marked valid", C2(REWIND_PATCH, rewind, 1), 0);
	C1(USLEEP, 0);
	EXPECT_EQ("rewind passes", g_w[5], 0xc0de);
}

static void RunAll(void) {
	CbInit(&g_cb, g_mem, 16384);
	TestBasics();
	TestCb();
	TestDraws();
	TestSync();
	TestData();
	TestPacketHelpers();
	TestQueue();
	TestShaders();
	TestDefaults();
	TestDriver();
	TestGrow();
	TestRun();
	TestWaits();
	PutDec((u64)g_checks);
	Put(" checks, ");
	PutDec((u64)g_failed);
	Put(" failed\ndone\n");
	Flush();
}

void _start(void) {
	RunAll();
	IMPORTS->exit(g_failed);
	for (;;) {
	}
}
