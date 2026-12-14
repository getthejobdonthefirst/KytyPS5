// Instructions the PS5's CPU (AMD Zen 2) runs that Blink doesn't implement yet: MOVBE, BMI1 (ANDN,
// BEXTR, BLSI, BLSMSK, BLSR), F16C (VCVTPH2PS, VCVTPS2PH), AES-NI, SHA, SSE4a (EXTRQ, INSERTQ),
// XSAVEC, and AMD's CLZERO, MONITORX and MWAITX. Games built for the PS5 use these freely, and
// Blink raises SIGILL on them.
//
// CMakeLists.txt builds Blink's machine.c with its GetOp renamed to BlinkGetOp, so the GetOp
// below sees every opcode first, and avx.c with a call to KytyVexSpecial ahead of its own VEX
// dispatch.

#include <string.h>

#include "blink/bus.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/machine.h"
#include "blink/modrm.h"
#include "blink/rde.h"

nexgen32e_f BlinkGetOp(long op);

////////////////////////////////////////////////////////////////////////////////
// MOVBE

static u16 Bswap16(u16 x) {
  return (u16)(x >> 8 | x << 8);
}

static void OpMovbe(P) {
  if (IsModrmRegister(rde)) {
    OpUdImpl(m);  // MOVBE only has memory forms
  }
  if (!(Opcode(rde) & 1)) {  // 0F 38 F0: MOVBE reg, mem
    if (Rexw(rde)) {
      Put64(RegRexrReg(m, rde), __builtin_bswap64(Load64(ComputeReserveAddressRead8(A))));
    } else if (Osz(rde)) {
      Put16(RegRexrReg(m, rde), Bswap16((u16)Load16(ComputeReserveAddressRead(A, 2))));
    } else {
      Put64(RegRexrReg(m, rde), __builtin_bswap32((u32)Load32(ComputeReserveAddressRead4(A))));
    }
  } else {  // 0F 38 F1: MOVBE mem, reg
    if (Rexw(rde)) {
      Store64(ComputeReserveAddressWrite8(A), __builtin_bswap64(Get64(RegRexrReg(m, rde))));
    } else if (Osz(rde)) {
      Store16(ComputeReserveAddressWrite(A, 2), Bswap16(Get16(RegRexrReg(m, rde))));
    } else {
      Store32(ComputeReserveAddressWrite4(A), __builtin_bswap32(Get32(RegRexrReg(m, rde))));
    }
  }
}

// 0F 38 F0 / F1: MOVBE without an F2 prefix, CRC32 (Blink's) with one.
static void Op2f01Kyty(P) {
  if (!Rep(rde)) {
    OpMovbe(A);
  } else {
    Op2f01(A);
  }
}

////////////////////////////////////////////////////////////////////////////////
// BMI1

static void SetBmiFlags(struct Machine *m, u64 result, int bits, bool cf, bool zf) {
  u32 f = m->flags;
  f = SetFlag(f, FLAGS_CF, cf);
  f = SetFlag(f, FLAGS_ZF, zf);
  f = SetFlag(f, FLAGS_SF, (result >> (bits - 1)) & 1);
  f = SetFlag(f, FLAGS_OF, false);
  f = SetFlag(f, FLAGS_AF, false);
  m->flags = SetLazyParityByte(f, result);
}

static u64 LoadRm(P, int bits) {
  return bits == 64 ? (u64)Load64(GetModrmRegisterWordPointerRead8(A))
                    : (u32)Load32(GetModrmRegisterWordPointerRead4(A));
}

// VEX.LZ.0F38 F2 /r: ANDN r, vvvv, r/m = ~vvvv & r/m
static void OpAndn(P) {
  int bits = Rexw(rde) ? 64 : 32;
  u64 z = ~Get64(RegVreg(m, rde)) & LoadRm(A, bits);
  if (bits == 32) {
    z = (u32)z;
  }
  Put64(RegRexrReg(m, rde), z);
  SetBmiFlags(m, z, bits, false, !z);
}

// VEX.LZ.0F38 F3 /1 BLSR, /2 BLSMSK, /3 BLSI: vvvv = f(r/m)
static void OpBlsGroup(P) {
  int bits = Rexw(rde) ? 64 : 32;
  u64 x = LoadRm(A, bits), z;
  bool cf;
  switch (ModrmReg(rde)) {
    case 1:  // BLSR: clear the lowest set bit
      z = x & (x - 1);
      cf = !x;
      break;
    case 2:  // BLSMSK: mask up to and including the lowest set bit
      z = x ^ (x - 1);
      cf = !x;
      break;
    case 3:  // BLSI: isolate the lowest set bit
      z = x & -x;
      cf = !!x;
      break;
    default:
      OpUdImpl(m);
  }
  if (bits == 32) {
    z = (u32)z;
  }
  Put64(RegVreg(m, rde), z);
  // BLSMSK always clears ZF: its result can't be zero.
  SetBmiFlags(m, z, bits, cf, ModrmReg(rde) != 2 && !z);
}

// VEX.LZ.0F38 F7 /r without a prefix: BEXTR r, r/m, vvvv (start in bits 0-7, length in 8-15)
static void OpBextr(P) {
  int bits = Rexw(rde) ? 64 : 32;
  u64 x = LoadRm(A, bits);
  u64 control = Get64(RegVreg(m, rde));
  unsigned start = control & 255, len = (control >> 8) & 255;
  u64 z = start < (unsigned)bits ? x >> start : 0;
  if (len < 64) {
    z &= ((u64)1 << len) - 1;
  }
  Put64(RegRexrReg(m, rde), z);
  SetBmiFlags(m, z, bits, false, !z);
  m->flags = SetFlag(m->flags, FLAGS_SF, false);
}

// 0F 38 F7: BEXTR without a prefix, Blink's SHLX/SARX/SHRX with one.
static void Op2f7Kyty(P) {
  if (!Osz(rde) && !Rep(rde)) {
    OpBextr(A);
  } else {
    OpShx(A);
  }
}

////////////////////////////////////////////////////////////////////////////////
// Vector register helpers

static void GetSrcXmm(P, u8 out[16]) {
  if (IsModrmRegister(rde)) {
    memcpy(out, m->xmm[RexbRm(rde)], 16);
  } else {
    memcpy(out, ComputeReserveAddressRead(A, 16), 16);
  }
}

static void PutXmmZeroUpper(struct Machine *m, int r, const u8 x[16], bool vex) {
  memcpy(m->xmm[r], x, 16);
  if (vex) {
    memset(m->ymmh[r], 0, 16);
  }
}

////////////////////////////////////////////////////////////////////////////////
// F16C

static u32 HalfToFloat(u16 h) {
  u32 sign = (u32)(h & 0x8000) << 16;
  u32 exp = (h >> 10) & 31;
  u32 man = h & 0x3ff;
  if (exp == 0) {
    if (!man) {
      return sign;
    }
    int e = -1;  // a denormal half is a normal float
    do {
      e++;
      man <<= 1;
    } while (!(man & 0x400));
    return sign | (u32)(112 - e) << 23 | (man & 0x3ff) << 13;
  }
  if (exp == 31) {
    return man ? sign | 0x7fc00000 | man << 13  // NaN, made quiet
               : sign | 0x7f800000;
  }
  return sign | (exp + 112) << 23 | man << 13;
}

// rc: 0 nearest even, 1 down, 2 up, 3 toward zero (the MXCSR.RC encoding)
static u16 FloatToHalf(u32 f, int rc) {
  u16 sign = (f >> 16) & 0x8000;
  u32 exp = (f >> 23) & 255;
  u32 man = f & 0x7fffff;
  if (exp == 255) {
    return man ? sign | 0x7e00 | man >> 13 : sign | 0x7c00;
  }
  if (!exp && !man) {
    return sign;
  }
  // value = sig * 2^(e - 23)
  u64 sig = exp ? man | 0x800000 : man;
  int e = exp ? (int)exp - 127 : -126;
  // Count the value in units of the half's step at that exponent: 2^(e - 10) for normal
  // halves, 2^-24 for denormal ones.
  int q = e >= -14 ? e - 10 : -24;
  int s = q - (e - 23);  // always positive here
  u64 units, rest;
  int cmp;  // remainder against half a unit: -2 none, -1 less, 0 equal, 1 more
  if (s >= 40) {
    units = 0;
    cmp = -1;
  } else {
    units = sig >> s;
    rest = sig & (((u64)1 << s) - 1);
    u64 halfway = (u64)1 << (s - 1);
    cmp = !rest ? -2 : rest < halfway ? -1 : rest == halfway ? 0 : 1;
  }
  bool up;
  switch (rc) {
    case 0:
      up = cmp > 0 || (cmp == 0 && (units & 1));
      break;
    case 1:
      up = cmp != -2 && sign;
      break;
    case 2:
      up = cmp != -2 && !sign;
      break;
    default:
      up = false;
      break;
  }
  units += up;
  if (e < -14) {
    return sign | (u16)units;  // 0x400 units is the smallest normal half
  }
  if (units == 0x800) {
    units = 0x400;
    e++;
  }
  if (e > 15) {  // overflow: infinity or the largest finite half, by rounding direction
    bool to_inf = rc == 0 || (rc == 1 && sign) || (rc == 2 && !sign);
    return sign | (to_inf ? 0x7c00 : 0x7bff);
  }
  return sign | (u16)(e + 15) << 10 | (units & 0x3ff);
}

// VEX.66.0F38.W0 13 /r: VCVTPH2PS xmm/ymm, xmm/m64/m128
static void OpVcvtph2ps(P) {
  int n = Ymm(rde) ? 8 : 4;
  u8 src[16], out[32] = {0};
  if (IsModrmRegister(rde)) {
    memcpy(src, m->xmm[RexbRm(rde)], 16);
  } else {
    memcpy(src, ComputeReserveAddressRead(A, n * 2), n * 2);
  }
  for (int i = 0; i < n; i++) {
    Put32(out + i * 4, HalfToFloat(Get16(src + i * 2)));
  }
  memcpy(m->xmm[RexrReg(rde)], out, 16);
  memcpy(m->ymmh[RexrReg(rde)], out + 16, 16);
}

// VEX.66.0F3A.W0 1D /r ib: VCVTPS2PH xmm/m64/m128, xmm/ymm, imm8
static void OpVcvtps2ph(P) {
  int n = Ymm(rde) ? 8 : 4;
  int rc = (uimm0 & 4) ? (m->mxcsr >> 13) & 3 : uimm0 & 3;
  u8 src[32], out[16] = {0};
  memcpy(src, m->xmm[RexrReg(rde)], 16);
  memcpy(src + 16, m->ymmh[RexrReg(rde)], 16);
  for (int i = 0; i < n; i++) {
    Put16(out + i * 2, FloatToHalf(Get32(src + i * 4), rc));
  }
  if (IsModrmRegister(rde)) {
    PutXmmZeroUpper(m, RexbRm(rde), out, true);
  } else {
    memcpy(ComputeReserveAddressWrite(A, n * 2), out, n * 2);
  }
}

////////////////////////////////////////////////////////////////////////////////
// AES-NI

static u8 g_aes_sbox[256];
static u8 g_aes_inv_sbox[256];

static u8 GfMul(u8 a, u8 b) {
  u8 r = 0;
  while (b) {
    if (b & 1) {
      r ^= a;
    }
    a = (u8)(a << 1) ^ ((a >> 7) * 0x1b);
    b >>= 1;
  }
  return r;
}

static void InitAes(void) {
  if (g_aes_sbox[0]) {
    return;  // S(0) is 0x63
  }
  for (int x = 0; x < 256; x++) {
    u8 inv = 0;
    for (int y = 1; x && y < 256; y++) {
      if (GfMul((u8)x, (u8)y) == 1) {
        inv = (u8)y;
        break;
      }
    }
    u8 s = inv;
    for (int k = 1; k <= 4; k++) {
      s ^= (u8)(inv << k | inv >> (8 - k));
    }
    s ^= 0x63;
    g_aes_sbox[x] = s;
    g_aes_inv_sbox[s] = (u8)x;
  }
}

// The state is column-major: byte r + 4c is row r, column c.
static void AesShiftRows(u8 s[16], bool inverse) {
  u8 t[16];
  for (int c = 0; c < 4; c++) {
    for (int r = 0; r < 4; r++) {
      if (inverse) {
        t[r + 4 * ((c + r) & 3)] = s[r + 4 * c];
      } else {
        t[r + 4 * c] = s[r + 4 * ((c + r) & 3)];
      }
    }
  }
  memcpy(s, t, 16);
}

static void AesSubBytes(u8 s[16], bool inverse) {
  for (int i = 0; i < 16; i++) {
    s[i] = inverse ? g_aes_inv_sbox[s[i]] : g_aes_sbox[s[i]];
  }
}

static void AesMixColumns(u8 s[16], bool inverse) {
  static const u8 kForward[4] = {2, 3, 1, 1};
  static const u8 kInverse[4] = {14, 11, 13, 9};
  const u8 *k = inverse ? kInverse : kForward;
  for (int c = 0; c < 4; c++) {
    u8 a[4], *col = s + 4 * c;
    memcpy(a, col, 4);
    for (int r = 0; r < 4; r++) {
      col[r] = GfMul(a[r], k[0]) ^ GfMul(a[(r + 1) & 3], k[1]) ^ GfMul(a[(r + 2) & 3], k[2]) ^
               GfMul(a[(r + 3) & 3], k[3]);
    }
  }
}

static u32 AesSubWord(u32 w) {
  return g_aes_sbox[w & 255] | g_aes_sbox[(w >> 8) & 255] << 8 |
         g_aes_sbox[(w >> 16) & 255] << 16 | (u32)g_aes_sbox[w >> 24] << 24;
}

// One AES operation on 16 bytes. op is the low opcode byte: DB AESIMC, DC AESENC, DD AESENCLAST,
// DE AESDEC, DF AESDECLAST (map 2) or AESKEYGENASSIST (map 3).
static void AesBlock(int map, int op, const u8 state[16], const u8 key[16], u8 imm,
                     u8 out[16]) {
  u8 s[16];
  memcpy(s, state, 16);
  if (map == 3) {
    u32 x1 = AesSubWord(Get32(key + 4)), x3 = AesSubWord(Get32(key + 12));
    Put32(out, x1);
    Put32(out + 4, (x1 >> 8 | x1 << 24) ^ imm);
    Put32(out + 8, x3);
    Put32(out + 12, (x3 >> 8 | x3 << 24) ^ imm);
    return;
  }
  switch (op) {
    case 0xDB:
      memcpy(s, key, 16);
      AesMixColumns(s, true);
      memcpy(out, s, 16);
      return;
    case 0xDC:
    case 0xDD:
      AesShiftRows(s, false);
      AesSubBytes(s, false);
      if (op == 0xDC) {
        AesMixColumns(s, false);
      }
      break;
    default:
      AesShiftRows(s, true);
      AesSubBytes(s, true);
      if (op == 0xDE) {
        AesMixColumns(s, true);
      }
      break;
  }
  for (int i = 0; i < 16; i++) {
    out[i] = s[i] ^ key[i];
  }
}

// 66 0F 38 DB-DF and 66 0F 3A DF: the SSE forms, where the destination is also the state.
static void OpAesLegacy(P) {
  u8 key[16], out[16];
  if (!Osz(rde)) {
    OpUdImpl(m);
  }
  InitAes();
  GetSrcXmm(A, key);
  AesBlock(Opmap(rde), Opcode(rde), m->xmm[RexrReg(rde)], key, (u8)uimm0, out);
  memcpy(m->xmm[RexrReg(rde)], out, 16);
}

// The VEX forms: VAESENC xmm1, xmm2 (vvvv, the state), xmm3/m128 and friends; VAESIMC and
// VAESKEYGENASSIST take only the r/m operand. 256-bit forms (VAES) work lane by lane.
static void OpAesVex(P) {
  int lanes = Ymm(rde) ? 2 : 1;
  u8 state[32], key[32], out[32] = {0};
  InitAes();
  memcpy(state, m->xmm[Vreg(rde)], 16);
  memcpy(state + 16, m->ymmh[Vreg(rde)], 16);
  if (IsModrmRegister(rde)) {
    memcpy(key, m->xmm[RexbRm(rde)], 16);
    memcpy(key + 16, m->ymmh[RexbRm(rde)], 16);
  } else {
    memcpy(key, ComputeReserveAddressRead(A, lanes * 16), lanes * 16);
  }
  for (int i = 0; i < lanes; i++) {
    AesBlock(Opmap(rde), Opcode(rde), state + i * 16, key + i * 16, (u8)uimm0, out + i * 16);
  }
  memcpy(m->xmm[RexrReg(rde)], out, 16);
  memcpy(m->ymmh[RexrReg(rde)], out + 16, 16);
}

////////////////////////////////////////////////////////////////////////////////
// SHA

static u32 Rol32(u32 x, int n) {
  return x << n | x >> (32 - n);
}
static u32 Ror32(u32 x, int n) {
  return x >> n | x << (32 - n);
}

// Lane i of a register is bits 32i..32i+31, so lane 3 is the SDM's [127:96].
static void OpSha(P) {
  u8 a[16], b[16];
  u32 s1[4], s2[4], d[4];
  if (Osz(rde) || Rep(rde)) {
    OpUdImpl(m);
  }
  memcpy(a, m->xmm[RexrReg(rde)], 16);
  GetSrcXmm(A, b);
  for (int i = 0; i < 4; i++) {
    s1[i] = Get32(a + i * 4);
    s2[i] = Get32(b + i * 4);
  }
  if (Opmap(rde) == 3) {  // 0F 3A CC: SHA1RNDS4
    static const u32 kK[4] = {0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xCA62C1D6};
    int fn = uimm0 & 3;
    u32 va = s1[3], vb = s1[2], vc = s1[1], vd = s1[0], ve = 0;
    u32 w[4] = {s2[3], s2[2], s2[1], s2[0]};
    for (int i = 0; i < 4; i++) {
      u32 f = fn == 0   ? (vb & vc) ^ (~vb & vd)
              : fn == 2 ? (vb & vc) ^ (vb & vd) ^ (vc & vd)
                        : vb ^ vc ^ vd;
      u32 na = f + Rol32(va, 5) + w[i] + ve + kK[fn];
      ve = vd;
      vd = vc;
      vc = Rol32(vb, 30);
      vb = va;
      va = na;
    }
    d[3] = va, d[2] = vb, d[1] = vc, d[0] = vd;
  } else {
    switch (Opcode(rde)) {
      case 0xC8:  // SHA1NEXTE
        d[3] = s2[3] + Rol32(s1[3], 30), d[2] = s2[2], d[1] = s2[1], d[0] = s2[0];
        break;
      case 0xC9:  // SHA1MSG1
        d[3] = s1[1] ^ s1[3], d[2] = s1[0] ^ s1[2], d[1] = s2[3] ^ s1[1], d[0] = s2[2] ^ s1[0];
        break;
      case 0xCA: {  // SHA1MSG2
        u32 w16 = Rol32(s1[3] ^ s2[2], 1), w17 = Rol32(s1[2] ^ s2[1], 1);
        u32 w18 = Rol32(s1[1] ^ s2[0], 1), w19 = Rol32(s1[0] ^ w16, 1);
        d[3] = w16, d[2] = w17, d[1] = w18, d[0] = w19;
        break;
      }
      case 0xCB: {  // SHA256RNDS2, with the two message words in xmm0
        u32 v[8] = {s2[3], s2[2], s1[3], s1[2], s2[1], s2[0], s1[1], s1[0]};  // A..H
        u32 wk[2] = {Get32(m->xmm[0]), Get32(m->xmm[0] + 4)};
        for (int i = 0; i < 2; i++) {
          u32 ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
          u32 maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
          u32 sig0 = Ror32(v[0], 2) ^ Ror32(v[0], 13) ^ Ror32(v[0], 22);
          u32 sig1 = Ror32(v[4], 6) ^ Ror32(v[4], 11) ^ Ror32(v[4], 25);
          u32 t = ch + sig1 + wk[i] + v[7];
          u32 na = t + maj + sig0, ne = t + v[3];
          v[7] = v[6], v[6] = v[5], v[5] = v[4], v[4] = ne;
          v[3] = v[2], v[2] = v[1], v[1] = v[0], v[0] = na;
        }
        d[3] = v[0], d[2] = v[1], d[1] = v[4], d[0] = v[5];
        break;
      }
      case 0xCC: {  // SHA256MSG1
        u32 w[5] = {s1[0], s1[1], s1[2], s1[3], s2[0]};
        for (int i = 0; i < 4; i++) {
          u32 x = w[i + 1];
          d[i] = w[i] + (Ror32(x, 7) ^ Ror32(x, 18) ^ (x >> 3));
        }
        break;
      }
      case 0xCD: {  // SHA256MSG2
        u32 w[4];
        u32 in[2] = {s2[2], s2[3]};  // W14, W15
        for (int i = 0; i < 4; i++) {
          u32 x = i < 2 ? in[i] : w[i - 2];
          w[i] = s1[i] + (Ror32(x, 17) ^ Ror32(x, 19) ^ (x >> 10));
        }
        memcpy(d, w, 16);
        break;
      }
      default:
        OpUdImpl(m);
    }
  }
  for (int i = 0; i < 4; i++) {
    Put32(m->xmm[RexrReg(rde)] + i * 4, d[i]);
  }
}

////////////////////////////////////////////////////////////////////////////////
// AMD: CLZERO, MONITORX, MWAITX

// 0F 01 FA MONITORX, FB MWAITX: a wait that ends at once is allowed; FC CLZERO zeroes the
// 64-byte cache line rAX points into.
static void Op101Kyty(P) {
  if (IsModrmRegister(rde) && ModrmReg(rde) == 7) {
    switch (ModrmRm(rde)) {
      case 2:
      case 3:
        return;
      case 4:
        memset(ReserveAddress(m, (i64)(Get64(m->ax) & ~(u64)63), 64, true), 0, 64);
        return;
      default:
        break;
    }
  }
  Op101(A);
}

////////////////////////////////////////////////////////////////////////////////
// SSE4a: EXTRQ and INSERTQ work on a bit field in the low quadword of an xmm register. Clang
// uses them for some byte shuffles when compiling for Zen 2. The upper quadword is left as is
// (AMD leaves it undefined).

static u64 FieldMask(unsigned len) {
  return len >= 64 ? ~(u64)0 : ((u64)1 << len) - 1;
}

// Field length 0 means 64; a field that runs past bit 63 is undefined on the CPU too.
static void Extrq(u8 *x, unsigned len, unsigned idx) {
  len &= 63;
  idx &= 63;
  Write64(x, (Read64(x) >> idx) & FieldMask(len ? len : 64));
}

static void Insertq(u8 *x, u64 src, unsigned len, unsigned idx) {
  u64 mask;
  len &= 63;
  idx &= 63;
  mask = FieldMask(len ? len : 64) << idx;
  Write64(x, (Read64(x) & ~mask) | ((src << idx) & mask));
}

// 0F 78 with two immediates (length, index): 66 EXTRQ xmm, imm8, imm8 (register in ModRM.rm),
// F2 INSERTQ xmm, xmm, imm8, imm8. CMakeLists.txt patches Blink's decoder to read both bytes.
static void Op178Kyty(P) {
  unsigned len = uimm0 & 0xff, idx = (uimm0 >> 8) & 0xff;
  if (Osz(rde) && !Rep(rde)) {
    if (!IsModrmRegister(rde) || ModrmReg(rde)) {
      OpUdImpl(m);
    }
    Extrq(m->xmm[RexbRm(rde)], len, idx);
  } else if (Rep(rde) == 2 && !Osz(rde)) {
    if (!IsModrmRegister(rde)) {
      OpUdImpl(m);
    }
    Insertq(m->xmm[RexrReg(rde)], Read64(m->xmm[RexbRm(rde)]), len, idx);
  } else {
    BlinkGetOp(0x178)(A);
  }
}

// 0F 79 with the field in a register: 66 EXTRQ xmm1, xmm2 (length and index in xmm2 bits 5:0 and
// 13:8), F2 INSERTQ xmm1, xmm2 (source in xmm2's low quadword, field in bits 69:64 and 77:72).
static void Op179Kyty(P) {
  const u8 *s;
  if ((Osz(rde) && !Rep(rde)) || (Rep(rde) == 2 && !Osz(rde))) {
    if (!IsModrmRegister(rde)) {
      OpUdImpl(m);
    }
    s = m->xmm[RexbRm(rde)];
    if (Osz(rde)) {
      Extrq(m->xmm[RexrReg(rde)], s[0], s[1]);
    } else {
      Insertq(m->xmm[RexrReg(rde)], Read64(s), s[8], s[9]);
    }
  } else {
    BlinkGetOp(0x179)(A);
  }
}

////////////////////////////////////////////////////////////////////////////////
// XSAVEC (0F C7 /4). For the x87, SSE and AVX state Blink keeps, the compacted layout is the
// standard one, so this is Blink's XSAVE plus the compacted header: XSTATE_BV is the requested
// set and XCOMP_BV has bit 63 set. CMakeLists.txt patches Blink's XRSTOR to accept that header.

static void Op1c7Kyty(P) {
  if (ModrmReg(rde) == 4 && !IsModrmRegister(rde)) {
    u8 hdr[16];
    i64 v = ComputeAddress(A);
    u64 rfbm = ((u64)Get32(m->dx) << 32 | Get32(m->ax)) & 7;
    BlinkGetOp(0x1AE)(A);  // 0F AE /4 with the same operand is XSAVE
    Write64(hdr, rfbm);
    Write64(hdr + 8, (u64)1 << 63 | rfbm);
    CopyToUser(m, v + 512, hdr, 16);
    return;
  }
  BlinkGetOp(0x1C7)(A);
}

////////////////////////////////////////////////////////////////////////////////
// Dispatch

nexgen32e_f GetOp(long op) {
  switch (op) {
    case 0x101:
      return Op101Kyty;
    case 0x178:
      return Op178Kyty;
    case 0x179:
      return Op179Kyty;
    case 0x1C7:
      return Op1c7Kyty;
    case 0x2C8 ... 0x2CD:
    case 0x3CC:
      return OpSha;
    case 0x2DB ... 0x2DF:
    case 0x3DF:
      return OpAesLegacy;
    case 0x2F0:
    case 0x2F1:
      return Op2f01Kyty;
    case 0x2F2:
      return OpAndn;
    case 0x2F3:
      return OpBlsGroup;
    case 0x2F7:
      return Op2f7Kyty;
    default:
      return BlinkGetOp(op);
  }
}

// Called by avx.c's OpVexImpl before its own dispatch; true if the instruction ran here.
bool KytyVexSpecial(P) {
  switch (Mopcode(rde)) {
    case 0x213:
      if (!Osz(rde) || Rexw(rde)) {
        OpUdImpl(m);
      }
      OpVcvtph2ps(A);
      return true;
    case 0x31D:
      if (!Osz(rde) || Rexw(rde)) {
        OpUdImpl(m);
      }
      OpVcvtps2ph(A);
      return true;
    case 0x2DB ... 0x2DF:
    case 0x3DF:
      if (!Osz(rde)) {
        OpUdImpl(m);
      }
      OpAesVex(A);
      return true;
    default:
      return false;
  }
}
