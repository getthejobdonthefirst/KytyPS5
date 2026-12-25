// Decoder for the subset of x86-64 integer instructions the web translator handles. Anything it
// does not recognize is reported as unsupported and left to the Blink interpreter.

#ifndef KYTY_WEB_JIT_X64_DECODER_H_
#define KYTY_WEB_JIT_X64_DECODER_H_

#include <cstdint>

namespace Jit::X64 {

enum class Kind : uint8_t {
	Unsupported,
	Nop,
	Mov,     // dst = src (width), 32-bit writes zero-extend; movbe (variant 0xbe) reverses the bytes
	MovZx,   // dst = zero-extended src (src_width)
	MovSx,   // dst = sign-extended src (src_width)
	Lea,     // dst = effective address
	Alu,     // dst = dst <alu> src, sets flags; Cmp/Test only set flags
	Inc,
	Dec,
	Neg,
	Not,
	Shift,   // count in src: an immediate, or register 1 (cl)
	Imul,    // dst = src * src2 (src2 may be the old dst)
	Cmov,
	Setcc,
	Push,
	Pop,
	Jcc,
	Jmp,
	Call,
	Ret,
	Sse,     // see SseOp
	Xchg,      // swap dst (r/m) and src (register)
	Xadd,      // dst (r/m) += src; src = the old dst; flags as add
	Cmpxchg,   // accumulator == dst (r/m) ? dst = src : accumulator = dst; flags as cmp
	Cmpxchg16b, // rdx:rax == dst (m128) ? dst = rcx:rbx : rdx:rax = dst; ZF alone
	Widen,     // cbw/cwde/cdqe: the accumulator's low half sign-extended to `width`
	SignSplit, // cwd/cdq/cqo: rdx (`width` bits) = the sign of the accumulator
	MulDiv,    // mul/imul/div/idiv of rdx:rax by dst (r/m), see MulOp
	JmpInd,    // jmp dst (r/m64)
	CallInd,   // call dst (r/m64)
	Leave,
	BitScan,   // dst (register) = bsf/bsr/tzcnt/lzcnt/popcnt of src (r/m), see BitOp
	Bswap,     // dst (register)
	BitTest,   // bt/bts/btr/btc dst (r/m), src (register or immediate)
	Bmi,       // BMI1/BMI2: dst (register), src (r/m), src2 (VEX.vvvv register), see BmiOp
	Interp,    // not translated: translated code calls the interpreter for it in place
	Pause,     // pause (f3 90), a spin-wait: ends the thread's turn when several take turns
};

enum class Alu : uint8_t { Add, Or, Adc, Sbb, And, Sub, Xor, Cmp, Test };
enum class ShiftOp : uint8_t { Shl, Shr, Sar, Rol, Ror };
enum class MulOp : uint8_t { Mul, Imul, Div, Idiv };
enum class BitOp : uint8_t { Bsf, Bsr, Tzcnt, Lzcnt, Popcnt, Bt, Bts, Btr, Btc };

// SSE and AVX operations. `fsize` is the float element size (32/64), or the lane size for integer
// operations that need one; `scalar` selects the ss/sd forms, which only touch the low element.
// The first source is `src1`: the destination register itself for legacy SSE encodings, VEX.vvvv
// for VEX three-operand forms. `vl` is the vector length (128 or 256); VEX.128 forms clear the
// upper half of a ymm destination.
enum class SseOp : uint8_t {
	MovAligned,   // movaps/movapd/movdqa (aligned memory)
	MovUnaligned, // movups/movupd/movdqu/lddqu
	MovScalar,    // movss/movsd
	MovdToXmm,    // movd/movq xmm, r/m (zero upper)
	MovdFromXmm,  // movd/movq r/m, xmm
	MovqLoad,     // movq xmm, xmm/m64 (zero upper)
	MovqStore,    // movq xmm/m64, xmm
	Add, Sub, Mul, Div, Min, Max, Sqrt,
	And, AndN, Or, Xor,
	PAddD, PSubD, PAddQ, PSubQ, PCmpEqD, PCmpGtD,
	Cmp,          // cmpps/cmpss/... with predicate imm8 (0..31)
	Shufps, Pshufd, UnpckLo32, UnpckHi32, UnpckLo64, UnpckHi64,
	PShiftD, PShiftQ, // immediate count; `shift` gives the direction
	CvtDq2Ps, CvtPs2Dq, CvtTPs2Dq,
	CvtSi2F,      // cvtsi2ss/sd from r/m32/64
	CvtF2Si,      // cvt(t)ss2si/cvt(t)sd2si to r32/64; `trunc` selects truncation
	CvtF2F,       // cvtss2sd / cvtsd2ss (fsize = source size)
	Comis,        // (u)comiss/(u)comisd
	Bin,          // lane-wise: dst = simd(src1, src), or simd(src, src1) with `swap`
	Unary,        // lane-wise: dst = simd(src)
	Shuffle2,     // dst = a fixed byte shuffle of (src1, src); `pattern` says which (per 128-bit half)
	PShiftW,      // like PShiftD, 16-bit lanes
	ByteShift,    // psrldq/pslldq by imm8 bytes
	ShiftXmm,     // psll/psrl/psra by the count in src (lane size `fsize`)
	Pshufb,
	BlendV,       // dst lanes (`fsize`) = the sign of the lane in src2 ? src : src1
	Insert128,    // vinsertf128/vinserti128: dst = src1 with half imm8 = src (imm8 2: both halves)
	Extract128,   // vextractf128/vextracti128: dst (xmm or m128) = half imm8 & 1 of src
	Perm2x128,    // vperm2f128/vperm2i128
	PermQ,        // vpermq/vpermpd with imm8
	PermD,        // vpermd/vpermps: dst dwords = src[src1 & 7]
	Broadcast,    // dst lanes (`fsize`) = lane 0 of src
	Movmsk,       // r32 = the sign bits of src's lanes (`fsize`)
	Ptest,
	Extract,      // r/m = lane imm8 of src (`fsize`): pextrb/w/d/q, extractps
	Insert,       // dst = src1 with lane imm8 (`fsize`) = r/m
	Insertps,
	Extend,       // pmovsx/pmovzx from `src_width`-bit lanes to `fsize`-bit lanes; `trunc` = zero-extend
	Round,        // roundps/pd/ss/sd, mode in imm8
	Hadd, Hsub,   // haddps/haddpd/hsubps/hsubpd
	CvtPs2Pd, CvtPd2Ps, CvtDq2Pd, CvtPd2Dq, // CvtPd2Dq truncates with `trunc`
	Fma,          // fused multiply-add, see `fma`
	VZeroUpper, VZeroAll,
	PMulUdq,
	MovHL, MovLH,       // movhlps/movlhps (register forms)
	MovHiLoad, MovHiStore, MovLoLoad, MovLoStore, // movhps/movhpd/movlps/movlpd with m64
	MovDup,       // imm8 0: movsldup, 1: movshdup, 2: movddup
	PMulHi,       // pmulhw, pmulhuw with `trunc` (unsigned): the high words of the products
	PMulHrsw,
	Psadbw,
	Palignr,      // dst = (src1:src) >> imm8 bytes, per 128-bit half
	PHadd,        // phadd/phsub w/d/sw: lane size `fsize`, `variant` bit 0 subtracts, bit 1 saturates
	PMaddubsw,
	PSign,        // psignb/w/d, lane size `fsize`
	VarShift,     // vpsllv/vpsrlv/vpsrav: lane size `fsize`, direction `shift` (count per lane in src)
	PMulDq,       // the signed low dwords of each quadword, multiplied to 64 bits
	PermilVar,    // vpermilps/vpermilpd with a control vector (src): lane size `fsize`
	Dpp,          // dpps/dppd: lane size `fsize`, masks in imm8
	MaskLoad,     // vmaskmovps/pd, vpmaskmovd/q load: dst lanes (`fsize`) = src1 lane's sign ? m : 0
	MaskStore,    // vmaskmovps/pd, vpmaskmovd/q store: m lanes where src1 lane's sign = src
};

// The byte shuffles of SseOp::Shuffle2.
enum class Pattern : uint8_t {
	UnpckLo8, UnpckHi8, UnpckLo16, UnpckHi16, // punpck(l/h)(bw/wd)
	Blend32, Blend64, Blend16,                // blendps/vpblendd, blendpd, pblendw with imm8
	Permil32, Permil64,                       // vpermilps/vpermilpd with imm8 (src only)
	PshufLw, PshufHw,                         // pshuflw/pshufhw with imm8 (src only)
};

struct Operand {
	enum class Type : uint8_t { None, Reg, Mem, Imm } type = Type::None;
	uint8_t seg  = 0;   // Mem: 4 for an fs: override (the thread pointer), else 0
	uint8_t reg  = 0;   // Reg: register number 0..15
	// Mem: [base + index * scale + disp]; base 0xff = none, 0x10 = rip-relative.
	uint8_t base  = 0xff;
	uint8_t index = 0xff;
	uint8_t scale = 1;
	int64_t disp  = 0;
	int64_t imm   = 0; // Imm: already sign-extended to 64 bits
};

constexpr uint8_t kRipBase = 0x10;

struct Insn {
	Kind     kind = Kind::Unsupported;
	uint8_t  length = 0;
	uint8_t  width  = 0;     // operation width in bits: 8, 16, 32 or 64
	uint8_t  src_width = 0;  // MovZx/MovSx source width
	Alu      alu   = Alu::Add;
	ShiftOp  shift = ShiftOp::Shl;
	uint8_t  cond  = 0;      // Jcc/Cmov/Setcc condition code 0..15
	Operand  dst;
	Operand  src;
	Operand  src2;
	uint64_t target = 0;     // Jcc/Jmp/Call absolute target
	SseOp    sse    = SseOp::Add;
	uint8_t  fsize  = 32;
	bool     scalar = false;
	bool     trunc  = false;
	uint8_t  imm8   = 0;
	MulOp    mulop  = MulOp::Mul;
	BitOp    bitop  = BitOp::Bsf;
	bool     lock   = false; // lock prefix (atomic; the translator runs one guest thread at a time)
	// SSE/AVX
	bool     vex     = false;
	uint16_t vl      = 128;
	Operand  src1;           // first source (see SseOp)
	uint32_t simd    = 0;    // Bin/Unary: the wasm SIMD opcode
	bool     swap    = false;
	Pattern  pattern = Pattern::UnpckLo8;
	// Fma: which operands multiply (132, 213 or 231) and what is negated.
	uint8_t  fma_order = 0;
	bool     fma_neg_mul = false, fma_neg_add = false;
	// Bmi: the operation, see BmiOp.
	uint8_t  bmi = 0;
	uint8_t  variant = 0; // op-specific (see SseOp)
};

// Kind::Bmi operations (VEX-encoded general-register instructions).
enum BmiOp : uint8_t { kAndn, kBextr, kBzhi, kBlsr, kBlsmsk, kBlsi, kShlx, kShrx, kSarx, kRorx, kMulx };

// Decodes one instruction at guest address `ip` from `bytes` (at least 15 readable bytes).
Insn Decode(const uint8_t* bytes, uint64_t ip);

} // namespace Jit::X64

#endif /* KYTY_WEB_JIT_X64_DECODER_H_ */
