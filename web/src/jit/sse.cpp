#include "jit/sse.h"

#include <cstdint>

namespace Jit {

namespace {

using X64::Pattern;
using X64::SseOp;
namespace S = Wasm::Simd;
namespace O = Wasm::Op;

bool IsMem(const X64::Operand& o) {
	return o.type == X64::Operand::Type::Mem;
}

// Size in bytes of the memory operand.
uint32_t MemSize(const X64::Insn& in) {
	const uint32_t vec = in.vl / 8u;
	switch (in.sse) {
		case SseOp::MovScalar:
		case SseOp::CvtF2Si:
		case SseOp::CvtF2F:
		case SseOp::Comis:
		case SseOp::Extract:
		case SseOp::Insert:
		case SseOp::Broadcast: return in.fsize / 8u;
		case SseOp::MovdToXmm:
		case SseOp::MovdFromXmm:
		case SseOp::CvtSi2F: return in.width / 8u;
		case SseOp::MovqLoad:
		case SseOp::MovqStore:
		case SseOp::MovHiLoad:
		case SseOp::MovHiStore:
		case SseOp::MovLoLoad:
		case SseOp::MovLoStore:
		case SseOp::CvtPs2Pd:
		case SseOp::CvtDq2Pd: return 8;
		case SseOp::Insertps: return 4;
		case SseOp::MovDup: return in.imm8 == 2 && in.vl == 128 ? 8 : vec;
		case SseOp::Extend: return in.vl == 256 ? 16 : 16u * in.src_width / in.fsize;
		case SseOp::Insert128:
		case SseOp::Extract128:
		case SseOp::ShiftXmm: return 16;
		default: return in.scalar ? in.fsize / 8u : vec;
	}
}

// Legacy SSE instructions fault on a 16-byte memory operand that isn't 16-byte aligned, except
// the explicitly unaligned moves. VEX-encoded ones don't (in Blink, not even vmovaps).
bool NeedsAlignment(const X64::Insn& in) {
	return !in.vex && MemSize(in) == 16 && in.sse != SseOp::MovUnaligned;
}

// Byte indices for i8x16.shuffle(src1, src) (src is bytes 16..31) of a Shuffle2 pattern, for
// 128-bit half `h`. `src_only` patterns index only the first operand, which is then src.
void PatternBytes(Pattern p, uint8_t imm, int h, uint8_t (&out)[16], bool* src_only) {
	*src_only = false;
	switch (p) {
		case Pattern::UnpckLo8:
		case Pattern::UnpckHi8: {
			const uint8_t base = p == Pattern::UnpckHi8 ? 8 : 0;
			for (uint8_t i = 0; i < 8; i++) {
				out[2 * i]     = static_cast<uint8_t>(base + i);
				out[2 * i + 1] = static_cast<uint8_t>(16 + base + i);
			}
			break;
		}
		case Pattern::UnpckLo16:
		case Pattern::UnpckHi16: {
			const uint8_t base = p == Pattern::UnpckHi16 ? 8 : 0;
			for (uint8_t i = 0; i < 4; i++) {
				for (uint8_t k = 0; k < 2; k++) {
					out[4 * i + k]     = static_cast<uint8_t>(base + 2 * i + k);
					out[4 * i + 2 + k] = static_cast<uint8_t>(16 + base + 2 * i + k);
				}
			}
			break;
		}
		case Pattern::Blend32:
		case Pattern::Blend64:
		case Pattern::Blend16: {
			// 256-bit blendps/vpblendd use imm bits 4..7 for the upper half, blendpd bits 2..3;
			// vpblendw uses the same bits for both halves.
			const uint8_t size = p == Pattern::Blend32 ? 4 : (p == Pattern::Blend64 ? 8 : 2);
			const uint8_t bits = h == 0 || p == Pattern::Blend16 ? imm : static_cast<uint8_t>(imm >> (16 / size));
			for (uint8_t i = 0; i < 16; i++) {
				out[i] = static_cast<uint8_t>(((bits >> (i / size)) & 1) != 0 ? 16 + i : i);
			}
			break;
		}
		case Pattern::Permil32:
			*src_only = true;
			for (uint8_t i = 0; i < 16; i++) {
				out[i] = static_cast<uint8_t>(((imm >> (2 * (i / 4))) & 3) * 4 + i % 4);
			}
			break;
		case Pattern::Permil64:
			*src_only = true;
			for (uint8_t i = 0; i < 16; i++) {
				out[i] = static_cast<uint8_t>(((imm >> (2 * h + i / 8)) & 1) * 8 + i % 8);
			}
			break;
		case Pattern::PshufLw:
		case Pattern::PshufHw: {
			*src_only = true;
			const uint8_t first = p == Pattern::PshufHw ? 4 : 0; // the words that get shuffled
			for (uint8_t i = 0; i < 8; i++) {
				const uint8_t w = i >= first && i < first + 4 ? static_cast<uint8_t>(first + ((imm >> (2 * (i - first))) & 3)) : i;
				out[2 * i]     = static_cast<uint8_t>(2 * w);
				out[2 * i + 1] = static_cast<uint8_t>(2 * w + 1);
			}
			break;
		}
	}
}

class SseEmitter {
public:
	SseEmitter(Emitter& e, const X64::Insn& in): m_e(e), m_c(e.Code()), m_in(in) {}

	// Pushes 128-bit half `h` of the source operand (register or translated memory).
	void Src(int h) {
		if (IsMem(m_in.src)) {
			m_c.Get(kHost), m_c.SimdMem(S::V128Load, 16u * static_cast<uint32_t>(h));
		} else {
			m_e.LoadVec(m_in.src.reg, h);
		}
	}

	void Src1(int h) { m_e.LoadVec(m_in.src1.reg, h); }

	// Writes local `v` to half `h` of the destination register. VEX.128 instructions clear the
	// upper half; legacy SSE instructions leave it.
	void Dst(int h, uint32_t v) {
		m_e.StoreVec(m_in.dst.reg, h, v);
		if (h == 0 && m_in.vex && m_in.vl == 128) {
			m_e.ZeroUpper(m_in.dst.reg);
		}
	}

	// Writes the v128 on the stack to half `h` of the destination.
	void DstTop(int h) {
		m_c.Set(kX);
		Dst(h, kX);
	}

	// Pushes the low element of the source as f32/f64.
	void SrcScalar(uint8_t fsize) {
		if (IsMem(m_in.src)) {
			m_c.Get(kHost), m_c.Mem(fsize == 32 ? O::F32Load : O::F64Load, 0);
		} else {
			m_e.LoadVec(m_in.src.reg, 0);
			m_c.SimdLane(fsize == 32 ? S::F32x4ExtractLane : S::F64x2ExtractLane, 0);
		}
	}

	void RegScalar(uint8_t reg, uint8_t fsize) {
		m_e.LoadVec(reg, 0);
		m_c.SimdLane(fsize == 32 ? S::F32x4ExtractLane : S::F64x2ExtractLane, 0);
	}

	// dst = src1 with its low element replaced by the f32/f64 on the stack.
	void StoreScalarResult(uint8_t fsize) {
		const uint32_t tmp = fsize == 32 ? kF : kDa;
		m_c.Set(tmp);
		Src1(0), m_c.Get(tmp);
		m_c.SimdLane(fsize == 32 ? S::F32x4ReplaceLane : S::F64x2ReplaceLane, 0);
		DstTop(0);
	}

	// Zero vector with the i32/i64 on the stack in lane 0.
	void ZeroExtendLow(bool is64) {
		const uint32_t tmp = is64 ? kV : kT;
		m_c.Set(tmp);
		m_c.V128Zero(), m_c.Get(tmp);
		m_c.SimdLane(is64 ? S::I64x2ReplaceLane : S::I32x4ReplaceLane, 0);
	}

	void Const(const uint8_t (&bytes)[16]) {
		m_c.Simd(S::V128Const);
		for (uint8_t b: bytes) {
			m_c.Byte(b);
		}
	}

	void Shuffle32(uint8_t l0, uint8_t l1, uint8_t l2, uint8_t l3) { // 32-bit lane indices 0..7
		uint8_t       lanes[16];
		const uint8_t sel[4] = {l0, l1, l2, l3};
		for (int i = 0; i < 4; i++) {
			for (int b = 0; b < 4; b++) {
				lanes[i * 4 + b] = static_cast<uint8_t>(sel[i] * 4 + b);
			}
		}
		m_c.Shuffle(lanes);
	}

	void Shuffle64(uint8_t q0, uint8_t q1) { // 64-bit lane indices 0..3
		uint8_t lanes[16];
		for (int b = 0; b < 8; b++) {
			lanes[b]     = static_cast<uint8_t>(q0 * 8 + b);
			lanes[8 + b] = static_cast<uint8_t>(q1 * 8 + b);
		}
		m_c.Shuffle(lanes);
	}

	// Packed compare of locals a and b with the AVX predicate `pred` (only its low 4 bits matter:
	// the signaling and quiet forms give the same results).
	void PackedCompare(bool f64, uint32_t a, uint32_t b, uint8_t pred) {
		const uint32_t eq = f64 ? S::F64x2Eq : S::F32x4Eq;
		const uint32_t ne = f64 ? S::F64x2Ne : S::F32x4Ne;
		const uint32_t lt = f64 ? S::F64x2Lt : S::F32x4Lt;
		const uint32_t le = f64 ? S::F64x2Le : S::F32x4Le;
		const uint32_t gt = f64 ? S::F64x2Gt : S::F32x4Gt;
		const uint32_t ge = f64 ? S::F64x2Ge : S::F32x4Ge;
		auto cmp          = [&](uint32_t op) { m_c.Get(a), m_c.Get(b), m_c.Simd(op); };
		auto ordered      = [&]() {
            m_c.Get(a), m_c.Get(a), m_c.Simd(eq);
            m_c.Get(b), m_c.Get(b), m_c.Simd(eq);
            m_c.Simd(S::V128And);
		};
		switch (pred & 15) {
			case 0: cmp(eq); break;
			case 1: cmp(lt); break;
			case 2: cmp(le); break;
			case 3: ordered(), m_c.Simd(S::V128Not); break;
			case 4: cmp(ne); break;
			case 5: cmp(lt), m_c.Simd(S::V128Not); break;
			case 6: cmp(le), m_c.Simd(S::V128Not); break;
			case 7: ordered(); break;
			case 8: cmp(eq), ordered(), m_c.Simd(S::V128Not), m_c.Simd(S::V128Or); break;
			case 9: cmp(ge), m_c.Simd(S::V128Not); break;
			case 10: cmp(gt), m_c.Simd(S::V128Not); break;
			case 11: m_c.V128Zero(); break;
			case 12: cmp(ne), ordered(), m_c.Simd(S::V128And); break;
			case 13: cmp(ge); break;
			case 14: cmp(gt); break;
			default: m_c.V128Zero(), m_c.Simd(S::V128Not); break;
		}
	}

	// Scalar compare of locals a and b with predicate `pred`; pushes i32 0/1.
	void ScalarCompare(bool f64, uint32_t a, uint32_t b, uint8_t pred) {
		const uint8_t eq = f64 ? O::F64Eq : O::F32Eq;
		const uint8_t ne = f64 ? O::F64Ne : O::F32Ne;
		const uint8_t lt = f64 ? O::F64Lt : O::F32Lt;
		const uint8_t le = f64 ? O::F64Le : O::F32Le;
		const uint8_t gt = f64 ? O::F64Gt : O::F32Gt;
		const uint8_t ge = f64 ? O::F64Ge : O::F32Ge;
		auto          cmp     = [&](uint8_t op) { m_c.Get(a), m_c.Get(b), m_c.Op(op); };
		auto          ordered = [&]() {
            m_c.Get(a), m_c.Get(a), m_c.Op(eq), m_c.Get(b), m_c.Get(b), m_c.Op(eq);
            m_c.Op(O::I32And);
		};
		switch (pred & 15) {
			case 0: cmp(eq); break;
			case 1: cmp(lt); break;
			case 2: cmp(le); break;
			case 3: ordered(), m_c.Op(O::I32Eqz); break;
			case 4: cmp(ne); break;
			case 5: cmp(lt), m_c.Op(O::I32Eqz); break;
			case 6: cmp(le), m_c.Op(O::I32Eqz); break;
			case 7: ordered(); break;
			case 8: cmp(eq), ordered(), m_c.Op(O::I32Eqz), m_c.Op(O::I32Or); break;
			case 9: cmp(ge), m_c.Op(O::I32Eqz); break;
			case 10: cmp(gt), m_c.Op(O::I32Eqz); break;
			case 11: m_c.I32(0); break;
			case 12: cmp(ne), ordered(), m_c.Op(O::I32And); break;
			case 13: cmp(ge); break;
			case 14: cmp(gt); break;
			default: m_c.I32(1); break;
		}
	}

	// The wasm operation that rounds a float to an integer value in MXCSR.RC's direction `rc`:
	// nearest, floor, ceil, trunc.
	void RoundOp(bool packed, bool f64, int rc) {
		static const uint8_t  kScalar[2][4] = {{O::F32Nearest, O::F32Floor, O::F32Ceil, O::F32Trunc},
		                                       {O::F64Nearest, O::F64Floor, O::F64Ceil, O::F64Trunc}};
		static const uint32_t kPacked[2][4] = {
		    {S::F32x4Nearest, S::F32x4Floor, S::F32x4Ceil, S::F32x4Trunc},
		    {S::F64x2Nearest, S::F64x2Floor, S::F64x2Ceil, S::F64x2Trunc}};
		if (packed) {
			m_c.Simd(kPacked[f64 ? 1 : 0][rc]);
		} else {
			m_c.Op(kScalar[f64 ? 1 : 0][rc]);
		}
	}

	// Rounds local `v` to integer values in the direction the program chose in MXCSR.RC.
	void RoundByMxcsr(bool packed, bool f64, uint32_t v) {
		auto rc_bit = [&](int32_t bit) { m_e.PushMxcsr(), m_c.I32(bit), m_c.Op(O::I32And); };
		auto round  = [&](int rc) { m_c.Get(v), RoundOp(packed, f64, rc), m_c.Set(v); };
		auto when   = [&](int32_t bit, auto&& set, auto&& clear) {
            rc_bit(bit), m_c.Op(O::If), m_c.Byte(Wasm::kBlockVoid);
            set();
            m_c.Op(O::Else);
            clear();
            m_c.Op(O::End);
		};
		when(
		    0x6000, [&]() { when(0x4000, [&]() { when(0x2000, [&]() { round(3); }, [&]() { round(2); }); }, [&]() { round(1); }); },
		    [&]() { round(0); });
	}

	// cvttps2dq/cvtps2dq: like i32x4.trunc_sat_f32x4_s, but out-of-range and NaN lanes give
	// 0x80000000 as on x86. Operand in kY.
	void PackedToInt(bool round) {
		if (round) {
			RoundByMxcsr(true, false, kY);
		}
		m_c.Get(kY), m_c.Simd(S::I32x4TruncSatF32x4S);
		m_c.I32(static_cast<int32_t>(0x80000000u)), m_c.Simd(S::I32x4Splat);
		m_c.F32(-2147483648.0f), m_c.Simd(S::F32x4Splat), m_c.Get(kY), m_c.Simd(S::F32x4Le);
		m_c.Get(kY), m_c.F32(2147483648.0f), m_c.Simd(S::F32x4Splat), m_c.Simd(S::F32x4Lt);
		m_c.Simd(S::V128And);
		m_c.Simd(S::V128Bitselect);
	}

	// Scalar float in kF (f32) or kDa (f64) to a signed integer of `width`, x86 semantics.
	void ScalarToInt(bool f64, uint8_t width, bool round) {
		const uint32_t v = f64 ? kDa : kF;
		if (round) {
			RoundByMxcsr(false, f64, v);
		}
		const double lim   = width == 64 ? 9223372036854775808.0 : 2147483648.0;
		auto         konst = [&](double d) { f64 ? m_c.F64(d) : m_c.F32(static_cast<float>(d)); };
		m_c.Get(v);
		if (width == 64) {
			m_c.Fc(f64 ? Wasm::Fc::I64TruncSatF64S : Wasm::Fc::I64TruncSatF32S);
			m_c.I64(INT64_MIN);
		} else {
			m_c.Fc(f64 ? Wasm::Fc::I32TruncSatF64S : Wasm::Fc::I32TruncSatF32S);
			m_c.Op(O::I64ExtendI32U);
			m_c.I64(0x80000000);
		}
		konst(-lim), m_c.Get(v), m_c.Op(f64 ? O::F64Le : O::F32Le);
		m_c.Get(v), konst(lim), m_c.Op(f64 ? O::F64Lt : O::F32Lt);
		m_c.Op(O::I32And);
		m_c.Op(O::Select);
	}

	// Pushes an i32 mask of the f64x2 sum in local `s` whose lanes demote_f64x2 could round
	// differently from a single rounding of the exact value: NaN, an exact f32 halfway point
	// (the low 29 mantissa bits are 0x10000000), or below the smallest normal f32.
	void FmaHazard(uint32_t s) {
		m_c.Get(s), m_c.Get(s), m_c.Simd(S::F64x2Ne);
		m_c.Get(s), m_c.I64(0x1fffffff), m_c.Simd(S::I64x2Splat), m_c.Simd(S::V128And);
		m_c.I64(0x10000000), m_c.Simd(S::I64x2Splat), m_c.Simd(S::I64x2Eq), m_c.Simd(S::V128Or);
		m_c.Get(s), m_c.Simd(S::F64x2Abs), m_c.F64(0x1p-126), m_c.Simd(S::F64x2Splat), m_c.Simd(S::F64x2Lt);
		m_c.Get(s), m_c.V128Zero(), m_c.Simd(S::F64x2Ne), m_c.Simd(S::V128And);
		m_c.Simd(S::V128Or);
	}

	// Pushes lanes 0-1 (or 2-3 with `high`) of the f32x4 in local `v`, negated with `neg`, as f64x2.
	void Promote(uint32_t v, bool high, bool neg) {
		m_c.Get(v);
		if (high) {
			m_c.Get(v), Shuffle32(2, 3, 2, 3);
		}
		if (neg) {
			m_c.Simd(S::F32x4Neg);
		}
		m_c.Simd(S::F64x2PromoteLowF32x4);
	}

	// vfmadd/vfmsub/vfnmadd/vfnmsub, single precision. The product of two f32 values is exact
	// in f64, so a*b+c rounded to f64 and then to f32 equals the correctly rounded fma except
	// when the f64 sum lands on an f32 halfway point (or for NaNs and tiny results); for those the
	// instruction goes to the interpreter before anything is written.
	void Fma(uint64_t at, uint32_t idx) {
		// Operand 1 is the destination, 2 is src1 (VEX.vvvv), 3 is src (r/m).
		const uint8_t order = m_in.fma_order;
		const int     ia    = order == 132 ? 1 : 2;
		const int     ib    = order == 213 ? 1 : 3;
		const int     ic    = order == 132 ? 2 : (order == 213 ? 3 : 1);
		if (m_in.scalar) {
			auto load = [&](int which) {
				if (which == 1) {
					RegScalar(m_in.dst.reg, 32);
				} else if (which == 2) {
					RegScalar(m_in.src1.reg, 32);
				} else {
					SrcScalar(32);
				}
				m_c.Op(O::F64PromoteF32);
			};
			load(ia);
			if (m_in.fma_neg_mul) {
				m_c.Op(O::F64Neg);
			}
			load(ib), m_c.Op(O::F64Mul);
			load(ic);
			if (m_in.fma_neg_add) {
				m_c.Op(O::F64Neg);
			}
			m_c.Op(O::F64Add), m_c.Set(kDa);
			m_c.Get(kDa), m_c.Get(kDa), m_c.Op(O::F64Ne);
			m_c.Get(kDa), m_c.Op(O::I64ReinterpretF64), m_c.I64(0x1fffffff), m_c.Op(O::I64And);
			m_c.I64(0x10000000), m_c.Op(O::I64Eq), m_c.Op(O::I32Or);
			m_c.Get(kDa), m_c.Op(O::F64Abs), m_c.F64(0x1p-126), m_c.Op(O::F64Lt);
			m_c.Get(kDa), m_c.F64(0), m_c.Op(O::F64Ne), m_c.Op(O::I32And), m_c.Op(O::I32Or);
			m_c.Op(O::If), m_c.Byte(Wasm::kBlockVoid);
			m_e.StopAt(at, idx);
			m_c.Op(O::End);
			// The other elements come from the destination itself.
			m_e.LoadVec(m_in.dst.reg, 0), m_c.Get(kDa), m_c.Op(O::F32DemoteF64);
			m_c.SimdLane(S::F32x4ReplaceLane, 0);
			DstTop(0);
			return;
		}
		const int halves = m_in.vl == 256 ? 2 : 1;
		for (int h = 0; h < halves; h++) {
			m_e.LoadVec(m_in.dst.reg, h), m_c.Set(kX);
			Src1(h), m_c.Set(kY);
			Src(h), m_c.Set(kZ);
			auto local = [](int which) { return which == 1 ? kX : (which == 2 ? kY : kZ); };
			for (int part = 0; part < 2; part++) {
				Promote(local(ia), part == 1, m_in.fma_neg_mul);
				Promote(local(ib), part == 1, false);
				m_c.Simd(S::F64x2Mul);
				Promote(local(ic), part == 1, m_in.fma_neg_add);
				m_c.Simd(S::F64x2Add);
				m_c.Set(kW0 + static_cast<uint32_t>(h * 2 + part));
			}
		}
		for (int k = 0; k < halves * 2; k++) {
			FmaHazard(kW0 + static_cast<uint32_t>(k));
			if (k != 0) {
				m_c.Simd(S::V128Or);
			}
		}
		m_c.Simd(S::V128AnyTrue);
		m_c.Op(O::If), m_c.Byte(Wasm::kBlockVoid);
		m_e.StopAt(at, idx);
		m_c.Op(O::End);
		for (int h = 0; h < halves; h++) {
			m_c.Get(kW0 + static_cast<uint32_t>(h * 2)), m_c.Simd(S::F32x4DemoteF64x2Zero);
			m_c.Get(kW0 + static_cast<uint32_t>(h * 2 + 1)), m_c.Simd(S::F32x4DemoteF64x2Zero);
			Shuffle32(0, 1, 4, 5);
			DstTop(h);
		}
	}

private:
	Emitter&         m_e;
	Wasm::Code&      m_c;
	const X64::Insn& m_in;
};

} // namespace

void EmitSse(Emitter& e, const X64::Insn& in, uint64_t at, uint64_t next, uint32_t idx,
             bool flags) {
	Wasm::Code& c = e.Code();
	SseEmitter  s(e, in);
	const bool  src_mem = IsMem(in.src);
	const bool  dst_mem = IsMem(in.dst);
	const int   halves  = in.vl == 256 ? 2 : 1;

	// Memory first, so a fault leaves the block before any state changes.
	if (src_mem || dst_mem) {
		const auto& mem   = src_mem ? in.src : in.dst;
		const bool  write = dst_mem;
		e.EffectiveAddress(mem, next);
		if (NeedsAlignment(in)) {
			e.RequireAligned16(at, idx);
		}
		e.Translate(MemSize(in), write, at, idx);
	}

	const bool f64 = in.fsize == 64;

	switch (in.sse) {
		case SseOp::VZeroUpper:
		case SseOp::VZeroAll:
			for (uint8_t r = 0; r < 16; r++) {
				e.ZeroUpper(r);
				if (in.sse == SseOp::VZeroAll) {
					c.Get(kM), c.V128Zero(), c.SimdMem(S::V128Store, e.VecOffset(r, 0));
				}
			}
			break;

		case SseOp::MovAligned:
		case SseOp::MovUnaligned:
			for (int h = 0; h < halves; h++) {
				if (dst_mem) {
					c.Get(kHost), e.LoadVec(in.src.reg, h), c.SimdMem(S::V128Store, 16u * h);
				} else {
					s.Src(h), s.DstTop(h);
				}
			}
			break;

		case SseOp::MovScalar:
			if (dst_mem) {
				c.Get(kHost), e.LoadVec(in.src.reg, 0);
				if (f64) {
					c.SimdLane(S::I64x2ExtractLane, 0), c.Mem(O::I64Store, 0);
				} else {
					c.SimdLane(S::I32x4ExtractLane, 0), c.Mem(O::I32Store, 0);
				}
			} else if (src_mem) {
				c.Get(kHost), c.Mem(f64 ? O::I64Load : O::I32Load, 0);
				s.ZeroExtendLow(f64), s.DstTop(0);
			} else {
				// dst = src1 with the low element of src (bitwise, keeps NaNs).
				s.Src1(0), e.LoadVec(in.src.reg, 0);
				c.SimdLane(f64 ? S::I64x2ExtractLane : S::I32x4ExtractLane, 0);
				c.SimdLane(f64 ? S::I64x2ReplaceLane : S::I32x4ReplaceLane, 0);
				s.DstTop(0);
			}
			break;

		case SseOp::MovdToXmm:
			if (src_mem) {
				c.Get(kHost), c.Mem(in.width == 64 ? O::I64Load : O::I32Load, 0);
			} else {
				e.LoadReg(in.src.reg);
				if (in.width == 32) {
					c.Op(O::I32WrapI64);
				}
			}
			s.ZeroExtendLow(in.width == 64), s.DstTop(0);
			break;

		case SseOp::MovdFromXmm:
			if (dst_mem) {
				c.Get(kHost), e.LoadVec(in.src.reg, 0);
				if (in.width == 64) {
					c.SimdLane(S::I64x2ExtractLane, 0), c.Mem(O::I64Store, 0);
				} else {
					c.SimdLane(S::I32x4ExtractLane, 0), c.Mem(O::I32Store, 0);
				}
			} else {
				e.LoadVec(in.src.reg, 0);
				if (in.width == 64) {
					c.SimdLane(S::I64x2ExtractLane, 0);
				} else {
					c.SimdLane(S::I32x4ExtractLane, 0), c.Op(O::I64ExtendI32U);
				}
				c.Set(kV);
				e.StoreReg(in.dst.reg, in.width, kV);
			}
			break;

		case SseOp::MovqLoad:
			if (src_mem) {
				c.Get(kHost), c.Mem(O::I64Load, 0);
			} else {
				e.LoadVec(in.src.reg, 0), c.SimdLane(S::I64x2ExtractLane, 0);
			}
			s.ZeroExtendLow(true), s.DstTop(0);
			break;

		case SseOp::MovqStore:
			if (dst_mem) {
				c.Get(kHost), e.LoadVec(in.src.reg, 0), c.SimdLane(S::I64x2ExtractLane, 0);
				c.Mem(O::I64Store, 0);
			} else {
				e.LoadVec(in.src.reg, 0), c.SimdLane(S::I64x2ExtractLane, 0);
				s.ZeroExtendLow(true), s.DstTop(0);
			}
			break;

		case SseOp::MovHL: // dst = src1 with the low quadword = the high quadword of src
			s.Src1(0), s.Src(0), s.Shuffle64(3, 1), s.DstTop(0);
			break;

		case SseOp::MovLH: // dst = src1 with the high quadword = the low quadword of src
			s.Src1(0), s.Src(0), s.Shuffle64(0, 2), s.DstTop(0);
			break;

		case SseOp::MovLoLoad:
		case SseOp::MovHiLoad:
			s.Src1(0), c.Get(kHost), c.Mem(O::I64Load, 0);
			c.SimdLane(S::I64x2ReplaceLane, in.sse == SseOp::MovHiLoad ? 1 : 0);
			s.DstTop(0);
			break;

		case SseOp::MovLoStore:
		case SseOp::MovHiStore:
			c.Get(kHost), e.LoadVec(in.src.reg, 0);
			c.SimdLane(S::I64x2ExtractLane, in.sse == SseOp::MovHiStore ? 1 : 0);
			c.Mem(O::I64Store, 0);
			break;

		case SseOp::MovDup:
			if (in.imm8 == 2 && in.vl == 128 && src_mem) { // movddup xmm, m64
				c.Get(kHost), c.Mem(O::I64Load, 0), c.Simd(S::I64x2Splat), s.DstTop(0);
				break;
			}
			for (int h = 0; h < halves; h++) {
				s.Src(h), c.Set(kY), c.Get(kY), c.Get(kY);
				if (in.imm8 == 2) {
					s.Shuffle64(0, 0);
				} else if (in.imm8 == 1) {
					s.Shuffle32(1, 1, 3, 3);
				} else {
					s.Shuffle32(0, 0, 2, 2);
				}
				s.DstTop(h);
			}
			break;

		case SseOp::Add:
		case SseOp::Sub:
		case SseOp::Mul:
		case SseOp::Div:
		case SseOp::Min:
		case SseOp::Max:
		case SseOp::Sqrt:
			if (in.scalar) {
				const uint32_t a = f64 ? kDa : kF;
				const uint32_t b = f64 ? kDb : kG;
				s.SrcScalar(in.fsize), c.Set(b);
				if (in.sse == SseOp::Sqrt) {
					c.Get(b), c.Op(f64 ? O::F64Sqrt : O::F32Sqrt);
				} else {
					s.RegScalar(in.src1.reg, in.fsize), c.Set(a);
					switch (in.sse) {
						case SseOp::Add: c.Get(a), c.Get(b), c.Op(f64 ? O::F64Add : O::F32Add); break;
						case SseOp::Sub: c.Get(a), c.Get(b), c.Op(f64 ? O::F64Sub : O::F32Sub); break;
						case SseOp::Mul: c.Get(a), c.Get(b), c.Op(f64 ? O::F64Mul : O::F32Mul); break;
						case SseOp::Div: c.Get(a), c.Get(b), c.Op(f64 ? O::F64Div : O::F32Div); break;
						case SseOp::Min: // a < b ? a : b (NaN or equal -> b, as on x86)
							c.Get(a), c.Get(b), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Lt : O::F32Lt);
							c.Op(O::Select);
							break;
						default: // Max: a > b ? a : b
							c.Get(a), c.Get(b), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Gt : O::F32Gt);
							c.Op(O::Select);
							break;
					}
				}
				s.StoreScalarResult(in.fsize);
			} else {
				for (int h = 0; h < halves; h++) {
					s.Src(h), c.Set(kY);
					if (in.sse != SseOp::Sqrt) {
						s.Src1(h), c.Set(kX);
					}
					switch (in.sse) {
						case SseOp::Add: c.Get(kX), c.Get(kY), c.Simd(f64 ? S::F64x2Add : S::F32x4Add); break;
						case SseOp::Sub: c.Get(kX), c.Get(kY), c.Simd(f64 ? S::F64x2Sub : S::F32x4Sub); break;
						case SseOp::Mul: c.Get(kX), c.Get(kY), c.Simd(f64 ? S::F64x2Mul : S::F32x4Mul); break;
						case SseOp::Div: c.Get(kX), c.Get(kY), c.Simd(f64 ? S::F64x2Div : S::F32x4Div); break;
						// x86 min(a, b) = a < b ? a : b = pmin(b, a); max likewise with pmax.
						case SseOp::Min: c.Get(kY), c.Get(kX), c.Simd(f64 ? S::F64x2Pmin : S::F32x4Pmin); break;
						case SseOp::Max: c.Get(kY), c.Get(kX), c.Simd(f64 ? S::F64x2Pmax : S::F32x4Pmax); break;
						default: c.Get(kY), c.Simd(f64 ? S::F64x2Sqrt : S::F32x4Sqrt); break;
					}
					s.DstTop(h);
				}
			}
			break;

		case SseOp::And:
		case SseOp::AndN:
		case SseOp::Or:
		case SseOp::Xor:
		case SseOp::PAddD:
		case SseOp::PSubD:
		case SseOp::PAddQ:
		case SseOp::PSubQ:
		case SseOp::PCmpEqD:
		case SseOp::PCmpGtD:
			for (int h = 0; h < halves; h++) {
				if (in.sse == SseOp::AndN) { // ~src1 & src
					s.Src(h), s.Src1(h), c.Simd(S::V128AndNot);
				} else {
					s.Src1(h), s.Src(h);
					switch (in.sse) {
						case SseOp::And: c.Simd(S::V128And); break;
						case SseOp::Or: c.Simd(S::V128Or); break;
						case SseOp::Xor: c.Simd(S::V128Xor); break;
						case SseOp::PAddD: c.Simd(S::I32x4Add); break;
						case SseOp::PSubD: c.Simd(S::I32x4Sub); break;
						case SseOp::PAddQ: c.Simd(S::I64x2Add); break;
						case SseOp::PSubQ: c.Simd(S::I64x2Sub); break;
						case SseOp::PCmpEqD: c.Simd(S::I32x4Eq); break;
						default: c.Simd(S::I32x4GtS); break;
					}
				}
				s.DstTop(h);
			}
			break;

		case SseOp::Bin:
			for (int h = 0; h < halves; h++) {
				if (in.swap) {
					s.Src(h), s.Src1(h);
				} else {
					s.Src1(h), s.Src(h);
				}
				c.Simd(in.simd);
				s.DstTop(h);
			}
			break;

		case SseOp::Unary:
			for (int h = 0; h < halves; h++) {
				s.Src(h), c.Simd(in.simd), s.DstTop(h);
			}
			break;

		case SseOp::Cmp:
			if (in.scalar) {
				const uint32_t a = f64 ? kDa : kF;
				const uint32_t b = f64 ? kDb : kG;
				s.SrcScalar(in.fsize), c.Set(b);
				s.RegScalar(in.src1.reg, in.fsize), c.Set(a);
				s.Src1(0);
				if (f64) {
					c.I64(0), s.ScalarCompare(true, a, b, in.imm8), c.Op(O::I64ExtendI32U), c.Op(O::I64Sub);
					c.SimdLane(S::I64x2ReplaceLane, 0);
				} else {
					c.I32(0), s.ScalarCompare(false, a, b, in.imm8), c.Op(O::I32Sub);
					c.SimdLane(S::I32x4ReplaceLane, 0);
				}
				s.DstTop(0);
			} else {
				for (int h = 0; h < halves; h++) {
					s.Src(h), c.Set(kY);
					s.Src1(h), c.Set(kX);
					s.PackedCompare(f64, kX, kY, in.imm8);
					s.DstTop(h);
				}
			}
			break;

		case SseOp::Shufps:
			for (int h = 0; h < halves; h++) {
				s.Src1(h), s.Src(h);
				if (f64) { // shufpd: a bit per element; the upper half uses bits 2 and 3
					const uint8_t i = static_cast<uint8_t>(in.imm8 >> (2 * h));
					s.Shuffle64(i & 1, static_cast<uint8_t>(2 + ((i >> 1) & 1)));
				} else {
					const uint8_t i = in.imm8;
					s.Shuffle32(i & 3, (i >> 2) & 3, static_cast<uint8_t>(4 + ((i >> 4) & 3)),
					            static_cast<uint8_t>(4 + ((i >> 6) & 3)));
				}
				s.DstTop(h);
			}
			break;

		case SseOp::Pshufd:
			for (int h = 0; h < halves; h++) {
				const uint8_t i = in.imm8;
				s.Src(h), c.Set(kY), c.Get(kY), c.Get(kY);
				s.Shuffle32(i & 3, (i >> 2) & 3, (i >> 4) & 3, (i >> 6) & 3);
				s.DstTop(h);
			}
			break;

		case SseOp::UnpckLo32:
		case SseOp::UnpckHi32:
		case SseOp::UnpckLo64:
		case SseOp::UnpckHi64:
			for (int h = 0; h < halves; h++) {
				s.Src1(h), s.Src(h);
				switch (in.sse) {
					case SseOp::UnpckLo32: s.Shuffle32(0, 4, 1, 5); break;
					case SseOp::UnpckHi32: s.Shuffle32(2, 6, 3, 7); break;
					case SseOp::UnpckLo64: s.Shuffle32(0, 1, 4, 5); break;
					default: s.Shuffle32(2, 3, 6, 7); break;
				}
				s.DstTop(h);
			}
			break;

		case SseOp::Shuffle2:
			for (int h = 0; h < halves; h++) {
				uint8_t lanes[16];
				bool    src_only = false;
				PatternBytes(in.pattern, in.imm8, h, lanes, &src_only);
				if (src_only) {
					s.Src(h), c.Set(kY), c.Get(kY), c.Get(kY);
				} else {
					s.Src1(h), s.Src(h);
				}
				c.Shuffle(lanes);
				s.DstTop(h);
			}
			break;

		case SseOp::PShiftW:
		case SseOp::PShiftD:
		case SseOp::PShiftQ: {
			// The source is the r/m register; the destination is the same register (legacy) or
			// VEX.vvvv.
			const uint32_t bits = in.sse == SseOp::PShiftW ? 16 : (in.sse == SseOp::PShiftD ? 32 : 64);
			uint32_t       cnt  = in.imm8;
			for (int h = 0; h < halves; h++) {
				if (cnt >= bits && in.shift != X64::ShiftOp::Sar) {
					c.V128Zero(); // logical shifts by >= the lane size clear the register
				} else {
					s.Src(h), c.I32(static_cast<int32_t>(cnt >= bits ? bits - 1 : cnt));
					if (bits == 16) {
						c.Simd(in.shift == X64::ShiftOp::Shl ? S::I16x8Shl : (in.shift == X64::ShiftOp::Shr ? S::I16x8ShrU : S::I16x8ShrS));
					} else if (bits == 32) {
						c.Simd(in.shift == X64::ShiftOp::Shl ? S::I32x4Shl : (in.shift == X64::ShiftOp::Shr ? S::I32x4ShrU : S::I32x4ShrS));
					} else {
						c.Simd(in.shift == X64::ShiftOp::Shl ? S::I64x2Shl : S::I64x2ShrU);
					}
				}
				s.DstTop(h);
			}
			break;
		}

		case SseOp::ByteShift: // psrldq/pslldq: bytes shifted in are zero
			for (int h = 0; h < halves; h++) {
				uint8_t        lanes[16];
				const uint32_t n = in.imm8;
				for (uint32_t i = 0; i < 16; i++) {
					if (in.shift == X64::ShiftOp::Shr) {
						lanes[i] = static_cast<uint8_t>(i + n < 16 ? i + n : 16);
					} else {
						lanes[i] = static_cast<uint8_t>(i >= n ? i - n : 16);
					}
				}
				s.Src(h), c.V128Zero(), c.Shuffle(lanes);
				s.DstTop(h);
			}
			break;

		case SseOp::ShiftXmm: {
			// The count is the low quadword of src (also for 256-bit shifts); counts beyond the
			// lane size clear logical shifts and fill arithmetic ones with the sign.
			const uint32_t bits = in.fsize;
			if (src_mem) {
				c.Get(kHost), c.Mem(O::I64Load, 0);
			} else {
				e.LoadVec(in.src.reg, 0), c.SimdLane(S::I64x2ExtractLane, 0);
			}
			c.Set(kS);
			for (int h = 0; h < halves; h++) {
				s.Src1(h);
				if (in.shift == X64::ShiftOp::Sar) {
					c.Get(kS), c.I64(bits - 1), c.Get(kS), c.I64(bits - 1), c.Op(O::I64LtU), c.Op(O::Select);
					c.Op(O::I32WrapI64);
					c.Simd(bits == 16 ? S::I16x8ShrS : S::I32x4ShrS);
				} else {
					c.Get(kS), c.Op(O::I32WrapI64);
					const bool left = in.shift == X64::ShiftOp::Shl;
					if (bits == 16) {
						c.Simd(left ? S::I16x8Shl : S::I16x8ShrU);
					} else if (bits == 32) {
						c.Simd(left ? S::I32x4Shl : S::I32x4ShrU);
					} else {
						c.Simd(left ? S::I64x2Shl : S::I64x2ShrU);
					}
					c.V128Zero(), c.Get(kS), c.I64(bits), c.Op(O::I64LtU), c.Op(O::Select);
				}
				s.DstTop(h);
			}
			break;
		}

		case SseOp::Pshufb: // a mask byte with bit 7 set gives 0, else it indexes the low 4 bits
			for (int h = 0; h < halves; h++) {
				s.Src1(h), s.Src(h), c.I32(0x8f), c.Simd(S::I8x16Splat), c.Simd(S::V128And);
				c.Simd(S::I8x16Swizzle);
				s.DstTop(h);
			}
			break;

		case SseOp::BlendV: // lanes whose mask lane (src2) has the sign bit set come from src
			for (int h = 0; h < halves; h++) {
				s.Src(h), s.Src1(h), e.LoadVec(in.src2.reg, h);
				if (in.fsize == 8) {
					c.I32(7), c.Simd(S::I8x16ShrS);
				} else if (in.fsize == 32) {
					c.I32(31), c.Simd(S::I32x4ShrS);
				} else {
					c.I32(63), c.Simd(S::I64x2ShrS);
				}
				c.Simd(S::V128Bitselect);
				s.DstTop(h);
			}
			break;

		case SseOp::MaskLoad:  // lanes whose mask lane (src1) has the sign bit clear are 0
		case SseOp::MaskStore: // only lanes whose mask lane has the sign bit set are written
			// The whole operand was translated above: an access that would fault, or crosses a
			// page, goes to the interpreter, which only touches the lanes the mask selects.
			for (int h = 0; h < halves; h++) {
				if (in.sse == SseOp::MaskStore) {
					c.Get(kHost);
					e.LoadVec(in.src.reg, h);
					c.Get(kHost), c.SimdMem(S::V128Load, 16u * h);
				} else {
					s.Src(h), c.V128Zero();
				}
				s.Src1(h);
				if (f64) {
					c.I32(63), c.Simd(S::I64x2ShrS);
				} else {
					c.I32(31), c.Simd(S::I32x4ShrS);
				}
				c.Simd(S::V128Bitselect);
				if (in.sse == SseOp::MaskStore) {
					c.SimdMem(S::V128Store, 16u * h);
				} else {
					s.DstTop(h);
				}
			}
			break;

		case SseOp::Insert128: // both halves are read before either is written
			for (int h = 0; h < 2; h++) {
				if (in.imm8 == 2 || in.imm8 == h) {
					s.Src(0);
				} else {
					s.Src1(h);
				}
				c.Set(kW0 + static_cast<uint32_t>(h));
			}
			s.Dst(0, kW0), s.Dst(1, kW1);
			break;

		case SseOp::Extract128:
			if (dst_mem) {
				c.Get(kHost), e.LoadVec(in.src.reg, in.imm8 & 1), c.SimdMem(S::V128Store, 0);
			} else {
				e.LoadVec(in.src.reg, in.imm8 & 1), c.Set(kX);
				e.StoreVec(in.dst.reg, 0, kX), e.ZeroUpper(in.dst.reg);
			}
			break;

		case SseOp::Perm2x128:
			for (int h = 0; h < 2; h++) {
				const uint8_t sel = static_cast<uint8_t>(in.imm8 >> (4 * h));
				if ((sel & 8) != 0) {
					c.V128Zero();
				} else if ((sel & 2) != 0) {
					s.Src(sel & 1);
				} else {
					s.Src1(sel & 1);
				}
				c.Set(kW0 + static_cast<uint32_t>(h));
			}
			s.Dst(0, kW0), s.Dst(1, kW1);
			break;

		case SseOp::PermQ: // dst quadword i = src quadword (imm8 >> 2i) & 3
			s.Src(0), c.Set(kW0), s.Src(1), c.Set(kW1);
			for (int h = 0; h < 2; h++) {
				c.Get(kW0), c.Get(kW1);
				s.Shuffle64((in.imm8 >> (4 * h)) & 3, (in.imm8 >> (4 * h + 2)) & 3);
				s.DstTop(h);
			}
			break;

		case SseOp::PermD: // dst dword i = src dword (src1 dword i & 7)
			s.Src(0), c.Set(kW0), s.Src(1), c.Set(kW1);
			s.Src1(0), c.Set(kW2), s.Src1(1), c.Set(kW3);
			for (int h = 0; h < 2; h++) {
				const uint32_t idx_local = h == 0 ? kW2 : kW3;
				// Byte indices into a 16-byte half: (index & 3) * 4 + 0..3.
				c.Get(idx_local), c.I32(3), c.Simd(S::I32x4Splat), c.Simd(S::V128And);
				c.I32(2), c.Simd(S::I32x4Shl);
				c.I32(0x01010101), c.Simd(S::I32x4Splat), c.Simd(S::I32x4Mul);
				c.I32(0x03020100), c.Simd(S::I32x4Splat), c.Simd(S::I32x4Add), c.Set(kZ);
				c.Get(kW1), c.Get(kZ), c.Simd(S::I8x16Swizzle);
				c.Get(kW0), c.Get(kZ), c.Simd(S::I8x16Swizzle);
				c.Get(idx_local), c.I32(29), c.Simd(S::I32x4Shl), c.I32(31), c.Simd(S::I32x4ShrS);
				c.Simd(S::V128Bitselect);
				s.DstTop(h);
			}
			break;

		case SseOp::Broadcast:
			if (src_mem) {
				c.Get(kHost);
				switch (in.fsize) {
					case 8: c.Mem(O::I32Load8U, 0); break;
					case 16: c.Mem(O::I32Load16U, 0); break;
					case 32: c.Mem(O::I32Load, 0); break;
					default: c.Mem(O::I64Load, 0); break;
				}
			} else {
				e.LoadVec(in.src.reg, 0);
				switch (in.fsize) {
					case 8: c.SimdLane(S::I8x16ExtractLaneU, 0); break;
					case 16: c.SimdLane(S::I16x8ExtractLaneU, 0); break;
					case 32: c.SimdLane(S::I32x4ExtractLane, 0); break;
					default: c.SimdLane(S::I64x2ExtractLane, 0); break;
				}
			}
			switch (in.fsize) {
				case 8: c.Simd(S::I8x16Splat); break;
				case 16: c.Simd(S::I16x8Splat); break;
				case 32: c.Simd(S::I32x4Splat); break;
				default: c.Simd(S::I64x2Splat); break;
			}
			c.Set(kY);
			for (int h = 0; h < halves; h++) {
				s.Dst(h, kY);
			}
			break;

		case SseOp::Movmsk: {
			const uint32_t op    = in.fsize == 8 ? S::I8x16Bitmask : (in.fsize == 32 ? S::I32x4Bitmask : S::I64x2Bitmask);
			const int32_t  lanes = 128 / in.fsize;
			e.LoadVec(in.src.reg, 0), c.Simd(op);
			if (halves == 2) {
				e.LoadVec(in.src.reg, 1), c.Simd(op), c.I32(lanes), c.Op(O::I32Shl), c.Op(O::I32Or);
			}
			c.Op(O::I64ExtendI32U), c.Set(kV);
			e.StoreReg(in.dst.reg, 64, kV);
			break;
		}

		case SseOp::Ptest: {
			if (!flags) {
				break;
			}
			// ZF = (dst & src) == 0, CF = (~dst & src) == 0; PF (lazily), AF, SF and OF = 0.
			// vtestps/vtestpd (variant 32/64) test only each lane's sign bit.
			const uint32_t any = in.variant == 32 ? S::I32x4Bitmask : in.variant == 64 ? S::I64x2Bitmask : S::V128AnyTrue;
			for (int h = 0; h < halves; h++) {
				e.LoadVec(in.dst.reg, h), s.Src(h), c.Simd(S::V128And);
				if (h != 0) {
					c.Simd(S::V128Or);
				}
			}
			c.Simd(any), c.Op(O::I32Eqz), c.Set(kT);
			for (int h = 0; h < halves; h++) {
				s.Src(h), e.LoadVec(in.dst.reg, h), c.Simd(S::V128AndNot);
				if (h != 0) {
					c.Simd(S::V128Or);
				}
			}
			c.Simd(any), c.Op(O::I32Eqz), c.Set(kCf);
			e.UpdateFlags(kCF | kAF | kZF | kSF | kOF | kLazyParity, [&]() {
				c.Get(kCf), c.Get(kT), c.I32(6), c.Op(O::I32Shl), c.Op(O::I32Or);
				c.I32(1 << 24), c.Op(O::I32Or);
			});
			break;
		}

		case SseOp::Extract: {
			const uint8_t lane = static_cast<uint8_t>(in.imm8 & (128 / in.fsize - 1));
			if (dst_mem) {
				c.Get(kHost);
			}
			e.LoadVec(in.src.reg, 0);
			switch (in.fsize) {
				case 8: c.SimdLane(S::I8x16ExtractLaneU, lane); break;
				case 16: c.SimdLane(S::I16x8ExtractLaneU, lane); break;
				case 32: c.SimdLane(S::I32x4ExtractLane, lane); break;
				default: c.SimdLane(S::I64x2ExtractLane, lane); break;
			}
			if (dst_mem) {
				switch (in.fsize) {
					case 8: c.Mem(O::I32Store8, 0); break;
					case 16: c.Mem(O::I32Store16, 0); break;
					case 32: c.Mem(O::I32Store, 0); break;
					default: c.Mem(O::I64Store, 0); break;
				}
			} else {
				if (in.fsize != 64) {
					c.Op(O::I64ExtendI32U);
				}
				c.Set(kV);
				e.StoreReg(in.dst.reg, 64, kV);
			}
			break;
		}

		case SseOp::Insert: {
			const uint8_t lane = static_cast<uint8_t>(in.imm8 & (128 / in.fsize - 1));
			s.Src1(0);
			if (src_mem) {
				c.Get(kHost);
				switch (in.fsize) {
					case 8: c.Mem(O::I32Load8U, 0); break;
					case 16: c.Mem(O::I32Load16U, 0); break;
					case 32: c.Mem(O::I32Load, 0); break;
					default: c.Mem(O::I64Load, 0); break;
				}
			} else {
				e.LoadReg(in.src.reg);
				if (in.fsize != 64) {
					c.Op(O::I32WrapI64);
				}
			}
			switch (in.fsize) {
				case 8: c.SimdLane(S::I8x16ReplaceLane, lane); break;
				case 16: c.SimdLane(S::I16x8ReplaceLane, lane); break;
				case 32: c.SimdLane(S::I32x4ReplaceLane, lane); break;
				default: c.SimdLane(S::I64x2ReplaceLane, lane); break;
			}
			s.DstTop(0);
			break;
		}

		case SseOp::Insertps: {
			s.Src1(0);
			if (src_mem) {
				c.Get(kHost), c.Mem(O::I32Load, 0);
			} else {
				e.LoadVec(in.src.reg, 0), c.SimdLane(S::I32x4ExtractLane, (in.imm8 >> 6) & 3);
			}
			c.SimdLane(S::I32x4ReplaceLane, (in.imm8 >> 4) & 3);
			if ((in.imm8 & 15) != 0) {
				uint8_t keep[16];
				for (int i = 0; i < 16; i++) {
					keep[i] = ((in.imm8 >> (i / 4)) & 1) != 0 ? 0 : 0xff;
				}
				s.Const(keep), c.Simd(S::V128And);
			}
			s.DstTop(0);
			break;
		}

		case SseOp::Extend: {
			const bool zx  = in.trunc;
			auto       ext = [&](uint8_t w, bool high) {
                switch (w) {
                    case 8:
                        c.Simd(high ? (zx ? S::I16x8ExtendHighI8x16U : S::I16x8ExtendHighI8x16S)
                                    : (zx ? S::I16x8ExtendLowI8x16U : S::I16x8ExtendLowI8x16S));
                        break;
                    case 16:
                        c.Simd(high ? (zx ? S::I32x4ExtendHighI16x8U : S::I32x4ExtendHighI16x8S)
                                    : (zx ? S::I32x4ExtendLowI16x8U : S::I32x4ExtendLowI16x8S));
                        break;
                    default:
                        c.Simd(high ? (zx ? S::I64x2ExtendHighI32x4U : S::I64x2ExtendHighI32x4S)
                                    : (zx ? S::I64x2ExtendLowI32x4U : S::I64x2ExtendLowI32x4S));
                        break;
                }
			};
			if (in.vl == 256) { // twice-as-wide lanes only: the low and high halves of a 16-byte source
				s.Src(0), c.Set(kW0); // read before the first write, which may be the same register
				for (int h = 0; h < 2; h++) {
					c.Get(kW0), ext(in.src_width, h == 1), s.DstTop(h);
				}
				break;
			}
			if (src_mem) {
				const uint32_t n = MemSize(in);
				c.Get(kHost);
				if (n == 8) {
					c.SimdMem(S::V128Load64Zero, 0);
				} else if (n == 4) {
					c.SimdMem(S::V128Load32Zero, 0);
				} else {
					c.Mem(O::I32Load16U, 0), c.Simd(S::I32x4Splat);
				}
			} else {
				e.LoadVec(in.src.reg, 0);
			}
			for (uint8_t w = in.src_width; w < in.fsize; w = static_cast<uint8_t>(w * 2)) {
				ext(w, false);
			}
			s.DstTop(0);
			break;
		}

		case SseOp::Round: {
			const bool by_mxcsr = (in.imm8 & 4) != 0;
			if (in.scalar) {
				const uint32_t v = f64 ? kDa : kF;
				s.SrcScalar(in.fsize);
				if (by_mxcsr) {
					c.Set(v), s.RoundByMxcsr(false, f64, v), c.Get(v);
				} else {
					s.RoundOp(false, f64, in.imm8 & 3);
				}
				s.StoreScalarResult(in.fsize);
			} else {
				for (int h = 0; h < halves; h++) {
					s.Src(h);
					if (by_mxcsr) {
						c.Set(kY), s.RoundByMxcsr(true, f64, kY), c.Get(kY);
					} else {
						s.RoundOp(true, f64, in.imm8 & 3);
					}
					s.DstTop(h);
				}
			}
			break;
		}

		case SseOp::Hadd:
		case SseOp::Hsub: // dst = (src1[0] op src1[1], ..., src[0] op src[1], ...)
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kX), s.Src(h), c.Set(kY);
				c.Get(kX), c.Get(kY);
				f64 ? s.Shuffle64(0, 2) : s.Shuffle32(0, 2, 4, 6);
				c.Get(kX), c.Get(kY);
				f64 ? s.Shuffle64(1, 3) : s.Shuffle32(1, 3, 5, 7);
				if (in.sse == SseOp::Hadd) {
					c.Simd(f64 ? S::F64x2Add : S::F32x4Add);
				} else {
					c.Simd(f64 ? S::F64x2Sub : S::F32x4Sub);
				}
				s.DstTop(h);
			}
			break;

		case SseOp::CvtPs2Pd:
		case SseOp::CvtDq2Pd:
			if (src_mem) {
				c.Get(kHost), c.SimdMem(S::V128Load64Zero, 0);
			} else {
				e.LoadVec(in.src.reg, 0);
			}
			c.Simd(in.sse == SseOp::CvtPs2Pd ? S::F64x2PromoteLowF32x4 : S::F64x2ConvertLowI32x4S);
			s.DstTop(0);
			break;

		case SseOp::CvtPd2Ps:
			s.Src(0), c.Simd(S::F32x4DemoteF64x2Zero), s.DstTop(0);
			break;

		case SseOp::CvtPd2Dq: {
			// Lanes that don't fit in an int32 (or NaN) give 0x80000000, as on x86.
			s.Src(0), c.Set(kY);
			if (!in.trunc) {
				s.RoundByMxcsr(true, true, kY);
			}
			c.Get(kY), c.Simd(S::I32x4TruncSatF64x2SZero);
			c.I32(static_cast<int32_t>(0x80000000u)), c.Simd(S::I32x4Splat);
			c.Get(kY), c.F64(-2147483649.0), c.Simd(S::F64x2Splat), c.Simd(S::F64x2Gt);
			c.Get(kY), c.F64(2147483648.0), c.Simd(S::F64x2Splat), c.Simd(S::F64x2Lt);
			c.Simd(S::V128And);
			c.V128Zero(), c.Simd(S::V128Not);
			s.Shuffle32(0, 2, 4, 5); // the 64-bit masks as 32-bit lanes; lanes 2 and 3 keep the zeros
			c.Simd(S::V128Bitselect);
			s.DstTop(0);
			break;
		}

		case SseOp::Fma: s.Fma(at, idx); break;

		case SseOp::PMulHi: // the high words of the 16 x 16-bit products
			for (int h = 0; h < halves; h++) {
				const bool u = in.trunc;
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Get(kZ), c.Simd(u ? S::I32x4ExtMulLowI16x8U : S::I32x4ExtMulLowI16x8S);
				c.I32(16), c.Simd(u ? S::I32x4ShrU : S::I32x4ShrS);
				c.Get(kY), c.Get(kZ), c.Simd(u ? S::I32x4ExtMulHighI16x8U : S::I32x4ExtMulHighI16x8S);
				c.I32(16), c.Simd(u ? S::I32x4ShrU : S::I32x4ShrS);
				c.Simd(u ? S::I16x8NarrowI32x4U : S::I16x8NarrowI32x4S); // exact: the values fit
				s.DstTop(h);
			}
			break;

		case SseOp::PMulHrsw: // (a * b + 0x4000) >> 15, where -32768 * -32768 wraps to -32768
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Get(kZ), c.Simd(S::I16x8Q15MulrSatS); // saturates that case to 0x7fff
				c.Get(kY), c.I32(0x8000), c.Simd(S::I16x8Splat), c.Simd(S::I16x8Eq);
				c.Get(kZ), c.I32(0x8000), c.Simd(S::I16x8Splat), c.Simd(S::I16x8Eq);
				c.Simd(S::V128And), c.Simd(S::V128Xor);
				s.DstTop(h);
			}
			break;

		case SseOp::Psadbw: { // per quadword: the sum of the absolute byte differences
			static const uint8_t low16[16] = {0xff, 0xff, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0, 0, 0, 0, 0, 0};
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Get(kZ), c.Simd(S::I8x16SubSatU);
				c.Get(kZ), c.Get(kY), c.Simd(S::I8x16SubSatU);
				c.Simd(S::V128Or);
				c.Simd(S::I16x8ExtAddPairwiseI8x16U), c.Simd(S::I32x4ExtAddPairwiseI16x8U), c.Tee(kY);
				c.I32(32), c.Simd(S::I64x2ShrU), c.Get(kY), c.Simd(S::I32x4Add);
				s.Const(low16), c.Simd(S::V128And);
				s.DstTop(h);
			}
			break;
		}

		case SseOp::Palignr: { // per half: bytes imm8.. of src1:src (src is the low 16 bytes)
			const unsigned n = in.imm8;
			for (int h = 0; h < halves; h++) {
				uint8_t lanes[16];
				if (n >= 32) {
					c.V128Zero();
				} else if (n >= 16) {
					for (unsigned i = 0; i < 16; i++) {
						lanes[i] = static_cast<uint8_t>(n - 16 + i < 16 ? n - 16 + i : 16);
					}
					s.Src1(h), c.V128Zero(), c.Shuffle(lanes);
				} else {
					for (unsigned i = 0; i < 16; i++) {
						lanes[i] = static_cast<uint8_t>(n + i);
					}
					s.Src(h), s.Src1(h), c.Shuffle(lanes);
				}
				s.DstTop(h);
			}
			break;
		}

		case SseOp::PHadd: { // (pairs of src1, pairs of src) added or subtracted, per half
			const bool w16 = in.fsize == 16, sub = (in.variant & 1) != 0, sat = (in.variant & 2) != 0;
			uint8_t    even[16], odd[16];
			const int  size = w16 ? 2 : 4;
			for (int i = 0; i < 16; i++) {
				const int lane = i / size, b = i % size;
				even[i] = static_cast<uint8_t>(lane * 2 * size + b);
				odd[i]  = static_cast<uint8_t>((lane * 2 + 1) * size + b);
			}
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Get(kZ), c.Shuffle(even);
				c.Get(kY), c.Get(kZ), c.Shuffle(odd);
				if (w16) {
					c.Simd(sub ? (sat ? S::I16x8SubSatS : S::I16x8Sub) : (sat ? S::I16x8AddSatS : S::I16x8Add));
				} else {
					c.Simd(sub ? S::I32x4Sub : S::I32x4Add);
				}
				s.DstTop(h);
			}
			break;
		}

		case SseOp::PMaddubsw: { // unsigned bytes of src1 times signed bytes of src, pairs summed
			uint8_t even[16], odd[16];
			for (int i = 0; i < 16; i++) {
				even[i] = static_cast<uint8_t>((i / 2) * 4 + i % 2);
				odd[i]  = static_cast<uint8_t>((i / 2) * 4 + 2 + i % 2);
			}
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Simd(S::I16x8ExtendLowI8x16U), c.Get(kZ), c.Simd(S::I16x8ExtendLowI8x16S);
				c.Simd(S::I16x8Mul), c.Set(kW0); // the products fit in 16 bits
				c.Get(kY), c.Simd(S::I16x8ExtendHighI8x16U), c.Get(kZ), c.Simd(S::I16x8ExtendHighI8x16S);
				c.Simd(S::I16x8Mul), c.Set(kW1);
				c.Get(kW0), c.Get(kW1), c.Shuffle(even);
				c.Get(kW0), c.Get(kW1), c.Shuffle(odd);
				c.Simd(S::I16x8AddSatS);
				s.DstTop(h);
			}
			break;
		}

		case SseOp::PSign: { // src1 lanes negated where src is negative, zeroed where it is zero
			const uint32_t neg = in.fsize == 8 ? S::I8x16Neg : (in.fsize == 16 ? S::I16x8Neg : S::I32x4Neg);
			const uint32_t sar = in.fsize == 8 ? S::I8x16ShrS : (in.fsize == 16 ? S::I16x8ShrS : S::I32x4ShrS);
			const uint32_t eq  = in.fsize == 8 ? S::I8x16Eq : (in.fsize == 16 ? S::I16x8Eq : S::I32x4Eq);
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY), c.Simd(neg), c.Get(kY);
				c.Get(kZ), c.I32(in.fsize - 1), c.Simd(sar); // all ones where src is negative
				c.Simd(S::V128Bitselect);
				c.Get(kZ), c.V128Zero(), c.Simd(eq);
				c.Simd(S::V128AndNot);
				s.DstTop(h);
			}
			break;
		}

		case SseOp::VarShift: { // each lane of src1 shifted by the matching lane of src
			const bool q = in.fsize == 64;
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.Set(kY), s.Src(h), c.Set(kZ);
				c.Get(kY);
				for (uint8_t lane = 0; lane < (q ? 2 : 4); lane++) {
					if (q) {
						c.Get(kZ), c.SimdLane(S::I64x2ExtractLane, lane), c.Set(kS);
						c.Get(kY), c.SimdLane(S::I64x2ExtractLane, lane), c.Get(kS);
						c.Op(in.shift == X64::ShiftOp::Shl ? O::I64Shl : O::I64ShrU);
						c.I64(0), c.Get(kS), c.I64(64), c.Op(O::I64LtU), c.Op(O::Select);
						c.SimdLane(S::I64x2ReplaceLane, lane);
						continue;
					}
					c.Get(kZ), c.SimdLane(S::I32x4ExtractLane, lane), c.Set(kT);
					c.Get(kY), c.SimdLane(S::I32x4ExtractLane, lane);
					if (in.shift == X64::ShiftOp::Sar) { // counts past 31 fill with the sign
						c.Get(kT), c.I32(31), c.Get(kT), c.I32(32), c.Op(O::I32LtU), c.Op(O::Select);
						c.Op(O::I32ShrS);
					} else {
						c.Get(kT), c.Op(in.shift == X64::ShiftOp::Shl ? O::I32Shl : O::I32ShrU);
						c.I32(0), c.Get(kT), c.I32(32), c.Op(O::I32LtU), c.Op(O::Select);
					}
					c.SimdLane(S::I32x4ReplaceLane, lane);
				}
				s.DstTop(h);
			}
			break;
		}

		case SseOp::PMulDq: // the signed low dwords of each quadword, multiplied to 64 bits
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.I32(32), c.Simd(S::I64x2Shl), c.I32(32), c.Simd(S::I64x2ShrS);
				s.Src(h), c.I32(32), c.Simd(S::I64x2Shl), c.I32(32), c.Simd(S::I64x2ShrS);
				c.Simd(S::I64x2Mul);
				s.DstTop(h);
			}
			break;

		case SseOp::PermilVar: { // dst lanes = the lanes of src1 that the control lanes in src pick
			static const uint8_t in32[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
			static const uint8_t in64[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
			for (int h = 0; h < halves; h++) {
				s.Src1(h);
				s.Src(h);
				if (in.fsize == 32) { // byte index (ctrl & 3) * 4 + 0..3
					c.I32(3), c.Simd(S::I32x4Splat), c.Simd(S::V128And);
					c.I32(2), c.Simd(S::I32x4Shl);
					c.I32(0x01010101), c.Simd(S::I32x4Splat), c.Simd(S::I32x4Mul);
					s.Const(in32);
				} else { // byte index ((ctrl >> 1) & 1) * 8 + 0..7
					c.I32(1), c.Simd(S::I64x2ShrU);
					c.I64(1), c.Simd(S::I64x2Splat), c.Simd(S::V128And);
					c.I32(3), c.Simd(S::I64x2Shl);
					c.I64(0x0101010101010101), c.Simd(S::I64x2Splat), c.Simd(S::I64x2Mul);
					s.Const(in64);
				}
				c.Simd(S::V128Or);
				c.Simd(S::I8x16Swizzle);
				s.DstTop(h);
			}
			break;
		}

		case SseOp::Dpp: { // dpps/dppd per half: products masked by imm8[7:4], summed pairwise,
			                // written to the lanes imm8[3:0] selects (others +0.0)
			const bool f64v  = in.fsize == 64;
			const int  lanes = f64v ? 2 : 4;
			uint8_t    take[16], put[16];
			for (int i = 0; i < 16; i++) {
				const int lane = i / (16 / lanes);
				take[i] = ((in.imm8 >> (4 + lane)) & 1) != 0 ? 0xff : 0;
				put[i]  = ((in.imm8 >> lane) & 1) != 0 ? 0xff : 0;
			}
			for (int h = 0; h < halves; h++) {
				s.Src1(h), s.Src(h), c.Simd(f64v ? S::F64x2Mul : S::F32x4Mul);
				s.Const(take), c.Simd(S::V128And), c.Tee(kY);
				if (f64v) {
					c.Get(kY), c.Get(kY), s.Shuffle64(1, 0), c.Simd(S::F64x2Add);
				} else {
					c.Get(kY), c.Get(kY), s.Shuffle32(1, 0, 3, 2), c.Simd(S::F32x4Add), c.Tee(kZ);
					c.Get(kZ), c.Get(kZ), s.Shuffle32(2, 3, 0, 1), c.Simd(S::F32x4Add);
				}
				s.Const(put), c.Simd(S::V128And);
				s.DstTop(h);
			}
			break;
		}

		case SseOp::PMulUdq: // the low dwords of each quadword, multiplied to 64 bits
			for (int h = 0; h < halves; h++) {
				s.Src1(h), c.I64(0xffffffff), c.Simd(S::I64x2Splat), c.Simd(S::V128And);
				s.Src(h), c.I64(0xffffffff), c.Simd(S::I64x2Splat), c.Simd(S::V128And);
				c.Simd(S::I64x2Mul);
				s.DstTop(h);
			}
			break;

		case SseOp::CvtDq2Ps:
			for (int h = 0; h < halves; h++) {
				s.Src(h), c.Simd(S::F32x4ConvertI32x4S), s.DstTop(h);
			}
			break;

		case SseOp::CvtPs2Dq:
		case SseOp::CvtTPs2Dq:
			for (int h = 0; h < halves; h++) {
				s.Src(h), c.Set(kY);
				s.PackedToInt(in.sse == SseOp::CvtPs2Dq);
				s.DstTop(h);
			}
			break;

		case SseOp::CvtSi2F:
			if (src_mem) {
				c.Get(kHost), c.Mem(in.width == 64 ? O::I64Load : O::I32Load, 0);
			} else {
				e.LoadReg(in.src.reg);
				if (in.width == 32) {
					c.Op(O::I32WrapI64);
				}
			}
			if (f64) {
				c.Op(in.width == 64 ? O::F64ConvertI64S : O::F64ConvertI32S);
			} else {
				c.Op(in.width == 64 ? O::F32ConvertI64S : O::F32ConvertI32S);
			}
			s.StoreScalarResult(in.fsize);
			break;

		case SseOp::CvtF2Si:
			s.SrcScalar(in.fsize), c.Set(f64 ? kDa : kF);
			s.ScalarToInt(f64, in.width, !in.trunc);
			c.Set(kV);
			e.StoreReg(in.dst.reg, in.width, kV);
			break;

		case SseOp::CvtF2F:
			s.SrcScalar(in.fsize);
			c.Op(f64 ? O::F32DemoteF64 : O::F64PromoteF32);
			s.StoreScalarResult(f64 ? 32 : 64);
			break;

		case SseOp::Comis: {
			if (!flags) {
				break;
			}
			const uint32_t a = f64 ? kDa : kF;
			const uint32_t b = f64 ? kDb : kG;
			s.SrcScalar(in.fsize), c.Set(b);
			s.RegScalar(in.dst.reg, in.fsize), c.Set(a);
			const uint8_t ne = f64 ? O::F64Ne : O::F32Ne;
			// unordered -> kT
			c.Get(a), c.Get(a), c.Op(ne), c.Get(b), c.Get(b), c.Op(ne), c.Op(O::I32Or), c.Set(kT);
			e.FlagsStoreBegin();
			e.LoadFlags();
			c.I32(static_cast<int32_t>(~(kCF | kAF | kZF | kSF | kOF | kLazyParity))); // as StoreFlags
			c.Op(O::I32And);
			// CF = unordered | a < b
			c.Get(kT), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Lt : O::F32Lt), c.Op(O::I32Or);
			c.Op(O::I32Or);
			// ZF = unordered | a == b
			c.Get(kT), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Eq : O::F32Eq), c.Op(O::I32Or);
			c.I32(6), c.Op(O::I32Shl), c.Op(O::I32Or);
			// PF = unordered; Blink keeps parity lazily, so store a byte with the right parity.
			c.I32(1), c.Get(kT), c.Op(O::I32Sub), c.I32(24), c.Op(O::I32Shl), c.Op(O::I32Or);
			e.FlagsStoreEnd();
			break;
		}
	}
}

} // namespace Jit
