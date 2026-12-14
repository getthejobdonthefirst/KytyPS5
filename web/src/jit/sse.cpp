#include "jit/sse.h"

#include <cstdint>

namespace Jit {

namespace {

using X64::SseOp;
namespace S = Wasm::Simd;
namespace O = Wasm::Op;

bool IsMem(const X64::Operand& o) {
	return o.type == X64::Operand::Type::Mem;
}

// Operations whose 128-bit memory operand must be 16-byte aligned (legacy SSE encoding).
bool NeedsAlignment(const X64::Insn& in) {
	if (in.scalar) {
		return false;
	}
	switch (in.sse) {
		case SseOp::MovUnaligned:
		case SseOp::MovScalar:
		case SseOp::MovdToXmm:
		case SseOp::MovdFromXmm:
		case SseOp::MovqLoad:
		case SseOp::MovqStore:
		case SseOp::CvtSi2F:
		case SseOp::CvtF2Si:
		case SseOp::CvtF2F:
		case SseOp::Comis: return false;
		default: return true;
	}
}

// Size in bytes of the memory operand.
uint32_t MemSize(const X64::Insn& in) {
	switch (in.sse) {
		case SseOp::MovScalar:
		case SseOp::CvtF2Si:
		case SseOp::CvtF2F:
		case SseOp::Comis: return in.fsize / 8u;
		case SseOp::MovdToXmm:
		case SseOp::MovdFromXmm:
		case SseOp::CvtSi2F: return in.width / 8u;
		case SseOp::MovqLoad:
		case SseOp::MovqStore: return 8;
		default: return in.scalar ? in.fsize / 8u : 16;
	}
}

class SseEmitter {
public:
	SseEmitter(Emitter& e, const X64::Insn& in): m_e(e), m_c(e.Code()), m_in(in) {}

	// Pushes the 128-bit source operand (xmm register or translated memory).
	void SrcV128() {
		if (IsMem(m_in.src)) {
			m_c.Get(kHost), m_c.SimdMem(S::V128Load, 0);
		} else {
			m_e.LoadXmm(m_in.src.reg);
		}
	}

	// Pushes the low scalar of the source as f32/f64.
	void SrcScalar(uint8_t fsize) {
		if (IsMem(m_in.src)) {
			m_c.Get(kHost), m_c.Mem(fsize == 32 ? O::F32Load : O::F64Load, 0);
		} else {
			m_e.LoadXmm(m_in.src.reg);
			m_c.SimdLane(fsize == 32 ? S::F32x4ExtractLane : S::F64x2ExtractLane, 0);
		}
	}

	void DstScalar(uint8_t fsize) {
		m_e.LoadXmm(m_in.dst.reg);
		m_c.SimdLane(fsize == 32 ? S::F32x4ExtractLane : S::F64x2ExtractLane, 0);
	}

	// Replaces the low float lane of dst with the f32/f64 on the stack (saved in kF/kDa first).
	void StoreDstScalar(uint8_t fsize) {
		const uint32_t tmp = fsize == 32 ? kF : kDa;
		m_c.Set(tmp);
		m_e.LoadXmm(m_in.dst.reg), m_c.Get(tmp);
		m_c.SimdLane(fsize == 32 ? S::F32x4ReplaceLane : S::F64x2ReplaceLane, 0);
		m_c.Set(kX);
		m_e.StoreXmm(m_in.dst.reg, kX);
	}

	void StoreDstV128() {
		m_c.Set(kX);
		m_e.StoreXmm(m_in.dst.reg, kX);
	}

	// Zero vector with the i32/i64 on the stack in lane 0.
	void ZeroExtendLow(bool is64) {
		const uint32_t tmp = is64 ? kV : kT;
		m_c.Set(tmp);
		m_c.V128Zero(), m_c.Get(tmp);
		m_c.SimdLane(is64 ? S::I64x2ReplaceLane : S::I32x4ReplaceLane, 0);
	}

	void Shuffle(uint8_t l0, uint8_t l1, uint8_t l2, uint8_t l3) { // 32-bit lane indices 0..7
		uint8_t lanes[16];
		const uint8_t sel[4] = {l0, l1, l2, l3};
		for (int i = 0; i < 4; i++) {
			for (int b = 0; b < 4; b++) {
				lanes[i * 4 + b] = static_cast<uint8_t>(sel[i] * 4 + b);
			}
		}
		m_c.Shuffle(lanes);
	}

	// Packed compare with x86 predicate 0..7 on locals kX (dst) and kY (src).
	void PackedCompare(bool f64) {
		const uint32_t eq = f64 ? S::F64x2Eq : S::F32x4Eq;
		const uint32_t ne = f64 ? S::F64x2Ne : S::F32x4Ne;
		const uint32_t lt = f64 ? S::F64x2Lt : S::F32x4Lt;
		const uint32_t le = f64 ? S::F64x2Le : S::F32x4Le;
		auto ordered = [&]() {
			m_c.Get(kX), m_c.Get(kX), m_c.Simd(eq);
			m_c.Get(kY), m_c.Get(kY), m_c.Simd(eq);
			m_c.Simd(S::V128And);
		};
		switch (m_in.imm8) {
			case 0: m_c.Get(kX), m_c.Get(kY), m_c.Simd(eq); break;
			case 1: m_c.Get(kX), m_c.Get(kY), m_c.Simd(lt); break;
			case 2: m_c.Get(kX), m_c.Get(kY), m_c.Simd(le); break;
			case 3: ordered(), m_c.Simd(S::V128Not); break;
			case 4: m_c.Get(kX), m_c.Get(kY), m_c.Simd(ne); break;
			case 5: m_c.Get(kX), m_c.Get(kY), m_c.Simd(lt), m_c.Simd(S::V128Not); break;
			case 6: m_c.Get(kX), m_c.Get(kY), m_c.Simd(le), m_c.Simd(S::V128Not); break;
			default: ordered(); break;
		}
	}

	// Scalar compare with predicate on (a, b) in locals; pushes i32 0/1.
	void ScalarCompare(bool f64, uint32_t a, uint32_t b) {
		const uint8_t eq = f64 ? O::F64Eq : O::F32Eq;
		const uint8_t ne = f64 ? O::F64Ne : O::F32Ne;
		const uint8_t lt = f64 ? O::F64Lt : O::F32Lt;
		const uint8_t le = f64 ? O::F64Le : O::F32Le;
		auto ordered = [&]() {
			m_c.Get(a), m_c.Get(a), m_c.Op(eq), m_c.Get(b), m_c.Get(b), m_c.Op(eq);
			m_c.Op(O::I32And);
		};
		switch (m_in.imm8) {
			case 0: m_c.Get(a), m_c.Get(b), m_c.Op(eq); break;
			case 1: m_c.Get(a), m_c.Get(b), m_c.Op(lt); break;
			case 2: m_c.Get(a), m_c.Get(b), m_c.Op(le); break;
			case 3: ordered(), m_c.Op(O::I32Eqz); break;
			case 4: m_c.Get(a), m_c.Get(b), m_c.Op(ne); break;
			case 5: m_c.Get(a), m_c.Get(b), m_c.Op(lt), m_c.Op(O::I32Eqz); break;
			case 6: m_c.Get(a), m_c.Get(b), m_c.Op(le), m_c.Op(O::I32Eqz); break;
			default: ordered(); break;
		}
	}

	// cvttps2dq/cvtps2dq: like i32x4.trunc_sat_f32x4_s, but out-of-range and NaN lanes give
	// 0x80000000 as on x86. Operand in kY.
	void PackedToInt(bool round) {
		if (round) {
			m_c.Get(kY), m_c.Simd(S::F32x4Nearest), m_c.Set(kY);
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
			m_c.Get(v), m_c.Op(f64 ? O::F64Nearest : O::F32Nearest), m_c.Set(v);
		}
		const double lim = width == 64 ? 9223372036854775808.0 : 2147483648.0;
		auto konst = [&](double d) { f64 ? m_c.F64(d) : m_c.F32(static_cast<float>(d)); };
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

private:
	Emitter&          m_e;
	Wasm::Code&       m_c;
	const X64::Insn&  m_in;
};

} // namespace

void EmitSse(Emitter& e, const X64::Insn& in, uint64_t at, uint64_t next, uint32_t idx,
             bool flags) {
	Wasm::Code& c = e.Code();
	SseEmitter  s(e, in);
	const bool  src_mem = IsMem(in.src);
	const bool  dst_mem = IsMem(in.dst);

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
		case SseOp::MovAligned:
		case SseOp::MovUnaligned:
			if (dst_mem) {
				c.Get(kHost), e.LoadXmm(in.src.reg), c.SimdMem(S::V128Store, 0);
			} else {
				s.SrcV128(), s.StoreDstV128();
			}
			break;

		case SseOp::MovScalar:
			if (dst_mem) {
				c.Get(kHost), e.LoadXmm(in.src.reg);
				if (f64) {
					c.SimdLane(S::I64x2ExtractLane, 0), c.Mem(O::I64Store, 0);
				} else {
					c.SimdLane(S::I32x4ExtractLane, 0), c.Mem(O::I32Store, 0);
				}
			} else if (src_mem) {
				c.Get(kHost), c.Mem(f64 ? O::I64Load : O::I32Load, 0);
				s.ZeroExtendLow(f64), s.StoreDstV128();
			} else {
				// Register to register: replace the low element only (bitwise, keeps NaNs).
				e.LoadXmm(in.dst.reg), e.LoadXmm(in.src.reg);
				c.SimdLane(f64 ? S::I64x2ExtractLane : S::I32x4ExtractLane, 0);
				c.SimdLane(f64 ? S::I64x2ReplaceLane : S::I32x4ReplaceLane, 0);
				s.StoreDstV128();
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
			s.ZeroExtendLow(in.width == 64), s.StoreDstV128();
			break;

		case SseOp::MovdFromXmm:
			if (dst_mem) {
				c.Get(kHost), e.LoadXmm(in.src.reg);
				if (in.width == 64) {
					c.SimdLane(S::I64x2ExtractLane, 0), c.Mem(O::I64Store, 0);
				} else {
					c.SimdLane(S::I32x4ExtractLane, 0), c.Mem(O::I32Store, 0);
				}
			} else {
				e.LoadXmm(in.src.reg);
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
				e.LoadXmm(in.src.reg), c.SimdLane(S::I64x2ExtractLane, 0);
			}
			s.ZeroExtendLow(true), s.StoreDstV128();
			break;

		case SseOp::MovqStore:
			if (dst_mem) {
				c.Get(kHost), e.LoadXmm(in.src.reg), c.SimdLane(S::I64x2ExtractLane, 0);
				c.Mem(O::I64Store, 0);
			} else {
				e.LoadXmm(in.src.reg), c.SimdLane(S::I64x2ExtractLane, 0);
				s.ZeroExtendLow(true), s.StoreDstV128();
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
					s.DstScalar(in.fsize), c.Set(a);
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
				s.StoreDstScalar(in.fsize);
			} else {
				s.SrcV128(), c.Set(kY);
				e.LoadXmm(in.dst.reg), c.Set(kX);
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
				s.StoreDstV128();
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
			s.SrcV128(), c.Set(kY);
			e.LoadXmm(in.dst.reg), c.Set(kX);
			if (in.sse == SseOp::AndN) { // ~dst & src
				c.Get(kY), c.Get(kX), c.Simd(S::V128AndNot);
			} else {
				c.Get(kX), c.Get(kY);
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
			s.StoreDstV128();
			break;

		case SseOp::Cmp:
			if (in.scalar) {
				const uint32_t a = f64 ? kDa : kF;
				const uint32_t b = f64 ? kDb : kG;
				s.SrcScalar(in.fsize), c.Set(b);
				s.DstScalar(in.fsize), c.Set(a);
				e.LoadXmm(in.dst.reg);
				if (f64) {
					c.I64(0), s.ScalarCompare(true, a, b), c.Op(O::I64ExtendI32U), c.Op(O::I64Sub);
					c.SimdLane(S::I64x2ReplaceLane, 0);
				} else {
					c.I32(0), s.ScalarCompare(false, a, b), c.Op(O::I32Sub);
					c.SimdLane(S::I32x4ReplaceLane, 0);
				}
				s.StoreDstV128();
			} else {
				s.SrcV128(), c.Set(kY);
				e.LoadXmm(in.dst.reg), c.Set(kX);
				s.PackedCompare(f64);
				s.StoreDstV128();
			}
			break;

		case SseOp::Shufps: {
			s.SrcV128(), c.Set(kY);
			e.LoadXmm(in.dst.reg), c.Set(kX);
			const uint8_t i = in.imm8;
			c.Get(kX), c.Get(kY);
			s.Shuffle(i & 3, (i >> 2) & 3, static_cast<uint8_t>(4 + ((i >> 4) & 3)),
			          static_cast<uint8_t>(4 + ((i >> 6) & 3)));
			s.StoreDstV128();
			break;
		}

		case SseOp::Pshufd: {
			s.SrcV128(), c.Set(kY);
			const uint8_t i = in.imm8;
			c.Get(kY), c.Get(kY);
			s.Shuffle(i & 3, (i >> 2) & 3, (i >> 4) & 3, (i >> 6) & 3);
			s.StoreDstV128();
			break;
		}

		case SseOp::UnpckLo32:
		case SseOp::UnpckHi32:
		case SseOp::UnpckLo64:
		case SseOp::UnpckHi64:
			s.SrcV128(), c.Set(kY);
			e.LoadXmm(in.dst.reg), c.Set(kX);
			c.Get(kX), c.Get(kY);
			switch (in.sse) {
				case SseOp::UnpckLo32: s.Shuffle(0, 4, 1, 5); break;
				case SseOp::UnpckHi32: s.Shuffle(2, 6, 3, 7); break;
				case SseOp::UnpckLo64: s.Shuffle(0, 1, 4, 5); break;
				default: s.Shuffle(2, 3, 6, 7); break;
			}
			s.StoreDstV128();
			break;

		case SseOp::PShiftD:
		case SseOp::PShiftQ: {
			const bool     q    = in.sse == SseOp::PShiftQ;
			const uint32_t bits = q ? 64 : 32;
			uint32_t       cnt  = in.imm8;
			if (cnt >= bits && in.shift != X64::ShiftOp::Sar) {
				c.V128Zero(); // logical shifts by >= the lane size clear the register
			} else {
				if (cnt >= bits) {
					cnt = bits - 1;
				}
				e.LoadXmm(in.dst.reg), c.I32(static_cast<int32_t>(cnt));
				switch (in.shift) {
					case X64::ShiftOp::Shl: c.Simd(q ? S::I64x2Shl : S::I32x4Shl); break;
					case X64::ShiftOp::Shr: c.Simd(q ? S::I64x2ShrU : S::I32x4ShrU); break;
					default: c.Simd(S::I32x4ShrS); break;
				}
			}
			s.StoreDstV128();
			break;
		}

		case SseOp::CvtDq2Ps:
			s.SrcV128(), c.Simd(S::F32x4ConvertI32x4S), s.StoreDstV128();
			break;

		case SseOp::CvtPs2Dq:
		case SseOp::CvtTPs2Dq:
			s.SrcV128(), c.Set(kY);
			s.PackedToInt(in.sse == SseOp::CvtPs2Dq);
			s.StoreDstV128();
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
			s.StoreDstScalar(in.fsize);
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
			s.StoreDstScalar(f64 ? 32 : 64);
			break;

		case SseOp::Comis: {
			if (!flags) {
				break;
			}
			const uint32_t a = f64 ? kDa : kF;
			const uint32_t b = f64 ? kDb : kG;
			s.SrcScalar(in.fsize), c.Set(b);
			s.DstScalar(in.fsize), c.Set(a);
			const uint8_t ne = f64 ? O::F64Ne : O::F32Ne;
			// unordered -> kT
			c.Get(a), c.Get(a), c.Op(ne), c.Get(b), c.Get(b), c.Op(ne), c.Op(O::I32Or), c.Set(kT);
			const Layout& l = e.GetLayout();
			c.Get(kM);
			c.Get(kM), c.Mem(O::I32Load, l.flags);
			c.I32(static_cast<int32_t>(~(kCF | kPF | kAF | kZF | kSF | kOF | kLazyParity)));
			c.Op(O::I32And);
			// CF = unordered | a < b
			c.Get(kT), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Lt : O::F32Lt), c.Op(O::I32Or);
			c.Op(O::I32Or);
			// ZF = unordered | a == b
			c.Get(kT), c.Get(a), c.Get(b), c.Op(f64 ? O::F64Eq : O::F32Eq), c.Op(O::I32Or);
			c.I32(6), c.Op(O::I32Shl), c.Op(O::I32Or);
			// PF = unordered; Blink keeps parity lazily, so store a byte with the right parity.
			c.I32(1), c.Get(kT), c.Op(O::I32Sub), c.I32(24), c.Op(O::I32Shl), c.Op(O::I32Or);
			c.Mem(O::I32Store, l.flags);
			break;
		}
	}
}

} // namespace Jit
