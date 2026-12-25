#include "jit/x64_decoder.h"

#include "jit/wasm_builder.h"

namespace Jit::X64 {

namespace {

struct Reader {
	const uint8_t* p;
	uint32_t       pos = 0;
	uint8_t        U8() { return p[pos++]; }
	int64_t        S8() { return static_cast<int8_t>(U8()); }
	int64_t        S16() {
		uint16_t v = p[pos] | (p[pos + 1] << 8);
		pos += 2;
		return static_cast<int16_t>(v);
	}
	int64_t S32() {
		uint32_t v = static_cast<uint32_t>(p[pos]) | (static_cast<uint32_t>(p[pos + 1]) << 8) |
		             (static_cast<uint32_t>(p[pos + 2]) << 16) |
		             (static_cast<uint32_t>(p[pos + 3]) << 24);
		pos += 4;
		return static_cast<int32_t>(v);
	}
	int64_t S64() {
		uint64_t lo = static_cast<uint32_t>(S32());
		uint64_t hi = static_cast<uint32_t>(S32());
		return static_cast<int64_t>(lo | (hi << 32u));
	}
};

struct Prefixes {
	bool    osz  = false;
	uint8_t rep  = 0; // 0xf2 or 0xf3
	bool    lock = false;
	uint8_t seg  = 0; // 4 for fs
	bool    rex  = false;
	uint8_t rex_w = 0, rex_r = 0, rex_x = 0, rex_b = 0;
	bool    vex  = false;
	uint8_t vvvv = 0; // VEX.vvvv, already inverted
	uint8_t vl   = 0; // VEX.L
};

struct ModRm {
	uint8_t mod = 0, reg = 0, rm = 0;
};

Operand RegOp(uint8_t r) {
	Operand o;
	o.type = Operand::Type::Reg;
	o.reg  = r;
	return o;
}

Operand ImmOp(int64_t v) {
	Operand o;
	o.type = Operand::Type::Imm;
	o.imm  = v;
	return o;
}

// Reads ModRM (+SIB, displacement). Returns the r/m operand; `m.reg` holds the reg field with REX.R.
Operand ReadModRm(Reader& r, const Prefixes& px, ModRm& m) {
	uint8_t b = r.U8();
	m.mod     = b >> 6;
	m.reg     = static_cast<uint8_t>(((b >> 3) & 7) | (px.rex_r << 3));
	m.rm      = b & 7;
	if (m.mod == 3) {
		return RegOp(static_cast<uint8_t>(m.rm | (px.rex_b << 3)));
	}
	Operand o;
	o.type = Operand::Type::Mem;
	o.seg  = px.seg;
	if (m.rm == 4) {
		uint8_t sib   = r.U8();
		uint8_t scale = sib >> 6;
		uint8_t index = static_cast<uint8_t>(((sib >> 3) & 7) | (px.rex_x << 3));
		uint8_t base  = sib & 7;
		o.scale       = static_cast<uint8_t>(1u << scale);
		o.index       = index == 4 ? 0xff : index;
		if (base == 5 && m.mod == 0) {
			o.base = 0xff;
			o.disp = r.S32();
		} else {
			o.base = static_cast<uint8_t>(base | (px.rex_b << 3));
		}
	} else if (m.rm == 5 && m.mod == 0) {
		o.base = kRipBase;
		o.disp = r.S32();
	} else {
		o.base = static_cast<uint8_t>(m.rm | (px.rex_b << 3));
	}
	if (m.mod == 1) {
		o.disp += r.S8();
	} else if (m.mod == 2) {
		o.disp += r.S32();
	}
	return o;
}

// Byte registers 4..7 without REX are AH, CH, DH, BH, which the translator doesn't model.
bool IsHighByteReg(const Operand& o, const Prefixes& px) {
	return o.type == Operand::Type::Reg && !px.rex && o.reg >= 4 && o.reg < 8;
}

// Map-1 (0f xx) opcodes that DecodeSse handles.
bool IsSseOpcode(uint8_t op2) {
	switch (op2) {
		case 0x10: case 0x11: case 0x12: case 0x13: case 0x14: case 0x15: case 0x16: case 0x17:
		case 0x28: case 0x29: case 0x2a: case 0x2b: case 0x2c: case 0x2d: case 0x2e: case 0x2f:
		case 0x50: case 0x51: case 0x54: case 0x55: case 0x56: case 0x57:
		case 0x58: case 0x59: case 0x5a: case 0x5b: case 0x5c: case 0x5d: case 0x5e: case 0x5f:
		case 0x60: case 0x61: case 0x62: case 0x63: case 0x64: case 0x65: case 0x66: case 0x67:
		case 0x68: case 0x69: case 0x6a: case 0x6b: case 0x6c: case 0x6d: case 0x6e: case 0x6f:
		case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x7c:
		case 0x7d: case 0x7e: case 0x7f: case 0xc2: case 0xc4: case 0xc5: case 0xc6:
		case 0xd1: case 0xd2: case 0xd3: case 0xd4: case 0xd5: case 0xd6: case 0xd7:
		case 0xd8: case 0xd9: case 0xda: case 0xdb: case 0xdc: case 0xdd: case 0xde: case 0xdf:
		case 0xe0: case 0xe1: case 0xe2: case 0xe3: case 0xe4: case 0xe5: case 0xe6: case 0xe7:
		case 0xe8: case 0xe9: case 0xea: case 0xeb: case 0xec: case 0xed: case 0xee: case 0xef:
		case 0xf0: case 0xf1: case 0xf2: case 0xf3: case 0xf4: case 0xf5: case 0xf6:
		case 0xf8: case 0xf9: case 0xfa: case 0xfb: case 0xfc: case 0xfd: case 0xfe:
			return true;
		default: return false;
	}
}

namespace S = Wasm::Simd;

// Decodes an SSE or AVX instruction in opcode map `map` (1: 0f, 2: 0f 38, 3: 0f 3a), legacy or
// VEX-encoded. Returns false if it isn't supported.
bool DecodeSse(Reader& r, const Prefixes& px, uint8_t map, uint8_t op2, Insn& in) {
	enum { kNone, k66, kF3, kF2 } pfx;
	if (px.rep == 0xf3) {
		pfx = kF3;
	} else if (px.rep == 0xf2) {
		pfx = kF2;
	} else {
		pfx = px.osz ? k66 : kNone;
	}
	if (px.rep != 0 && px.osz) {
		return false;
	}
	const bool vex = px.vex;
	in.vex         = vex;
	in.vl          = vex && px.vl ? 256 : 128;
	ModRm m;
	// Default shape: xmm dst (reg field), xmm/mem src (r/m field), first source vvvv or dst.
	auto load_form = [&]() {
		in.src  = ReadModRm(r, px, m);
		in.dst  = RegOp(m.reg);
		in.src1 = vex ? RegOp(px.vvvv) : in.dst;
	};
	auto store_form = [&]() {
		in.dst  = ReadModRm(r, px, m);
		in.src  = RegOp(m.reg);
		in.src1 = vex ? RegOp(px.vvvv) : in.dst;
	};
	auto float_kind = [&]() { // ps / pd / ss / sd
		in.fsize  = (pfx == k66 || pfx == kF2) ? 64 : 32;
		in.scalar = pfx == kF3 || pfx == kF2;
		if (in.scalar) {
			in.vl = 128;
		}
	};
	auto bin = [&](uint32_t simd, bool swap = false) {
		in.sse  = SseOp::Bin;
		in.simd = simd;
		in.swap = swap;
		load_form();
		return true;
	};
	auto unary = [&](uint32_t simd) {
		in.sse  = SseOp::Unary;
		in.simd = simd;
		load_form();
		return true;
	};
	auto shuffle2 = [&](Pattern pattern) {
		in.sse     = SseOp::Shuffle2;
		in.pattern = pattern;
		load_form();
		return true;
	};
	const uint8_t gpr_width = px.rex_w != 0 ? 64 : 32;
	// Operations with no 256-bit form (VEX.L=1 is invalid for them).
	const bool    no256     = vex && px.vl != 0;
	// AVX2 integer forms need VEX.256 support in the emitter like the float ones; VEX-only opcodes
	// need VEX.
	if (map == 2) {
		if (pfx != k66) {
			return false;
		}
		switch (op2) {
			case 0x00:
				in.sse = SseOp::Pshufb;
				load_form();
				return true;
			case 0x01: case 0x02: case 0x03: case 0x05: case 0x06: case 0x07:
				// phaddw, phaddd, phaddsw, phsubw, phsubd, phsubsw
				in.sse     = SseOp::PHadd;
				in.fsize   = (op2 & 3) == 2 ? 32 : 16;
				in.variant = static_cast<uint8_t>((op2 >= 5 ? 1 : 0) | ((op2 & 3) == 3 ? 2 : 0));
				load_form();
				return true;
			case 0x04:
				in.sse = SseOp::PMaddubsw;
				load_form();
				return true;
			case 0x08: case 0x09: case 0x0a: // psignb, psignw, psignd
				in.sse   = SseOp::PSign;
				in.fsize = static_cast<uint8_t>(8 << (op2 - 8));
				load_form();
				return true;
			case 0x0b:
				in.sse = SseOp::PMulHrsw;
				load_form();
				return true;
			case 0x0c: case 0x0d: // vpermilps, vpermilpd with a control vector
				if (!vex || px.rex_w != 0) return false;
				in.sse   = SseOp::PermilVar;
				in.fsize = op2 == 0x0c ? 32 : 64;
				load_form();
				return true;
			case 0x28:
				in.sse = SseOp::PMulDq;
				load_form();
				return true;
			case 0x2c: case 0x2d: case 0x2e: case 0x2f: // vmaskmovps/pd load, store
			case 0x8c: case 0x8e: {                     // vpmaskmovd/q load, store
				if (!vex || (op2 < 0x80 && px.rex_w != 0)) return false;
				const bool store = op2 == 0x2e || op2 == 0x2f || op2 == 0x8e;
				in.sse           = store ? SseOp::MaskStore : SseOp::MaskLoad;
				in.fsize         = op2 >= 0x80 ? (px.rex_w != 0 ? 64 : 32) : ((op2 & 1) != 0 ? 64 : 32);
				store ? store_form() : load_form();
				// The mask is VEX.vvvv; there is no register form.
				return (store ? in.dst : in.src).type == Operand::Type::Mem;
			}
			case 0x45: case 0x46: case 0x47: // vpsrlvd/q, vpsravd, vpsllvd/q
				if (!vex || (op2 == 0x46 && px.rex_w != 0)) return false;
				in.sse   = SseOp::VarShift;
				in.fsize = px.rex_w != 0 ? 64 : 32;
				in.shift = op2 == 0x45 ? ShiftOp::Shr : (op2 == 0x46 ? ShiftOp::Sar : ShiftOp::Shl);
				load_form();
				return true;
			case 0x10: case 0x14: case 0x15: // pblendvb, blendvps, blendvpd with xmm0
				if (vex) return false;
				in.sse   = SseOp::BlendV;
				in.fsize = op2 == 0x10 ? 8 : (op2 == 0x14 ? 32 : 64);
				load_form();
				in.src2 = RegOp(0);
				return true;
			case 0x16: case 0x36: // vpermps, vpermd
				if (!vex || in.vl != 256 || px.rex_w != 0) return false;
				in.sse = SseOp::PermD;
				load_form();
				return true;
			case 0x17:
				if (vex && px.rex_w != 0) return false;
				in.sse = SseOp::Ptest;
				load_form();
				return true;
			case 0x0e: case 0x0f: // vtestps, vtestpd: ptest of the lanes' sign bits
				if (!vex || px.rex_w != 0) return false;
				in.sse     = SseOp::Ptest;
				in.variant = op2 == 0x0e ? 32 : 64;
				load_form();
				return true;
			case 0x18: case 0x19: case 0x58: case 0x59: case 0x78: case 0x79: // broadcasts
				if (!vex || px.rex_w != 0) return false;
				in.sse   = SseOp::Broadcast;
				in.fsize = op2 == 0x18 || op2 == 0x58 ? 32 : op2 == 0x19 || op2 == 0x59 ? 64 : op2 == 0x78 ? 8 : 16;
				if (op2 == 0x19 && in.vl != 256) return false;
				load_form();
				// vbroadcastss/sd from a register needs AVX2, which the PS5 has.
				return true;
			case 0x1a: case 0x5a: // vbroadcastf128/i128 m128
				if (!vex || in.vl != 256 || px.rex_w != 0) return false;
				in.sse = SseOp::Insert128;
				load_form();
				if (in.src.type != Operand::Type::Mem) return false;
				in.imm8 = 2; // both halves
				return true;
			case 0x1c: return unary(S::I8x16Abs);
			case 0x1d: return unary(S::I16x8Abs);
			case 0x1e: return unary(S::I32x4Abs);
			case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25:
			case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35: {
				// pmovsx/pmovzx: bw, bd, bq, wd, wq, dq
				static const uint8_t from[6] = {8, 8, 8, 16, 16, 32}, to[6] = {16, 32, 64, 32, 64, 64};
				const uint8_t k = op2 & 7;
				in.sse          = SseOp::Extend;
				in.src_width    = from[k];
				in.fsize        = to[k];
				in.trunc        = op2 >= 0x30; // zero-extend
				load_form();
				// 256-bit results only from twice-as-wide lanes (bw, wd, dq).
				if (in.vl == 256 && to[k] != from[k] * 2) return false;
				return true;
			}
			case 0x29: return bin(S::I64x2Eq);
			case 0x2a: // movntdqa: an aligned load; the non-temporal hint changes nothing here
				if (vex && px.vvvv != 0) return false;
				in.sse = SseOp::MovAligned;
				load_form();
				return in.src.type == Operand::Type::Mem;
			case 0x2b: return bin(S::I16x8NarrowI32x4U);
			case 0x37: return bin(S::I64x2GtS);
			case 0x38: return bin(S::I8x16MinS);
			case 0x39: return bin(S::I32x4MinS);
			case 0x3a: return bin(S::I16x8MinU);
			case 0x3b: return bin(S::I32x4MinU);
			case 0x3c: return bin(S::I8x16MaxS);
			case 0x3d: return bin(S::I32x4MaxS);
			case 0x3e: return bin(S::I16x8MaxU);
			case 0x3f: return bin(S::I32x4MaxU);
			case 0x40: return bin(S::I32x4Mul);
			default: break;
		}
		if (vex && op2 >= 0x98 && op2 <= 0xbf && (op2 & 0x0f) >= 0x08) {
			// vfmadd, vfmsub, vfnmadd, vfnmsub: 132 (9x), 213 (ax), 231 (bx); even = packed,
			// odd = scalar. Single precision only (W0); the interpreter does the rest.
			if (px.rex_w != 0) return false;
			const uint8_t kind = (op2 & 0x0f) >> 1; // 4 madd, 5 msub, 6 nmadd, 7 nmsub
			in.sse         = SseOp::Fma;
			in.fsize       = 32;
			in.scalar      = (op2 & 1) != 0;
			in.fma_order   = op2 < 0xa0 ? 132 : (op2 < 0xb0 ? 213 : 231);
			in.fma_neg_mul = kind >= 6;
			in.fma_neg_add = kind == 5 || kind == 7;
			load_form();
			if (in.scalar) in.vl = 128;
			return true;
		}
		return false;
	}
	if (map == 3) {
		if (pfx != k66) {
			return false;
		}
		switch (op2) {
			case 0x00: case 0x01: // vpermq, vpermpd
				if (!vex || in.vl != 256 || px.rex_w == 0) return false;
				in.sse = SseOp::PermQ;
				load_form();
				in.imm8 = r.U8();
				return true;
			case 0x02: // vpblendd
				if (!vex || px.rex_w != 0) return false;
				shuffle2(Pattern::Blend32);
				in.imm8 = r.U8();
				return true;
			case 0x04: case 0x05: // vpermilps, vpermilpd with imm8
				if (!vex || px.rex_w != 0) return false;
				shuffle2(op2 == 0x04 ? Pattern::Permil32 : Pattern::Permil64);
				in.imm8 = r.U8();
				return true;
			case 0x06: case 0x46: // vperm2f128, vperm2i128
				if (!vex || in.vl != 256 || px.rex_w != 0) return false;
				in.sse = SseOp::Perm2x128;
				load_form();
				in.imm8 = r.U8();
				return true;
			case 0x08: case 0x09: case 0x0a: case 0x0b: // roundps/pd/ss/sd
				in.sse    = SseOp::Round;
				in.fsize  = (op2 & 1) != 0 ? 64 : 32;
				in.scalar = op2 >= 0x0a;
				load_form();
				if (in.scalar) in.vl = 128;
				in.imm8 = r.U8();
				return true;
			case 0x0c: case 0x0d: case 0x0e: // blendps, blendpd, pblendw
				shuffle2(op2 == 0x0c ? Pattern::Blend32 : (op2 == 0x0d ? Pattern::Blend64 : Pattern::Blend16));
				in.imm8 = r.U8();
				return true;
			case 0x0f: // palignr
				in.sse = SseOp::Palignr;
				load_form();
				in.imm8 = r.U8();
				return true;
			case 0x40: case 0x41: // dpps, dppd (dppd has no 256-bit form)
				if (op2 == 0x41 && no256) return false;
				in.sse   = SseOp::Dpp;
				in.fsize = op2 == 0x40 ? 32 : 64;
				load_form();
				in.imm8 = r.U8();
				return true;
			case 0x14: case 0x15: case 0x16: case 0x17: // pextrb/w/d/q, extractps to r/m
				if (no256) return false;
				in.sse   = SseOp::Extract;
				in.fsize = op2 == 0x14 ? 8 : op2 == 0x15 ? 16 : (op2 == 0x16 && px.rex_w != 0) ? 64 : 32;
				in.dst   = ReadModRm(r, px, m);
				in.src   = RegOp(m.reg);
				in.vl    = 128;
				in.imm8  = r.U8();
				return true;
			case 0x18: case 0x38: // vinsertf128, vinserti128
				if (!vex || in.vl != 256 || px.rex_w != 0) return false;
				in.sse = SseOp::Insert128;
				load_form();
				in.imm8 = r.U8() & 1;
				return true;
			case 0x19: case 0x39: // vextractf128, vextracti128
				if (!vex || in.vl != 256 || px.rex_w != 0) return false;
				in.sse  = SseOp::Extract128;
				in.dst  = ReadModRm(r, px, m);
				in.src  = RegOp(m.reg);
				in.imm8 = r.U8() & 1;
				return true;
			case 0x20: case 0x22: // pinsrb, pinsrd/q
				if (no256) return false;
				in.sse   = SseOp::Insert;
				in.fsize = op2 == 0x20 ? 8 : (px.rex_w != 0 ? 64 : 32);
				load_form();
				in.vl   = 128;
				in.imm8 = r.U8();
				return true;
			case 0x21:
				if (no256) return false;
				in.sse = SseOp::Insertps;
				load_form();
				in.vl   = 128;
				in.imm8 = r.U8();
				return true;
			case 0x4a: case 0x4b: case 0x4c: { // vblendvps/pd, vpblendvb: mask register in imm8[7:4]
				if (!vex || px.rex_w != 0) return false;
				in.sse   = SseOp::BlendV;
				in.fsize = op2 == 0x4a ? 32 : (op2 == 0x4b ? 64 : 8);
				load_form();
				in.src2 = RegOp(static_cast<uint8_t>(r.U8() >> 4));
				return true;
			}
			default: return false;
		}
	}

	switch (op2) {
		case 0x10:
		case 0x11:
			if (pfx == kF3 || pfx == kF2) {
				in.sse   = SseOp::MovScalar;
				in.fsize = pfx == kF3 ? 32 : 64;
				in.vl    = 128;
			} else {
				in.sse = SseOp::MovUnaligned;
			}
			op2 == 0x10 ? load_form() : store_form();
			return true;
		case 0x12:
		case 0x16:
			if (pfx == kF3 || pfx == kF2) { // movsldup/movshdup, movddup
				if (pfx == kF2 && op2 == 0x16) return false;
				in.sse  = SseOp::MovDup;
				in.imm8 = pfx == kF2 ? 2 : (op2 == 0x16 ? 1 : 0);
				load_form();
				return true;
			}
			load_form();
			in.vl = 128;
			if (no256) return false;
			if (in.src.type == Operand::Type::Mem) { // movlps/movlpd, movhps/movhpd m64
				in.sse = op2 == 0x12 ? SseOp::MovLoLoad : SseOp::MovHiLoad;
				return true;
			}
			if (pfx != kNone) return false;
			in.sse = op2 == 0x12 ? SseOp::MovHL : SseOp::MovLH;
			return true;
		case 0x13:
		case 0x17:
			if (pfx != kNone && pfx != k66) return false;
			store_form();
			if (in.dst.type != Operand::Type::Mem || no256) return false;
			in.sse = op2 == 0x13 ? SseOp::MovLoStore : SseOp::MovHiStore;
			in.vl  = 128;
			return true;
		case 0x28:
		case 0x29:
			if (pfx != kNone && pfx != k66) return false;
			in.sse = SseOp::MovAligned;
			op2 == 0x28 ? load_form() : store_form();
			return true;
		case 0x2b: // movntps/movntpd
		case 0xe7: // movntdq
			if (op2 == 0x2b ? (pfx != kNone && pfx != k66) : pfx != k66) return false;
			in.sse = SseOp::MovAligned;
			store_form();
			return in.dst.type == Operand::Type::Mem;
		case 0xf0: // lddqu
			if (pfx != kF2) return false;
			in.sse = SseOp::MovUnaligned;
			load_form();
			return in.src.type == Operand::Type::Mem;
		case 0x6f:
		case 0x7f:
			if (pfx != k66 && pfx != kF3) return false;
			in.sse = pfx == k66 ? SseOp::MovAligned : SseOp::MovUnaligned;
			op2 == 0x6f ? load_form() : store_form();
			return true;
		case 0x6e:
			if (pfx != k66 || no256) return false;
			in.sse   = SseOp::MovdToXmm;
			in.width = gpr_width;
			in.vl    = 128;
			load_form();
			return true;
		case 0x7e:
			if (no256) return false;
			in.vl = 128;
			if (pfx == k66) {
				in.sse   = SseOp::MovdFromXmm;
				in.width = gpr_width;
				store_form();
				return true;
			}
			if (pfx == kF3) {
				in.sse = SseOp::MovqLoad;
				load_form();
				return true;
			}
			return false;
		case 0xd6:
			if (pfx != k66 || no256) return false;
			in.sse = SseOp::MovqStore;
			in.vl  = 128;
			store_form();
			return true;
		case 0x50: // movmskps/pd
			if (pfx != kNone && pfx != k66) return false;
			in.sse   = SseOp::Movmsk;
			in.fsize = pfx == k66 ? 64 : 32;
			load_form();
			return in.src.type == Operand::Type::Reg;
		case 0xd7: // pmovmskb
			if (pfx != k66) return false;
			in.sse   = SseOp::Movmsk;
			in.fsize = 8;
			load_form();
			return in.src.type == Operand::Type::Reg;
		case 0x51: case 0x58: case 0x59: case 0x5c: case 0x5d: case 0x5e: case 0x5f:
			float_kind();
			in.sse = op2 == 0x51 ? SseOp::Sqrt
			       : op2 == 0x58 ? SseOp::Add
			       : op2 == 0x59 ? SseOp::Mul
			       : op2 == 0x5c ? SseOp::Sub
			       : op2 == 0x5d ? SseOp::Min
			       : op2 == 0x5e ? SseOp::Div
			                     : SseOp::Max;
			load_form();
			return true;
		case 0x54: case 0x55: case 0x56: case 0x57:
			if (pfx != kNone && pfx != k66) return false;
			in.sse = op2 == 0x54 ? SseOp::And : op2 == 0x55 ? SseOp::AndN : op2 == 0x56 ? SseOp::Or : SseOp::Xor;
			load_form();
			return true;
		case 0xdb: case 0xdf: case 0xeb: case 0xef:
			if (pfx != k66) return false;
			in.sse = op2 == 0xdb ? SseOp::And : op2 == 0xdf ? SseOp::AndN : op2 == 0xeb ? SseOp::Or : SseOp::Xor;
			load_form();
			return true;
		case 0xfe: case 0xfa: case 0xd4: case 0xfb: case 0x76: case 0x66:
			if (pfx != k66) return false;
			in.sse = op2 == 0xfe ? SseOp::PAddD : op2 == 0xfa ? SseOp::PSubD : op2 == 0xd4 ? SseOp::PAddQ
			       : op2 == 0xfb ? SseOp::PSubQ : op2 == 0x76 ? SseOp::PCmpEqD : SseOp::PCmpGtD;
			load_form();
			return true;
		case 0xc2:
			float_kind();
			in.sse = SseOp::Cmp;
			load_form();
			in.imm8 = r.U8();
			return in.imm8 < (vex ? 32 : 8);
		case 0xc6:
			if (pfx != kNone && pfx != k66) return false;
			in.sse   = SseOp::Shufps;
			in.fsize = pfx == k66 ? 64 : 32;
			load_form();
			in.imm8 = r.U8();
			return true;
		case 0x70:
			if (pfx == k66) {
				in.sse = SseOp::Pshufd;
				load_form();
				in.imm8 = r.U8();
				return true;
			}
			if (pfx == kF3 || pfx == kF2) {
				shuffle2(pfx == kF2 ? Pattern::PshufLw : Pattern::PshufHw);
				in.imm8 = r.U8();
				return true;
			}
			return false;
		case 0x14: case 0x15:
			if (pfx == kNone) {
				in.sse = op2 == 0x14 ? SseOp::UnpckLo32 : SseOp::UnpckHi32;
			} else if (pfx == k66) {
				in.sse = op2 == 0x14 ? SseOp::UnpckLo64 : SseOp::UnpckHi64;
			} else {
				return false;
			}
			load_form();
			return true;
		case 0x62: case 0x6a: case 0x6c: case 0x6d:
			if (pfx != k66) return false;
			in.sse = op2 == 0x62 ? SseOp::UnpckLo32 : op2 == 0x6a ? SseOp::UnpckHi32
			       : op2 == 0x6c ? SseOp::UnpckLo64 : SseOp::UnpckHi64;
			load_form();
			return true;
		case 0x60: case 0x61: case 0x68: case 0x69:
			if (pfx != k66) return false;
			return shuffle2(op2 == 0x60 ? Pattern::UnpckLo8 : op2 == 0x61 ? Pattern::UnpckLo16
			                : op2 == 0x68 ? Pattern::UnpckHi8 : Pattern::UnpckHi16);
		case 0x71:
		case 0x72:
		case 0x73: {
			if (pfx != k66) return false;
			in.src    = ReadModRm(r, px, m);
			// Legacy: shifts the r/m register in place. VEX: dst = vvvv, source r/m.
			in.dst    = vex ? RegOp(px.vvvv) : in.src;
			uint8_t n = m.reg & 7;
			if (in.src.type != Operand::Type::Reg) return false;
			if (n == 2) {
				in.shift = ShiftOp::Shr;
			} else if (n == 6) {
				in.shift = ShiftOp::Shl;
			} else if (n == 4 && op2 != 0x73) {
				in.shift = ShiftOp::Sar;
			} else if ((n == 3 || n == 7) && op2 == 0x73) { // psrldq, pslldq
				in.shift = n == 3 ? ShiftOp::Shr : ShiftOp::Shl;
				in.sse   = SseOp::ByteShift;
				in.imm8  = r.U8();
				return true;
			} else {
				return false;
			}
			in.sse  = op2 == 0x71 ? SseOp::PShiftW : op2 == 0x72 ? SseOp::PShiftD : SseOp::PShiftQ;
			in.imm8 = r.U8();
			return true;
		}
		case 0xd1: case 0xd2: case 0xd3: case 0xe1: case 0xe2: case 0xf1: case 0xf2: case 0xf3: {
			if (pfx != k66) return false;
			const uint8_t lane = (op2 & 3) == 1 ? 16 : ((op2 & 3) == 2 ? 32 : 64);
			in.sse   = SseOp::ShiftXmm;
			in.fsize = lane;
			in.shift = op2 >= 0xf0 ? ShiftOp::Shl : (op2 >= 0xe0 ? ShiftOp::Sar : ShiftOp::Shr);
			load_form();
			return true;
		}
		case 0x5b:
			in.sse = pfx == kNone ? SseOp::CvtDq2Ps : pfx == k66 ? SseOp::CvtPs2Dq : SseOp::CvtTPs2Dq;
			if (pfx == kF2) return false;
			load_form();
			return true;
		case 0x2a:
			if (pfx != kF3 && pfx != kF2) return false;
			in.sse   = SseOp::CvtSi2F;
			in.fsize = pfx == kF3 ? 32 : 64;
			in.width = gpr_width;
			in.vl    = 128;
			load_form();
			return true;
		case 0x2c:
		case 0x2d:
			if (pfx != kF3 && pfx != kF2) return false;
			in.sse   = SseOp::CvtF2Si;
			in.fsize = pfx == kF3 ? 32 : 64;
			in.width = gpr_width;
			in.trunc = op2 == 0x2c;
			in.vl    = 128;
			load_form(); // dst is a general register here
			return true;
		case 0x5a:
			if (pfx == kNone || pfx == k66) { // cvtps2pd, cvtpd2ps
				in.sse = pfx == kNone ? SseOp::CvtPs2Pd : SseOp::CvtPd2Ps;
				load_form();
				return in.vl == 128;
			}
			in.sse   = SseOp::CvtF2F;
			in.fsize = pfx == kF3 ? 32 : 64;
			in.vl    = 128;
			load_form();
			return true;
		case 0xe6:
			if (pfx == kNone) return false;
			in.sse   = pfx == kF3 ? SseOp::CvtDq2Pd : SseOp::CvtPd2Dq;
			in.trunc = pfx == k66;
			load_form();
			return in.vl == 128;
		case 0x2e:
		case 0x2f:
			if (pfx != kNone && pfx != k66) return false;
			in.sse   = SseOp::Comis;
			in.fsize = pfx == k66 ? 64 : 32;
			in.vl    = 128;
			load_form();
			return true;
		case 0x7c:
		case 0x7d:
			if (pfx != k66 && pfx != kF2) return false;
			in.sse   = op2 == 0x7c ? SseOp::Hadd : SseOp::Hsub;
			in.fsize = pfx == k66 ? 64 : 32;
			load_form();
			return true;
		case 0xc4: // pinsrw
			if (pfx != k66 || no256) return false;
			in.sse   = SseOp::Insert;
			in.fsize = 16;
			load_form();
			in.vl   = 128;
			in.imm8 = r.U8();
			return true;
		case 0xc5: // pextrw r32, xmm
			if (pfx != k66 || no256) return false;
			in.sse   = SseOp::Extract;
			in.fsize = 16;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			in.vl    = 128;
			in.imm8  = r.U8();
			// dst: the general register in the reg field; src: the xmm register in r/m.
			return in.src.type == Operand::Type::Reg;
		case 0xf4:
			if (pfx != k66) return false;
			in.sse = SseOp::PMulUdq;
			load_form();
			return true;
		case 0xe4: case 0xe5: // pmulhuw, pmulhw
			if (pfx != k66) return false;
			in.sse   = SseOp::PMulHi;
			in.trunc = op2 == 0xe4;
			load_form();
			return true;
		case 0xf6:
			if (pfx != k66) return false;
			in.sse = SseOp::Psadbw;
			load_form();
			return true;
		default: break;
	}
	if (pfx != k66) {
		return false;
	}
	switch (op2) { // packed integer operations with a single wasm equivalent
		case 0x63: return bin(S::I8x16NarrowI16x8S);
		case 0x64: return bin(S::I8x16GtS);
		case 0x65: return bin(S::I16x8GtS);
		case 0x67: return bin(S::I8x16NarrowI16x8U);
		case 0x6b: return bin(S::I16x8NarrowI32x4S);
		case 0x74: return bin(S::I8x16Eq);
		case 0x75: return bin(S::I16x8Eq);
		case 0xd5: return bin(S::I16x8Mul);
		case 0xd8: return bin(S::I8x16SubSatU);
		case 0xd9: return bin(S::I16x8SubSatU);
		case 0xda: return bin(S::I8x16MinU);
		case 0xdc: return bin(S::I8x16AddSatU);
		case 0xdd: return bin(S::I16x8AddSatU);
		case 0xde: return bin(S::I8x16MaxU);
		case 0xe0: return bin(S::I8x16AvgrU);
		case 0xe3: return bin(S::I16x8AvgrU);
		case 0xe8: return bin(S::I8x16SubSatS);
		case 0xe9: return bin(S::I16x8SubSatS);
		case 0xea: return bin(S::I16x8MinS);
		case 0xec: return bin(S::I8x16AddSatS);
		case 0xed: return bin(S::I16x8AddSatS);
		case 0xee: return bin(S::I16x8MaxS);
		case 0xf5: return bin(S::I32x4DotI16x8S);
		case 0xf8: return bin(S::I8x16Sub);
		case 0xf9: return bin(S::I16x8Sub);
		case 0xfc: return bin(S::I8x16Add);
		case 0xfd: return bin(S::I16x8Add);
		default: return false;
	}
}

// Decodes a VEX-encoded general-register instruction (BMI1/BMI2). Returns false if unsupported.
bool DecodeBmi(Reader& r, const Prefixes& px, uint8_t map, uint8_t op, Insn& in) {
	if (px.vl != 0) {
		return false;
	}
	ModRm m;
	in.width = px.rex_w != 0 ? 64 : 32;
	in.src   = ReadModRm(r, px, m);
	in.dst   = RegOp(m.reg);
	in.src2  = RegOp(px.vvvv);
	const uint8_t pp = px.osz ? 1 : (px.rep == 0xf3 ? 2 : (px.rep == 0xf2 ? 3 : 0));
	if (map == 3) {
		if (op != 0xf0 || pp != 3) return false;
		in.bmi  = kRorx;
		in.imm8 = static_cast<uint8_t>(r.U8() & (in.width - 1));
		return true;
	}
	switch (op) {
		case 0xf2: in.bmi = kAndn; return pp == 0;
		case 0xf3: // blsr /1, blsmsk /2, blsi /3: the destination is vvvv
			if (pp != 0) return false;
			switch (m.reg & 7) {
				case 1: in.bmi = kBlsr; break;
				case 2: in.bmi = kBlsmsk; break;
				case 3: in.bmi = kBlsi; break;
				default: return false;
			}
			in.dst = RegOp(px.vvvv);
			return true;
		case 0xf5: in.bmi = kBzhi; return pp == 0;
		case 0xf6: in.bmi = kMulx; return pp == 3;
		case 0xf7:
			in.bmi = pp == 0 ? kBextr : pp == 1 ? kShlx : pp == 2 ? kSarx : kShrx;
			return true;
		default: return false;
	}
}

} // namespace

Insn Decode(const uint8_t* bytes, uint64_t ip) {
	Reader   r{bytes};
	Prefixes px;
	Insn     in;

	// Legacy prefixes. In 64-bit mode the cs, ds, es and ss overrides do nothing; fs selects the
	// thread pointer; gs and the address-size prefix are left to the interpreter.
	for (;;) {
		const uint8_t b = r.p[r.pos];
		if (b == 0x66) {
			px.osz = true;
		} else if (b == 0xf2 || b == 0xf3) {
			px.rep = b;
		} else if (b == 0xf0) {
			px.lock = true;
		} else if (b == 0x2e || b == 0x3e || b == 0x26 || b == 0x36) {
			// ignored
		} else if (b == 0x64) {
			px.seg = 4;
		} else if (b == 0x65 || b == 0x67) {
			return in;
		} else {
			break;
		}
		if (++r.pos >= 14) {
			return in;
		}
	}
	if ((r.p[r.pos] & 0xf0) == 0x40) {
		uint8_t rex = r.U8();
		px.rex      = true;
		px.rex_w    = (rex >> 3) & 1;
		px.rex_r    = (rex >> 2) & 1;
		px.rex_x    = (rex >> 1) & 1;
		px.rex_b    = rex & 1;
	}

	if (!px.rex && (r.p[r.pos] == 0xc4 || r.p[r.pos] == 0xc5)) {
		// VEX: c5 [R vvvv L pp], c4 [R X B mmmmm] [W vvvv L pp] (R, X, B and vvvv inverted).
		if (px.osz || px.rep != 0 || px.lock) {
			return in;
		}
		const uint8_t b0  = r.U8();
		const uint8_t b1  = r.U8();
		uint8_t       map = 1, b2 = b1;
		px.rex_r          = (b1 & 0x80) != 0 ? 0 : 1;
		if (b0 == 0xc4) {
			px.rex_x = (b1 & 0x40) != 0 ? 0 : 1;
			px.rex_b = (b1 & 0x20) != 0 ? 0 : 1;
			map      = b1 & 0x1f;
			b2       = r.U8();
			px.rex_w = b2 >> 7;
		}
		px.rex          = true;
		px.vex          = true;
		px.vvvv         = static_cast<uint8_t>((~b2 >> 3) & 15);
		px.vl           = (b2 >> 2) & 1;
		const uint8_t pp = b2 & 3;
		px.osz          = pp == 1;
		px.rep          = pp == 2 ? 0xf3 : (pp == 3 ? 0xf2 : 0);
		const uint8_t vop = r.U8();
		Insn          v;
		if (map == 1 && vop == 0x77) { // vzeroupper, vzeroall
			v.sse = px.vl != 0 ? SseOp::VZeroAll : SseOp::VZeroUpper;
			v.vex = true;
			v.kind = Kind::Sse;
		} else if ((map == 2 && vop >= 0xf2 && vop <= 0xf7) || (map == 3 && vop == 0xf0)) {
			if (!DecodeBmi(r, px, map, vop, v)) {
				return in;
			}
			v.kind = Kind::Bmi;
		} else if ((map == 1 && IsSseOpcode(vop)) || map == 2 || map == 3) {
			if (!DecodeSse(r, px, map, vop, v)) {
				return in;
			}
			v.kind = Kind::Sse;
		} else {
			return in;
		}
		v.length = static_cast<uint8_t>(r.pos);
		if (v.length > 15) {
			return in;
		}
		return v;
	}

	const uint8_t width = px.rex_w != 0 ? 64 : (px.osz ? 16 : 32);
	ModRm         m;
	uint8_t       op = r.U8();

	auto finish = [&](Kind k) {
		in.kind   = k;
		in.length = static_cast<uint8_t>(r.pos);
		in.lock   = px.lock;
		if (in.length > 15) {
			in.kind = Kind::Unsupported;
		}
		if (px.lock) {
			// lock is only valid on read-modify-write instructions with a memory destination.
			bool ok = in.dst.type == Operand::Type::Mem;
			switch (k) {
				case Kind::Alu: ok = ok && in.alu != Alu::Cmp && in.alu != Alu::Test; break;
				case Kind::Inc:
				case Kind::Dec:
				case Kind::Neg:
				case Kind::Not:
				case Kind::Xchg:
				case Kind::Xadd:
				case Kind::Cmpxchg:
				case Kind::Cmpxchg16b: break;
				case Kind::BitTest: ok = ok && in.bitop != BitOp::Bt; break;
				default: ok = false; break;
			}
			if (!ok) {
				in.kind = Kind::Unsupported;
			}
		}
		return in;
	};
	auto alu_of = [](uint8_t n) { return static_cast<Alu>(n); };
	// Iz: a 16- or 32-bit immediate, sign-extended.
	auto iz = [&]() { return width == 16 ? r.S16() : r.S32(); };
	auto high_byte = [&](const Operand& o) { return IsHighByteReg(o, px); };

	if (op == 0x0f) {
		uint8_t op2 = r.U8();
		if (IsSseOpcode(op2) || op2 == 0x38 || op2 == 0x3a) {
			uint8_t map = 1;
			if (op2 == 0x38 || op2 == 0x3a) {
				map = op2 == 0x38 ? 2 : 3;
				op2 = r.U8();
			}
			if (map == 2 && (op2 == 0xf0 || op2 == 0xf1) && px.rep == 0 && !px.lock) {
				// movbe: a load or a store with the bytes reversed (with f2 these are crc32).
				in.width        = width;
				const Operand o = ReadModRm(r, px, m);
				if (o.type != Operand::Type::Mem) {
					return Insn{};
				}
				in.dst     = op2 == 0xf0 ? RegOp(m.reg) : o;
				in.src     = op2 == 0xf0 ? o : RegOp(m.reg);
				in.variant = 0xbe;
				return finish(Kind::Mov);
			}
			if (px.lock || !DecodeSse(r, px, map, op2, in)) {
				return Insn{};
			}
			return finish(Kind::Sse);
		}
		if (px.rep == 0xf3) {
			switch (op2) {
				case 0x1e: // endbr64 / endbr32
					if (r.p[r.pos] == 0xfa || r.p[r.pos] == 0xfb) {
						r.pos++;
						return finish(Kind::Nop);
					}
					return in;
				case 0xb8:
				case 0xbc:
				case 0xbd:
					in.bitop = op2 == 0xb8 ? BitOp::Popcnt : (op2 == 0xbc ? BitOp::Tzcnt : BitOp::Lzcnt);
					in.width = width;
					in.src   = ReadModRm(r, px, m);
					in.dst   = RegOp(m.reg);
					return finish(Kind::BitScan);
				default: return in;
			}
		}
		if (px.rep != 0) {
			if (op2 >= 0x80 && op2 <= 0x8f) { // bnd jcc
				in.cond   = op2 & 15;
				int64_t d = r.S32();
				in.target = ip + r.pos + static_cast<uint64_t>(d);
				return finish(Kind::Jcc);
			}
			return in;
		}
		switch (op2) {
			case 0xc7: // cmpxchg16b m128 (cmpxchg8b, without REX.W, isn't translated)
				in.dst = ReadModRm(r, px, m);
				if ((m.reg & 7) != 1 || px.rex_w == 0 || in.dst.type != Operand::Type::Mem) {
					return in;
				}
				in.width = 64;
				return finish(Kind::Cmpxchg16b);
			case 0x0d: // prefetchw
			case 0x18: // prefetch
			case 0x1f: // multi-byte nop
				ReadModRm(r, px, m);
				return finish(Kind::Nop);
			case 0xae: { // lfence, mfence, sfence
				const uint8_t b = r.p[r.pos];
				if (b == 0xe8 || b == 0xf0 || b == 0xf8) {
					r.pos++;
					return finish(Kind::Nop);
				}
				return in;
			}
			default: break;
		}
		if (op2 >= 0x80 && op2 <= 0x8f) {
			in.cond   = op2 & 15;
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jcc);
		}
		if (op2 >= 0x40 && op2 <= 0x4f) {
			in.cond  = op2 & 15;
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			return finish(Kind::Cmov);
		}
		if (op2 >= 0x90 && op2 <= 0x9f) {
			in.cond  = op2 & 15;
			in.width = 8;
			in.dst   = ReadModRm(r, px, m);
			if (high_byte(in.dst)) {
				return in;
			}
			return finish(Kind::Setcc);
		}
		switch (op2) {
			case 0xc3: // movnti
				in.width = width;
				in.dst   = ReadModRm(r, px, m);
				in.src   = RegOp(m.reg);
				if (in.dst.type != Operand::Type::Mem || px.osz || px.rep != 0 || px.lock) {
					return Insn{};
				}
				return finish(Kind::Mov);
			case 0xaf:
				in.width = width;
				in.src   = ReadModRm(r, px, m);
				in.dst   = RegOp(m.reg);
				in.src2  = in.dst;
				return finish(Kind::Imul);
			case 0xb6:
			case 0xb7:
			case 0xbe:
			case 0xbf:
				in.width     = width;
				in.src_width = (op2 & 1) != 0 ? 16 : 8;
				in.src       = ReadModRm(r, px, m);
				in.dst       = RegOp(m.reg);
				if (in.src_width == 8 && high_byte(in.src)) {
					// ah, ch, dh, bh: bits 8-15 of rax..rbx (variant 8).
					in.src.reg = static_cast<uint8_t>(in.src.reg - 4);
					in.variant = 8;
				}
				return finish(op2 < 0xbe ? Kind::MovZx : Kind::MovSx);
			case 0xb0:
			case 0xb1:
			case 0xc0:
			case 0xc1:
				in.width = (op2 & 1) != 0 ? width : 8;
				in.dst   = ReadModRm(r, px, m);
				in.src   = RegOp(m.reg);
				if (in.width == 8 && (high_byte(in.dst) || high_byte(in.src))) {
					return in;
				}
				return finish(op2 < 0xc0 ? Kind::Cmpxchg : Kind::Xadd);
			case 0xbc:
			case 0xbd:
				in.bitop = op2 == 0xbc ? BitOp::Bsf : BitOp::Bsr;
				in.width = width;
				in.src   = ReadModRm(r, px, m);
				in.dst   = RegOp(m.reg);
				if (width == 16) {
					return in;
				}
				return finish(Kind::BitScan);
			case 0xa3:
			case 0xab:
			case 0xb3:
			case 0xbb:
				// The register forms only: with memory, the bit offset can reach other bytes.
				in.bitop = op2 == 0xa3 ? BitOp::Bt : op2 == 0xab ? BitOp::Bts : op2 == 0xb3 ? BitOp::Btr : BitOp::Btc;
				in.width = width;
				in.dst   = ReadModRm(r, px, m);
				in.src   = RegOp(m.reg);
				if (in.dst.type != Operand::Type::Reg || width == 16) {
					return in;
				}
				return finish(Kind::BitTest);
			case 0xba: {
				in.width  = width;
				in.dst    = ReadModRm(r, px, m);
				uint8_t n = m.reg & 7;
				if (n < 4 || width == 16) {
					return in;
				}
				in.bitop = static_cast<BitOp>(static_cast<uint8_t>(BitOp::Bt) + (n - 4));
				in.src   = ImmOp(r.U8() & (width - 1));
				return finish(Kind::BitTest);
			}
			case 0xc8: case 0xc9: case 0xca: case 0xcb: case 0xcc: case 0xcd: case 0xce: case 0xcf:
				if (px.osz) {
					return in;
				}
				in.width = width;
				in.dst   = RegOp(static_cast<uint8_t>((op2 & 7) | (px.rex_b << 3)));
				return finish(Kind::Bswap);
			default: return in;
		}
	}

	// f3 90 is pause, f3 c3 the "repz ret" some compilers emit, f2 before a branch is the MPX
	// bnd prefix. Other rep prefixes are string instructions, left to the interpreter.
	if (px.rep != 0) {
		const bool ok = (op == 0x90 && px.rep == 0xf3) || op == 0xc3 || ((op == 0xe8 || op == 0xe9 || op == 0xeb ||
		                (op >= 0x70 && op <= 0x7f)) && px.rep == 0xf2);
		if (!ok) {
			return in;
		}
	}

	if (op < 0x40 && (op & 7) <= 5) {
		// ALU group: add/or/adc/sbb/and/sub/xor/cmp.
		in.alu = alu_of(op >> 3);
		switch (op & 7) {
			case 0: // Eb, Gb
			case 1: // Ev, Gv
				in.width = (op & 1) != 0 ? width : 8;
				in.dst   = ReadModRm(r, px, m);
				in.src   = RegOp(m.reg);
				break;
			case 2: // Gb, Eb
			case 3: // Gv, Ev
				in.width = (op & 1) != 0 ? width : 8;
				in.src   = ReadModRm(r, px, m);
				in.dst   = RegOp(m.reg);
				break;
			case 4: // AL, Ib
				in.width = 8;
				in.dst   = RegOp(0);
				in.src   = ImmOp(r.S8());
				break;
			default: // eAX, Iz
				in.width = width;
				in.dst   = RegOp(0);
				in.src   = ImmOp(iz());
				break;
		}
		if (in.width == 8 && (high_byte(in.dst) || high_byte(in.src))) {
			return in;
		}
		return finish(Kind::Alu);
	}

	switch (op) {
		case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
			if (px.osz) return in;
			in.width = 64;
			in.src   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			return finish(Kind::Push);
		case 0x58: case 0x59: case 0x5a: case 0x5b: case 0x5c: case 0x5d: case 0x5e: case 0x5f:
			if (px.osz) return in;
			in.width = 64;
			in.dst   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			if (in.dst.reg == 4) {
				return in; // pop rsp
			}
			return finish(Kind::Pop);
		case 0x63: // movsxd
			if (px.rex_w == 0) {
				return in;
			}
			in.width     = 64;
			in.src_width = 32;
			in.src       = ReadModRm(r, px, m);
			in.dst       = RegOp(m.reg);
			return finish(Kind::MovSx);
		case 0x68:
		case 0x6a:
			if (px.osz) return in;
			in.width = 64;
			in.src   = ImmOp(op == 0x68 ? r.S32() : r.S8());
			return finish(Kind::Push);
		case 0x69:
		case 0x6b:
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			in.src2  = ImmOp(op == 0x69 ? iz() : r.S8());
			return finish(Kind::Imul);
		case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x77:
		case 0x78: case 0x79: case 0x7a: case 0x7b: case 0x7c: case 0x7d: case 0x7e: case 0x7f: {
			in.cond   = op & 15;
			int64_t d = r.S8();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jcc);
		}
		case 0x80:
		case 0x81:
		case 0x83: {
			in.width = op == 0x80 ? 8 : width;
			in.dst   = ReadModRm(r, px, m);
			in.alu   = alu_of(m.reg & 7);
			in.src   = ImmOp(op == 0x81 ? iz() : r.S8());
			if (in.width == 8 && high_byte(in.dst)) {
				return in;
			}
			return finish(Kind::Alu);
		}
		case 0x84:
		case 0x85:
			in.width = op == 0x84 ? 8 : width;
			in.alu   = Alu::Test;
			in.dst   = ReadModRm(r, px, m);
			in.src   = RegOp(m.reg);
			if (in.width == 8 && (high_byte(in.dst) || high_byte(in.src))) {
				return in;
			}
			return finish(Kind::Alu);
		case 0x86:
		case 0x87:
			in.width = op == 0x86 ? 8 : width;
			in.dst   = ReadModRm(r, px, m);
			in.src   = RegOp(m.reg);
			if (in.width == 8 && (high_byte(in.dst) || high_byte(in.src))) {
				return in;
			}
			return finish(Kind::Xchg);
		case 0x88: // mov Eb, Gb
		case 0x8a: // mov Gb, Eb
			in.width = 8;
			if (op == 0x88) {
				in.dst = ReadModRm(r, px, m);
				in.src = RegOp(m.reg);
			} else {
				in.src = ReadModRm(r, px, m);
				in.dst = RegOp(m.reg);
			}
			if (high_byte(in.dst) || high_byte(in.src)) {
				return in;
			}
			return finish(Kind::Mov);
		case 0x89:
			in.width = width;
			in.dst   = ReadModRm(r, px, m);
			in.src   = RegOp(m.reg);
			return finish(Kind::Mov);
		case 0x8b:
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			return finish(Kind::Mov);
		case 0x8d:
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			if (in.src.type != Operand::Type::Mem || width == 16 || in.src.seg != 0) {
				return in;
			}
			return finish(Kind::Lea);
		case 0x90:
			if (px.rex_b == 0) {
				return finish(px.rep == 0xf3 ? Kind::Pause : Kind::Nop); // pause; nop, xchg ax, ax
			}
			[[fallthrough]];
		case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97:
			in.width = width;
			in.dst   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			in.src   = RegOp(0);
			return finish(Kind::Xchg);
		case 0x98:
			in.width = width;
			return finish(Kind::Widen);
		case 0x99:
			in.width = width;
			return finish(Kind::SignSplit);
		case 0xa8:
		case 0xa9:
			in.width = op == 0xa8 ? 8 : width;
			in.alu   = Alu::Test;
			in.dst   = RegOp(0);
			in.src   = ImmOp(op == 0xa8 ? r.S8() : iz());
			return finish(Kind::Alu);
		case 0xb0: case 0xb1: case 0xb2: case 0xb3: case 0xb4: case 0xb5: case 0xb6: case 0xb7:
			in.width = 8;
			in.dst   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			in.src   = ImmOp(r.S8());
			if (high_byte(in.dst)) {
				return in;
			}
			return finish(Kind::Mov);
		case 0xb8: case 0xb9: case 0xba: case 0xbb: case 0xbc: case 0xbd: case 0xbe: case 0xbf:
			in.width = width;
			in.dst   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			if (px.rex_w != 0) {
				in.src = ImmOp(r.S64());
			} else if (width == 16) {
				in.src = ImmOp(r.S16());
			} else {
				in.src = ImmOp(static_cast<int64_t>(static_cast<uint32_t>(r.S32())));
			}
			return finish(Kind::Mov);
		case 0xc0:
		case 0xc1:
		case 0xd0:
		case 0xd1:
		case 0xd2:
		case 0xd3: {
			const bool byte = (op & 1) == 0;
			in.width        = byte ? 8 : width;
			in.dst          = ReadModRm(r, px, m);
			const uint8_t n = m.reg & 7;
			switch (n) {
				case 0: in.shift = ShiftOp::Rol; break;
				case 1: in.shift = ShiftOp::Ror; break;
				case 4:
				case 6: in.shift = ShiftOp::Shl; break;
				case 5: in.shift = ShiftOp::Shr; break;
				case 7: in.shift = ShiftOp::Sar; break;
				default: return in; // rcl, rcr
			}
			if (byte && high_byte(in.dst)) {
				return in;
			}
			if (op >= 0xd2) {
				// By cl: 32- and 64-bit operands only.
				if (in.width < 32) {
					return in;
				}
				in.src = RegOp(1);
				return finish(Kind::Shift);
			}
			in.src = ImmOp(op <= 0xc1 ? r.U8() : 1);
			in.src.imm &= (in.width == 64 ? 63 : 31);
			// A count of 0 changes nothing; narrow operands and rotates need counts below the width.
			if (in.src.imm == 0 || in.src.imm >= in.width ||
			    ((in.shift == ShiftOp::Rol || in.shift == ShiftOp::Ror) && in.width < 32)) {
				return in;
			}
			return finish(Kind::Shift);
		}
		case 0xc3:
			if (px.osz) return in;
			return finish(Kind::Ret);
		case 0xc6: // mov Eb, Ib
			in.width = 8;
			in.dst   = ReadModRm(r, px, m);
			if ((m.reg & 7) != 0 || high_byte(in.dst)) {
				return in;
			}
			in.src = ImmOp(r.S8());
			return finish(Kind::Mov);
		case 0xc7:
			in.width = width;
			in.dst   = ReadModRm(r, px, m);
			if ((m.reg & 7) != 0) {
				return in;
			}
			in.src = ImmOp(iz());
			return finish(Kind::Mov);
		case 0xc9:
			if (px.osz) return in;
			return finish(Kind::Leave);
		case 0xe8: {
			if (px.osz) return in;
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Call);
		}
		case 0xe9: {
			if (px.osz) return in;
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jmp);
		}
		case 0xeb: {
			int64_t d = r.S8();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jmp);
		}
		case 0xf6:
		case 0xf7: {
			const bool byte = op == 0xf6;
			in.width        = byte ? 8 : width;
			in.dst          = ReadModRm(r, px, m);
			const uint8_t n = m.reg & 7;
			if (byte && high_byte(in.dst)) {
				return in;
			}
			switch (n) {
				case 0:
					in.alu = Alu::Test;
					in.src = ImmOp(byte ? r.S8() : iz());
					return finish(Kind::Alu);
				case 2: return finish(Kind::Not);
				case 3: return finish(Kind::Neg);
				default:
					if (in.width < 32) {
						return in;
					}
					in.mulop = static_cast<MulOp>(n - 4);
					return finish(Kind::MulDiv);
			}
		}
		case 0xfe: {
			in.width  = 8;
			in.dst    = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			if (n > 1 || high_byte(in.dst)) {
				return in;
			}
			return finish(n == 0 ? Kind::Inc : Kind::Dec);
		}
		case 0xff: {
			in.width  = width;
			in.dst    = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			switch (n) {
				case 0: return finish(Kind::Inc);
				case 1: return finish(Kind::Dec);
				case 2:
				case 4:
				case 6:
					if (px.osz) return in;
					in.width = 64;
					if (n == 6) {
						in.src = in.dst;
						in.dst = Operand{};
						return finish(Kind::Push);
					}
					return finish(n == 2 ? Kind::CallInd : Kind::JmpInd);
				default: return in;
			}
		}
		default: return in;
	}
}

} // namespace Jit::X64
