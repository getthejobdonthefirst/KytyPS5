#include "jit/x64_decoder.h"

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
	bool    osz = false;
	bool    rex = false;
	uint8_t rex_w = 0, rex_r = 0, rex_x = 0, rex_b = 0;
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

} // namespace

Insn Decode(const uint8_t* bytes, uint64_t ip) {
	Reader   r{bytes};
	Prefixes px;
	Insn     in;

	// Legacy prefixes we accept: operand size only. Anything else (lock, rep, segment) is
	// unsupported.
	for (;;) {
		uint8_t b = r.p[r.pos];
		if (b == 0x66) {
			px.osz = true;
			r.pos++;
		} else {
			break;
		}
		if (r.pos > 4) {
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

	const uint8_t width = px.rex_w != 0 ? 64 : (px.osz ? 16 : 32);
	ModRm         m;
	uint8_t       op = r.U8();

	auto finish = [&](Kind k) {
		in.kind   = k;
		in.length = static_cast<uint8_t>(r.pos);
		if (in.length > 15) {
			in.kind = Kind::Unsupported;
		}
		return in;
	};
	auto alu_of = [](uint8_t n) { return static_cast<Alu>(n); };

	if (op == 0x0f) {
		uint8_t op2 = r.U8();
		if (op2 == 0x1f) { // multi-byte nop
			ReadModRm(r, px, m);
			return finish(Kind::Nop);
		}
		if (op2 >= 0x80 && op2 <= 0x8f) {
			in.cond   = op2 & 15;
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jcc);
		}
		if (px.osz) {
			return in;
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
			if (IsHighByteReg(in.dst, px)) {
				return in;
			}
			return finish(Kind::Setcc);
		}
		if (op2 == 0xaf) {
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			in.src2  = in.dst;
			return finish(Kind::Imul);
		}
		if (op2 == 0xb6 || op2 == 0xb7 || op2 == 0xbe || op2 == 0xbf) {
			in.width     = width;
			in.src_width = (op2 & 1) != 0 ? 16 : 8;
			in.src       = ReadModRm(r, px, m);
			in.dst       = RegOp(m.reg);
			if (in.src_width == 8 && IsHighByteReg(in.src, px)) {
				return in;
			}
			return finish(op2 < 0xbe ? Kind::MovZx : Kind::MovSx);
		}
		return in;
	}

	// Everything below handles 32/64-bit operand sizes only, except the byte stores.
	if (px.osz && op != 0x90) {
		return in;
	}

	if (op < 0x40 && (op & 7) <= 5 && (op >> 3) != 2 && (op >> 3) != 3) {
		// ALU group: add/or/and/sub/xor/cmp (adc/sbb left to the interpreter).
		in.alu   = alu_of(op >> 3);
		in.width = width;
		switch (op & 7) {
			case 1: // Ev, Gv
				in.dst = ReadModRm(r, px, m);
				in.src = RegOp(m.reg);
				return finish(Kind::Alu);
			case 3: // Gv, Ev
				in.src = ReadModRm(r, px, m);
				in.dst = RegOp(m.reg);
				return finish(Kind::Alu);
			case 5: // eAX, Iz
				in.dst = RegOp(0);
				in.src = ImmOp(r.S32());
				return finish(Kind::Alu);
			default: return in; // byte forms
		}
	}

	switch (op) {
		case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
			in.width = 64;
			in.src   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			return finish(Kind::Push);
		case 0x58: case 0x59: case 0x5a: case 0x5b: case 0x5c: case 0x5d: case 0x5e: case 0x5f:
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
		case 0x69:
		case 0x6b:
			in.width = width;
			in.src   = ReadModRm(r, px, m);
			in.dst   = RegOp(m.reg);
			in.src2  = ImmOp(op == 0x69 ? r.S32() : r.S8());
			return finish(Kind::Imul);
		case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x77:
		case 0x78: case 0x79: case 0x7a: case 0x7b: case 0x7c: case 0x7d: case 0x7e: case 0x7f: {
			in.cond   = op & 15;
			int64_t d = r.S8();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jcc);
		}
		case 0x81:
		case 0x83: {
			in.width = width;
			in.dst   = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			if (n == 2 || n == 3) {
				return in;
			}
			in.alu = alu_of(n);
			in.src = ImmOp(op == 0x81 ? r.S32() : r.S8());
			return finish(Kind::Alu);
		}
		case 0x85:
			in.width = width;
			in.alu   = Alu::Test;
			in.dst   = ReadModRm(r, px, m);
			in.src   = RegOp(m.reg);
			return finish(Kind::Alu);
		case 0x88: // mov Eb, Gb
			in.width = 8;
			in.dst   = ReadModRm(r, px, m);
			in.src   = RegOp(m.reg);
			if (IsHighByteReg(in.dst, px) || IsHighByteReg(in.src, px)) {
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
			if (in.src.type != Operand::Type::Mem) {
				return in;
			}
			return finish(Kind::Lea);
		case 0x90:
			return finish(Kind::Nop);
		case 0xa9:
			in.width = width;
			in.alu   = Alu::Test;
			in.dst   = RegOp(0);
			in.src   = ImmOp(r.S32());
			return finish(Kind::Alu);
		case 0xb8: case 0xb9: case 0xba: case 0xbb: case 0xbc: case 0xbd: case 0xbe: case 0xbf:
			in.width = width;
			in.dst   = RegOp(static_cast<uint8_t>((op & 7) | (px.rex_b << 3)));
			in.src   = ImmOp(px.rex_w != 0 ? r.S64() : static_cast<int64_t>(static_cast<uint32_t>(r.S32())));
			return finish(Kind::Mov);
		case 0xc1:
		case 0xd1: {
			in.width  = width;
			in.dst    = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			if (n != 4 && n != 5 && n != 7) {
				return in;
			}
			in.shift = n == 4 ? ShiftOp::Shl : (n == 5 ? ShiftOp::Shr : ShiftOp::Sar);
			in.src   = ImmOp(op == 0xc1 ? (r.U8()) : 1);
			in.src.imm &= (width == 64 ? 63 : 31);
			if (in.src.imm == 0) {
				return in;
			}
			return finish(Kind::Shift);
		}
		case 0xc3:
			return finish(Kind::Ret);
		case 0xc6: // mov Eb, Ib
			in.width = 8;
			in.dst   = ReadModRm(r, px, m);
			if ((m.reg & 7) != 0 || IsHighByteReg(in.dst, px)) {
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
			in.src = ImmOp(r.S32());
			return finish(Kind::Mov);
		case 0xe8: {
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Call);
		}
		case 0xe9: {
			int64_t d = r.S32();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jmp);
		}
		case 0xeb: {
			int64_t d = r.S8();
			in.target = ip + r.pos + static_cast<uint64_t>(d);
			return finish(Kind::Jmp);
		}
		case 0xf7: {
			in.width  = width;
			in.dst    = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			if (n == 0) {
				in.alu = Alu::Test;
				in.src = ImmOp(r.S32());
				return finish(Kind::Alu);
			}
			if (n == 2) {
				return finish(Kind::Not);
			}
			if (n == 3) {
				return finish(Kind::Neg);
			}
			return in;
		}
		case 0xff: {
			in.width  = width;
			in.dst    = ReadModRm(r, px, m);
			uint8_t n = m.reg & 7;
			if (n == 0) {
				return finish(Kind::Inc);
			}
			if (n == 1) {
				return finish(Kind::Dec);
			}
			return in;
		}
		default: return in;
	}
}

} // namespace Jit::X64
