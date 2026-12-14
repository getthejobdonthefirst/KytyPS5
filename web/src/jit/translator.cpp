// x86-64 to WebAssembly block translator for the KytyPS5 web build.
//
// Like KytyPS5's guest instruction patcher (src/loader/guestInstructionPatcher.cpp), it decodes
// guest code into straight-line blocks that end at control flow, and analyzes which values are
// live so work can be skipped. Instead of patching native code in place, each hot block becomes a
// small WebAssembly function that operates directly on Blink's machine state:
//
// - Guest registers stay in Blink's register file in linear memory, so the interpreter and
//   translated code can hand over at any instruction boundary.
// - Guest memory goes through a 4096-entry TLB of guest page -> host page, checked inline. A miss
//   calls kyty_jit_translate(); an access that faults or crosses a page leaves the block at that
//   instruction so the interpreter can execute it precisely.
// - Flags are only computed for instructions whose flags can be observed later (a backwards
//   liveness pass over the block), in Blink's layout (lazy parity in bits 24..31).
// - Anything the decoder doesn't handle ends the block and runs in the interpreter.

#include "guest_cpu.h"
#include "jit/wasm_builder.h"
#include "jit/x64_decoder.h"

#include <emscripten.h>

#include <cstring>
#include <vector>

using namespace Jit;
using Wasm::Op::Block;

namespace {

constexpr uint32_t kMaxBlockInsns = 64;

// Locals (param 0 is the machine pointer).
enum : uint32_t { kM = 0, kA, kB, kR, kEa, kHost, kT, kCf, kOf, kAf, kV, kIdx, kLocalCount };

const std::vector<Wasm::Type> kLocalTypes = {
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I32,
    Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I64,
    Wasm::Type::I32};

// Flag bits in Blink's representation.
constexpr uint32_t kCF = 1u << 0, kPF = 1u << 2, kAF = 1u << 4, kZF = 1u << 6, kSF = 1u << 7,
                   kOF = 1u << 11, kLazyParity = 0xff000000u;

struct Layout {
	uint32_t regs, ip, flags, tlb;
};

uint64_t Mask(uint8_t width) {
	return width == 64 ? ~0ull : ((1ull << width) - 1);
}

bool ReadsFlags(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Jcc:
		case X64::Kind::Cmov:
		case X64::Kind::Setcc:
		case X64::Kind::Inc: // keep CF
		case X64::Kind::Dec: return true;
		default: return false;
	}
}

bool WritesFlags(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Alu:
		case X64::Kind::Inc:
		case X64::Kind::Dec:
		case X64::Kind::Neg:
		case X64::Kind::Shift:
		case X64::Kind::Imul: return true;
		default: return false;
	}
}

bool EndsBlock(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Jcc:
		case X64::Kind::Jmp:
		case X64::Kind::Call:
		case X64::Kind::Ret: return true;
		default: return false;
	}
}

class Emitter {
public:
	explicit Emitter(const Layout& l): m_l(l) {}

	Wasm::Code& Code() { return m_c; }

	void LoadReg(uint8_t reg) {
		m_c.Get(kM);
		m_c.Mem(Wasm::Op::I64Load, m_l.regs + reg * 8u);
	}

	// Stores local `v` into a register with x86-64 width semantics.
	void StoreReg(uint8_t reg, uint8_t width, uint32_t v) {
		m_c.Get(kM);
		if (width == 64) {
			m_c.Get(v);
		} else if (width == 32) {
			m_c.Get(v), m_c.I64(0xffffffff), m_c.Op(Wasm::Op::I64And);
		} else { // 8 or 16: merge into the low bits
			LoadReg(reg), m_c.I64(static_cast<int64_t>(~Mask(width))), m_c.Op(Wasm::Op::I64And);
			m_c.Get(v), m_c.I64(static_cast<int64_t>(Mask(width))), m_c.Op(Wasm::Op::I64And);
			m_c.Op(Wasm::Op::I64Or);
		}
		m_c.Mem(Wasm::Op::I64Store, m_l.regs + reg * 8u);
	}

	void ExitTo(uint64_t ip, uint32_t executed) {
		m_c.Get(kM), m_c.I64(static_cast<int64_t>(ip)), m_c.Mem(Wasm::Op::I64Store, m_l.ip);
		m_c.I32(static_cast<int32_t>(executed * 2)), m_c.Op(Wasm::Op::Return);
	}

	// Computes the effective address of a memory operand into local kEa.
	void EffectiveAddress(const X64::Operand& o, uint64_t next_ip) {
		if (o.base == X64::kRipBase) {
			m_c.I64(static_cast<int64_t>(next_ip + static_cast<uint64_t>(o.disp)));
		} else {
			bool have = false;
			if (o.base != 0xff) {
				LoadReg(o.base);
				have = true;
			}
			if (o.index != 0xff) {
				LoadReg(o.index);
				if (o.scale != 1) {
					m_c.I64(o.scale == 2 ? 1 : (o.scale == 4 ? 2 : 3)), m_c.Op(Wasm::Op::I64Shl);
				}
				if (have) {
					m_c.Op(Wasm::Op::I64Add);
				}
				have = true;
			}
			if (!have) {
				m_c.I64(o.disp);
			} else if (o.disp != 0) {
				m_c.I64(o.disp), m_c.Op(Wasm::Op::I64Add);
			}
		}
		m_c.Set(kEa);
	}

	// Translates kEa to a host pointer in kHost, leaving the block on a miss that can't be served.
	void Translate(uint32_t size, bool write, uint64_t insn_ip, uint32_t index) {
		// idx = tlb + ((ea >> 12) & 4095) * 16
		m_c.Get(kEa), m_c.I64(12), m_c.Op(Wasm::Op::I64ShrU), m_c.Op(Wasm::Op::I32WrapI64);
		m_c.I32(4095), m_c.Op(Wasm::Op::I32And), m_c.I32(4), m_c.Op(Wasm::Op::I32Shl);
		m_c.I32(static_cast<int32_t>(m_l.tlb)), m_c.Op(Wasm::Op::I32Add), m_c.Set(kIdx);
		// hit = tag == (ea >> 12) + 1 && (!write || writable) && (ea & 4095) <= 4096 - size
		m_c.Get(kIdx), m_c.Mem(Wasm::Op::I64Load, 0);
		m_c.Get(kEa), m_c.I64(12), m_c.Op(Wasm::Op::I64ShrU), m_c.I64(1), m_c.Op(Wasm::Op::I64Add);
		m_c.Op(Wasm::Op::I64Eq);
		if (write) {
			m_c.Get(kIdx), m_c.Mem(Wasm::Op::I32Load, 12), m_c.Op(Wasm::Op::I32And);
		}
		m_c.Get(kEa), m_c.Op(Wasm::Op::I32WrapI64), m_c.I32(4095), m_c.Op(Wasm::Op::I32And);
		m_c.I32(static_cast<int32_t>(4096 - size)), m_c.Op(Wasm::Op::I32LeU);
		m_c.Op(Wasm::Op::I32And);
		m_c.Op(Wasm::Op::If), m_c.Byte(Wasm::kBlockVoid);
		{
			m_c.Get(kIdx), m_c.Mem(Wasm::Op::I32Load, 8);
			m_c.Get(kEa), m_c.Op(Wasm::Op::I32WrapI64), m_c.I32(4095), m_c.Op(Wasm::Op::I32And);
			m_c.Op(Wasm::Op::I32Add), m_c.Set(kHost);
		}
		m_c.Op(Wasm::Op::Else);
		{
			m_c.Get(kEa), m_c.I32(static_cast<int32_t>(size)), m_c.I32(write ? 1 : 0);
			m_c.Op(Wasm::Op::Call), m_c.U32(0);
			m_c.Tee(kHost), m_c.Op(Wasm::Op::I32Eqz);
			m_c.Op(Wasm::Op::If), m_c.Byte(Wasm::kBlockVoid);
			m_c.Get(kM), m_c.I64(static_cast<int64_t>(insn_ip)), m_c.Mem(Wasm::Op::I64Store, m_l.ip);
			m_c.I32(static_cast<int32_t>(index * 2 + 1)), m_c.Op(Wasm::Op::Return);
			m_c.Op(Wasm::Op::End);
		}
		m_c.Op(Wasm::Op::End);
	}

	// Loads from kHost with the given width, zero-extended to i64.
	void LoadHost(uint8_t width) {
		m_c.Get(kHost);
		switch (width) {
			case 8: m_c.Mem(Wasm::Op::I64Load8U, 0); break;
			case 16: m_c.Mem(Wasm::Op::I64Load16U, 0); break;
			case 32: m_c.Mem(Wasm::Op::I64Load32U, 0); break;
			default: m_c.Mem(Wasm::Op::I64Load, 0); break;
		}
	}

	void StoreHost(uint8_t width, uint32_t v) {
		m_c.Get(kHost), m_c.Get(v);
		switch (width) {
			case 8: m_c.Mem(Wasm::Op::I64Store8, 0); break;
			case 16: m_c.Mem(Wasm::Op::I64Store16, 0); break;
			case 32: m_c.Mem(Wasm::Op::I64Store32, 0); break;
			default: m_c.Mem(Wasm::Op::I64Store, 0); break;
		}
	}

	// Pushes an operand's value (zero-extended from `width`) onto the wasm stack. Memory operands
	// must already be translated into kHost.
	void Value(const X64::Operand& o, uint8_t width) {
		switch (o.type) {
			case X64::Operand::Type::Reg:
				LoadReg(o.reg);
				if (width != 64) {
					m_c.I64(static_cast<int64_t>(Mask(width))), m_c.Op(Wasm::Op::I64And);
				}
				break;
			case X64::Operand::Type::Imm:
				m_c.I64(static_cast<int64_t>(static_cast<uint64_t>(o.imm) & Mask(width)));
				break;
			case X64::Operand::Type::Mem: LoadHost(width); break;
			default: m_c.Op(Wasm::Op::Unreachable); break;
		}
	}

	// Pushes the i32 value of condition code `cond` evaluated on the current flags.
	void Condition(uint8_t cond) {
		auto bit = [this](uint32_t n) {
			m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags);
			m_c.I32(static_cast<int32_t>(n)), m_c.Op(Wasm::Op::I32ShrU);
			m_c.I32(1), m_c.Op(Wasm::Op::I32And);
		};
		switch (cond >> 1) {
			case 0: bit(11); break;                                       // O
			case 1: bit(0); break;                                        // B
			case 2: bit(6); break;                                        // Z
			case 3: bit(0), bit(6), m_c.Op(Wasm::Op::I32Or); break;       // BE
			case 4: bit(7); break;                                        // S
			case 5:                                                       // P
				m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags);
				m_c.I32(24), m_c.Op(Wasm::Op::I32ShrU), m_c.Op(Wasm::Op::I32Popcnt);
				m_c.I32(1), m_c.Op(Wasm::Op::I32And), m_c.Op(Wasm::Op::I32Eqz);
				break;
			case 6: bit(7), bit(11), m_c.Op(Wasm::Op::I32Xor); break;     // L
			case 7:                                                       // LE
				bit(6), bit(7), bit(11), m_c.Op(Wasm::Op::I32Xor), m_c.Op(Wasm::Op::I32Or);
				break;
		}
		if ((cond & 1) != 0) {
			m_c.Op(Wasm::Op::I32Eqz);
		}
	}

	// i32 of (local >> shift) & 1 for an i64 local.
	void Bit64(uint32_t local, uint32_t shift) {
		m_c.Get(local), m_c.I64(shift), m_c.Op(Wasm::Op::I64ShrU), m_c.Op(Wasm::Op::I32WrapI64);
		m_c.I32(1), m_c.Op(Wasm::Op::I32And);
	}

	// Writes flags from kR (result, already masked to `width`) and kCf/kOf/kAf.
	void StoreFlags(uint8_t width) {
		m_c.Get(kM);
		m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags);
		m_c.I32(static_cast<int32_t>(~(kCF | kPF | kAF | kZF | kSF | kOF | kLazyParity)));
		m_c.Op(Wasm::Op::I32And);
		m_c.Get(kCf), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kAf), m_c.I32(4), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kR), m_c.Op(Wasm::Op::I64Eqz), m_c.I32(6), m_c.Op(Wasm::Op::I32Shl);
		m_c.Op(Wasm::Op::I32Or);
		Bit64(kR, width - 1u), m_c.I32(7), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kOf), m_c.I32(11), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kR), m_c.Op(Wasm::Op::I32WrapI64), m_c.I32(24), m_c.Op(Wasm::Op::I32Shl);
		m_c.Op(Wasm::Op::I32Or);
		m_c.Mem(Wasm::Op::I32Store, m_l.flags);
	}

	void SetLocalI32Zero(uint32_t l) { m_c.I32(0), m_c.Set(l); }

	void OldCarry() {
		m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags), m_c.I32(1), m_c.Op(Wasm::Op::I32And);
		m_c.Set(kCf);
	}

	// af = ((a ^ b ^ r) >> 4) & 1
	void AuxCarry() {
		m_c.Get(kA), m_c.Get(kB), m_c.Op(Wasm::Op::I64Xor), m_c.Get(kR), m_c.Op(Wasm::Op::I64Xor);
		m_c.Set(kV);
		Bit64(kV, 4), m_c.Set(kAf);
	}

	// Add/sub flags (cf, of, af) from kA, kB, kR.
	void AddFlags(uint8_t width, bool keep_cf) {
		if (keep_cf) {
			OldCarry();
		} else {
			m_c.Get(kR), m_c.Get(kA), m_c.Op(Wasm::Op::I64LtU), m_c.Set(kCf);
		}
		m_c.Get(kA), m_c.Get(kR), m_c.Op(Wasm::Op::I64Xor);
		m_c.Get(kB), m_c.Get(kR), m_c.Op(Wasm::Op::I64Xor), m_c.Op(Wasm::Op::I64And), m_c.Set(kV);
		Bit64(kV, width - 1u), m_c.Set(kOf);
		AuxCarry();
	}

	void SubFlags(uint8_t width, bool keep_cf) {
		if (keep_cf) {
			OldCarry();
		} else {
			m_c.Get(kA), m_c.Get(kB), m_c.Op(Wasm::Op::I64LtU), m_c.Set(kCf);
		}
		m_c.Get(kA), m_c.Get(kB), m_c.Op(Wasm::Op::I64Xor);
		m_c.Get(kA), m_c.Get(kR), m_c.Op(Wasm::Op::I64Xor), m_c.Op(Wasm::Op::I64And), m_c.Set(kV);
		Bit64(kV, width - 1u), m_c.Set(kOf);
		AuxCarry();
	}

	void MaskR(uint8_t width) {
		if (width != 64) {
			m_c.Get(kR), m_c.I64(static_cast<int64_t>(Mask(width))), m_c.Op(Wasm::Op::I64And);
			m_c.Set(kR);
		}
	}

private:
	const Layout& m_l;
	Wasm::Code    m_c;
};

int Install(const std::vector<uint8_t>& bytes);

EM_JS(int, kyty_jit_install_js, (const uint8_t* ptr, uint32_t len, uint32_t translate_fn), {
	const bytes  = HEAPU8.slice(ptr, ptr + len);
	const module = new WebAssembly.Module(bytes);
	const inst   = new WebAssembly.Instance(
        module, {env : {memory : wasmMemory, translate : wasmTable.get(translate_fn)}});
	return addFunction(inst.exports.f, 'ii');
});

int Install(const std::vector<uint8_t>& bytes) {
	return kyty_jit_install_js(bytes.data(), static_cast<uint32_t>(bytes.size()),
	                           static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&kyty_jit_translate)));
}

} // namespace

extern "C" int kyty_jit_compile(uint64_t start_ip) {
	Layout l{};
	kyty_jit_layout(&l.regs, &l.ip, &l.flags, &l.tlb);

	// Decode the block.
	std::vector<X64::Insn> insns;
	std::vector<uint64_t>  addrs;
	uint64_t               ip = start_ip;
	while (insns.size() < kMaxBlockInsns) {
		uint8_t buf[16] = {};
		// Read as many of the next 15 bytes as are mapped.
		uint32_t n = 0;
		while (n < 15 && kyty_cpu_read(ip + n, buf + n, 1) == 0) {
			n++;
		}
		if (n == 0) {
			break;
		}
		X64::Insn in = X64::Decode(buf, ip);
		if (in.kind == X64::Kind::Unsupported || in.length > n) {
			break;
		}
		insns.push_back(in);
		addrs.push_back(ip);
		ip += in.length;
		if (EndsBlock(in)) {
			break;
		}
	}

	// Flag liveness, backwards. Flags are live at the end of the block.
	std::vector<bool> flags_needed(insns.size());
	bool              live = true;
	for (size_t i = insns.size(); i-- > 0;) {
		flags_needed[i] = live;
		if (WritesFlags(insns[i])) {
			live = ReadsFlags(insns[i]);
		} else if (ReadsFlags(insns[i])) {
			live = true;
		}
	}
	// 64-bit imul overflow needs a 128-bit product; leave it to the interpreter when its flags
	// matter.
	for (size_t i = 0; i < insns.size(); i++) {
		if (insns[i].kind == X64::Kind::Imul && insns[i].width == 64 && flags_needed[i]) {
			insns.resize(i);
			flags_needed.resize(i);
			break;
		}
	}
	if (insns.empty()) {
		return 0;
	}

	Emitter     e(l);
	Wasm::Code& c = e.Code();

	for (size_t i = 0; i < insns.size(); i++) {
		const X64::Insn& in      = insns[i];
		const uint64_t   at      = addrs[i];
		const uint64_t   next    = at + in.length;
		const auto       idx     = static_cast<uint32_t>(i);
		const bool       flags   = flags_needed[i];
		const uint8_t    w       = in.width;
		const bool       dst_mem = in.dst.type == X64::Operand::Type::Mem;
		const bool       src_mem = in.src.type == X64::Operand::Type::Mem;

		switch (in.kind) {
			case X64::Kind::Nop: break;

			case X64::Kind::Mov:
				if (src_mem) {
					e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
				}
				e.Value(in.src, w), c.Set(kV);
				if (dst_mem) {
					e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
					e.StoreHost(w, kV);
				} else {
					e.StoreReg(in.dst.reg, w, kV);
				}
				break;

			case X64::Kind::MovZx:
			case X64::Kind::MovSx:
				if (src_mem) {
					e.EffectiveAddress(in.src, next), e.Translate(in.src_width / 8u, false, at, idx);
				}
				e.Value(in.src, in.src_width);
				if (in.kind == X64::Kind::MovSx) {
					if (in.src_width == 32) {
						c.Op(Wasm::Op::I64Extend32S);
					} else {
						const int64_t sh = 64 - in.src_width;
						c.I64(sh), c.Op(Wasm::Op::I64Shl), c.I64(sh), c.Op(Wasm::Op::I64ShrS);
					}
				}
				c.Set(kV);
				e.StoreReg(in.dst.reg, w, kV);
				break;

			case X64::Kind::Lea:
				e.EffectiveAddress(in.src, next);
				c.Get(kEa), c.Set(kV);
				e.StoreReg(in.dst.reg, w, kV);
				break;

			case X64::Kind::Alu: {
				const bool writes = in.alu != X64::Alu::Cmp && in.alu != X64::Alu::Test;
				if (dst_mem) {
					e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, writes, at, idx);
				}
				if (src_mem) { // dst is a register then
					e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
				}
				e.Value(in.dst, w), c.Set(kA);
				e.Value(in.src, w), c.Set(kB);
				c.Get(kA), c.Get(kB);
				switch (in.alu) {
					case X64::Alu::Add: c.Op(Wasm::Op::I64Add); break;
					case X64::Alu::Or: c.Op(Wasm::Op::I64Or); break;
					case X64::Alu::And:
					case X64::Alu::Test: c.Op(Wasm::Op::I64And); break;
					case X64::Alu::Sub:
					case X64::Alu::Cmp: c.Op(Wasm::Op::I64Sub); break;
					case X64::Alu::Xor: c.Op(Wasm::Op::I64Xor); break;
					default: c.Op(Wasm::Op::Unreachable); break;
				}
				c.Set(kR);
				e.MaskR(w);
				if (flags) {
					switch (in.alu) {
						case X64::Alu::Add: e.AddFlags(w, false); break;
						case X64::Alu::Sub:
						case X64::Alu::Cmp: e.SubFlags(w, false); break;
						default:
							e.SetLocalI32Zero(kCf), e.SetLocalI32Zero(kOf), e.SetLocalI32Zero(kAf);
							break;
					}
					e.StoreFlags(w);
				}
				if (writes) {
					if (dst_mem) {
						e.StoreHost(w, kR);
					} else {
						e.StoreReg(in.dst.reg, w, kR);
					}
				}
				break;
			}

			case X64::Kind::Inc:
			case X64::Kind::Dec:
			case X64::Kind::Neg:
			case X64::Kind::Not: {
				if (dst_mem) {
					e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
				}
				e.Value(in.dst, w), c.Set(kA);
				if (in.kind == X64::Kind::Neg) {
					// r = 0 - a, flags as sub(0, a)
					c.Get(kA), c.Set(kB), c.I64(0), c.Set(kA);
					c.Get(kA), c.Get(kB), c.Op(Wasm::Op::I64Sub), c.Set(kR);
				} else if (in.kind == X64::Kind::Not) {
					c.Get(kA), c.I64(-1), c.Op(Wasm::Op::I64Xor), c.Set(kR);
				} else {
					c.I64(1), c.Set(kB);
					c.Get(kA), c.Get(kB);
					c.Op(in.kind == X64::Kind::Inc ? Wasm::Op::I64Add : Wasm::Op::I64Sub);
					c.Set(kR);
				}
				e.MaskR(w);
				if (flags && in.kind != X64::Kind::Not) {
					if (in.kind == X64::Kind::Inc) {
						e.AddFlags(w, true);
					} else {
						e.SubFlags(w, in.kind == X64::Kind::Dec);
						if (in.kind == X64::Kind::Neg) {
							// CF = source != 0. Blink also reports AF = CF for neg; match it so
							// the interpreter and translated code agree.
							c.Get(kB), c.Op(Wasm::Op::I64Eqz), c.Op(Wasm::Op::I32Eqz), c.Tee(kCf);
							c.Set(kAf);
						}
					}
					e.StoreFlags(w);
				}
				if (dst_mem) {
					e.StoreHost(w, kR);
				} else {
					e.StoreReg(in.dst.reg, w, kR);
				}
				break;
			}

			case X64::Kind::Shift: {
				const auto cnt = static_cast<uint32_t>(in.src.imm);
				if (dst_mem) {
					e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
				}
				e.Value(in.dst, w), c.Set(kA);
				if (in.shift == X64::ShiftOp::Sar && w == 32) {
					c.Get(kA), c.Op(Wasm::Op::I64Extend32S), c.Set(kA);
				}
				c.Get(kA), c.I64(cnt);
				c.Op(in.shift == X64::ShiftOp::Shl
				         ? Wasm::Op::I64Shl
				         : (in.shift == X64::ShiftOp::Shr ? Wasm::Op::I64ShrU : Wasm::Op::I64ShrS));
				c.Set(kR);
				e.MaskR(w);
				if (flags) {
					e.SetLocalI32Zero(kAf);
					if (in.shift == X64::ShiftOp::Shl) {
						e.Bit64(kA, w - cnt), c.Set(kCf);
						e.Bit64(kR, w - 1u), c.Get(kCf), c.Op(Wasm::Op::I32Xor), c.Set(kOf);
					} else if (in.shift == X64::ShiftOp::Shr) {
						e.Bit64(kA, cnt - 1u), c.Set(kCf);
						e.Bit64(kA, w - 1u), c.Set(kOf);
					} else {
						e.Bit64(kA, cnt - 1u), c.Set(kCf);
						e.SetLocalI32Zero(kOf);
					}
					e.StoreFlags(w);
				}
				if (dst_mem) {
					e.StoreHost(w, kR);
				} else {
					e.StoreReg(in.dst.reg, w, kR);
				}
				break;
			}

			case X64::Kind::Imul: {
				if (src_mem) {
					e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
				}
				e.Value(in.src, w);
				if (w == 32) {
					c.Op(Wasm::Op::I64Extend32S);
				}
				c.Set(kA);
				e.Value(in.src2, w);
				if (w == 32) {
					c.Op(Wasm::Op::I64Extend32S);
				}
				c.Set(kB);
				c.Get(kA), c.Get(kB), c.Op(Wasm::Op::I64Mul), c.Set(kV); // full product (32-bit)
				c.Get(kV), c.Set(kR);
				e.MaskR(w);
				if (flags) { // only reached for 32-bit
					// overflow if the 64-bit product doesn't fit in 32 bits signed
					c.Get(kV), c.Get(kR), c.Op(Wasm::Op::I64Extend32S), c.Op(Wasm::Op::I64Ne);
					c.Tee(kCf), c.Set(kOf);
					e.SetLocalI32Zero(kAf);
					e.StoreFlags(w);
				}
				e.StoreReg(in.dst.reg, w, kR);
				break;
			}

			case X64::Kind::Cmov:
				if (src_mem) {
					e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
				}
				e.Value(in.src, w);
				e.LoadReg(in.dst.reg);
				e.Condition(in.cond);
				c.Op(Wasm::Op::Select), c.Set(kV);
				e.StoreReg(in.dst.reg, w, kV);
				break;

			case X64::Kind::Setcc:
				e.Condition(in.cond);
				c.Op(Wasm::Op::I64ExtendI32U), c.Set(kV);
				if (dst_mem) {
					e.EffectiveAddress(in.dst, next), e.Translate(1, true, at, idx);
					e.StoreHost(8, kV);
				} else {
					e.StoreReg(in.dst.reg, 8, kV);
				}
				break;

			case X64::Kind::Push:
			case X64::Kind::Call: {
				if (in.kind == X64::Kind::Push) {
					e.LoadReg(in.src.reg);
				} else {
					c.I64(static_cast<int64_t>(next));
				}
				c.Set(kV);
				e.LoadReg(4), c.I64(8), c.Op(Wasm::Op::I64Sub), c.Set(kEa);
				e.Translate(8, true, at, idx);
				e.StoreHost(64, kV);
				c.Get(kM), c.Get(kEa), c.Mem(Wasm::Op::I64Store, l.regs + 4 * 8);
				if (in.kind == X64::Kind::Call) {
					e.ExitTo(in.target, idx + 1);
				}
				break;
			}

			case X64::Kind::Pop:
			case X64::Kind::Ret:
				e.LoadReg(4), c.Set(kEa);
				e.Translate(8, false, at, idx);
				e.LoadHost(64), c.Set(kV);
				c.Get(kM), c.Get(kEa), c.I64(8), c.Op(Wasm::Op::I64Add);
				c.Mem(Wasm::Op::I64Store, l.regs + 4 * 8);
				if (in.kind == X64::Kind::Pop) {
					e.StoreReg(in.dst.reg, 64, kV);
				} else {
					c.Get(kM), c.Get(kV), c.Mem(Wasm::Op::I64Store, l.ip);
					c.I32(static_cast<int32_t>((idx + 1) * 2)), c.Op(Wasm::Op::Return);
				}
				break;

			case X64::Kind::Jcc:
				e.Condition(in.cond);
				c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
				e.ExitTo(in.target, idx + 1);
				c.Op(Wasm::Op::End);
				e.ExitTo(next, idx + 1);
				break;

			case X64::Kind::Jmp: e.ExitTo(in.target, idx + 1); break;

			default: c.Op(Wasm::Op::Unreachable); break;
		}
	}
	const X64::Insn& last = insns.back();
	if (!EndsBlock(last)) {
		e.ExitTo(addrs.back() + last.length, static_cast<uint32_t>(insns.size()));
	}
	// Every path returns explicitly; the function's end is unreachable.
	c.Op(Wasm::Op::Unreachable);

	return Install(Wasm::BuildModule(kLocalTypes, c));
}
