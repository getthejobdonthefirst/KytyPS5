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
#include "jit/emitter.h"
#include "jit/sse.h"
#include "jit/wasm_builder.h"
#include "jit/x64_decoder.h"

#include <emscripten.h>

#include <cstring>
#include <vector>

using namespace Jit;
using Wasm::Op::Block;

namespace {

uint32_t g_max_block_insns = 64; // lowered by tests to find a bad instruction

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

extern "C" void kyty_jit_set_max_block(uint32_t n) {
	g_max_block_insns = n < 1 ? 1 : (n > 64 ? 64 : n);
}

extern "C" int kyty_jit_compile(uint64_t start_ip) {
	Layout l{};
	kyty_jit_layout(&l.regs, &l.ip, &l.flags, &l.tlb, &l.xmm);

	// Decode the block.
	std::vector<X64::Insn> insns;
	std::vector<uint64_t>  addrs;
	uint64_t               ip = start_ip;
	while (insns.size() < g_max_block_insns) {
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

	// Flag liveness, backwards. Flags are live at the end of the block. 64-bit imul overflow
	// needs a 128-bit product, so the block ends before one whose flags matter and the
	// interpreter runs it. Ending the block earlier makes flags live at the new end, so the
	// liveness is worked out again for what is left.
	std::vector<bool> flags_needed;
	for (;;) {
		flags_needed.assign(insns.size(), false);
		bool live = true;
		for (size_t i = insns.size(); i-- > 0;) {
			flags_needed[i] = live;
			if (WritesFlags(insns[i])) {
				live = ReadsFlags(insns[i]);
			} else if (ReadsFlags(insns[i])) {
				live = true;
			}
		}
		size_t cut = insns.size();
		for (size_t i = 0; i < insns.size(); i++) {
			if (insns[i].kind == X64::Kind::Imul && insns[i].width == 64 && flags_needed[i]) {
				cut = i;
				break;
			}
		}
		if (cut == insns.size()) {
			break;
		}
		insns.resize(cut);
		addrs.resize(cut);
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
						if (in.kind == X64::Kind::Neg) { // CF = source != 0
							c.Get(kB), c.Op(Wasm::Op::I64Eqz), c.Op(Wasm::Op::I32Eqz), c.Set(kCf);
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

			case X64::Kind::Sse: EmitSse(e, in, at, next, idx, flags); break;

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
