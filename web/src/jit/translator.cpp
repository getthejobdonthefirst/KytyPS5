// x86-64 to WebAssembly translator for the KytyPS5 web build.
//
// Like KytyPS5's guest instruction patcher (src/loader/guestInstructionPatcher.cpp), it decodes
// guest code into straight-line blocks that end at control flow, and analyzes which values are
// live so work can be skipped. Instead of patching native code in place, hot code becomes small
// WebAssembly functions that operate directly on Blink's machine state:
//
// - A function covers a region: the basic blocks reachable from a hot address through direct
//   jumps, branches and calls (up to a limit), so loops run inside one call. Blocks branch to each
//   other through a loop around a br_table, and a return goes straight back to the block after
//   its call when that block is in the region. A region returns to the run loop after about
//   kRegionBudget instructions, so other threads and timers keep running.
// - Guest registers stay in Blink's register file in linear memory, so the interpreter and
//   translated code can hand over at any instruction boundary.
// - Guest memory goes through a 4096-entry TLB of guest page -> host page, checked inline. A miss
//   calls kyty_jit_translate(); an access that faults or crosses a page leaves the function at that
//   instruction so the interpreter can execute it precisely.
// - Flags are only computed for instructions whose flags can be observed later (a backwards
//   liveness pass over each block), in Blink's layout (lazy parity in bits 24..31).
// - Anything the decoder doesn't handle ends the block, and the interpreter runs it.

#include "guest_cpu.h"
#include "jit/emitter.h"
#include "jit/sse.h"
#include "jit/wasm_builder.h"
#include "jit/x64_decoder.h"

#include <emscripten.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <vector>

using namespace Jit;

namespace {

uint32_t g_max_block_insns = 64; // lowered by tests to find a bad instruction
// Set by the lockstep test: compute every flag result, even ones the next instructions overwrite,
// so the state also matches the interpreter where a block stops early for the interpreter.
bool g_precise_flags = false;
// Keep the guest's general registers and flags in WebAssembly locals while a region runs.
bool g_register_cache = true;
// Let translated code call the interpreter in place for instructions it doesn't translate.
bool g_inline_interp = true;
// Count why regions return to the run loop (kyty_jit_exit_stats), for measurements.
bool g_exit_stats = false;
// Copy small functions that another region already holds into the regions that call them
// (kyty_jit_set_inline_calls), so the call and the return stay in the caller's region.
bool               g_inline_calls  = true;
constexpr uint32_t kInlineInsns    = 48; // at most this many instructions
constexpr uint32_t kInlineBlocks   = 12; // in at most this many basic blocks
constexpr uint32_t kMaxReturnGuess = 16; // return addresses a ret checks before leaving
// Indirect jumps and calls branch straight to the targets they went to before when those are in
// the region (kyty_jit_set_indirect_dispatch), and a region they keep leaving is translated again.
bool               g_indirect_dispatch = true;
// Code left to the interpreter, for tests of it (kyty_jit_set_exclude).
uint64_t           g_exclude_start = 0, g_exclude_end = 0;
constexpr uint32_t kMaxIndirectTargets = 16;

constexpr uint32_t kMaxBlockInsns   = 64;
// Region size limits (see kyty_jit_set_region_limits).
uint32_t g_max_region_blocks = 48;
uint32_t g_max_region_insns  = 1024;
// Instructions after which a region returns to the run loop at its next backward branch.
constexpr uint32_t kRegionBudget = 20000;

int Install(const std::vector<uint8_t>& bytes);

// Compiles a region's module and puts its function in the table, returning its index. The table
// grows 256 slots at a time, which the translator hands out itself: Emscripten's addFunction
// grows it by one slot per call and, the first time, reads every slot to build a map of them,
// which together cost about as much as compiling the regions of the benchmark.
EM_JS(int, kyty_jit_install_js, (const uint8_t* ptr, uint32_t len, uint32_t translate_fn, uint32_t interp_fn), {
	ptr >>>= 0; // above 2 GB it arrives negative
	const jit = (Module['kytyJit'] ||= {
		imports : {env : {memory : wasmMemory, translate : wasmTable.get(translate_fn), interp : wasmTable.get(interp_fn)}},
		next : 0,
		end : 0
	});
	const module = new WebAssembly.Module(HEAPU8.slice(ptr, ptr + len));
	const inst   = new WebAssembly.Instance(module, jit.imports);
	if (jit.next == jit.end) {
		jit.next = wasmTable.grow(256);
		jit.end  = jit.next + 256;
	}
	const index = jit.next++;
	wasmTable.set(index, inst.exports.f);
	return index;
});

uint64_t g_code_bytes = 0; // WebAssembly generated so far

int Install(const std::vector<uint8_t>& bytes) {
	g_code_bytes += bytes.size();
	return kyty_jit_install_js(bytes.data(), static_cast<uint32_t>(bytes.size()),
	                           static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&kyty_jit_translate)),
	                           static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&kyty_jit_interp)));
}

// Sign-extends the i64 on the stack from `width` bits.
void SignExtend(Wasm::Code& c, uint8_t width) {
	switch (width) {
		case 8: c.Op(Wasm::Op::I64Extend8S); break;
		case 16: c.Op(Wasm::Op::I64Extend16S); break;
		case 32: c.Op(Wasm::Op::I64Extend32S); break;
		default: break;
	}
}

// Pushes kV on the guest stack.
void PushValue(Emitter& e, uint64_t at, uint32_t idx) {
	Wasm::Code& c = e.Code();
	e.LoadReg(4), c.I64(8), c.Op(Wasm::Op::I64Sub), c.Set(kEa);
	e.Translate(8, true, at, idx);
	e.StoreHost(64, kV);
	e.StoreReg(4, 64, kEa);
}

// Pops the top of the guest stack into kV.
void PopValue(Emitter& e, uint64_t at, uint32_t idx) {
	Wasm::Code& c = e.Code();
	e.LoadReg(4), c.Set(kEa);
	e.Translate(8, false, at, idx);
	e.LoadHost(64), c.Set(kV);
	c.Get(kEa), c.I64(8), c.Op(Wasm::Op::I64Add), c.Set(kEa);
	e.StoreReg(4, 64, kEa);
}

// mul/imul/div/idiv with rdx:rax. Division by zero, a quotient that doesn't fit, and a 64-bit
// dividend wider than 64 bits leave the block before the instruction, for the interpreter.
void EmitMulDiv(Emitter& e, const X64::Insn& in, uint64_t at, uint32_t idx, bool flags) {
	namespace O        = Wasm::Op;
	Wasm::Code&    c   = e.Code();
	const uint8_t  w   = in.width;
	const uint64_t nxt = at + in.length;
	if (in.dst.type == X64::Operand::Type::Mem) {
		e.EffectiveAddress(in.dst, nxt), e.Translate(w / 8u, false, at, idx);
	}
	e.Value(in.dst, w), c.Set(kB);
	e.LoadReg(0), c.Set(kA);
	auto stop_if = [&]() { // stops when the i32 on the stack is nonzero
		c.Op(O::If), c.Byte(Wasm::kBlockVoid);
		e.StopAt(at, idx);
		c.Op(O::End);
	};
	switch (in.mulop) {
		case X64::MulOp::Mul:
		case X64::MulOp::Imul: {
			const bool sign = in.mulop == X64::MulOp::Imul;
			if (w == 64) {
				sign ? e.MulHiS(kA, kB) : e.MulHiU(kA, kB);
				c.Set(kS);
				c.Get(kA), c.Get(kB), c.Op(O::I64Mul), c.Set(kR);
				if (flags) { // CF = OF = the high half isn't just the extension of the low half
					c.Get(kS);
					if (sign) {
						c.Get(kR), c.I64(63), c.Op(O::I64ShrS);
					} else {
						c.I64(0);
					}
					c.Op(O::I64Ne), c.Tee(kCf), c.Set(kOf);
					e.StoreCfOf();
				}
				e.StoreReg(0, 64, kR);
				e.StoreReg(2, 64, kS);
			} else {
				if (sign) {
					c.Get(kA), c.Op(O::I64Extend32S), c.Get(kB), c.Op(O::I64Extend32S);
				} else {
					c.Get(kA), c.I64(0xffffffff), c.Op(O::I64And), c.Get(kB);
				}
				c.Op(O::I64Mul), c.Set(kR);
				if (flags) {
					c.Get(kR);
					if (sign) {
						c.Get(kR), c.Op(O::I64Extend32S);
					} else {
						c.Get(kR), c.I64(0xffffffff), c.Op(O::I64And);
					}
					c.Op(O::I64Ne), c.Tee(kCf), c.Set(kOf);
					e.StoreCfOf();
				}
				c.Get(kR), c.I64(32), c.Op(O::I64ShrU), c.Set(kS);
				e.StoreReg(0, 32, kR);
				e.StoreReg(2, 32, kS);
			}
			break;
		}
		case X64::MulOp::Div:
		case X64::MulOp::Idiv: {
			const bool sign = in.mulop == X64::MulOp::Idiv;
			e.LoadReg(2), c.Set(kS);
			if (w == 64) {
				// The dividend must fit in 64 bits: rdx is 0 (or rax's sign, for idiv).
				c.Get(kS);
				if (sign) {
					c.Get(kA), c.I64(63), c.Op(O::I64ShrS);
				} else {
					c.I64(0);
				}
				c.Op(O::I64Ne), c.Get(kB), c.Op(O::I64Eqz), c.Op(O::I32Or);
				if (sign) { // INT64_MIN / -1 overflows
					c.Get(kA), c.I64(INT64_MIN), c.Op(O::I64Eq), c.Get(kB), c.I64(-1), c.Op(O::I64Eq);
					c.Op(O::I32And), c.Op(O::I32Or);
				}
				stop_if();
				c.Get(kA), c.Get(kB), c.Op(sign ? O::I64DivS : O::I64DivU), c.Set(kR);
				c.Get(kA), c.Get(kB), c.Op(sign ? O::I64RemS : O::I64RemU), c.Set(kV);
				e.StoreReg(0, 64, kR);
				e.StoreReg(2, 64, kV);
			} else {
				// 64-bit dividend edx:eax; the quotient must fit in 32 bits.
				c.Get(kS), c.I64(32), c.Op(O::I64Shl), c.Get(kA), c.I64(0xffffffff), c.Op(O::I64And);
				c.Op(O::I64Or), c.Set(kA);
				if (sign) {
					c.Get(kB), c.Op(O::I64Extend32S), c.Set(kB);
				}
				c.Get(kB), c.Op(O::I64Eqz);
				if (sign) {
					c.Get(kA), c.I64(INT64_MIN), c.Op(O::I64Eq), c.Get(kB), c.I64(-1), c.Op(O::I64Eq);
					c.Op(O::I32And), c.Op(O::I32Or);
				}
				stop_if();
				c.Get(kA), c.Get(kB), c.Op(sign ? O::I64DivS : O::I64DivU), c.Set(kR);
				c.Get(kR);
				if (sign) {
					c.Get(kR), c.Op(O::I64Extend32S);
				} else {
					c.Get(kR), c.I64(0xffffffff), c.Op(O::I64And);
				}
				c.Op(O::I64Ne);
				stop_if();
				c.Get(kA), c.Get(kB), c.Op(sign ? O::I64RemS : O::I64RemU), c.Set(kV);
				e.StoreReg(0, 32, kR);
				e.StoreReg(2, 32, kV);
			}
			break;
		}
	}
}

// bsf/bsr/tzcnt/lzcnt/popcnt, with the flags Blink's interpreter gives them.
void EmitBitScan(Emitter& e, const X64::Insn& in, uint64_t at, uint32_t idx, bool flags) {
	namespace O        = Wasm::Op;
	Wasm::Code&    c   = e.Code();
	const uint8_t  w   = in.width;
	const uint64_t nxt = at + in.length;
	if (in.src.type == X64::Operand::Type::Mem) {
		e.EffectiveAddress(in.src, nxt), e.Translate(w / 8u, false, at, idx);
	}
	e.Value(in.src, w), c.Set(kA);
	switch (in.bitop) {
		case X64::BitOp::Bsf: // a zero source leaves the register as it was, all 64 bits of it
		case X64::BitOp::Bsr:
			e.LoadReg(in.dst.reg), c.Tee(kB);
			if (in.bitop == X64::BitOp::Bsf) {
				c.Get(kA), c.Op(O::I64Ctz);
			} else {
				c.I64(63), c.Get(kA), c.Op(O::I64Clz), c.Op(O::I64Sub);
			}
			if (w == 16) {
				c.Get(kB), c.I64(~0xffffll), c.Op(O::I64And), c.Op(O::I64Or);
			}
			c.Get(kA), c.Op(O::I64Eqz), c.Op(O::Select);
			break;
		case X64::BitOp::Tzcnt: // the width for a zero source
			c.Get(kA);
			if (w != 64) {
				c.I64(static_cast<int64_t>(1ull << w)), c.Op(O::I64Or);
			}
			c.Op(O::I64Ctz);
			break;
		case X64::BitOp::Lzcnt:
			c.Get(kA), c.Op(O::I64Clz), c.I64(64 - w), c.Op(O::I64Sub);
			break;
		default: c.Get(kA), c.Op(O::I64Popcnt); break;
	}
	c.Set(kR);
	if (flags) {
		switch (in.bitop) {
			case X64::BitOp::Bsf:
			case X64::BitOp::Bsr: // ZF = the source is zero
				e.UpdateFlags(kZF, [&]() { c.Get(kA), c.Op(O::I64Eqz), c.I32(6), c.Op(O::I32Shl); });
				break;
			case X64::BitOp::Tzcnt:
			case X64::BitOp::Lzcnt: // CF = the source is zero, ZF = the result is zero
				e.UpdateFlags(kCF | kZF, [&]() {
					c.Get(kA), c.Op(O::I64Eqz), c.Get(kR), c.Op(O::I64Eqz), c.I32(6), c.Op(O::I32Shl);
					c.Op(O::I32Or);
				});
				break;
			default: // popcnt: ZF = the source is zero; the others clear
				e.UpdateFlags(kCF | kZF | kSF | kOF | kAF | kLazyParity, [&]() {
					c.Get(kA), c.Op(O::I64Eqz), c.I32(6), c.Op(O::I32Shl), c.I32(1 << 24), c.Op(O::I32Or);
				});
				break;
		}
	}
	e.StoreReg(in.dst.reg, in.bitop == X64::BitOp::Bsf || in.bitop == X64::BitOp::Bsr ? 64 : w, kR);
}

// Emits an instruction that doesn't transfer control. `idx` is its index in the basic block,
// `flags` whether its flags can be observed.
// BMI1/BMI2 (andn, bextr, bzhi, blsr, blsmsk, blsi, shlx, shrx, sarx, rorx, mulx), with the
// interpreter's flags: CF, ZF, SF and the parity byte from the result, OF = AF = 0 (bextr also
// clears SF; bzhi sets only ZF, CF, SF and OF; the shifts, rorx and mulx change none).
void EmitBmi(Emitter& e, const X64::Insn& in, uint64_t at, uint32_t idx, bool flags) {
	namespace O = Wasm::Op;
	Wasm::Code&    c    = e.Code();
	const uint64_t next = at + in.length;
	const uint8_t  w    = in.width;
	if (in.src.type == X64::Operand::Type::Mem) {
		e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
	}
	e.Value(in.src, w), c.Set(kA); // r/m, zero-extended
	auto bmi_flags = [&](bool zf_never, bool sf_zero) { // CF from kCf
		e.UpdateFlags(kCF | kZF | kSF | kOF | kAF | kLazyParity, [&]() {
			c.Get(kCf);
			if (!zf_never) {
				c.Get(kR), c.Op(O::I64Eqz), c.I32(6), c.Op(O::I32Shl), c.Op(O::I32Or);
			}
			if (!sf_zero) {
				e.Bit64(kR, w - 1u), c.I32(7), c.Op(O::I32Shl), c.Op(O::I32Or);
			}
			c.Get(kR), c.Op(O::I32WrapI64), c.I32(24), c.Op(O::I32Shl), c.Op(O::I32Or);
		});
	};
	switch (in.bmi) {
		case X64::kAndn: // dst = ~src2 & src
			e.LoadReg(in.src2.reg), c.I64(-1), c.Op(O::I64Xor), c.Get(kA), c.Op(O::I64And), c.Set(kR);
			if (flags) {
				c.I32(0), c.Set(kCf), bmi_flags(false, false);
			}
			e.StoreReg(in.dst.reg, w, kR);
			break;

		case X64::kBlsr:   // dst (vvvv) = src & (src - 1), CF = src == 0
		case X64::kBlsmsk: // src ^ (src - 1), CF = src == 0, ZF = 0
		case X64::kBlsi:   // src & -src, CF = src != 0
			if (in.bmi == X64::kBlsi) {
				c.I64(0), c.Get(kA), c.Op(O::I64Sub), c.Get(kA), c.Op(O::I64And);
			} else {
				c.Get(kA), c.Get(kA), c.I64(1), c.Op(O::I64Sub);
				c.Op(in.bmi == X64::kBlsr ? O::I64And : O::I64Xor);
			}
			c.Set(kR), e.MaskR(w);
			if (flags) {
				c.Get(kA), c.Op(O::I64Eqz);
				if (in.bmi == X64::kBlsi) {
					c.Op(O::I32Eqz);
				}
				c.Set(kCf);
				bmi_flags(in.bmi == X64::kBlsmsk, false);
			}
			e.StoreReg(in.dst.reg, w, kR);
			break;

		case X64::kBextr: { // start = src2[7:0], length = src2[15:8]
			e.LoadReg(in.src2.reg), c.Set(kB);
			c.Get(kA), c.Get(kB), c.I64(0xff), c.Op(O::I64And), c.Op(O::I64ShrU), c.I64(0);
			c.Get(kB), c.I64(0xff), c.Op(O::I64And), c.I64(w), c.Op(O::I64LtU), c.Op(O::Select);
			c.Set(kR);
			c.Get(kR), c.I64(1), c.Get(kB), c.I64(8), c.Op(O::I64ShrU), c.I64(0xff), c.Op(O::I64And);
			c.Op(O::I64Shl), c.I64(1), c.Op(O::I64Sub), c.Op(O::I64And);
			c.Get(kR);
			c.Get(kB), c.I64(8), c.Op(O::I64ShrU), c.I64(0xff), c.Op(O::I64And), c.I64(64), c.Op(O::I64LtU);
			c.Op(O::Select), c.Set(kR);
			if (flags) {
				c.I32(0), c.Set(kCf), bmi_flags(false, true);
			}
			e.StoreReg(in.dst.reg, w, kR);
			break;
		}

		case X64::kBzhi: { // n = src2[7:0]: n < width ? src with bits n.. cleared : src (CF = 1)
			e.LoadReg(in.src2.reg), c.I64(0xff), c.Op(O::I64And), c.Set(kB);
			c.Get(kA), c.I64(1), c.Get(kB), c.Op(O::I64Shl), c.I64(1), c.Op(O::I64Sub), c.Op(O::I64And);
			c.Get(kA);
			c.Get(kB), c.I64(w), c.Op(O::I64LtU), c.Op(O::Select), c.Set(kR);
			if (flags) {
				e.UpdateFlags(kCF | kZF | kSF | kOF, [&]() {
					c.Get(kB), c.I64(w), c.Op(O::I64GeU);
					c.Get(kR), c.Op(O::I64Eqz), c.I32(6), c.Op(O::I32Shl), c.Op(O::I32Or);
					e.Bit64(kR, w - 1u), c.I32(7), c.Op(O::I32Shl), c.Op(O::I32Or);
				});
			}
			e.StoreReg(in.dst.reg, w, kR);
			break;
		}

		case X64::kShlx:
		case X64::kShrx:
		case X64::kSarx: // count = src2 & (width - 1)
			e.LoadReg(in.src2.reg), c.I64(w - 1), c.Op(O::I64And), c.Set(kB);
			c.Get(kA);
			if (in.bmi == X64::kSarx) {
				SignExtend(c, w), c.Get(kB), c.Op(O::I64ShrS);
			} else {
				c.Get(kB), c.Op(in.bmi == X64::kShlx ? O::I64Shl : O::I64ShrU);
			}
			c.Set(kR);
			e.StoreReg(in.dst.reg, w, kR);
			break;

		case X64::kRorx:
			if (w == 64) {
				c.Get(kA), c.I64(in.imm8), c.Op(O::I64Rotr);
			} else {
				c.Get(kA), c.Op(O::I32WrapI64), c.I32(in.imm8), c.Op(O::I32Rotr), c.Op(O::I64ExtendI32U);
			}
			c.Set(kR);
			e.StoreReg(in.dst.reg, w, kR);
			break;

		default: // mulx: hi:lo = rdx * src (unsigned); src2 (vvvv) = lo, then dst = hi
			if (w == 64) {
				e.LoadReg(2), c.Set(kB);
				c.Get(kA), c.Get(kB), c.Op(O::I64Mul), c.Set(kR);
				e.MulHiU(kA, kB), c.Set(kV);
			} else {
				e.LoadReg(2), c.I64(0xffffffff), c.Op(O::I64And), c.Get(kA), c.Op(O::I64Mul), c.Set(kB);
				c.Get(kB), c.I64(0xffffffff), c.Op(O::I64And), c.Set(kR);
				c.Get(kB), c.I64(32), c.Op(O::I64ShrU), c.Set(kV);
			}
			e.StoreReg(in.src2.reg, 64, kR);
			e.StoreReg(in.dst.reg, 64, kV);
			break;
	}
}

void EmitBody(Emitter& e, const X64::Insn& in, uint64_t at, uint32_t idx, bool flags) {
	Wasm::Code&    c       = e.Code();
	const uint64_t next    = at + in.length;
	const uint8_t  w       = in.width;
	const bool     dst_mem = in.dst.type == X64::Operand::Type::Mem;
	const bool     src_mem = in.src.type == X64::Operand::Type::Mem;

	switch (in.kind) {
		case X64::Kind::Nop: break;

		case X64::Kind::Pause: { // a spin-wait: while several threads take turns, let another run
			const Layout& l = e.GetLayout();
			c.I32(static_cast<int32_t>(l.pause)), c.Mem(Wasm::Op::I32Load, 0);
			c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
			c.I32(static_cast<int32_t>(l.pause)), c.I32(1), c.Mem(Wasm::Op::I32Store, 4);
			c.Get(kM), c.I64(static_cast<int64_t>(next)), c.Mem(Wasm::Op::I64Store, l.ip);
			e.CountExit(ExitKind::Pause);
			e.ReturnExecuted(idx + 1, false);
			c.Op(Wasm::Op::End);
			break;
		}

		case X64::Kind::Mov:
			if (src_mem) {
				e.EffectiveAddress(in.src, next), e.Translate(w / 8u, false, at, idx);
			}
			e.Value(in.src, w), c.Set(kV);
			if (in.variant == 0xbe) { // movbe: the bytes reversed
				namespace S = Wasm::Simd;
				if (w == 64) {
					c.Get(kV), c.Simd(S::I64x2Splat), c.Tee(kX), c.Get(kX);
					c.Shuffle({7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0});
					c.SimdLane(S::I64x2ExtractLane, 0);
				} else if (w == 32) {
					c.Get(kV), c.Op(Wasm::Op::I32WrapI64), c.Simd(S::I32x4Splat), c.Tee(kX), c.Get(kX);
					c.Shuffle({3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0});
					c.SimdLane(S::I32x4ExtractLane, 0), c.Op(Wasm::Op::I64ExtendI32U);
				} else {
					c.Get(kV), c.I64(8), c.Op(Wasm::Op::I64ShrU);
					c.Get(kV), c.I64(8), c.Op(Wasm::Op::I64Shl), c.Op(Wasm::Op::I64Or);
					c.I64(0xffff), c.Op(Wasm::Op::I64And);
				}
				c.Set(kV);
			}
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
			if (in.variant == 8) { // a high byte register: bits 8-15 of the low word
				e.Value(in.src, 16), c.I64(8), c.Op(Wasm::Op::I64ShrU);
			} else {
				e.Value(in.src, in.src_width);
			}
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
			const bool carry_in = in.alu == X64::Alu::Adc || in.alu == X64::Alu::Sbb;
			if (carry_in) {
				e.OldCarry(), c.Get(kCf), c.Set(kT);
			}
			c.Get(kA), c.Get(kB);
			switch (in.alu) {
				case X64::Alu::Add: c.Op(Wasm::Op::I64Add); break;
				case X64::Alu::Adc:
					c.Op(Wasm::Op::I64Add), c.Get(kT), c.Op(Wasm::Op::I64ExtendI32U), c.Op(Wasm::Op::I64Add);
					break;
				case X64::Alu::Or: c.Op(Wasm::Op::I64Or); break;
				case X64::Alu::And:
				case X64::Alu::Test: c.Op(Wasm::Op::I64And); break;
				case X64::Alu::Sub:
				case X64::Alu::Cmp: c.Op(Wasm::Op::I64Sub); break;
				case X64::Alu::Sbb:
					c.Op(Wasm::Op::I64Sub), c.Get(kT), c.Op(Wasm::Op::I64ExtendI32U), c.Op(Wasm::Op::I64Sub);
					break;
				case X64::Alu::Xor: c.Op(Wasm::Op::I64Xor); break;
				default: c.Op(Wasm::Op::Unreachable); break;
			}
			c.Set(kR);
			e.MaskR(w);
			if (flags) {
				switch (in.alu) {
					case X64::Alu::Add: e.AddFlags(w, false); break;
					case X64::Alu::Adc: // carry out: r < a, or r == a with a carry in
						e.AddFlags(w, false);
						c.Get(kCf), c.Get(kT), c.Get(kR), c.Get(kA), c.Op(Wasm::Op::I64Eq), c.Op(Wasm::Op::I32And);
						c.Op(Wasm::Op::I32Or), c.Set(kCf);
						break;
					case X64::Alu::Sub:
					case X64::Alu::Cmp: e.SubFlags(w, false); break;
					case X64::Alu::Sbb: // borrow: a < b, or a == b with a borrow in
						e.SubFlags(w, false);
						c.Get(kCf), c.Get(kT), c.Get(kA), c.Get(kB), c.Op(Wasm::Op::I64Eq), c.Op(Wasm::Op::I32And);
						c.Op(Wasm::Op::I32Or), c.Set(kCf);
						break;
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
			namespace O      = Wasm::Op;
			const bool by_cl = in.src.type == X64::Operand::Type::Reg;
			const auto cnt   = static_cast<uint32_t>(in.src.imm);
			if (dst_mem) {
				e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
			}
			e.Value(in.dst, w), c.Set(kA);
			if (in.shift == X64::ShiftOp::Sar && w != 64) {
				c.Get(kA), SignExtend(c, w), c.Set(kA);
			}
			if (by_cl) {
				e.LoadReg(1), c.I64(w == 64 ? 63 : 31), c.Op(O::I64And), c.Set(kB);
			} else {
				c.I64(cnt), c.Set(kB);
			}
			switch (in.shift) {
				case X64::ShiftOp::Shl: c.Get(kA), c.Get(kB), c.Op(O::I64Shl); break;
				case X64::ShiftOp::Shr: c.Get(kA), c.Get(kB), c.Op(O::I64ShrU); break;
				case X64::ShiftOp::Sar: c.Get(kA), c.Get(kB), c.Op(O::I64ShrS); break;
				case X64::ShiftOp::Rol:
				case X64::ShiftOp::Ror: {
					const bool left = in.shift == X64::ShiftOp::Rol;
					if (w == 64) {
						c.Get(kA), c.Get(kB), c.Op(left ? O::I64Rotl : O::I64Rotr);
					} else { // 32-bit
						c.Get(kA), c.Op(O::I32WrapI64), c.Get(kB), c.Op(O::I32WrapI64);
						c.Op(left ? O::I32Rotl : O::I32Rotr), c.Op(O::I64ExtendI32U);
					}
					break;
				}
			}
			c.Set(kR);
			e.MaskR(w);
			if (flags) {
				if (by_cl) { // a count of 0 leaves the flags alone
					c.Get(kB), c.Op(O::I64Eqz), c.Op(O::I32Eqz), c.Op(O::If), c.Byte(Wasm::kBlockVoid);
				}
				switch (in.shift) {
					case X64::ShiftOp::Shl: // CF = last bit shifted out, OF = msb(r) ^ CF
						c.Get(kA), c.I64(w), c.Get(kB), c.Op(O::I64Sub), c.Op(O::I64ShrU), c.Op(O::I32WrapI64);
						c.I32(1), c.Op(O::I32And), c.Set(kCf);
						e.Bit64(kR, w - 1u), c.Get(kCf), c.Op(O::I32Xor), c.Set(kOf);
						break;
					case X64::ShiftOp::Shr: // OF = msb(r) ^ (msb - 1)(r), as Blink computes it
					case X64::ShiftOp::Sar:
						c.Get(kA), c.Get(kB), c.I64(1), c.Op(O::I64Sub), c.Op(O::I64ShrU), c.Op(O::I32WrapI64);
						c.I32(1), c.Op(O::I32And), c.Set(kCf);
						if (in.shift == X64::ShiftOp::Shr) {
							e.Bit64(kR, w - 1u), e.Bit64(kR, w - 2u), c.Op(O::I32Xor), c.Set(kOf);
						} else {
							e.SetLocalI32Zero(kOf);
						}
						break;
					case X64::ShiftOp::Rol: // CF = lsb(r), OF = msb(r) ^ lsb(r)
						e.Bit64(kR, 0), c.Set(kCf);
						e.Bit64(kR, w - 1u), c.Get(kCf), c.Op(O::I32Xor), c.Set(kOf);
						break;
					case X64::ShiftOp::Ror: // CF = msb(r), OF = msb(r) ^ (msb - 1)(r)
						e.Bit64(kR, w - 1u), c.Set(kCf);
						c.Get(kCf), e.Bit64(kR, w - 2u), c.Op(O::I32Xor), c.Set(kOf);
						break;
				}
				if (in.shift == X64::ShiftOp::Rol || in.shift == X64::ShiftOp::Ror) {
					e.StoreCfOf();
				} else {
					e.SetLocalI32Zero(kAf);
					e.StoreFlags(w);
				}
				if (by_cl) {
					c.Op(O::End);
				}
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
			SignExtend(c, w);
			c.Set(kA);
			e.Value(in.src2, w);
			SignExtend(c, w);
			c.Set(kB);
			c.Get(kA), c.Get(kB), c.Op(Wasm::Op::I64Mul), c.Set(kV); // full product below 64 bits
			c.Get(kV), c.Set(kR);
			e.MaskR(w);
			if (flags) {
				// CF = OF = the signed product doesn't fit in the destination.
				if (w == 64) {
					e.MulHiS(kA, kB), c.Get(kR), c.I64(63), c.Op(Wasm::Op::I64ShrS);
					c.Op(Wasm::Op::I64Ne);
				} else {
					c.Get(kV), c.Get(kR), SignExtend(c, w), c.Op(Wasm::Op::I64Ne);
				}
				c.Tee(kCf), c.Set(kOf);
				e.StoreCfOf(); // the interpreter leaves the other flags (undefined on hardware)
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
			if (src_mem) {
				e.EffectiveAddress(in.src, next), e.Translate(8, false, at, idx);
			}
			e.Value(in.src, 64), c.Set(kV);
			PushValue(e, at, idx);
			break;

		case X64::Kind::Leave: // mov rsp, rbp; pop rbp
			e.LoadReg(5), c.Set(kEa);
			e.Translate(8, false, at, idx);
			e.LoadHost(64), c.Set(kV);
			c.Get(kEa), c.I64(8), c.Op(Wasm::Op::I64Add), c.Set(kEa);
			e.StoreReg(4, 64, kEa);
			e.StoreReg(5, 64, kV);
			break;

		case X64::Kind::Xchg:
			if (dst_mem) {
				e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
			}
			e.Value(in.dst, w), c.Set(kA);
			e.Value(in.src, w), c.Set(kB);
			if (dst_mem) {
				e.StoreHost(w, kB);
			} else {
				e.StoreReg(in.dst.reg, w, kB);
			}
			e.StoreReg(in.src.reg, w, kA);
			break;

		case X64::Kind::Xadd: // tmp = dst + src; src = dst; dst = tmp
			if (dst_mem) {
				e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
			}
			e.Value(in.dst, w), c.Set(kA);
			e.Value(in.src, w), c.Set(kB);
			c.Get(kA), c.Get(kB), c.Op(Wasm::Op::I64Add), c.Set(kR);
			e.MaskR(w);
			if (flags) {
				e.AddFlags(w, false);
				e.StoreFlags(w);
			}
			e.StoreReg(in.src.reg, w, kA);
			if (dst_mem) {
				e.StoreHost(w, kR);
			} else {
				e.StoreReg(in.dst.reg, w, kR);
			}
			break;

		case X64::Kind::Cmpxchg: {
			namespace O = Wasm::Op;
			if (dst_mem) {
				e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, true, at, idx);
			}
			X64::Operand acc;
			acc.type = X64::Operand::Type::Reg;
			acc.reg  = 0;
			e.Value(acc, w), c.Set(kA);
			e.Value(in.dst, w), c.Set(kB);
			if (flags) { // as cmp accumulator, dst
				c.Get(kA), c.Get(kB), c.Op(O::I64Sub), c.Set(kR);
				e.MaskR(w);
				e.SubFlags(w, false);
				e.StoreFlags(w);
			}
			c.Get(kA), c.Get(kB), c.Op(O::I64Eq), c.Op(O::If), c.Byte(Wasm::kBlockVoid);
			{
				e.Value(in.src, w), c.Set(kV);
				if (dst_mem) {
					e.StoreHost(w, kV);
				} else {
					e.StoreReg(in.dst.reg, w, kV);
				}
			}
			c.Op(O::Else);
			{
				e.StoreReg(0, w, kB);
			}
			c.Op(O::End);
			break;
		}

		case X64::Kind::Cmpxchg16b: {
			// One guest thread runs at a time, so this is atomic as it is.
			namespace O = Wasm::Op;
			e.EffectiveAddress(in.dst, next), e.Translate(16, true, at, idx);
			c.Get(kHost), c.Mem(O::I64Load, 0), c.Set(kA);
			c.Get(kHost), c.Mem(O::I64Load, 8), c.Set(kB);
			c.Get(kA), e.LoadReg(0), c.Op(O::I64Eq);
			c.Get(kB), e.LoadReg(2), c.Op(O::I64Eq), c.Op(O::I32And), c.Set(kT);
			c.Get(kT), c.Op(O::If), c.Byte(Wasm::kBlockVoid);
			{
				c.Get(kHost), e.LoadReg(3), c.Mem(O::I64Store, 0); // rbx
				c.Get(kHost), e.LoadReg(1), c.Mem(O::I64Store, 8); // rcx
			}
			c.Op(O::Else);
			{
				e.StoreReg(0, 64, kA);
				e.StoreReg(2, 64, kB);
			}
			c.Op(O::End);
			if (flags) {
				e.UpdateFlags(kZF, [&]() { c.Get(kT), c.I32(6), c.Op(O::I32Shl); });
			}
			break;
		}

		case X64::Kind::Widen: // cbw/cwde/cdqe
			e.LoadReg(0), SignExtend(c, static_cast<uint8_t>(w / 2u)), c.Set(kV);
			e.StoreReg(0, w, kV);
			break;

		case X64::Kind::SignSplit: // cwd/cdq/cqo
			e.LoadReg(0), SignExtend(c, w), c.I64(63), c.Op(Wasm::Op::I64ShrS), c.Set(kV);
			e.StoreReg(2, w, kV);
			break;

		case X64::Kind::MulDiv: EmitMulDiv(e, in, at, idx, flags); break;

		case X64::Kind::BitScan: EmitBitScan(e, in, at, idx, flags); break;

		case X64::Kind::Bswap: {
			namespace S = Wasm::Simd;
			e.LoadReg(in.dst.reg);
			// Reverse the bytes with a shuffle of the value splatted into a vector.
			if (w == 64) {
				c.Simd(S::I64x2Splat), c.Tee(kX), c.Get(kX);
				c.Shuffle({7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0});
				c.SimdLane(S::I64x2ExtractLane, 0);
			} else {
				c.Op(Wasm::Op::I32WrapI64), c.Simd(S::I32x4Splat), c.Tee(kX), c.Get(kX);
				c.Shuffle({3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0});
				c.SimdLane(S::I32x4ExtractLane, 0), c.Op(Wasm::Op::I64ExtendI32U);
			}
			c.Set(kV);
			e.StoreReg(in.dst.reg, w, kV);
			break;
		}

		case X64::Kind::BitTest: {
			namespace O = Wasm::Op;
			const bool modifies = in.bitop != X64::BitOp::Bt;
			if (dst_mem) {
				e.EffectiveAddress(in.dst, next), e.Translate(w / 8u, modifies, at, idx);
			}
			e.Value(in.dst, w), c.Set(kA);
			if (in.src.type == X64::Operand::Type::Imm) {
				c.I64(in.src.imm), c.Set(kB);
			} else {
				e.LoadReg(in.src.reg), c.I64(w - 1), c.Op(O::I64And), c.Set(kB);
			}
			if (flags) { // CF = the bit
				e.UpdateFlags(kCF, [&]() {
					c.Get(kA), c.Get(kB), c.Op(O::I64ShrU), c.Op(O::I32WrapI64), c.I32(1), c.Op(O::I32And);
				});
			}
			if (modifies) {
				c.Get(kA), c.I64(1), c.Get(kB), c.Op(O::I64Shl);
				switch (in.bitop) {
					case X64::BitOp::Bts: c.Op(O::I64Or); break;
					case X64::BitOp::Btr: c.I64(-1), c.Op(O::I64Xor), c.Op(O::I64And); break;
					default: c.Op(O::I64Xor); break;
				}
				c.Set(kR);
				if (dst_mem) {
					e.StoreHost(w, kR);
				} else {
					e.StoreReg(in.dst.reg, w, kR);
				}
			}
			break;
		}

		case X64::Kind::Pop:
			PopValue(e, at, idx);
			e.StoreReg(in.dst.reg, 64, kV);
			break;

		case X64::Kind::Sse: EmitSse(e, in, at, next, idx, flags); break;

		case X64::Kind::Bmi: EmitBmi(e, in, at, idx, flags); break;

		case X64::Kind::Interp: { // the interpreter runs it in place, then the region goes on
			const Layout& l = e.GetLayout();
			e.SpillAll();
			c.Get(kM), c.I64(static_cast<int64_t>(at)), c.Mem(Wasm::Op::I64Store, l.ip);
			c.Get(kM), c.Op(Wasm::Op::Call), c.U32(1), c.Op(Wasm::Op::Drop);
			e.ReloadAll();
			// It jumped, or didn't finish (a string instruction the interpreter interrupted):
			// back to the run loop, at the rip the interpreter left.
			c.Get(kM), c.Mem(Wasm::Op::I64Load, l.ip), c.I64(static_cast<int64_t>(next)), c.Op(Wasm::Op::I64Ne);
			c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
			e.CountExit(ExitKind::Interp);
			e.ReturnExecuted(idx + 1, false);
			c.Op(Wasm::Op::End);
			break;
		}

		default: c.Op(Wasm::Op::Unreachable); break;
	}
}

// The 64 KiB pieces of guest memory that translated code was made from (kyty_jit_code_in).
std::set<uint64_t> g_code_chunks;

struct Block {
	uint64_t               start = 0;
	std::vector<X64::Insn> insns;
	std::vector<uint64_t>  addrs;
	uint64_t               next = 0; // address after the last instruction
};

bool ReadInsn(uint64_t ip, X64::Insn* out) {
	uint8_t buf[16] = {};
	// Read as many of the next 15 bytes as are mapped: those on this page, then the next page's.
	uint32_t       n     = 0;
	const uint32_t first = std::min<uint32_t>(15, 4096 - static_cast<uint32_t>(ip & 4095));
	if (kyty_cpu_read(ip, buf, first) == 0) {
		n = first;
		if (n < 15 && kyty_cpu_read(ip + n, buf + n, 15 - n) == 0) {
			n = 15;
		}
	}
	if (n == 0) {
		return false;
	}
	X64::Insn in = X64::Decode(buf, ip);
	if (in.kind == X64::Kind::Unsupported || in.length > n) {
		// Not translated: translated code can still call the interpreter for it in place, unless
		// it stops the machine or enters the kernel.
		const uint32_t length = g_inline_interp ? kyty_cpu_interp_length(ip) : 0;
		if (length == 0 || length > n) {
			return false;
		}
		in        = X64::Insn{};
		in.kind   = X64::Kind::Interp;
		in.length = static_cast<uint8_t>(length);
	}
	*out = in;
	return true;
}

// Decodes a basic block at `start`: up to a control-flow instruction (included), an instruction
// the translator doesn't handle (excluded), the start of a block already decoded, or `max` instructions.
Block DecodeBlock(uint64_t start, const std::map<uint64_t, uint32_t>& known, uint32_t max) {
	Block    b;
	uint64_t ip = start;
	b.start     = start;
	while (b.insns.size() < max) {
		if (ip != start && known.count(ip) != 0) {
			break;
		}
		X64::Insn in;
		if (!ReadInsn(ip, &in)) {
			break;
		}
		b.insns.push_back(in);
		b.addrs.push_back(ip);
		ip += in.length;
		if (EndsBlock(in)) {
			break;
		}
	}
	b.next = ip;
	return b;
}

// The blocks of the function at `entry` if it is small and makes no calls: reachable through
// jumps alone, leaving only by ret, at most kInlineInsns instructions in kInlineBlocks blocks.
// Empty if it isn't such a function.
std::vector<uint64_t> SmallLeaf(uint64_t entry) {
	std::vector<uint64_t>        starts;
	std::map<uint64_t, uint32_t> seen;
	std::deque<uint64_t>         work{entry};
	uint32_t                     total = 0;
	while (!work.empty()) {
		const uint64_t a = work.front();
		work.pop_front();
		if (seen.count(a) != 0) {
			continue;
		}
		const Block b = DecodeBlock(a, seen, kInlineInsns);
		total += static_cast<uint32_t>(b.insns.size());
		if (b.insns.empty() || total > kInlineInsns || starts.size() >= kInlineBlocks) {
			return {};
		}
		seen[a] = static_cast<uint32_t>(starts.size());
		starts.push_back(a);
		const X64::Insn& last = b.insns.back();
		switch (EndsBlock(last) ? last.kind : X64::Kind::Nop) {
			case X64::Kind::Jcc: work.push_back(last.target), work.push_back(b.next); break;
			case X64::Kind::Jmp: work.push_back(last.target); break;
			case X64::Kind::Ret: break;
			case X64::Kind::Call:
			case X64::Kind::CallInd:
			case X64::Kind::JmpInd: return {};
			default: work.push_back(b.next); break;
		}
	}
	return starts;
}

} // namespace

extern "C" void kyty_jit_set_max_block(uint32_t n) {
	g_max_block_insns = n < 1 ? 1 : (n > kMaxBlockInsns ? kMaxBlockInsns : n);
}

extern "C" void kyty_jit_set_precise_flags(int on) {
	g_precise_flags = on != 0;
}

extern "C" void kyty_jit_set_register_cache(int on) {
	g_register_cache = on != 0;
}

extern "C" void kyty_jit_set_inline_interp(int on) {
	g_inline_interp = on != 0;
}

extern "C" double kyty_jit_code_bytes(void) {
	return static_cast<double>(g_code_bytes);
}

extern "C" void kyty_jit_set_indirect_dispatch(int on) {
	g_indirect_dispatch = on != 0;
}

extern "C" void kyty_jit_set_inline_calls(int on) {
	g_inline_calls = on != 0;
}

extern "C" void kyty_jit_set_exit_stats(int on) {
	g_exit_stats = on != 0;
}

extern "C" void kyty_jit_set_exclude(uint64_t start, uint64_t end) {
	g_exclude_start = start;
	g_exclude_end   = end;
}

extern "C" void kyty_jit_set_region_limits(uint32_t blocks, uint32_t insns) {
	g_max_region_blocks = blocks < 1 ? 1 : blocks;
	g_max_region_insns  = insns < 1 ? 1 : insns;
}

namespace {

// Translates the region at start_ip. With `replace` (a region translated before), that region's
// blocks are free to take, and the run loop enters the new region at the blocks it took.
int Compile(uint64_t start_ip, int32_t replace, int32_t* entry) {
	Layout l{};
	kyty_jit_layout(&l.regs, &l.ip, &l.flags, &l.tlb, &l.xmm, &l.ymmh, &l.fs_base, &l.mxcsr);
	l.exit_stats = g_exit_stats ? static_cast<uint32_t>(reinterpret_cast<uintptr_t>(kyty_jit_exit_stats())) : 0;
	l.pause      = kyty_jit_pause_address();
	l.ind_exit   = kyty_jit_ind_exit_address();

	// Find the region: blocks reachable from start_ip, breadth first. A test that limits blocks
	// to fewer instructions gets single blocks.
	const bool                   single = g_max_block_insns < kMaxBlockInsns;
	std::vector<Block>           blocks;
	std::map<uint64_t, uint32_t> found;
	std::deque<uint64_t>         work{start_ip};
	uint32_t                     total = 0;
	// Blocks this region copies although another region holds them: small functions it calls,
	// and where its indirect jumps and calls went.
	std::set<uint64_t> copied;
	// Code another region holds (not the one this translation takes over from).
	auto elsewhere = [&](uint64_t a) {
		const int32_t fn = kyty_jit_entry_fn(a);
		return fn != 0 && fn != replace;
	};
	auto copy_small = [&](uint64_t target) {
		if (g_inline_calls && found.count(target) == 0 && elsewhere(target)) {
			for (uint64_t s: SmallLeaf(target)) {
				copied.insert(s);
			}
		}
	};
	// The targets each indirect jump or call went to (most frequent first), by its address.
	std::map<uint64_t, std::vector<uint64_t>> indirect;
	auto add_indirect = [&](uint64_t site, bool call) {
		uint64_t       t[kMaxIndirectTargets];
		const uint32_t n = g_indirect_dispatch ? kyty_jit_indirect_targets(site, t, kMaxIndirectTargets) : 0;
		auto&          v = indirect[site];
		for (uint32_t i = 0; i < n; i++) {
			if (call) {
				copy_small(t[i]);
			} else if (elsewhere(t[i])) {
				copied.insert(t[i]); // a case of a switch: its first block
			}
			v.push_back(t[i]);
		}
		// Next, before the rest: they ran (more often than most of the region, likely).
		for (uint32_t i = n; i-- > 0;) {
			work.push_front(t[i]);
		}
	};
	while (!work.empty() && blocks.size() < g_max_region_blocks && total < g_max_region_insns) {
		const uint64_t a = work.front();
		work.pop_front();
		// Code another region already covers is left to it: branches there leave this region.
		// Small functions it calls are the exception: they are copied, so the call and the
		// return stay here.
		if (found.count(a) != 0 || (a != start_ip && elsewhere(a) && copied.count(a) == 0)) {
			continue;
		}
		if (a >= g_exclude_start && a < g_exclude_end) {
			continue;
		}
		Block b = DecodeBlock(a, found, std::min(g_max_block_insns, g_max_region_insns - total));
		if (b.insns.empty()) {
			continue;
		}
		total += static_cast<uint32_t>(b.insns.size());
		found[a]               = static_cast<uint32_t>(blocks.size());
		const X64::Insn& last  = b.insns.back();
		switch (last.kind) {
			case X64::Kind::Jcc: work.push_back(last.target), work.push_back(b.next); break;
			case X64::Kind::Jmp: work.push_back(last.target); break;
			case X64::Kind::Call:
				copy_small(last.target);
				work.push_back(last.target), work.push_back(b.next);
				break;
			case X64::Kind::CallInd: work.push_back(b.next), add_indirect(b.addrs.back(), true); break;
			case X64::Kind::JmpInd: add_indirect(b.addrs.back(), false); break;
			case X64::Kind::Ret: break;
			default: work.push_back(b.next); break;
		}
		blocks.push_back(std::move(b));
		if (single) {
			break;
		}
	}
	if (blocks.empty() || blocks[0].start != start_ip) {
		return 0;
	}

	// Lay the blocks out in address order, so a branch that isn't taken usually falls through to
	// the next block.
	std::vector<uint32_t> order(blocks.size());
	for (uint32_t i = 0; i < order.size(); i++) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return blocks[x].start < blocks[y].start; });
	std::map<uint64_t, uint32_t> pos;
	for (uint32_t k = 0; k < order.size(); k++) {
		pos[blocks[order[k]].start] = k;
	}
	// The return addresses each ret may go back to: those of the calls in the region whose
	// function reaches that ret (following jumps, and calls by their return), when the return
	// address is in the region too.
	std::map<uint64_t, uint32_t> by_start; // block start -> index in `blocks`
	for (uint32_t i = 0; i < blocks.size(); i++) {
		by_start[blocks[i].start] = i;
	}
	std::map<uint32_t, std::vector<uint64_t>> returns; // ret block index -> return addresses
	for (const Block& call: blocks) {
		const X64::Insn&      c = call.insns.back();
		std::vector<uint64_t> stack;
		if (c.kind == X64::Kind::Call) {
			stack.push_back(c.target);
		} else if (c.kind == X64::Kind::CallInd) {
			if (auto it = indirect.find(call.addrs.back()); it != indirect.end()) {
				stack = it->second;
			}
		}
		if (stack.empty() || pos.count(call.next) == 0) {
			continue;
		}
		std::set<uint32_t> seen;
		while (!stack.empty()) {
			const uint64_t a = stack.back();
			stack.pop_back();
			const auto it = by_start.find(a);
			if (it == by_start.end() || !seen.insert(it->second).second) {
				continue;
			}
			const Block&     b    = blocks[it->second];
			const X64::Insn& last = b.insns.back();
			switch (EndsBlock(last) ? last.kind : X64::Kind::Nop) {
				case X64::Kind::Jcc: stack.push_back(last.target), stack.push_back(b.next); break;
				case X64::Kind::Jmp: stack.push_back(last.target); break;
				case X64::Kind::Ret: {
					auto& r = returns[it->second];
					if (r.size() < kMaxReturnGuess && std::find(r.begin(), r.end(), call.next) == r.end()) {
						r.push_back(call.next);
					}
					break;
				}
				case X64::Kind::JmpInd: break;
				default: stack.push_back(b.next); break; // calls continue at their return address
			}
		}
	}

	// Flag liveness across the region's blocks: flags are live at the end of a block if a block it
	// may go to next reads them before writing them. Wherever it may leave the region (a return,
	// an indirect branch, code elsewhere), they are taken to be live.
	std::vector<bool> live_out(blocks.size(), true);
	if (!g_precise_flags) {
		std::vector<bool> live_in(blocks.size(), false);
		auto              live_at = [&](uint64_t a) {
            const auto it = by_start.find(a);
            return it == by_start.end() || live_in[it->second];
		};
		auto out_of = [&](const Block& b) {
			const X64::Insn& last = b.insns.back();
			switch (EndsBlock(last) ? last.kind : X64::Kind::Nop) {
				case X64::Kind::Jcc: return live_at(last.target) || live_at(b.next);
				case X64::Kind::Jmp:
				case X64::Kind::Call: return live_at(last.target);
				case X64::Kind::Ret:
				case X64::Kind::JmpInd:
				case X64::Kind::CallInd: return true;
				default: return live_at(b.next);
			}
		};
		for (bool changed = true; changed;) {
			changed = false;
			for (uint32_t k = static_cast<uint32_t>(order.size()); k-- > 0;) {
				const uint32_t i    = order[k];
				const Block&   b    = blocks[i];
				bool           live = out_of(b);
				live_out[i]         = live;
				for (uint32_t j = static_cast<uint32_t>(b.insns.size()); j-- > 0;) {
					live = FlagsLiveBefore(b.insns[j], live);
				}
				if (live && !live_in[i]) {
					live_in[i] = true;
					changed    = true;
				}
			}
		}
	}

	const auto count = static_cast<uint32_t>(order.size());
	// Emits the region. With the register cache, a region that calls the interpreter in place is
	// emitted twice: the first pass finds the registers the region uses, so the second only
	// spills and reloads those around each call.
	auto emit = [&](Emitter& e) {
	Wasm::Code& c = e.Code();
	e.BeginRegion();

	// loop { block { ... block { br_table } code 0 } code 1 ... } with code k after the end of the
	// k-th innermost block, so `br_table k` starts block k and code k falls through to code k + 1.
	// kPc (the second param) says which block to start at.
	c.Op(Wasm::Op::Loop), c.Byte(Wasm::kBlockVoid);
	for (uint32_t k = 0; k < count; k++) {
		c.Op(Wasm::Op::Block), c.Byte(Wasm::kBlockVoid);
	}
	c.Get(kPc), c.Op(Wasm::Op::BrTable), c.U32(count);
	for (uint32_t k = 0; k < count; k++) {
		c.U32(k);
	}
	c.U32(0);

	for (uint32_t k = 0; k < count; k++) {
		c.Op(Wasm::Op::End);
		const Block&   b = blocks[order[k]];
		const uint32_t n = static_cast<uint32_t>(b.insns.size());

		// Continues at `target`: the block for it if it's in the region (through the loop, depth
		// `depth` blocks deeper than the block's own code), otherwise back to the run loop. A
		// backward branch first checks the budget.
		auto go_to = [&](uint64_t target, uint32_t depth) {
			auto it = pos.find(target);
			if (it == pos.end()) {
				e.ExitTo(target, 0);
				return;
			}
			if (it->second <= k) {
				c.Get(kN), c.I32(static_cast<int32_t>(kRegionBudget * 2)), c.Op(Wasm::Op::I32GeU);
				c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
				e.ExitTo(target, 0, ExitKind::Budget);
				c.Op(Wasm::Op::End);
			}
			c.I32(static_cast<int32_t>(it->second)), c.Set(kPc);
			c.Op(Wasm::Op::Br), c.U32(count - 1 - k + depth);
		};
		auto complete_block = [&]() { // kN += n * 2
			c.Get(kN), c.I32(static_cast<int32_t>(n * 2)), c.Op(Wasm::Op::I32Add), c.Set(kN);
		};

		// Flag liveness, backwards from the end of the block.
		std::vector<bool> flags_needed(n, false);
		bool              live = live_out[order[k]];
		for (uint32_t i = n; i-- > 0;) {
			flags_needed[i] = live || g_precise_flags;
			live            = FlagsLiveBefore(b.insns[i], live);
		}

		const X64::Insn& last     = b.insns.back();
		const bool       transfer = EndsBlock(last);
		for (uint32_t i = 0; i < (transfer ? n - 1 : n); i++) {
			// Flags only the next instruction reads (a cmp before a jcc, say): it works its
			// condition out from this one's operands instead.
			const Fused fused = i + 1 < n && flags_needed[i] && !flags_needed[i + 1] && !g_precise_flags
			                        ? FusedKind(b.insns[i], b.insns[i + 1])
			                        : Fused::None;
			EmitBody(e, b.insns[i], b.addrs[i], i, flags_needed[i] && fused == Fused::None);
			if (fused != Fused::None) {
				e.Fuse(fused, b.insns[i].width);
			}
		}
		const uint64_t at = b.addrs[n - 1];
		switch (transfer ? last.kind : X64::Kind::Nop) {
			case X64::Kind::Jcc:
				complete_block();
				e.Condition(last.cond);
				c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
				go_to(last.target, 1);
				c.Op(Wasm::Op::End);
				if (pos.count(b.next) == 0 || pos[b.next] != k + 1) {
					go_to(b.next, 0);
				}
				break;
			case X64::Kind::Jmp:
				complete_block();
				go_to(last.target, 0);
				break;
			case X64::Kind::Call:
				c.I64(static_cast<int64_t>(b.next)), c.Set(kV);
				PushValue(e, at, n - 1);
				complete_block();
				go_to(last.target, 0);
				break;
			case X64::Kind::Ret:
				PopValue(e, at, n - 1);
				complete_block();
				for (uint64_t r: returns[order[k]]) {
					c.Get(kV), c.I64(static_cast<int64_t>(r)), c.Op(Wasm::Op::I64Eq);
					c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
					go_to(r, 1);
					c.Op(Wasm::Op::End);
				}
				e.CountExit(ExitKind::Ret);
				c.Get(kM), c.Get(kV), c.Mem(Wasm::Op::I64Store, l.ip);
				e.ReturnExecuted(0, false);
				break;
			case X64::Kind::JmpInd:
			case X64::Kind::CallInd:
				if (last.dst.type == X64::Operand::Type::Mem) {
					e.EffectiveAddress(last.dst, b.next), e.Translate(8, false, at, n - 1);
				}
				e.Value(last.dst, 64), c.Set(kS);
				if (last.kind == X64::Kind::CallInd) {
					c.I64(static_cast<int64_t>(b.next)), c.Set(kV);
					PushValue(e, at, n - 1);
				}
				complete_block();
				// Targets it went to before that are in the region: straight there.
				if (auto it = indirect.find(at); it != indirect.end()) {
					for (uint64_t t: it->second) {
						if (pos.count(t) != 0) {
							c.Get(kS), c.I64(static_cast<int64_t>(t)), c.Op(Wasm::Op::I64Eq);
							c.Op(Wasm::Op::If), c.Byte(Wasm::kBlockVoid);
							go_to(t, 1);
							c.Op(Wasm::Op::End);
						}
					}
				}
				// Elsewhere: the run loop notes where it went (kyty_jit_retranslate).
				c.I32(static_cast<int32_t>(l.ind_exit)), c.I64(static_cast<int64_t>(at));
				c.Mem(Wasm::Op::I64Store, 0);
				c.I32(static_cast<int32_t>(l.ind_exit));
				c.I64(last.kind == X64::Kind::CallInd ? static_cast<int64_t>(b.next) : 0);
				c.Mem(Wasm::Op::I64Store, 8);
				e.CountExit(last.kind == X64::Kind::CallInd ? ExitKind::CallInd : ExitKind::JmpInd);
				c.Get(kM), c.Get(kS), c.Mem(Wasm::Op::I64Store, l.ip);
				e.ReturnExecuted(0, false);
				break;
			default: // runs on into the next block, or stops before an instruction it can't translate
				complete_block();
				if (pos.count(b.next) == 0 || pos[b.next] != k + 1) {
					go_to(b.next, 0);
				}
				break;
		}
	}
	c.Op(Wasm::Op::End); // loop
	// The last block always leaves through a branch or a return.
	c.Op(Wasm::Op::Unreachable);
	};

	Emitter first(l, g_register_cache);
	emit(first);
	int fn;
	if (!first.Spilled()) {
		fn = Install(Wasm::BuildModule(kLocalTypes, first.EndRegion()));
	} else {
		Emitter second(l, g_register_cache);
		second.SetSpillSets(first);
		emit(second);
		fn = Install(Wasm::BuildModule(kLocalTypes, second.EndRegion()));
	}
	// Every block of the region can be entered from the run loop (after a return, an indirect
	// jump or a budget exit lands there), so its code is never translated again elsewhere.
	if (fn > 0) {
		for (const Block& b: blocks) {
			for (uint64_t c = b.start >> 16; b.next > b.start && c <= (b.next - 1) >> 16; c++) {
				g_code_chunks.insert(c);
			}
			if (replace != 0) {
				// The start, and the blocks taken over: the run loop enters them here now.
				if (const int32_t cur = kyty_jit_entry_fn(b.start); b.start == start_ip || cur == 0 || cur == replace) {
					kyty_jit_replace_entry(b.start, cur, fn, static_cast<int32_t>(pos[b.start]));
				}
			} else if (b.start != start_ip) {
				kyty_jit_add_entry(b.start, fn, static_cast<int32_t>(pos[b.start]));
			}
		}
	}
	*entry = static_cast<int32_t>(pos[start_ip]);
	return fn;
}

} // namespace

extern "C" int kyty_jit_compile(uint64_t start_ip, int32_t* entry) {
	const int fn = Compile(start_ip, 0, entry);
	if (fn <= 0) {
		// The run loop remembers that it couldn't translate here; new code mapped here later
		// should get another try.
		g_code_chunks.insert(start_ip >> 16);
	}
	return fn;
}

extern "C" int kyty_jit_code_in(uint64_t addr, uint64_t size) {
	if (size == 0 || g_code_chunks.empty()) {
		return 0;
	}
	const uint64_t last = addr + size - 1 < addr ? UINT64_MAX >> 16 : (addr + size - 1) >> 16;
	auto           it   = g_code_chunks.lower_bound(addr >> 16);
	return it != g_code_chunks.end() && *it <= last ? 1 : 0;
}

extern "C" void kyty_jit_forget_code(void) {
	g_code_chunks.clear();
}

extern "C" int32_t kyty_jit_retranslate(int32_t fn, uint64_t start) {
	int32_t entry = 0;
	return g_indirect_dispatch ? Compile(start, fn, &entry) : 0;
}
