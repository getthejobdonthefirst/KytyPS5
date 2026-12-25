// Shared WebAssembly emission helpers for the x86-64 translator (translator.cpp, sse.cpp).

#ifndef KYTY_WEB_JIT_EMITTER_H_
#define KYTY_WEB_JIT_EMITTER_H_

#include "jit/wasm_builder.h"
#include "jit/x64_decoder.h"

#include <cstdint>
#include <vector>

namespace Jit {

// Locals. Params: 0 is the machine pointer, 1 the basic block to start at (then the block to run
// next, an index into the region).
enum : uint32_t {
	kM = 0,
	kPc,
	kA, kB, kR, kEa, kHost, kT, kCf, kOf, kAf, kV, kIdx, // integer
	kX, kY,                                              // v128
	kF, kG,                                              // f32
	kDa, kDb,                                            // f64
	kN,   // i32: twice the instructions completed in earlier basic blocks of this call
	kP, kQ, kS, // i64 scratch for wide products and divisions
	kZ,         // v128 scratch
	kW0, kW1, kW2, kW3, kW4, kW5, // v128 scratch for 256-bit and cross-lane AVX operations
	kG0,                          // i64 x 16: the guest's general registers while the region runs
	kFl = kG0 + 16,               // i32: the guest's flags while the region runs
	kRet,                         // i32: the value the region returns (see ReturnExecuted)
	kLocalCount
};

inline const std::vector<Wasm::Type> kLocalTypes = {
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I32,
    Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I32, Wasm::Type::I64,
    Wasm::Type::I32, Wasm::Type::V128, Wasm::Type::V128, Wasm::Type::F32, Wasm::Type::F32,
    Wasm::Type::F64, Wasm::Type::F64, Wasm::Type::I32, Wasm::Type::I64,
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::V128, Wasm::Type::V128, Wasm::Type::V128,
    Wasm::Type::V128, Wasm::Type::V128, Wasm::Type::V128, Wasm::Type::V128,
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64,
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64,
    Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64, Wasm::Type::I64,
    Wasm::Type::I64, Wasm::Type::I32, Wasm::Type::I32};
static_assert(kLocalCount == 48, "kLocalTypes lists the kLocalCount - 2 locals after the two params");

// Flag bits in Blink's representation.
constexpr uint32_t kCF = 1u << 0, kPF = 1u << 2, kAF = 1u << 4, kZF = 1u << 6, kSF = 1u << 7,
                   kOF = 1u << 11, kLazyParity = 0xff000000u;

struct Layout {
	uint32_t regs, ip, flags, tlb, xmm, ymmh, fs_base, mxcsr;
	// Address of the exit counters (see ExitKind), or 0 to not count exits.
	uint32_t exit_stats;
	// Address of the spin-wait flags: i32 yield (read), i32 hit (set when a pause ends a turn).
	uint32_t pause;
	// Where an indirect jump or call that leaves the region writes its own address (i64).
	uint32_t ind_exit;
};

// Why a region returned to the run loop, for kyty_jit_set_exit_stats.
enum class ExitKind : uint32_t {
	Direct,   // a branch, call or fall-through to code outside the region
	Budget,   // a backward branch after the region ran its budget of instructions
	Ret,      // a return the region didn't predict
	JmpInd,   // an indirect jump
	CallInd,  // an indirect call
	Stop,     // an instruction left to the interpreter (TLB miss, alignment, a hard case)
	Interp,   // an instruction the interpreter ran in place changed rip
	Pause,    // a pause, while several threads take turns
	Count
};

inline uint64_t Mask(uint8_t width) {
	return width == 64 ? ~0ull : ((1ull << width) - 1);
}

// Whether the instruction reads the flags.
inline bool ReadsFlags(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Jcc:
		case X64::Kind::Cmov:
		case X64::Kind::Setcc: return true;
		case X64::Kind::Alu: return in.alu == X64::Alu::Adc || in.alu == X64::Alu::Sbb;
		case X64::Kind::Interp: return true; // may read any flag
		default: return false;
	}
}

// Whether the instruction may leave some flags as they were (without reading them): a later
// instruction that reads those sees the ones from before it, so they are live before it when
// they are live after it.
inline bool KeepsFlags(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Inc: // keep CF
		case X64::Kind::Dec:
		case X64::Kind::BitScan:
		case X64::Kind::BitTest:
		case X64::Kind::Cmpxchg16b: return true; // sets ZF alone
		case X64::Kind::Shift: // a count of 0 changes no flags; rotates change only CF and OF
			return in.src.type == X64::Operand::Type::Reg || in.shift == X64::ShiftOp::Rol ||
			       in.shift == X64::ShiftOp::Ror;
		case X64::Kind::MulDiv: return in.mulop == X64::MulOp::Mul || in.mulop == X64::MulOp::Imul;
		case X64::Kind::Imul: return true;                // sets only CF and OF
		case X64::Kind::Bmi: return in.bmi == X64::kBzhi; // leaves AF and PF
		default: return false;
	}
}

inline bool WritesFlags(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Alu:
		case X64::Kind::Inc:
		case X64::Kind::Dec:
		case X64::Kind::Neg:
		case X64::Kind::Shift:
		case X64::Kind::Imul:
		case X64::Kind::Xadd:
		case X64::Kind::Cmpxchg:
		case X64::Kind::Cmpxchg16b:
		case X64::Kind::BitScan:
		case X64::Kind::BitTest: return true;
		case X64::Kind::MulDiv: return in.mulop == X64::MulOp::Mul || in.mulop == X64::MulOp::Imul;
		case X64::Kind::Sse: return in.sse == X64::SseOp::Comis || in.sse == X64::SseOp::Ptest;
		case X64::Kind::Bmi: return in.bmi <= X64::kBlsi; // andn, bextr, bzhi, blsr, blsmsk, blsi
		default: return false;
	}
}

// Whether flags are live before `in` (some later instruction may read them), given whether they
// are live after it.
inline bool FlagsLiveBefore(const X64::Insn& in, bool live_after) {
	if (ReadsFlags(in)) {
		return true;
	}
	if (WritesFlags(in) && !KeepsFlags(in)) {
		return false;
	}
	return live_after;
}

// How an instruction whose flags only the next instruction reads hands its condition over
// without computing flags (see Emitter::Fuse): from its operands in kA and kB and its result in kR.
enum class Fused : uint8_t {
	None,
	Sub,   // cmp, sub, dec: r = a - b
	Add,   // add, inc: r = a + b
	Logic, // test, and, or, xor: CF = OF = 0
};

// The way `writer` can hand its condition to `reader`, the next instruction, or Fused::None.
// The reader must work its condition out before anything that may leave the region, since the
// interpreter would then run it on flags that weren't computed.
inline Fused FusedKind(const X64::Insn& writer, const X64::Insn& reader) {
	switch (reader.kind) {
		case X64::Kind::Jcc: break;
		case X64::Kind::Setcc: // a byte register
		case X64::Kind::Cmov:  // from a register
			if ((reader.kind == X64::Kind::Setcc ? reader.dst : reader.src).type != X64::Operand::Type::Reg) {
				return Fused::None;
			}
			break;
		default: return Fused::None;
	}
	const uint8_t cond = reader.cond >> 1;
	switch (writer.kind) {
		case X64::Kind::Alu:
			switch (writer.alu) {
				case X64::Alu::Cmp:
				case X64::Alu::Sub: return Fused::Sub;
				case X64::Alu::Add: return Fused::Add;
				case X64::Alu::And:
				case X64::Alu::Or:
				case X64::Alu::Xor:
				case X64::Alu::Test: return Fused::Logic;
				default: return Fused::None;
			}
		case X64::Kind::Inc: // CF is the one from before: not for b, be, a, ae
		case X64::Kind::Dec:
			if (cond == 1 || cond == 3) {
				return Fused::None;
			}
			return writer.kind == X64::Kind::Inc ? Fused::Add : Fused::Sub;
		default: return Fused::None;
	}
}

inline bool EndsBlock(const X64::Insn& in) {
	switch (in.kind) {
		case X64::Kind::Jcc:
		case X64::Kind::Jmp:
		case X64::Kind::Call:
		case X64::Kind::Ret:
		case X64::Kind::JmpInd:
		case X64::Kind::CallInd: return true;
		default: return false;
	}
}

// Code for a region is emitted inside one outer block: every way out of the region stores its
// return value in kRet and branches to the end of that block, where the epilogue writes the cached
// registers back. With the register cache on, the guest's general registers and flags live in
// locals while the region runs (so the WebAssembly compiler can keep them in host registers):
// the prologue loads the ones the region uses and the epilogue stores the ones it changed.
class Emitter {
public:
	Emitter(const Layout& l, bool cache): m_l(l), m_cache(cache) {}

	Wasm::Code& Code() { return m_c; }

	void LoadReg(uint8_t reg) {
		if (m_cache) {
			m_read |= 1u << reg;
			m_c.Get(kG0 + reg);
			return;
		}
		m_c.Get(kM);
		m_c.Mem(Wasm::Op::I64Load, m_l.regs + reg * 8u);
	}

	// Stores local `v` into a register with x86-64 width semantics.
	void StoreReg(uint8_t reg, uint8_t width, uint32_t v) {
		if (!m_cache) {
			m_c.Get(kM);
		}
		if (width == 64) {
			m_c.Get(v);
		} else if (width == 32) {
			m_c.Get(v), m_c.I64(0xffffffff), m_c.Op(Wasm::Op::I64And);
		} else { // 8 or 16: merge into the low bits
			LoadReg(reg), m_c.I64(static_cast<int64_t>(~Mask(width))), m_c.Op(Wasm::Op::I64And);
			m_c.Get(v), m_c.I64(static_cast<int64_t>(Mask(width))), m_c.Op(Wasm::Op::I64And);
			m_c.Op(Wasm::Op::I64Or);
		}
		if (m_cache) {
			m_written |= 1u << reg;
			m_c.Set(kG0 + reg);
			return;
		}
		m_c.Mem(Wasm::Op::I64Store, m_l.regs + reg * 8u);
	}

	// Pushes the guest flags (an i32 in Blink's layout).
	void LoadFlags() {
		if (m_cache) {
			m_flags = true;
			m_c.Get(kFl);
			return;
		}
		m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags);
	}

	// Writing the flags: FlagsStoreBegin(), push the new i32 value, FlagsStoreEnd().
	void FlagsStoreBegin() {
		if (!m_cache) {
			m_c.Get(kM);
		}
	}
	void FlagsStoreEnd() {
		if (m_cache) {
			m_flags = true;
			m_c.Set(kFl);
			return;
		}
		m_c.Mem(Wasm::Op::I32Store, m_l.flags);
	}

	// Around a call into C code that reads or writes the guest's registers and flags: SpillAll()
	// stores the cached registers the region changes, ReloadAll() loads the ones it uses again.
	// Those sets are only known once the whole region is emitted, so a region that spills is
	// emitted twice (see SetSpillSets); the first pass's code is thrown away.
	void SpillAll() {
		if (!m_cache) {
			return;
		}
		m_spilled = true;
		for (uint8_t r = 0; r < 16; r++) {
			if ((m_spill_written & (1u << r)) != 0) {
				m_c.Get(kM), m_c.Get(kG0 + r), m_c.Mem(Wasm::Op::I64Store, m_l.regs + r * 8u);
			}
		}
		if (m_spill_flags) {
			m_c.Get(kM), m_c.Get(kFl), m_c.Mem(Wasm::Op::I32Store, m_l.flags);
		}
	}
	void ReloadAll() {
		if (!m_cache) {
			return;
		}
		for (uint8_t r = 0; r < 16; r++) {
			if ((m_spill_used & (1u << r)) != 0) {
				m_c.Get(kM), m_c.Mem(Wasm::Op::I64Load, m_l.regs + r * 8u), m_c.Set(kG0 + r);
			}
		}
		if (m_spill_flags) {
			m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.flags), m_c.Set(kFl);
		}
	}
	// Whether the code called SpillAll (with the register cache on).
	[[nodiscard]] bool Spilled() const { return m_spilled; }
	// Takes the register sets of a first pass over the same region.
	void SetSpillSets(const Emitter& first) {
		m_spill_written = first.m_written;
		m_spill_used    = first.m_read | first.m_written;
		m_spill_flags   = first.m_flags;
	}

	// Opens the region's outer block. Call before emitting any instruction.
	void BeginRegion() {
		m_c.Op(Wasm::Op::Block), m_c.Byte(Wasm::kBlockVoid);
		m_exit_depth = m_c.Depth();
	}

	// Closes the outer block and returns the whole function body: prologue, code, epilogue.
	Wasm::Code EndRegion() {
		m_c.Op(Wasm::Op::End);
		Wasm::Code f;
		const uint32_t used = m_read | m_written;
		for (uint8_t r = 0; r < 16; r++) {
			if ((used & (1u << r)) != 0) {
				f.Get(kM), f.Mem(Wasm::Op::I64Load, m_l.regs + r * 8u), f.Set(kG0 + r);
			}
		}
		if (m_flags) {
			f.Get(kM), f.Mem(Wasm::Op::I32Load, m_l.flags), f.Set(kFl);
		}
		f.Append(m_c);
		for (uint8_t r = 0; r < 16; r++) {
			if ((m_written & (1u << r)) != 0) {
				f.Get(kM), f.Get(kG0 + r), f.Mem(Wasm::Op::I64Store, m_l.regs + r * 8u);
			}
		}
		if (m_flags) {
			f.Get(kM), f.Get(kFl), f.Mem(Wasm::Op::I32Store, m_l.flags);
		}
		f.Get(kRet);
		return f;
	}

	// Returns to the run loop, reporting the instructions completed: those of earlier basic blocks
	// (kN) and `executed` more. `stopped` asks the run loop to interpret the instruction at rip.
	void ReturnExecuted(uint32_t executed, bool stopped) {
		m_c.Get(kN), m_c.I32(static_cast<int32_t>(executed * 2 + (stopped ? 1 : 0)));
		m_c.Op(Wasm::Op::I32Add), m_c.Set(kRet);
		m_c.Op(Wasm::Op::Br), m_c.U32(static_cast<uint32_t>(m_c.Depth() - m_exit_depth));
	}

	void ExitTo(uint64_t ip, uint32_t executed, ExitKind kind = ExitKind::Direct) {
		CountExit(kind);
		m_c.Get(kM), m_c.I64(static_cast<int64_t>(ip)), m_c.Mem(Wasm::Op::I64Store, m_l.ip);
		ReturnExecuted(executed, false);
	}

	// Counts an exit of the given kind, when exit statistics are on.
	void CountExit(ExitKind kind) {
		if (m_l.exit_stats == 0) {
			return;
		}
		const auto at = static_cast<int32_t>(m_l.exit_stats + static_cast<uint32_t>(kind) * 8u);
		m_c.I32(at), m_c.I32(at), m_c.Mem(Wasm::Op::I64Load, 0);
		m_c.I64(1), m_c.Op(Wasm::Op::I64Add), m_c.Mem(Wasm::Op::I64Store, 0);
	}

	// Leaves the block before the instruction at `insn_ip` (its `index` in the basic block), for
	// the interpreter to run it.
	void StopAt(uint64_t insn_ip, uint32_t index) {
		CountExit(ExitKind::Stop);
		m_c.Get(kM), m_c.I64(static_cast<int64_t>(insn_ip)), m_c.Mem(Wasm::Op::I64Store, m_l.ip);
		ReturnExecuted(index, true);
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
		if (o.seg == 4) { // fs: the thread pointer
			m_c.Get(kM), m_c.Mem(Wasm::Op::I64Load, m_l.fs_base), m_c.Op(Wasm::Op::I64Add);
		}
		m_c.Set(kEa);
	}

	// Leaves the block at this instruction (for the interpreter to run it) when kEa isn't 16-byte
	// aligned, so aligned SSE accesses fault exactly as on hardware.
	void RequireAligned16(uint64_t insn_ip, uint32_t index) {
		m_c.Get(kEa), m_c.Op(Wasm::Op::I32WrapI64), m_c.I32(15), m_c.Op(Wasm::Op::I32And);
		m_c.Op(Wasm::Op::If), m_c.Byte(Wasm::kBlockVoid);
		StopAt(insn_ip, index);
		m_c.Op(Wasm::Op::End);
	}

	void PushMxcsr() { m_c.Get(kM), m_c.Mem(Wasm::Op::I32Load, m_l.mxcsr); }

	void LoadXmm(uint8_t reg) {
		m_c.Get(kM);
		m_c.SimdMem(Wasm::Simd::V128Load, m_l.xmm + reg * 16u);
	}

	void StoreXmm(uint8_t reg, uint32_t v) {
		m_c.Get(kM), m_c.Get(v);
		m_c.SimdMem(Wasm::Simd::V128Store, m_l.xmm + reg * 16u);
	}

	// Half 0 of a ymm register is its xmm register; Blink keeps half 1 in a separate array.
	[[nodiscard]] uint32_t VecOffset(uint8_t reg, int half) const {
		return (half == 0 ? m_l.xmm : m_l.ymmh) + reg * 16u;
	}

	void LoadVec(uint8_t reg, int half) {
		m_c.Get(kM);
		m_c.SimdMem(Wasm::Simd::V128Load, VecOffset(reg, half));
	}

	void StoreVec(uint8_t reg, int half, uint32_t v) {
		m_c.Get(kM), m_c.Get(v);
		m_c.SimdMem(Wasm::Simd::V128Store, VecOffset(reg, half));
	}

	// Clears the upper half of a ymm register (what VEX.128 instructions do to their destination).
	void ZeroUpper(uint8_t reg) {
		m_c.Get(kM), m_c.V128Zero();
		m_c.SimdMem(Wasm::Simd::V128Store, VecOffset(reg, 1));
	}

	[[nodiscard]] const Layout& GetLayout() const { return m_l; }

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
			StopAt(insn_ip, index);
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

	// The flag-setting instruction just emitted left its operands and result in kA, kB and kR
	// (`width` bits, zero-extended) instead of computing flags: the next Condition() works its
	// condition out from them.
	void Fuse(Fused kind, uint8_t width) {
		m_fused       = kind;
		m_fused_width = width;
	}

	// Pushes the i32 value of condition code `cond` evaluated on the current flags.
	void Condition(uint8_t cond) {
		if (m_fused != Fused::None) {
			FusedCondition(cond);
			m_fused = Fused::None;
			return;
		}
		auto bit = [this](uint32_t n) {
			LoadFlags();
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
				LoadFlags();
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

	// Condition `cond` from a fused instruction's kA, kB and kR (see Fuse).
	void FusedCondition(uint8_t cond) {
		namespace O     = Wasm::Op;
		const uint8_t w = m_fused_width;
		auto sext       = [&](uint32_t local) { // the local, sign-extended from w bits
            m_c.Get(local);
            switch (w) {
                case 8: m_c.Op(O::I64Extend8S); break;
                case 16: m_c.Op(O::I64Extend16S); break;
                case 32: m_c.Op(O::I64Extend32S); break;
                default: break;
            }
		};
		auto overflow = [&]() { // OF: sub (a ^ b) & (a ^ r), add (a ^ r) & (b ^ r), at the sign bit
			if (m_fused == Fused::Logic) {
				m_c.I32(0);
				return;
			}
			m_c.Get(kA), m_c.Get(m_fused == Fused::Sub ? kB : kR), m_c.Op(O::I64Xor);
			m_c.Get(m_fused == Fused::Sub ? kA : kB), m_c.Get(kR), m_c.Op(O::I64Xor), m_c.Op(O::I64And);
			m_c.I64(w - 1u), m_c.Op(O::I64ShrU), m_c.Op(O::I32WrapI64), m_c.I32(1), m_c.Op(O::I32And);
		};
		auto carry = [&]() { // CF: sub a < b, add r < a (unsigned)
			if (m_fused == Fused::Logic) {
				m_c.I32(0);
			} else if (m_fused == Fused::Sub) {
				m_c.Get(kA), m_c.Get(kB), m_c.Op(O::I64LtU);
			} else {
				m_c.Get(kR), m_c.Get(kA), m_c.Op(O::I64LtU);
			}
		};
		auto zero = [&]() { m_c.Get(kR), m_c.Op(O::I64Eqz); };
		auto sign = [&]() { Bit64(kR, w - 1u); };
		switch (cond >> 1) {
			case 0: overflow(); break; // O
			case 1: carry(); break;    // B
			case 2: zero(); break;     // Z
			case 3:                    // BE
				if (m_fused == Fused::Sub) {
					m_c.Get(kA), m_c.Get(kB), m_c.Op(O::I64LeU);
				} else {
					carry(), zero(), m_c.Op(O::I32Or);
				}
				break;
			case 4: sign(); break; // S
			case 5:                // P: even number of bits set in the low byte
				m_c.Get(kR), m_c.Op(O::I32WrapI64), m_c.I32(255), m_c.Op(O::I32And), m_c.Op(O::I32Popcnt);
				m_c.I32(1), m_c.Op(O::I32And), m_c.Op(O::I32Eqz);
				break;
			case 6: // L: SF != OF
				if (m_fused == Fused::Sub) {
					sext(kA), sext(kB), m_c.Op(O::I64LtS);
				} else if (m_fused == Fused::Logic) {
					sign();
				} else {
					sign(), overflow(), m_c.Op(O::I32Xor);
				}
				break;
			case 7: // LE: ZF or SF != OF
				if (m_fused == Fused::Sub) {
					sext(kA), sext(kB), m_c.Op(O::I64LeS);
				} else if (m_fused == Fused::Logic) {
					sext(kR), m_c.I64(0), m_c.Op(O::I64LeS);
				} else {
					zero(), sign(), overflow(), m_c.Op(O::I32Xor), m_c.Op(O::I32Or);
				}
				break;
		}
		if ((cond & 1) != 0) {
			m_c.Op(O::I32Eqz);
		}
	}

	// i32 of (local >> shift) & 1 for an i64 local.
	void Bit64(uint32_t local, uint32_t shift) {
		m_c.Get(local), m_c.I64(shift), m_c.Op(Wasm::Op::I64ShrU), m_c.Op(Wasm::Op::I32WrapI64);
		m_c.I32(1), m_c.Op(Wasm::Op::I32And);
	}

	// Writes flags from kR (result, already masked to `width`) and kCf/kOf/kAf. PF is the parity
	// of the lazy byte; like Blink, this leaves bit 2 as popf or sahf last set it.
	void StoreFlags(uint8_t width) {
		FlagsStoreBegin();
		LoadFlags();
		m_c.I32(static_cast<int32_t>(~(kCF | kAF | kZF | kSF | kOF | kLazyParity)));
		m_c.Op(Wasm::Op::I32And);
		m_c.Get(kCf), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kAf), m_c.I32(4), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kR), m_c.Op(Wasm::Op::I64Eqz), m_c.I32(6), m_c.Op(Wasm::Op::I32Shl);
		m_c.Op(Wasm::Op::I32Or);
		Bit64(kR, width - 1u), m_c.I32(7), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kOf), m_c.I32(11), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		m_c.Get(kR), m_c.Op(Wasm::Op::I32WrapI64), m_c.I32(24), m_c.Op(Wasm::Op::I32Shl);
		m_c.Op(Wasm::Op::I32Or);
		FlagsStoreEnd();
	}

	void SetLocalI32Zero(uint32_t l) { m_c.I32(0), m_c.Set(l); }

	// flags = (flags & ~clear) | the i32 that `value` pushes.
	template <typename F>
	void UpdateFlags(uint32_t clear, F value) {
		FlagsStoreBegin();
		LoadFlags();
		m_c.I32(static_cast<int32_t>(~clear)), m_c.Op(Wasm::Op::I32And);
		value();
		m_c.Op(Wasm::Op::I32Or);
		FlagsStoreEnd();
	}

	// Sets CF from kCf and OF from kOf, leaving the other flags (rotates, multiplies).
	void StoreCfOf() {
		UpdateFlags(kCF | kOF, [&]() {
			m_c.Get(kCf), m_c.Get(kOf), m_c.I32(11), m_c.Op(Wasm::Op::I32Shl), m_c.Op(Wasm::Op::I32Or);
		});
	}

	void OldCarry() {
		LoadFlags(), m_c.I32(1), m_c.Op(Wasm::Op::I32And);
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

	// Pushes the high 64 bits of the unsigned 128-bit product of i64 locals a and b (uses kP, kQ).
	void MulHiU(uint32_t a, uint32_t b) {
		namespace O = Wasm::Op;
		const int64_t lo = 0xffffffff;
		m_c.Get(a), m_c.I64(lo), m_c.Op(O::I64And), m_c.Get(b), m_c.I64(lo), m_c.Op(O::I64And);
		m_c.Op(O::I64Mul), m_c.I64(32), m_c.Op(O::I64ShrU), m_c.Set(kP);
		m_c.Get(a), m_c.I64(32), m_c.Op(O::I64ShrU), m_c.Get(b), m_c.I64(lo), m_c.Op(O::I64And);
		m_c.Op(O::I64Mul), m_c.Get(kP), m_c.Op(O::I64Add), m_c.Set(kQ);
		m_c.Get(a), m_c.I64(lo), m_c.Op(O::I64And), m_c.Get(b), m_c.I64(32), m_c.Op(O::I64ShrU);
		m_c.Op(O::I64Mul), m_c.Get(kQ), m_c.I64(lo), m_c.Op(O::I64And), m_c.Op(O::I64Add), m_c.Set(kP);
		m_c.Get(a), m_c.I64(32), m_c.Op(O::I64ShrU), m_c.Get(b), m_c.I64(32), m_c.Op(O::I64ShrU);
		m_c.Op(O::I64Mul);
		m_c.Get(kQ), m_c.I64(32), m_c.Op(O::I64ShrU), m_c.Op(O::I64Add);
		m_c.Get(kP), m_c.I64(32), m_c.Op(O::I64ShrU), m_c.Op(O::I64Add);
	}

	// Pushes the high 64 bits of the signed 128-bit product of i64 locals a and b.
	void MulHiS(uint32_t a, uint32_t b) {
		namespace O = Wasm::Op;
		MulHiU(a, b);
		m_c.Get(a), m_c.I64(63), m_c.Op(O::I64ShrS), m_c.Get(b), m_c.Op(O::I64And), m_c.Op(O::I64Sub);
		m_c.Get(b), m_c.I64(63), m_c.Op(O::I64ShrS), m_c.Get(a), m_c.Op(O::I64And), m_c.Op(O::I64Sub);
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
	bool          m_cache;
	uint32_t      m_read    = 0; // registers the region reads (cache on)
	uint32_t      m_written = 0; // registers the region writes (cache on)
	bool          m_flags   = false;
	int           m_exit_depth = 0;
	bool          m_spilled = false;
	uint32_t      m_spill_written = 0, m_spill_used = 0;
	bool          m_spill_flags = false;
	Fused         m_fused       = Fused::None;
	uint8_t       m_fused_width = 64;
};

} // namespace Jit

#endif /* KYTY_WEB_JIT_EMITTER_H_ */
