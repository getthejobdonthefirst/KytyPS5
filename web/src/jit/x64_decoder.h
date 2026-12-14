// Decoder for the subset of x86-64 integer instructions the web translator handles. Anything it
// does not recognize is reported as unsupported and left to the Blink interpreter.

#ifndef KYTY_WEB_JIT_X64_DECODER_H_
#define KYTY_WEB_JIT_X64_DECODER_H_

#include <cstdint>

namespace Jit::X64 {

enum class Kind : uint8_t {
	Unsupported,
	Nop,
	Mov,     // dst = src (width), 32-bit writes zero-extend
	MovZx,   // dst = zero-extended src (src_width)
	MovSx,   // dst = sign-extended src (src_width)
	Lea,     // dst = effective address
	Alu,     // dst = dst <alu> src, sets flags; Cmp/Test only set flags
	Inc,
	Dec,
	Neg,
	Not,
	Shift,   // immediate count only
	Imul,    // dst = src * src2 (src2 may be the old dst)
	Cmov,
	Setcc,
	Push,
	Pop,
	Jcc,
	Jmp,
	Call,
	Ret,
};

enum class Alu : uint8_t { Add, Or, Adc, Sbb, And, Sub, Xor, Cmp, Test };
enum class ShiftOp : uint8_t { Shl, Shr, Sar };

struct Operand {
	enum class Type : uint8_t { None, Reg, Mem, Imm } type = Type::None;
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
};

// Decodes one instruction at guest address `ip` from `bytes` (at least 15 readable bytes).
Insn Decode(const uint8_t* bytes, uint64_t ip);

} // namespace Jit::X64

#endif /* KYTY_WEB_JIT_X64_DECODER_H_ */
