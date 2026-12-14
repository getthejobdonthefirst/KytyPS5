// Small WebAssembly bytecode builder used by the x86-64 translator.

#ifndef KYTY_WEB_JIT_WASM_BUILDER_H_
#define KYTY_WEB_JIT_WASM_BUILDER_H_

#include <cstdint>
#include <vector>

namespace Jit::Wasm {

enum class Type : uint8_t { I32 = 0x7f, I64 = 0x7e };

namespace Op {
constexpr uint8_t Unreachable = 0x00;
constexpr uint8_t Block       = 0x02;
constexpr uint8_t If          = 0x04;
constexpr uint8_t Else        = 0x05;
constexpr uint8_t End         = 0x0b;
constexpr uint8_t Br          = 0x0c;
constexpr uint8_t BrIf        = 0x0d;
constexpr uint8_t Return      = 0x0f;
constexpr uint8_t Call        = 0x10;
constexpr uint8_t Drop        = 0x1a;
constexpr uint8_t Select      = 0x1b;
constexpr uint8_t LocalGet    = 0x20;
constexpr uint8_t LocalSet    = 0x21;
constexpr uint8_t LocalTee    = 0x22;
constexpr uint8_t I32Load     = 0x28;
constexpr uint8_t I64Load     = 0x29;
constexpr uint8_t I32Load8U   = 0x2d;
constexpr uint8_t I32Load16U  = 0x2f;
constexpr uint8_t I64Load8S   = 0x30;
constexpr uint8_t I64Load8U   = 0x31;
constexpr uint8_t I64Load16S  = 0x32;
constexpr uint8_t I64Load16U  = 0x33;
constexpr uint8_t I64Load32S  = 0x34;
constexpr uint8_t I64Load32U  = 0x35;
constexpr uint8_t I32Store    = 0x36;
constexpr uint8_t I64Store    = 0x37;
constexpr uint8_t I64Store8   = 0x3c;
constexpr uint8_t I64Store16  = 0x3d;
constexpr uint8_t I64Store32  = 0x3e;
constexpr uint8_t I32Const    = 0x41;
constexpr uint8_t I64Const    = 0x42;
constexpr uint8_t I32Eqz      = 0x45;
constexpr uint8_t I32Eq       = 0x46;
constexpr uint8_t I32Ne       = 0x47;
constexpr uint8_t I32LtU      = 0x49;
constexpr uint8_t I32GtU      = 0x4b;
constexpr uint8_t I32LeU      = 0x4d;
constexpr uint8_t I64Eqz      = 0x50;
constexpr uint8_t I64Eq       = 0x51;
constexpr uint8_t I64Ne       = 0x52;
constexpr uint8_t I64LtU      = 0x54;
constexpr uint8_t I32Add      = 0x6a;
constexpr uint8_t I32Sub      = 0x6b;
constexpr uint8_t I32And      = 0x71;
constexpr uint8_t I32Or       = 0x72;
constexpr uint8_t I32Xor      = 0x73;
constexpr uint8_t I32Shl      = 0x74;
constexpr uint8_t I32ShrU     = 0x76;
constexpr uint8_t I32Popcnt   = 0x69;
constexpr uint8_t I64Add      = 0x7c;
constexpr uint8_t I64Sub      = 0x7d;
constexpr uint8_t I64Mul      = 0x7e;
constexpr uint8_t I64And      = 0x83;
constexpr uint8_t I64Or       = 0x84;
constexpr uint8_t I64Xor      = 0x85;
constexpr uint8_t I64Shl      = 0x86;
constexpr uint8_t I64ShrS     = 0x87;
constexpr uint8_t I64ShrU     = 0x88;
constexpr uint8_t I32WrapI64  = 0xa7;
constexpr uint8_t I64ExtendI32S = 0xac;
constexpr uint8_t I64ExtendI32U = 0xad;
constexpr uint8_t I64Extend32S  = 0xc4;
} // namespace Op

constexpr uint8_t kBlockVoid = 0x40;

class Code {
public:
	void Byte(uint8_t b) { m_bytes.push_back(b); }
	void Op(uint8_t op) { Byte(op); }
	void U32(uint32_t v) {
		do {
			uint8_t b = v & 0x7f;
			v >>= 7;
			Byte(v != 0 ? (b | 0x80) : b);
		} while (v != 0);
	}
	void S64(int64_t v) {
		for (;;) {
			uint8_t b    = v & 0x7f;
			v          >>= 7;
			bool done    = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
			Byte(done ? b : (b | 0x80));
			if (done) {
				break;
			}
		}
	}
	void I32(int32_t v) { Op(Op::I32Const), S64(v); }
	void I64(int64_t v) { Op(Op::I64Const), S64(v); }
	void Get(uint32_t local) { Op(Op::LocalGet), U32(local); }
	void Set(uint32_t local) { Op(Op::LocalSet), U32(local); }
	void Tee(uint32_t local) { Op(Op::LocalTee), U32(local); }
	// Memory access with natural-ish alignment hint 0 (unaligned is allowed).
	void Mem(uint8_t op, uint32_t offset) { Op(op), U32(0), U32(offset); }

	[[nodiscard]] const std::vector<uint8_t>& Bytes() const { return m_bytes; }

private:
	std::vector<uint8_t> m_bytes;
};

// Builds a module that imports `env.memory` and `env.translate(i64 addr, i32 size, i32 write) ->
// i32` and exports one function `f(i32 machine) -> i32` with the given locals and body.
inline std::vector<uint8_t> BuildModule(const std::vector<Type>& locals, const Code& body) {
	Code m;
	auto section = [&m](uint8_t id, const Code& c) {
		m.Byte(id);
		m.U32(static_cast<uint32_t>(c.Bytes().size()));
		for (uint8_t b : c.Bytes()) {
			m.Byte(b);
		}
	};
	auto name = [](Code& c, const char* s) {
		uint32_t n = 0;
		while (s[n] != '\0') {
			n++;
		}
		c.U32(n);
		for (uint32_t i = 0; i < n; i++) {
			c.Byte(static_cast<uint8_t>(s[i]));
		}
	};

	for (uint8_t b : {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}) {
		m.Byte(b);
	}

	Code types; // 0: (i32) -> i32, 1: (i64, i32, i32) -> i32
	types.U32(2);
	types.Byte(0x60), types.U32(1), types.Byte(0x7f), types.U32(1), types.Byte(0x7f);
	types.Byte(0x60), types.U32(3), types.Byte(0x7e), types.Byte(0x7f), types.Byte(0x7f);
	types.U32(1), types.Byte(0x7f);
	section(1, types);

	Code imports;
	imports.U32(2);
	name(imports, "env"), name(imports, "memory"), imports.Byte(0x02), imports.Byte(0x00),
	    imports.U32(1);
	name(imports, "env"), name(imports, "translate"), imports.Byte(0x00), imports.U32(1);
	section(2, imports);

	Code funcs;
	funcs.U32(1), funcs.U32(0);
	section(3, funcs);

	Code exports;
	exports.U32(1);
	name(exports, "f"), exports.Byte(0x00), exports.U32(1);
	section(7, exports);

	Code fn;
	fn.U32(static_cast<uint32_t>(locals.size()));
	for (Type t : locals) {
		fn.U32(1), fn.Byte(static_cast<uint8_t>(t));
	}
	for (uint8_t b : body.Bytes()) {
		fn.Byte(b);
	}
	fn.Op(Op::End);

	Code code;
	code.U32(1);
	code.U32(static_cast<uint32_t>(fn.Bytes().size()));
	for (uint8_t b : fn.Bytes()) {
		code.Byte(b);
	}
	section(10, code);
	return m.Bytes();
}

} // namespace Jit::Wasm

#endif /* KYTY_WEB_JIT_WASM_BUILDER_H_ */
