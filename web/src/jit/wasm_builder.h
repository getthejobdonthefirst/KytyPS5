// Small WebAssembly bytecode builder used by the x86-64 translator.

#ifndef KYTY_WEB_JIT_WASM_BUILDER_H_
#define KYTY_WEB_JIT_WASM_BUILDER_H_

#include <cstdint>
#include <vector>

namespace Jit::Wasm {

enum class Type : uint8_t { I32 = 0x7f, I64 = 0x7e, F32 = 0x7d, F64 = 0x7c, V128 = 0x7b };

namespace Op {
constexpr uint8_t Unreachable = 0x00;
constexpr uint8_t Block       = 0x02;
constexpr uint8_t Loop        = 0x03;
constexpr uint8_t BrTable     = 0x0e;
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
constexpr uint8_t I32Mul        = 0x6c;
constexpr uint8_t I64ExtendI32SOp = 0xac;
constexpr uint8_t I32LtS = 0x48, I32GtS = 0x4a, I32LeS = 0x4c, I32GeS = 0x4e, I32GeU = 0x4f;
constexpr uint8_t I64LtS = 0x53, I64GtS = 0x55, I64GtU = 0x56, I64LeS = 0x57, I64LeU = 0x58,
                  I64GeS = 0x59, I64GeU = 0x5a;
constexpr uint8_t I32Clz = 0x67, I32Ctz = 0x68, I32ShrS = 0x75, I32Rotl = 0x77, I32Rotr = 0x78;
constexpr uint8_t I64Clz = 0x79, I64Ctz = 0x7a, I64Popcnt = 0x7b, I64DivS = 0x7f, I64DivU = 0x80,
                  I64RemS = 0x81, I64RemU = 0x82, I64Rotl = 0x89, I64Rotr = 0x8a;
constexpr uint8_t I32Load8S = 0x2c, I32Load16S = 0x2e, I32Store16 = 0x3b;
constexpr uint8_t I64Extend8S = 0xc2, I64Extend16S = 0xc3;
constexpr uint8_t F32Load       = 0x2a;
constexpr uint8_t F64Load       = 0x2b;
constexpr uint8_t F32Store      = 0x38;
constexpr uint8_t F64Store      = 0x39;
constexpr uint8_t F32Const      = 0x43;
constexpr uint8_t F64Const      = 0x44;
constexpr uint8_t F32Eq = 0x5b, F32Ne = 0x5c, F32Lt = 0x5d, F32Gt = 0x5e, F32Le = 0x5f, F32Ge = 0x60;
constexpr uint8_t F64Eq = 0x61, F64Ne = 0x62, F64Lt = 0x63, F64Gt = 0x64, F64Le = 0x65, F64Ge = 0x66;
constexpr uint8_t F32Abs = 0x8b, F32Neg = 0x8c, F32Ceil = 0x8d, F32Floor = 0x8e, F32Trunc = 0x8f;
constexpr uint8_t F64Abs = 0x99, F64Neg = 0x9a, F64Ceil = 0x9b, F64Floor = 0x9c, F64Trunc = 0x9d;
constexpr uint8_t F32Nearest = 0x90, F32Sqrt = 0x91, F32Add = 0x92, F32Sub = 0x93, F32Mul = 0x94,
                  F32Div = 0x95;
constexpr uint8_t F64Nearest = 0x9e, F64Sqrt = 0x9f, F64Add = 0xa0, F64Sub = 0xa1, F64Mul = 0xa2,
                  F64Div = 0xa3;
constexpr uint8_t F32ConvertI32S = 0xb2, F32ConvertI64S = 0xb4, F32DemoteF64 = 0xb6;
constexpr uint8_t F64ConvertI32S = 0xb7, F64ConvertI64S = 0xb9, F64PromoteF32 = 0xbb;
constexpr uint8_t I32ReinterpretF32 = 0xbc, I64ReinterpretF64 = 0xbd;
constexpr uint8_t I64Load32SOp = 0x34;
constexpr uint8_t I32Store8    = 0x3a;
constexpr uint8_t I64Store32Op = 0x3e;
} // namespace Op

// 0xfc-prefixed saturating truncations.
namespace Fc {
constexpr uint32_t I32TruncSatF32S = 0, I32TruncSatF64S = 2, I64TruncSatF32S = 4, I64TruncSatF64S = 6;
} // namespace Fc

// 0xfd-prefixed SIMD opcodes (checked against binaryen's assembler).
namespace Simd {
constexpr uint32_t V128Load = 0x00, V128Store = 0x0b, V128Const = 0x0c, I8x16Shuffle = 0x0d;
constexpr uint32_t I32x4Splat = 0x11, I64x2Splat = 0x12, F32x4Splat = 0x13;
constexpr uint32_t I32x4ExtractLane = 0x1b, I32x4ReplaceLane = 0x1c, I64x2ExtractLane = 0x1d,
                   I64x2ReplaceLane = 0x1e, F32x4ExtractLane = 0x1f, F32x4ReplaceLane = 0x20,
                   F64x2ExtractLane = 0x21, F64x2ReplaceLane = 0x22;
constexpr uint32_t I32x4Eq = 0x37, I32x4GtS = 0x3b;
constexpr uint32_t F32x4Eq = 0x41, F32x4Ne = 0x42, F32x4Lt = 0x43, F32x4Le = 0x45;
constexpr uint32_t F64x2Eq = 0x47, F64x2Ne = 0x48, F64x2Lt = 0x49, F64x2Le = 0x4b;
constexpr uint32_t V128Not = 0x4d, V128And = 0x4e, V128AndNot = 0x4f, V128Or = 0x50, V128Xor = 0x51,
                   V128Bitselect = 0x52;
constexpr uint32_t F32x4Nearest = 0x6a, F64x2Nearest = 0x94;
constexpr uint32_t I32x4Shl = 0xab, I32x4ShrS = 0xac, I32x4ShrU = 0xad, I32x4Add = 0xae,
                   I32x4Sub = 0xb1;
constexpr uint32_t I64x2Shl = 0xcb, I64x2ShrU = 0xcd, I64x2Add = 0xce, I64x2Sub = 0xd1;
constexpr uint32_t F32x4Sqrt = 0xe3, F32x4Add = 0xe4, F32x4Sub = 0xe5, F32x4Mul = 0xe6,
                   F32x4Div = 0xe7, F32x4Pmin = 0xea, F32x4Pmax = 0xeb;
constexpr uint32_t F64x2Sqrt = 0xef, F64x2Add = 0xf0, F64x2Sub = 0xf1, F64x2Mul = 0xf2,
                   F64x2Div = 0xf3, F64x2Pmin = 0xf6, F64x2Pmax = 0xf7;
constexpr uint32_t I32x4TruncSatF32x4S = 0xf8, F32x4ConvertI32x4S = 0xfa;
// Everything else the AVX translation uses.
constexpr uint32_t I8x16Swizzle = 0x0e, I8x16Splat = 0x0f, I16x8Splat = 0x10, F64x2Splat = 0x14;
constexpr uint32_t I8x16ExtractLaneU = 0x16, I8x16ReplaceLane = 0x17, I16x8ExtractLaneU = 0x19,
                   I16x8ReplaceLane = 0x1a;
constexpr uint32_t I8x16Eq = 0x23, I8x16GtS = 0x27, I16x8Eq = 0x2d, I16x8GtS = 0x31;
constexpr uint32_t F32x4Gt = 0x44, F32x4Ge = 0x46, F64x2Gt = 0x4a, F64x2Ge = 0x4c;
constexpr uint32_t V128AnyTrue = 0x53, V128Load32Zero = 0x5c, V128Load64Zero = 0x5d;
constexpr uint32_t F32x4DemoteF64x2Zero = 0x5e, F64x2PromoteLowF32x4 = 0x5f;
constexpr uint32_t I8x16Abs = 0x60, I8x16Bitmask = 0x64, I8x16NarrowI16x8S = 0x65,
                   I8x16NarrowI16x8U = 0x66;
constexpr uint32_t F32x4Ceil = 0x67, F32x4Floor = 0x68, F32x4Trunc = 0x69;
constexpr uint32_t I8x16ShrS = 0x6c, I8x16Add = 0x6e, I8x16AddSatS = 0x6f, I8x16AddSatU = 0x70,
                   I8x16Sub = 0x71, I8x16SubSatS = 0x72, I8x16SubSatU = 0x73;
constexpr uint32_t F64x2Ceil = 0x74, F64x2Floor = 0x75;
constexpr uint32_t I8x16MinS = 0x76, I8x16MinU = 0x77, I8x16MaxS = 0x78, I8x16MaxU = 0x79;
constexpr uint32_t F64x2Trunc = 0x7a, I8x16AvgrU = 0x7b;
constexpr uint32_t I8x16Neg = 0x61, I16x8ExtAddPairwiseI8x16U = 0x7d, I32x4ExtAddPairwiseI16x8U = 0x7f;
constexpr uint32_t I16x8Neg = 0x81, I16x8Q15MulrSatS = 0x82, I32x4Neg = 0xa1;
constexpr uint32_t I32x4ExtMulLowI16x8S = 0xbc, I32x4ExtMulHighI16x8S = 0xbd, I32x4ExtMulLowI16x8U = 0xbe,
                   I32x4ExtMulHighI16x8U = 0xbf;
constexpr uint32_t I16x8Abs = 0x80, I16x8NarrowI32x4S = 0x85, I16x8NarrowI32x4U = 0x86;
constexpr uint32_t I16x8ExtendLowI8x16S = 0x87, I16x8ExtendHighI8x16S = 0x88,
                   I16x8ExtendLowI8x16U = 0x89, I16x8ExtendHighI8x16U = 0x8a;
constexpr uint32_t I16x8Shl = 0x8b, I16x8ShrS = 0x8c, I16x8ShrU = 0x8d, I16x8Add = 0x8e,
                   I16x8AddSatS = 0x8f, I16x8AddSatU = 0x90, I16x8Sub = 0x91, I16x8SubSatS = 0x92,
                   I16x8SubSatU = 0x93;
constexpr uint32_t I16x8Mul = 0x95, I16x8MinS = 0x96, I16x8MinU = 0x97, I16x8MaxS = 0x98,
                   I16x8MaxU = 0x99, I16x8AvgrU = 0x9b;
constexpr uint32_t I32x4Abs = 0xa0, I32x4Bitmask = 0xa4;
constexpr uint32_t I32x4ExtendLowI16x8S = 0xa7, I32x4ExtendHighI16x8S = 0xa8,
                   I32x4ExtendLowI16x8U = 0xa9, I32x4ExtendHighI16x8U = 0xaa;
constexpr uint32_t I32x4Mul = 0xb5, I32x4MinS = 0xb6, I32x4MinU = 0xb7, I32x4MaxS = 0xb8,
                   I32x4MaxU = 0xb9, I32x4DotI16x8S = 0xba;
constexpr uint32_t I64x2Bitmask = 0xc4, I64x2ExtendLowI32x4S = 0xc7, I64x2ExtendHighI32x4S = 0xc8,
                   I64x2ExtendLowI32x4U = 0xc9, I64x2ExtendHighI32x4U = 0xca, I64x2ShrS = 0xcc;
constexpr uint32_t I64x2Mul = 0xd5, I64x2Eq = 0xd6, I64x2GtS = 0xd9;
constexpr uint32_t F32x4Abs = 0xe0, F32x4Neg = 0xe1, F64x2Abs = 0xec, F64x2Neg = 0xed;
constexpr uint32_t I32x4TruncSatF64x2SZero = 0xfc, F64x2ConvertLowI32x4S = 0xfe;
} // namespace Simd

constexpr uint8_t kBlockVoid = 0x40;

class Code {
public:
	void Byte(uint8_t b) { m_bytes.push_back(b); }
	// Every structured instruction goes through Op(), so Depth() is the number of blocks, loops
	// and ifs open at this point (for branch depths to an outer label).
	void Op(uint8_t op) {
		Byte(op);
		if (op == Op::Block || op == Op::Loop || op == Op::If) {
			m_depth++;
		} else if (op == Op::End) {
			m_depth--;
		}
	}
	[[nodiscard]] int Depth() const { return m_depth; }
	void Append(const Code& other) { m_bytes.insert(m_bytes.end(), other.m_bytes.begin(), other.m_bytes.end()); }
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
	void F32(float v) {
		uint32_t bits;
		__builtin_memcpy(&bits, &v, 4);
		Op(Op::F32Const);
		for (int i = 0; i < 4; i++) {
			Byte(static_cast<uint8_t>(bits >> (8 * i)));
		}
	}
	void F64(double v) {
		uint64_t bits;
		__builtin_memcpy(&bits, &v, 8);
		Op(Op::F64Const);
		for (int i = 0; i < 8; i++) {
			Byte(static_cast<uint8_t>(bits >> (8 * i)));
		}
	}
	void Simd(uint32_t op) { Byte(0xfd), U32(op); }
	void SimdMem(uint32_t op, uint32_t offset) { Simd(op), U32(0), U32(offset); }
	void SimdLane(uint32_t op, uint8_t lane) { Simd(op), Byte(lane); }
	void Shuffle(const uint8_t (&lanes)[16]) {
		Simd(Simd::I8x16Shuffle);
		for (uint8_t b : lanes) {
			Byte(b);
		}
	}
	void V128Zero() {
		Simd(Simd::V128Const);
		for (int i = 0; i < 16; i++) {
			Byte(0);
		}
	}
	void Fc(uint32_t op) { Byte(0xfc), U32(op); }
	void I64(int64_t v) { Op(Op::I64Const), S64(v); }
	void Get(uint32_t local) { Op(Op::LocalGet), U32(local); }
	void Set(uint32_t local) { Op(Op::LocalSet), U32(local); }
	void Tee(uint32_t local) { Op(Op::LocalTee), U32(local); }
	// Memory access with natural-ish alignment hint 0 (unaligned is allowed).
	void Mem(uint8_t op, uint32_t offset) { Op(op), U32(0), U32(offset); }

	[[nodiscard]] const std::vector<uint8_t>& Bytes() const { return m_bytes; }

private:
	std::vector<uint8_t> m_bytes;
	int                  m_depth = 0;
};

// Builds a module that imports `env.memory`, `env.translate(i64 addr, i32 size, i32 write) -> i32`
// and `env.interp(i32 machine) -> i32`, and exports one function `f(i32 machine, i32 entry) -> i32`
// with the given locals (after the two params) and body.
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

	Code types; // 0: (i32) -> i32, 1: (i64, i32, i32) -> i32, 2: (i32, i32) -> i32
	types.U32(3);
	types.Byte(0x60), types.U32(1), types.Byte(0x7f), types.U32(1), types.Byte(0x7f);
	types.Byte(0x60), types.U32(3), types.Byte(0x7e), types.Byte(0x7f), types.Byte(0x7f);
	types.U32(1), types.Byte(0x7f);
	types.Byte(0x60), types.U32(2), types.Byte(0x7f), types.Byte(0x7f), types.U32(1), types.Byte(0x7f);
	section(1, types);

	Code imports; // functions: 0 translate, 1 interp; 2 is the module's own
	imports.U32(3);
	name(imports, "env"), name(imports, "memory"), imports.Byte(0x02), imports.Byte(0x00),
	    imports.U32(1);
	name(imports, "env"), name(imports, "translate"), imports.Byte(0x00), imports.U32(1);
	name(imports, "env"), name(imports, "interp"), imports.Byte(0x00), imports.U32(0);
	section(2, imports);

	Code funcs;
	funcs.U32(1), funcs.U32(2);
	section(3, funcs);

	Code exports;
	exports.U32(1);
	name(exports, "f"), exports.Byte(0x00), exports.U32(2);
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
