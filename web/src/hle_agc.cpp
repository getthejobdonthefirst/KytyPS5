// The Agc library (src/libs/agc.cpp, registered in src/libs/libAgcDriver.cpp): the builders that
// write PM4 packets into a guest CommandBuffer, the helpers that patch packets already written,
// the shader, primitive-state and interpolant helpers, the register defaults, and the AgcDriver
// functions hle_kernel.cpp doesn't serve.
//
// Every structure stays in guest memory: command buffers, packets, shaders and register lists are
// read and written through kyty_cpu_read and kyty_cpu_write. A builder makes its packets on the
// host and then takes room for all of them at once from the command buffer
// (CommandBuffer::AllocateDW). When the buffer is short, its grow callback runs in the guest
// (CallGuestThenRetry) and the call starts over once the callback returns. KytyPS5 allocates a few
// multi-packet sequences piece by piece (sceAgcDcbContextStateOp, sceAgcAcbResetQueue, register
// runs); here each is one allocation, so a callback that moves to a new buffer can't split them.
// Where KytyPS5 stops the emulator on an argument it doesn't handle, these return a null packet
// or an error instead.
//
// Psml, the PS5 Pro's upscaling library, is here too (see the end).

#include "hle_internal.h"

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/pm4.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <vector>

namespace WebHle {
namespace {

namespace Pm4 = Libs::Graphics::Pm4; // KYTY_PM4 names Pm4::R_NUM
using Libs::Graphics::Prospero::GsOutputPrimitiveType;
using Libs::Graphics::Prospero::PrimitiveType;
using Libs::Graphics::Prospero::ShaderBinaryType;

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

constexpr uint64_t kOk = 0;
// src/libs/agc.cpp
constexpr uint32_t kErrInvalidShaderProgram  = 0x8a6c0005u; // AGC_ERROR_INVALID_SHADER_PROGRAM
constexpr uint32_t kErrInvalidShaderHalves   = 0x8a6c0008u; // AGC_ERROR_INVALID_SHADER_HALVES
constexpr uint32_t kErrInvalidPacket         = 0x8a6c000cu; // AGC_ERROR_INVALID_PACKET
constexpr uint32_t kErrDriverInvalidValue    = 0x8a6c0033u; // AGC_DRIVER_ERROR_INVALID_VALUE
constexpr uint32_t kErrDriverInvalidArgument = 0x8a6c0035u; // AGC_DRIVER_ERROR_INVALID_ARGUMENT
constexpr uint32_t kErrDriverFailed          = 0x8a6d0003u; // AGC_DRIVER_ERROR_FAILED
constexpr uint32_t kErrDriverEmptySubmit     = 0x8a6d0109u; // AGC_DRIVER_ERROR_EMPTY_SUBMIT
constexpr uint32_t kErrKernelInval           = 0x80020016u;
constexpr uint32_t kNoResourceRegistration   = 0x8a6c9018u; // what the registration functions return

Action Ret(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}
// The 7th and later integer arguments (n counts from 0).
uint64_t StackArg(int n) {
	return Read64(kyty_cpu_get_sp() + 8ull * static_cast<uint64_t>(n - 5));
}
uint8_t  U8(uint64_t v) { return static_cast<uint8_t>(v); }
uint32_t U32(uint64_t v) { return static_cast<uint32_t>(v); }
uint32_t Lo(uint64_t v) { return static_cast<uint32_t>(v); }
uint32_t Hi(uint64_t v) { return static_cast<uint32_t>(v >> 32u); }

bool ReadDwords(uint64_t addr, uint32_t* out, uint64_t n) {
	return n == 0 || (addr != 0 && kyty_cpu_read(addr, out, 4 * n) == 0);
}
void WriteDwords(uint64_t addr, const uint32_t* in, uint64_t n) {
	if (n != 0 && addr != 0) kyty_cpu_write(addr, in, 4 * n);
}

// --- The command buffer (CommandBuffer in agc.cpp) ---

// bottom, top, cursor_up, cursor_down, callback(buf, num_dw, user_data), user_data, reserved_dw.
struct GuestCommandBuffer {
	uint64_t bottom, top, cursor_up, cursor_down, callback, user_data;
	uint32_t reserved_dw, pad;
};
static_assert(sizeof(GuestCommandBuffer) == 56);
constexpr uint64_t kCursorUpOffset = 16;

uint64_t AvailableDw(const GuestCommandBuffer& cb) {
	const auto distance  = static_cast<int64_t>(cb.cursor_down - cb.cursor_up);
	const auto available = static_cast<uint64_t>(distance >> 2);
	return available <= cb.reserved_dw ? 0 : available - cb.reserved_dw;
}

enum class Room { Ok, Failed, Growing };

// CommandBuffer::AllocateDW: `dw` dwords of the command buffer `buf` for the call with arguments
// `a`, their guest address in *at. A short buffer runs its grow callback first (Growing: the
// handler returns Action::Jumped and the call comes back once the callback is done).
Room TakeRoom(const uint64_t* a, uint64_t buf, uint64_t dw, uint64_t* at) {
	uint64_t   callback_result = 0;
	const bool retried         = TakeRetry(&callback_result);
	GuestCommandBuffer cb;
	if (dw == 0 || dw > 0xffffffffull || !ReadStruct(buf, &cb)) {
		return Room::Failed;
	}
	if (retried) {
		// ReserveDW: a false result, or a buffer still too small, fails.
		if ((callback_result & 0xffu) == 0 || dw > AvailableDw(cb)) {
			return Room::Failed;
		}
	} else if (dw > AvailableDw(cb)) {
		if (cb.callback == 0) {
			return Room::Failed;
		}
		CallGuestThenRetry(a, cb.callback, buf, static_cast<uint32_t>(dw + cb.reserved_dw), cb.user_data);
		return Room::Growing;
	}
	*at = cb.cursor_up;
	Write64(buf + kCursorUpOffset, cb.cursor_up + 4 * dw);
	return Room::Ok;
}

// Puts the packets `dw` (the first `dw.size()` of `total` dwords; KytyPS5 leaves the rest as they
// were) in the command buffer a[0]. The result is their address, 0 without room.
Action Emit(const uint64_t* a, const std::vector<uint32_t>& dw, uint64_t* r, uint64_t total = 0) {
	uint64_t at = 0;
	switch (TakeRoom(a, a[0], std::max<uint64_t>(total, dw.size()), &at)) {
		case Room::Growing: return Action::Jumped;
		case Room::Failed: return Ret(r, 0);
		case Room::Ok: break;
	}
	WriteDwords(at, dw.data(), dw.size());
	return Ret(r, at);
}
Action Emit(const uint64_t* a, std::initializer_list<uint32_t> dw, uint64_t* r) {
	return Emit(a, std::vector<uint32_t>(dw), r);
}

constexpr uint32_t Pm4Header(uint32_t len, uint32_t op, uint32_t r) {
	return KYTY_PM4(len, op, r);
}
uint32_t PacketOp(uint32_t header) {
	return (header >> 8u) & 0xffu;
}

// --- Register defaults (sceAgcGetRegisterDefaults2) ---

struct ShaderRegister {
	uint32_t offset;
	uint32_t value;
};
struct CompactRegisterDefaults {
	ShaderRegister* tbl0_regs            = nullptr;
	uint32_t        tbl0_register_count  = 0;
	const uint16_t* tbl0_pointer_offsets = nullptr;
	uint32_t        tbl0_pointer_count   = 0;
	ShaderRegister* tbl1_regs            = nullptr;
	uint32_t        tbl1_register_count  = 0;
	const uint16_t* tbl1_pointer_offsets = nullptr;
	uint32_t        tbl1_pointer_count   = 0;
	ShaderRegister* tbl2_regs            = nullptr;
	uint32_t        tbl2_register_count  = 0;
	const uint16_t* tbl2_pointer_offsets = nullptr;
	uint32_t        tbl2_pointer_count   = 0;
	ShaderRegister* tbl3_regs            = nullptr;
	uint32_t        tbl3_register_count  = 0;
	const uint16_t* tbl3_pointer_offsets = nullptr;
	uint32_t        tbl3_pointer_count   = 0;
	uint32_t*       types                = nullptr;
	uint32_t        count                = 0;
};

#include "libs/agcRegisterDefaults.inc"

constexpr uint32_t kMaxDefaultsVersion = 13; // GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION, and the fallback

// Guest copies of the tables, shared like KytyPS5's statics: register arrays by their host table,
// and the RegisterDefaults (with its pointer tables) per version.
std::map<const void*, uint64_t> g_defaults_data;
uint64_t                        g_defaults[2][kMaxDefaultsVersion + 1] = {};

uint64_t GuestTable(const void* host, uint64_t bytes) {
	if (host == nullptr || bytes == 0) return 0;
	auto [it, added] = g_defaults_data.try_emplace(host, 0);
	if (added) {
		it->second = AllocObject(bytes);
		WriteBytes(it->second, host, bytes);
	}
	return it->second;
}

// init_register_default_pointer_table: a table of pointers into the register array.
uint64_t PointerTable(const ShaderRegister* regs, uint32_t register_count, const uint16_t* offsets, uint32_t pointer_count) {
	if (pointer_count == 0 || regs == nullptr || offsets == nullptr) return 0;
	const uint64_t        guest_regs = GuestTable(regs, sizeof(ShaderRegister) * register_count);
	std::vector<uint64_t> table(pointer_count);
	for (uint32_t i = 0; i < pointer_count; i++) {
		table[i] = offsets[i] < register_count ? guest_regs + sizeof(ShaderRegister) * offsets[i] : 0;
	}
	const uint64_t guest = AllocObject(8ull * pointer_count);
	WriteBytes(guest, table.data(), 8ull * pointer_count);
	return guest;
}

// RegisterDefaults: four ShaderRegister** tables, their register counts, the types (three dwords
// each) and their count at 0x38.
struct GuestRegisterDefaults {
	uint64_t tbl[4];
	uint32_t register_count[4];
	uint64_t types;
	uint32_t count, pad;
};
static_assert(sizeof(GuestRegisterDefaults) == 64 && offsetof(GuestRegisterDefaults, count) == 0x38);

uint64_t RegisterDefaults(bool internal, uint32_t ver) {
	const uint32_t index = std::min(ver, kMaxDefaultsVersion);
	uint64_t&      guest = g_defaults[internal ? 1 : 0][index];
	if (guest != 0) return guest;
	const CompactRegisterDefaults& c = *(internal ? g_agc_internal_reg_defaults_by_version : g_agc_public_reg_defaults_by_version)[index];
	GuestRegisterDefaults d {};
	d.tbl[0] = PointerTable(c.tbl0_regs, c.tbl0_register_count, c.tbl0_pointer_offsets, c.tbl0_pointer_count);
	d.tbl[1] = PointerTable(c.tbl1_regs, c.tbl1_register_count, c.tbl1_pointer_offsets, c.tbl1_pointer_count);
	d.tbl[2] = PointerTable(c.tbl2_regs, c.tbl2_register_count, c.tbl2_pointer_offsets, c.tbl2_pointer_count);
	d.tbl[3] = PointerTable(c.tbl3_regs, c.tbl3_register_count, c.tbl3_pointer_offsets, c.tbl3_pointer_count);
	d.register_count[0] = c.tbl0_register_count;
	d.register_count[1] = c.tbl1_register_count;
	d.register_count[2] = c.tbl2_register_count;
	d.register_count[3] = c.tbl3_register_count;
	d.types = GuestTable(c.types, 12ull * c.count);
	d.count = c.count;
	guest   = AllocObject(sizeof(d));
	WriteStruct(guest, d);
	return guest;
}

HLE(AgcInit) { // (state, ver)
	return Ret(r, kOk);
}
HLE(AgcGetRegisterDefaults2) { // (ver)
	return Ret(r, RegisterDefaults(false, U32(a[0])));
}
HLE(AgcGetRegisterDefaults2Internal) { // (ver)
	return Ret(r, RegisterDefaults(true, U32(a[0])));
}

// --- Shaders (Shader in src/graphics/shader/shader.h) ---

struct GuestShader {
	uint32_t file_header, version;
	uint64_t user_data, code, cx_registers, sh_registers, specials, input_semantics, output_semantics;
	uint32_t header_size, shader_size, embedded_constant_buffer_size_dqw, target, num_input_semantics;
	uint16_t scratch_size_dw_per_thread, num_output_semantics, special_sizes_bytes;
	uint8_t  type, num_cx_registers, num_sh_registers, pad[3];
};
static_assert(sizeof(GuestShader) == 96 && offsetof(GuestShader, type) == 90);
struct GuestUserData {
	uint64_t direct_resource_offset;
	uint64_t sharp_resource_offset[4];
	uint16_t eud_size_dw, srt_size_dw, direct_resource_count;
	uint16_t sharp_resource_count[4];
	uint16_t pad;
};
static_assert(sizeof(GuestUserData) == 56);
// ShaderSpecialRegs
struct GuestSpecials {
	ShaderRegister ge_cntl;
	ShaderRegister vgt_shader_stages_en;
	uint32_t       dispatch_modifier;
	uint16_t       user_data_start, user_data_end;
	uint32_t       draw_modifier[2];
	ShaderRegister vgt_gs_out_prim_type;
	ShaderRegister ge_user_vgpr_en;
};
static_assert(sizeof(GuestSpecials) == 48);

using Regs = std::vector<ShaderRegister>;

bool ReadRegs(uint64_t addr, uint32_t n, Regs* out) {
	out->assign(n, {});
	return n == 0 || (addr != 0 && kyty_cpu_read(addr, out->data(), sizeof(ShaderRegister) * n) == 0);
}
void WriteRegs(uint64_t addr, const Regs& regs) {
	if (!regs.empty() && addr != 0) kyty_cpu_write(addr, regs.data(), sizeof(ShaderRegister) * regs.size());
}
ShaderRegister* FindReg(Regs& regs, uint32_t offset, uint32_t occurrence = 0) {
	for (auto& reg: regs) {
		if (reg.offset != offset) continue;
		if (occurrence == 0) return &reg;
		occurrence--;
	}
	return nullptr;
}

bool ProgramAddressRegister(uint8_t type, uint32_t* lo) {
	switch (static_cast<ShaderBinaryType>(type)) {
		case ShaderBinaryType::kCs: *lo = Pm4::COMPUTE_PGM_LO; return true;
		case ShaderBinaryType::kPs: *lo = Pm4::SPI_SHADER_PGM_LO_PS; return true;
		case ShaderBinaryType::kGs: *lo = Pm4::SPI_SHADER_PGM_LO_ES; return true;
		case ShaderBinaryType::kHs: *lo = Pm4::SPI_SHADER_PGM_LO_LS; return true;
		case ShaderBinaryType::kGsBack: *lo = Pm4::SPI_SHADER_PGM_LO_GS; return true;
		case ShaderBinaryType::kHsBack: *lo = Pm4::SPI_SHADER_PGM_LO_HS; return true;
		default: return false;
	}
}

// ShaderProgramSize in shader.cpp: a shader's code in bytes, without the footer after it.
uint32_t ProgramSize(uint64_t code, uint32_t size) {
	constexpr uint32_t kFooter = 0x30;
	uint32_t           footer[kFooter / 4];
	if (size < kFooter || kyty_cpu_read(code + size - kFooter, footer, kFooter) != 0) return size;
	const uint32_t end = ((footer[5] + 15u) & ~15u) + footer[6];
	return std::memcmp(footer, "barefoot", 8) == 0 && footer[4] == 1 && footer[5] != 0 && end % 4 == 0 && end <= size - kFooter
	           ? end
	           : size;
}

// What the page needs to know of a shader to compile it (ShaderMappedData in shader.cpp).
ShaderProgram DescribeProgram(const GuestShader& h) {
	ShaderProgram program {.type           = h.type,
	                       .code_size      = ProgramSize(h.code, h.shader_size),
	                       .scratch_dwords = h.scratch_size_dw_per_thread};
	if (h.type == static_cast<uint8_t>(ShaderBinaryType::kPs)) {
		// ShaderSemantic: is_f16 is bits 20-21, is_custom bit 24.
		for (uint32_t i = 0; i < h.num_input_semantics && i < 32; ++i) {
			const uint32_t semantic = Read32(h.input_semantics + 4ull * i);
			if ((semantic & 0x1000000u) != 0 && (semantic & 0x300000u) == 0) program.custom_inputs |= 1u << i;
		}
	}
	return program;
}

// patch_program_address_register: the program address registers hold the code's offset from the
// header; this adds the code's address.
uint32_t PatchProgramAddress(Regs& regs, uint8_t type, uint64_t base, const ShaderProgram& program) {
	uint32_t lo = 0;
	if (!ProgramAddressRegister(type, &lo)) return kOk;
	if (regs.empty()) return kErrInvalidShaderProgram;
	for (size_t i = 0; i < regs.size(); i++) {
		if (regs[i].offset != lo) continue;
		if (i + 1 >= regs.size() || regs[i + 1].offset != lo + 1u) return kErrInvalidShaderProgram;
		const uint64_t offset = (static_cast<uint64_t>(regs[i].value) << 8u) | ((static_cast<uint64_t>(regs[i + 1].value) & 0xffu) << 40u);
		const uint64_t addr   = base + offset;
		if (addr != base) {
			ShaderProgram at = program;
			at.code_size -= static_cast<uint32_t>(std::min<uint64_t>(offset, at.code_size));
			NoteShaderProgram(addr, at);
		}
		regs[i].value         = static_cast<uint32_t>((addr >> 8u) & 0xffffffffu);
		regs[i + 1].value     = (regs[i + 1].value & 0xffffff00u) | static_cast<uint32_t>((addr >> 40u) & 0xffu);
		return kOk;
	}
	return kErrInvalidShaderProgram;
}

// patch_shader_register_address
void PatchRegisterAddress(Regs& regs, uint32_t lo_offset, uint64_t address) {
	for (size_t i = 0; i < regs.size(); i++) {
		if (regs[i].offset != lo_offset) continue;
		if (i + 1 < regs.size() && regs[i + 1].offset == lo_offset + 1u) {
			regs[i].value     = static_cast<uint32_t>((address >> 8u) & 0xffffffffu);
			regs[i + 1].value = (regs[i + 1].value & 0xffffff00u) | static_cast<uint32_t>((address >> 40u) & 0xffu);
		}
		return;
	}
}

// (Shader** dst, void* header, const void* code): the header's pointers are relative to where they
// are stored; they become addresses, and the program address registers point at `code`.
HLE(AgcCreateShader) {
	const uint64_t header = a[1], code = a[2];
	GuestShader    h;
	if (a[0] == 0 || code == 0 || !ReadStruct(header, &h)) return Ret(r, kErrInvalidShaderProgram);
	const auto relocate = [](uint64_t& field, uint64_t field_addr) {
		if (field != 0) field += field_addr;
	};
	relocate(h.cx_registers, header + offsetof(GuestShader, cx_registers));
	relocate(h.sh_registers, header + offsetof(GuestShader, sh_registers));
	relocate(h.user_data, header + offsetof(GuestShader, user_data));
	relocate(h.specials, header + offsetof(GuestShader, specials));
	relocate(h.input_semantics, header + offsetof(GuestShader, input_semantics));
	relocate(h.output_semantics, header + offsetof(GuestShader, output_semantics));
	GuestUserData ud;
	if (h.user_data != 0 && ReadStruct(h.user_data, &ud)) {
		relocate(ud.direct_resource_offset, h.user_data + offsetof(GuestUserData, direct_resource_offset));
		for (uint64_t i = 0; i < 4; i++) {
			relocate(ud.sharp_resource_offset[i], h.user_data + offsetof(GuestUserData, sharp_resource_offset) + 8 * i);
		}
		WriteStruct(h.user_data, ud);
	}
	h.code = code;
	WriteStruct(header, h);
	// Halves have no program address register: their program is the code itself (the fused
	// shader's ES or LS address, FuseShaderHalves).
	const ShaderProgram program = DescribeProgram(h);
	NoteShaderProgram(code, program);
	Regs sh;
	ReadRegs(h.sh_registers, h.num_sh_registers, &sh);
	if (const uint32_t err = PatchProgramAddress(sh, h.type, code, program); err != kOk) return Ret(r, err);
	WriteRegs(h.sh_registers, sh);
	Write64(a[0], header);
	return Ret(r, kOk);
}

bool IsHalves(uint8_t front, uint8_t back) {
	return (front == static_cast<uint8_t>(ShaderBinaryType::kGsFront) && back == static_cast<uint8_t>(ShaderBinaryType::kGsBack)) ||
	       (front == static_cast<uint8_t>(ShaderBinaryType::kHsFront) && back == static_cast<uint8_t>(ShaderBinaryType::kHsBack));
}

HLE(AgcGetFusedShaderSize) { // (SizeAlign* dst, front, back)
	GuestShader front, back;
	if (a[0] == 0 || !ReadStruct(a[1], &front) || !ReadStruct(a[2], &back)) return Ret(r, kErrInvalidShaderHalves);
	if (!IsHalves(front.type, back.type)) return Ret(r, kErrInvalidShaderHalves);
	const uint64_t size_align[2] = {8ull * back.num_sh_registers, 4};
	WriteBytes(a[0], size_align, sizeof(size_align));
	return Ret(r, kOk);
}

void MergeMaxField(ShaderRegister* dst, const ShaderRegister* src, uint32_t shift, uint32_t mask) {
	const uint32_t field = std::max((dst->value >> shift) & mask, (src->value >> shift) & mask);
	dst->value           = (dst->value & ~(mask << shift)) | (field << shift);
}

// fuse_shader_halves: the back half's header with the front half's program, checksums and the
// larger of the two halves' register needs.
uint32_t FuseShaderHalves(uint64_t fused_addr, uint64_t front_addr, uint64_t back_addr, uint64_t scratch, bool recompute_shared_vgprs) {
	GuestShader front, back;
	if (fused_addr == 0 || !ReadStruct(front_addr, &front) || !ReadStruct(back_addr, &back)) return kErrInvalidShaderHalves;
	const bool is_gs = front.type == static_cast<uint8_t>(ShaderBinaryType::kGsFront);
	if (!IsHalves(front.type, back.type)) return kErrInvalidShaderHalves;
	GuestShader fused = back;
	fused.type = static_cast<uint8_t>(is_gs ? ShaderBinaryType::kGs : ShaderBinaryType::kHs);
	GuestSpecials front_specials {}, back_specials {};
	ReadStruct(front.specials, &front_specials);
	ReadStruct(back.specials, &back_specials);
	const uint32_t mismatch_bit = is_gs ? (1u << 22u) : (1u << 21u);
	if (((front_specials.vgt_shader_stages_en.value ^ back_specials.vgt_shader_stages_en.value) & mismatch_bit) != 0) {
		WriteStruct(fused_addr, fused);
		return kErrInvalidShaderHalves;
	}
	Regs fused_regs, front_regs;
	ReadRegs(back.sh_registers, back.num_sh_registers, &fused_regs);
	ReadRegs(front.sh_registers, front.num_sh_registers, &front_regs);
	if (scratch != 0) {
		fused.sh_registers = scratch; // else the back half's registers change in place
	}
	const uint32_t checksum = is_gs ? Pm4::SPI_SHADER_PGM_CHKSUM_GS : Pm4::SPI_SHADER_PGM_CHKSUM_HS;
	for (uint32_t occurrence = 0; occurrence < 2; occurrence++) {
		const auto* src = FindReg(front_regs, checksum, occurrence);
		auto*       dst = FindReg(fused_regs, checksum, occurrence);
		if (src != nullptr && dst != nullptr) dst->value = src->value;
	}
	const uint32_t rsrc1_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC1_GS : Pm4::SPI_SHADER_PGM_RSRC1_HS;
	const uint32_t rsrc2_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC2_GS : Pm4::SPI_SHADER_PGM_RSRC2_HS;
	const auto*    front_rsrc1  = FindReg(front_regs, rsrc1_offset);
	const auto*    front_rsrc2  = FindReg(front_regs, rsrc2_offset);
	auto*          fused_rsrc1  = FindReg(fused_regs, rsrc1_offset);
	auto*          fused_rsrc2  = FindReg(fused_regs, rsrc2_offset);
	if (front_rsrc1 != nullptr && front_rsrc2 != nullptr && fused_rsrc1 != nullptr && fused_rsrc2 != nullptr) {
		if (recompute_shared_vgprs) {
			const uint32_t front_vgprs = ((front_rsrc1->value & 0x3fu) + 1u) * 4u;
			const uint32_t back_vgprs  = ((fused_rsrc1->value & 0x3fu) + 1u) * 4u;
			const uint32_t front_total = front_vgprs + (front_rsrc2->value >> 28u) * 8u;
			const uint32_t back_total  = back_vgprs + (fused_rsrc2->value >> 28u) * 8u;
			const uint32_t max_total   = std::max(front_total, back_total);
			// sceAgcFuseShaderHalves reallocates shared VGPRs; the older export takes the maximum.
			const uint32_t shared = std::max(front_vgprs, back_vgprs) >= max_total
			                            ? 0u
			                            : (max_total - std::min(front_total, back_total) + 7u) / 64u;
			fused_rsrc2->value = (fused_rsrc2->value & 0x0fffffffu) | ((shared & 0xfu) << 28u);
		} else {
			MergeMaxField(fused_rsrc2, front_rsrc2, 28, 0x0fu);
		}
		MergeMaxField(fused_rsrc1, front_rsrc1, 0, 0x3fu);
		if (is_gs) {
			MergeMaxField(fused_rsrc1, front_rsrc1, 29, 0x03u);
			MergeMaxField(fused_rsrc2, front_rsrc2, 16, 0x03u);
			fused_rsrc2->value = (fused_rsrc2->value & 0xfffbffffu) | (front_rsrc2->value & 0x00040000u);
		} else {
			MergeMaxField(fused_rsrc1, front_rsrc1, 28, 0x03u);
		}
		fused_rsrc2->value = (fused_rsrc2->value & 0xf7ffffc1u) | (front_rsrc2->value & 0x0800003eu);
	}
	PatchRegisterAddress(fused_regs, is_gs ? Pm4::SPI_SHADER_PGM_LO_ES : Pm4::SPI_SHADER_PGM_LO_LS, front.code);
	fused.user_data = recompute_shared_vgprs ? 0 : front.user_data;
	WriteRegs(fused.sh_registers, fused_regs);
	WriteStruct(fused_addr, fused);
	return kOk;
}

HLE(AgcFuseShaderHalves_0200) { // (fused_result, front, back, scratch_mem)
	return Ret(r, FuseShaderHalves(a[0], a[1], a[2], a[3], true));
}
HLE(AgcFuseShaderHalves) {
	return Ret(r, FuseShaderHalves(a[0], a[1], a[2], a[3], false));
}

// --- Register-indirect packets (SET_*_REG_INDIRECT) ---

enum class Indirect { Cx, Sh, Uc };
constexpr uint32_t kRegIndirectDw = 5;

uint32_t IndirectOp(Indirect type) {
	switch (type) {
		case Indirect::Cx: return Pm4::IT_SET_CONTEXT_REG_INDIRECT;
		case Indirect::Sh: return Pm4::IT_SET_SH_REG_INDIRECT;
		case Indirect::Uc: return Pm4::IT_SET_UCONFIG_REG_INDIRECT;
	}
	return 0;
}
// reg_indirect_write_packet; R is 1 for UC only in Trinity mode, which this build never is.
std::vector<uint32_t> IndirectPacket(uint64_t regs, uint32_t num_regs, Indirect type) {
	return {Pm4Header(kRegIndirectDw, IndirectOp(type), 0u), Lo(regs) & 0xfffffffcu, Hi(regs), 0x80000000u,
	        num_regs & 0x3fffu};
}

enum class IndirectPatch { Address, SetCount, AddCount };

uint32_t PatchIndirect(uint64_t cmd, uint64_t value, Indirect type, IndirectPatch patch) {
	uint32_t dw[kRegIndirectDw];
	if (!ReadDwords(cmd, dw, kRegIndirectDw)) return kErrInvalidPacket;
	if (PacketOp(dw[0]) != IndirectOp(type)) return kErrInvalidPacket;
	switch (patch) {
		case IndirectPatch::Address:
			dw[1] = (dw[1] & 0x3u) | (Lo(value) & 0xfffffffcu);
			dw[2] = Hi(value);
			break;
		case IndirectPatch::SetCount: dw[4] = (dw[4] & ~0x3fffu) | (Lo(value) & 0x3fffu); break;
		case IndirectPatch::AddCount: dw[4] = (dw[4] & ~0x3fffu) | (((dw[4] & 0x3fffu) + Lo(value)) & 0x3fffu); break;
	}
	WriteDwords(cmd, dw, kRegIndirectDw);
	return kOk;
}

HLE(AgcSetCxRegIndirectPatchSetAddress) { return Ret(r, a[1] == 0 ? kErrInvalidPacket : PatchIndirect(a[0], a[1], Indirect::Cx, IndirectPatch::Address)); }
HLE(AgcSetShRegIndirectPatchSetAddress) { return Ret(r, a[1] == 0 ? kErrInvalidPacket : PatchIndirect(a[0], a[1], Indirect::Sh, IndirectPatch::Address)); }
HLE(AgcSetUcRegIndirectPatchSetAddress) { return Ret(r, a[1] == 0 ? kErrInvalidPacket : PatchIndirect(a[0], a[1], Indirect::Uc, IndirectPatch::Address)); }
HLE(AgcSetCxRegIndirectPatchSetNumRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Cx, IndirectPatch::SetCount)); }
HLE(AgcSetShRegIndirectPatchSetNumRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Sh, IndirectPatch::SetCount)); }
HLE(AgcSetUcRegIndirectPatchSetNumRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Uc, IndirectPatch::SetCount)); }
HLE(AgcSetCxRegIndirectPatchAddRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Cx, IndirectPatch::AddCount)); }
HLE(AgcSetShRegIndirectPatchAddRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Sh, IndirectPatch::AddCount)); }
HLE(AgcSetUcRegIndirectPatchAddRegisters) { return Ret(r, PatchIndirect(a[0], a[1], Indirect::Uc, IndirectPatch::AddCount)); }

// --- Primitive state ---

uint32_t GsOutPrimitive(uint32_t prim_type) {
	switch (static_cast<PrimitiveType>(prim_type)) {
		case PrimitiveType::kPointList: return static_cast<uint32_t>(GsOutputPrimitiveType::kPoints);
		case PrimitiveType::kLineList:
		case PrimitiveType::kLineStrip:
		case PrimitiveType::kLineListAdjacency:
		case PrimitiveType::kLineStripAdjacency:
		case PrimitiveType::kLineLoop: return static_cast<uint32_t>(GsOutputPrimitiveType::kLines);
		case PrimitiveType::kRectList: return static_cast<uint32_t>(GsOutputPrimitiveType::k2dRectangle);
		case PrimitiveType::kRectListLegacy: return static_cast<uint32_t>(GsOutputPrimitiveType::kRectList);
		default: return static_cast<uint32_t>(GsOutputPrimitiveType::kTriangles);
	}
}

// (cx_regs[2], uc_regs[3], hs, gs, prim_type): VGT_SHADER_STAGES_EN and VGT_GS_OUT_PRIM_TYPE, then
// GE_CNTL, GE_USER_VGPR_EN and VGT_PRIMITIVE_TYPE, from the shaders' special registers.
HLE(AgcCreatePrimState) {
	const uint64_t cx_regs = a[0], uc_regs = a[1], hs_addr = a[2], gs_addr = a[3];
	const uint32_t prim_type = U32(a[4]);
	if (cx_regs == 0 && uc_regs == 0) return Ret(r, kOk);
	GuestShader   gs, hs;
	GuestSpecials gs_specials {}, hs_specials {};
	if (!ReadStruct(gs_addr, &gs) || !ReadStruct(gs.specials, &gs_specials)) return Ret(r, kOk);
	const bool has_hs = hs_addr != 0 && ReadStruct(hs_addr, &hs) && ReadStruct(hs.specials, &hs_specials);
	if (cx_regs != 0) {
		ShaderRegister cx[2] = {gs_specials.vgt_shader_stages_en, {}};
		if ((cx[0].value & 0x20u) != 0) {
			cx[1] = gs_specials.vgt_gs_out_prim_type;
		} else {
			cx[1] = {Pm4::VGT_GS_OUT_PRIM_TYPE, GsOutPrimitive(prim_type)};
		}
		if (has_hs) {
			cx[0].value |= hs_specials.vgt_shader_stages_en.value;
			if ((cx[0].value & 0x20u) == 0) cx[1] = hs_specials.vgt_gs_out_prim_type;
		}
		WriteBytes(cx_regs, cx, sizeof(cx));
	}
	if (uc_regs != 0) {
		ShaderRegister uc[3] = {gs_specials.ge_cntl, gs_specials.ge_user_vgpr_en, {Pm4::VGT_PRIMITIVE_TYPE, prim_type}};
		if (has_hs) uc[1] = hs_specials.ge_user_vgpr_en;
		WriteBytes(uc_regs, uc, sizeof(uc));
	}
	return Ret(r, kOk);
}

HLE(AgcUpdatePrimState) { // (cx_regs, uc_regs, prim_type)
	const uint32_t prim_type = U32(a[2]);
	ShaderRegister cx[2];
	if (a[0] != 0 && ReadStruct(a[0], &cx) && (cx[0].value & 0x24u) == 0) {
		cx[1].value = (cx[1].value & ~0x7u) | GsOutPrimitive(prim_type);
		WriteStruct(a[0], cx);
	}
	ShaderRegister uc[3];
	if (a[1] != 0 && ReadStruct(a[1], &uc)) {
		uc[2].value = (uc[2].value & ~0x1fu) | prim_type;
		WriteStruct(a[1], uc);
	}
	return Ret(r, kOk);
}

struct GsOccupancy {
	uint32_t vertex, export_count;
};

// get_gs_occupancy_limits
GsOccupancy GsOccupancyLimits(Regs& cx, uint32_t stages, uint32_t vertex_capacity, uint32_t export_capacity) {
	const auto value = [&](uint32_t offset) {
		const auto* reg = FindReg(cx, offset);
		return reg != nullptr ? reg->value : 0u;
	};
	const uint32_t onchip = value(Pm4::VGT_GS_ONCHIP_CNTL), subgroup = value(Pm4::GE_NGG_SUBGRP_CNTL);
	const uint32_t vs_out = value(Pm4::SPI_VS_OUT_CONFIG), cl_out = value(Pm4::PA_CL_VS_OUT_CNTL);
	const uint32_t max_output    = value(Pm4::GE_MAX_OUTPUT_PER_SUBGROUP);
	const uint32_t output_words  = std::max((((max_output & 0x3ffu) + 31u) >> 5u), 1u); // 0 would divide by zero
	const uint32_t subgroup_work = ((((onchip >> 11u) & 0x7ffu) * (subgroup & 0x1ffu)) + 31u) >> 5u;
	uint32_t       waves         = std::max(subgroup_work, output_words);
	if ((stages & 0x00400000u) == 0) waves >>= 1u;
	waves = std::max(waves, 1u);
	const uint32_t exports = 1u + ((cl_out >> 21u) & 1u) + ((cl_out >> 22u) & 1u) + ((cl_out >> 23u) & 1u);
	const uint32_t export_limit = (export_capacity / exports) * 4u;
	const uint32_t vertex_limit = (vs_out & 0x80u) != 0 ? 2048u : vertex_capacity / (((vs_out >> 2u) & 0xfu) + 1u);
	return {waves * (vertex_limit / output_words), waves * (export_limit / output_words)};
}

uint32_t FloatToU32(float v) {
	if (!(v >= 0.0f)) return 0;
	if (v >= 4294967296.0f) return UINT32_MAX;
	return static_cast<uint32_t>(v);
}

// (regs[2], gs, budget, float factor): UC_PARAMETER_OVERSUBSCRIPTION and SPI_SHADER_PGM_RSRC4_GS.
HLE(AgcGetGsOversubscription) {
	KytyCpuContext ctx;
	kyty_cpu_save(&ctx);
	float factor = 0;
	std::memcpy(&factor, ctx.xmm[0], sizeof(factor));
	constexpr uint32_t kFullPc = 0x7ffu, kFullSh = 0x007f0000u;
	const uint32_t     budget  = U32(a[2]);
	ShaderRegister     regs[2] = {{Pm4::UC_PARAMETER_OVERSUBSCRIPTION, 0u}, {Pm4::SPI_SHADER_PGM_RSRC4_GS, 0u}};
	const auto         done    = [&] {
        WriteBytes(a[0], regs, sizeof(regs));
        return Ret(r, kOk);
	};
	if (budget == 0u) return done();
	if (budget == UINT32_MAX) {
		regs[0].value |= kFullPc;
		regs[1].value |= kFullSh;
		return done();
	}
	GuestShader   gs;
	GuestSpecials specials {};
	if (!ReadStruct(a[1], &gs)) return done();
	ReadStruct(gs.specials, &specials);
	Regs cx;
	ReadRegs(gs.cx_registers, gs.num_cx_registers, &cx);
	const uint32_t stages   = specials.vgt_shader_stages_en.value;
	const auto     base     = GsOccupancyLimits(cx, stages, 1024u, 128u);
	const auto     expanded = GsOccupancyLimits(cx, stages, 2048u, 382u);
	const uint32_t base_min = std::min(base.vertex, base.export_count);
	const uint32_t shift    = (stages & 0x00400000u) != 0 ? 5u : 6u;
	const uint32_t expanded_limit = std::min({expanded.vertex, expanded.export_count, budget >> shift, 1024u});
	const uint32_t headroom       = expanded_limit > base_min ? expanded_limit - base_min : 0u;
	const uint32_t target = FloatToU32(std::fma(factor, static_cast<float>(headroom), static_cast<float>(base_min)));
	if (target <= base_min) return done();
	if (target < base.export_count) {
		const uint32_t range = std::max(expanded.vertex - base.vertex, 1u);
		uint32_t value = static_cast<uint32_t>(std::min<uint64_t>((static_cast<uint64_t>(target - base.vertex) << 10u) / range, 1024));
		value          = std::max(value, 1u);
		regs[0].value  = (regs[0].value & ~kFullPc) | (((value << 1u) - 1u) & kFullPc);
		regs[1].value |= kFullSh;
	} else {
		const uint32_t range = std::max(expanded.export_count - base.export_count, 1u);
		const uint32_t value = static_cast<uint32_t>(std::min<uint64_t>((static_cast<uint64_t>(target - base.export_count) * 127u) / range, 127));
		regs[0].value |= kFullPc;
		regs[1].value = (regs[1].value & ~kFullSh) | (value << 16u);
	}
	return done();
}

// --- Interpolant mapping (SPI_PS_INPUT_CNTL_0..31) ---

// A ShaderSemantic's bit fields are the bits of its dword (shader_semantic_word).
uint32_t DefaultValue(uint32_t value, uint32_t ps_word) {
	return (value & ~0x00000300u) | (((ps_word >> 28u) & 0x3u) << 8u);
}
uint32_t DefaultValueHi(uint32_t value, uint32_t ps_word) {
	return (value & ~0x00600000u) | (((ps_word >> 30u) & 0x3u) << 21u);
}
uint32_t MappingValue(uint32_t value, uint32_t ps_word, uint32_t gs_word) {
	const uint32_t flat = ((ps_word & 0x00400000u) != 0 || (ps_word & 0x01000000u) != 0) ? 0x00000400u : 0u;
	value               = (value & ~0x0000001fu) | ((gs_word >> 8u) & 0x1fu);
	value               = (value & ~0x00000400u) | flat;
	return DefaultValue(value, ps_word);
}
uint32_t DefaultMappingValue(uint32_t value, uint32_t ps_word) {
	return DefaultValue(value & ~0x0000041fu, ps_word);
}
uint32_t F16Value(uint32_t ps_word, const uint32_t* gs_word) {
	uint32_t value = (ps_word << 4u) & 0x03000000u;
	if (gs_word == nullptr) {
		value |= 0x00180020u;
	} else {
		const uint32_t common = ps_word & *gs_word;
		value &= 0xfff7ffdfu;
		value |= (common >> 15u) & 0x20u;
		value ^= 0x00080020u;
		value &= ~0x00100000u;
		value |= (~common >> 1u) & 0x00100000u;
	}
	return DefaultValueHi(value, ps_word);
}
uint32_t NonF16Value(uint32_t ps_word, const uint32_t* gs_word) {
	return ((ps_word & 0x01000000u) != 0 || gs_word == nullptr) ? 0x20u : 0u;
}
uint32_t TwoBitField(uint32_t value, uint32_t field, uint32_t shift) {
	const uint32_t mask = 0x3u << shift;
	return (value & ~mask) | ((field & 0x3u) << shift);
}
uint32_t FinalMask(uint32_t flags, uint32_t source, uint32_t mask) {
	flags = (flags & 0xffffffe0u) | ((mask >> 8u) & 0x1fu);
	return (flags & 0xfffffbffu) | ((source & 0x400000u) != 0 ? 0x400u : ((source >> 14u) & 0x400u));
}

// (regs[32], gs, ps). Version 2 is sceAgcCreateInterpolantMapping's newer form.
Action InterpolantMapping(const uint64_t* a, uint64_t* r, bool v2) {
	std::array<ShaderRegister, 32> regs;
	for (uint32_t i = 0; i < 32; i++) regs[i] = {Pm4::SPI_PS_INPUT_CNTL_0 + i, i};
	GuestShader ps, gs;
	if (a[0] == 0) return Ret(r, kOk);
	if (a[2] == 0 || !ReadStruct(a[2], &ps) || ps.num_input_semantics == 0 || ps.input_semantics == 0 ||
	    !ReadStruct(a[1], &gs)) {
		WriteBytes(a[0], regs.data(), sizeof(regs));
		return Ret(r, kOk);
	}
	const uint32_t        inputs = std::min(ps.num_input_semantics, 32u);
	std::vector<uint32_t> ps_words(inputs), gs_words(gs.output_semantics != 0 ? gs.num_output_semantics : 0);
	ReadDwords(ps.input_semantics, ps_words.data(), ps_words.size());
	if (!ReadDwords(gs.output_semantics, gs_words.data(), gs_words.size())) gs_words.clear();
	const auto find = [&](uint32_t semantic) -> const uint32_t* {
		for (const auto& w: gs_words)
			if ((w & 0xffu) == (semantic & 0xffu)) return &w;
		return nullptr;
	};
	for (uint32_t i = 0; i < inputs; i++) {
		const uint32_t  source = ps_words[i];
		const uint32_t* gs_w   = find(source);
		uint32_t        value  = 0;
		if (!v2) {
			value = (source & 0x00300000u) != 0 ? F16Value(source, gs_w) : NonF16Value(source, gs_w);
			value = gs_w == nullptr ? DefaultMappingValue(value, source) : MappingValue(value, source, *gs_w);
		} else {
			const bool     has_mask = gs_w != nullptr;
			const uint32_t mask     = has_mask ? *gs_w : 0u;
			const uint32_t mode     = (source >> 20u) & 0x3u;
			if (mode == 0) {
				value = (((source >> 24u) & 0x1u) | (has_mask ? 0u : 1u)) << 5u;
				value = TwoBitField(value, source >> 28u, 8u);
			} else {
				value = ((source << 4u) & 0x03000000u) + 0x80000u;
				if (mode == 2) {
					value &= 0xffefffdfu;
					value |= has_mask ? ((~(mask & source) >> 16u) & 0x20u) : 0x20u;
					value = TwoBitField(value, source >> 30u, 8u);
					value = TwoBitField(value, source >> 30u, 21u);
				} else {
					if (has_mask) {
						const uint32_t masked = mask & source;
						value = (value & 0xffffffdfu) | ((masked >> 15u) & 0x20u);
						value ^= 0x20u;
						value = (value & 0xffefffffu) | ((~masked >> 1u) & 0x100000u);
						value = TwoBitField(value, source >> 28u, 8u);
					} else {
						value |= 0x100020u;
						value = TwoBitField(value, source >> 28u, 8u);
					}
					value = TwoBitField(value, source >> 30u, 21u);
				}
			}
			value = has_mask ? FinalMask(value, source, mask) : (value & 0xfffffbe0u);
		}
		regs[i].value = value;
	}
	WriteBytes(a[0], regs.data(), sizeof(regs));
	return Ret(r, kOk);
}
HLE(AgcCreateInterpolantMapping) {
	return InterpolantMapping(a, r, false);
}
HLE(AgcCreateInterpolantMapping2) {
	return InterpolantMapping(a, r, true);
}

// --- Packet helpers ---

HLE(AgcGetDataPacketPayloadAddress) { // (uint32_t** addr, cmd, int type)
	if (a[0] == 0) return Ret(r, kOk);
	uint64_t payload = a[1] + 8;
	if (static_cast<int32_t>(a[2]) == 0) {
		payload = (~Read32(a[1]) & 0x3fff0000u) != 0 ? a[1] + 4 : 0;
	}
	Write64(a[0], payload);
	return Ret(r, kOk);
}

HLE(AgcGetDataPacketPayloadRange) { // (MemoryRange* {base, size}, cmd, int type)
	if (a[0] == 0 || a[1] == 0) return Ret(r, kOk);
	const uint32_t id       = Read32(a[1]);
	uint64_t       range[2] = {a[1] + 8, static_cast<uint64_t>((id >> 14u) & 0xfffcu)};
	if (static_cast<int32_t>(a[2]) == 0) {
		if ((~id & 0x3fff0000u) == 0) {
			range[0] = range[1] = 0;
		} else {
			range[0] = a[1] + 4;
			range[1] += 4;
		}
	}
	WriteBytes(a[0], range, sizeof(range));
	return Ret(r, kOk);
}

HLE(AgcWriteDataPatchSetAddressOrOffset) { // (cmd, address_or_offset)
	uint32_t dw[4];
	if (!ReadDwords(a[0], dw, 4) || PacketOp(dw[0]) != Pm4::IT_WRITE_DATA) return Ret(r, kErrInvalidPacket);
	dw[2] = Lo(a[1]);
	dw[3] = Hi(a[1]);
	WriteDwords(a[0] + 8, dw + 2, 2);
	return Ret(r, kOk);
}

HLE(AgcJumpPatchSetTarget) { // (cmd, target, size_in_dwords)
	uint32_t dw[4];
	if (!ReadDwords(a[0], dw, 4) || PacketOp(dw[0]) != Pm4::IT_INDIRECT_BUFFER) return Ret(r, kErrInvalidPacket);
	dw[1] = (dw[1] & 0x3u) | (Lo(a[1]) & ~0x3u);
	dw[2] = Hi(a[1]);
	dw[3] = (dw[3] & 0xfff00000u) | (U32(a[2]) & 0xfffffu);
	WriteDwords(a[0], dw, 4);
	return Ret(r, kOk);
}

// (cmd, cache_policy, target, size_in_dwords, ...): the jump's cache policy too.
HLE(AgcJumpPatchSetTarget_0300) {
	uint32_t dw[4];
	if (!ReadDwords(a[0], dw, 4) || PacketOp(dw[0]) != Pm4::IT_INDIRECT_BUFFER) return Ret(r, kErrInvalidPacket);
	dw[1] = (dw[1] & 0x3u) | (Lo(a[2]) & 0xfffffffcu);
	dw[2] = Hi(a[2]);
	dw[3] = (dw[3] & 0xcff00000u) | ((U32(a[1]) & 0x3u) << 28u) | (U32(a[3]) & 0xfffffu);
	WriteDwords(a[0], dw, 4);
	return Ret(r, kOk);
}

HLE(AgcSuspendPoint) {
	return GpuSuspendPoint() ? Ret(r, kOk) : Action::Block;
}

// sceAgcDcbContextStateOp: the operation rides on a NOP (R_CONTEXT_STATE) the command processor
// applies; the native save and restore packets become NOPs of their sizes.
uint32_t ContextStateOpSizeDw(uint32_t operation) {
	switch (operation) {
		case 0: return 5;           // Clear
		case 1: case 2: return 27;  // Push, Pop
		case 3: return 32;          // PushClear
		default: return 0;
	}
}
HLE(AgcDcbContextStateOp) { // (buf, operation)
	const uint32_t operation = U32(a[1]);
	const uint32_t size      = ContextStateOpSizeDw(operation);
	if (a[0] == 0 || size == 0) return Ret(r, 0);
	std::vector<uint32_t> dw;
	const auto append = [&](uint32_t segment) {
		const size_t at = dw.size();
		dw.resize(at + segment, 0u);
		if (at == 0) {
			dw[0] = Pm4Header(segment, Pm4::IT_NOP, Pm4::R_CONTEXT_STATE);
			dw[1] = operation;
		} else {
			dw[at] = Pm4Header(segment, Pm4::IT_NOP, Pm4::R_ZERO);
		}
	};
	const auto save_restore = [&] {
		append(5);
		append(8);
		append(9);
	};
	switch (operation) {
		case 0: append(5); break;
		case 1: save_restore(); append(3); append(2); break;
		case 2: append(3); save_restore(); append(2); break;
		case 3: save_restore(); append(3); append(2); append(5); break;
		default: break;
	}
	return Emit(a, dw, r);
}
HLE(AgcDcbContextStateOpGetSize) {
	return Ret(r, 4ull * ContextStateOpSizeDw(U32(a[0])));
}

HLE(AgcGetIsTrinityMode) { // (uint8_t* result): this build is never a PS5 Pro
	if (a[0] != 0) {
		const uint8_t zero = 0;
		WriteBytes(a[0], &zero, 1);
	}
	return Ret(r, 0);
}

// --- AgcDriver ---

constexpr uint32_t kWorkloadStreamMin = 1, kWorkloadStreamMax = 31, kWorkloadIdMax = 63, kWorkloadActiveMax = 63;
uint32_t g_workload_streams = 0; // registered streams, by bit
uint64_t g_workload_slots   = 0; // the streams' masks, which the workload packets' ATOMIC_MEM update

HLE(AgcDriverRegisterWorkloadStream) { // (stream_id, stream)
	const uint32_t id = U32(a[0]);
	if (id < kWorkloadStreamMin || id > kWorkloadStreamMax || (g_workload_streams & (1u << id)) != 0) {
		return Ret(r, kErrDriverInvalidValue);
	}
	if (a[1] == 0) return Ret(r, kErrDriverInvalidArgument);
	g_workload_streams |= 1u << id;
	return Ret(r, kOk);
}
HLE(AgcDriverNoResourceRegistration) {
	return Ret(r, kNoResourceRegistration);
}
HLE(AgcDriverQueryResourceRegistrationUserMemoryRequirements) { // (uint64_t* size)
	if (a[0] != 0) Write64(a[0], 0);
	return Ret(r, kNoResourceRegistration);
}
HLE(AgcDriverAgrSubmit) { // the AGR queue is never set up
	return Ret(r, kErrDriverFailed);
}
HLE(AgcDriverSubmitMultiAcbs) { // (queue, acbs*, sizes*, count)
	const uint32_t count = U32(a[3]);
	if (count == 0) return Ret(r, kErrDriverEmptySubmit);
	if (a[1] == 0 || a[2] == 0) return Ret(r, kErrKernelInval);
	for (uint32_t i = 0; i < count; i++) {
		const uint64_t acb  = Read64(a[1] + 8ull * i);
		const uint32_t size = Read32(a[2] + 4ull * i);
		if (acb != 0 && size != 0) GpuSubmit(acb, size, U32(a[0]), true);
	}
	return Ret(r, kOk);
}
HLE(AgcDriverGetEqContextId) { // (KernelEvent*): the data's upper bits
	return Ret(r, static_cast<uint32_t>(Read64(a[0] + 16) >> 16u));
}
HLE(AgcDriverSetTFRing) { // (base, size)
	return Ret(r, kOk);
}
HLE(AgcDriverSetHsOffchipParam) {
	return Ret(r, kOk);
}
HLE(AgcDebugRaiseException) {
	return Ret(r, kErrDriverFailed);
}

// --- Builders ---

HLE(AgcCbNop) { // (buf, size_in_dwords): only the header is written
	const uint32_t size = U32(a[1]);
	if (a[0] == 0 || size == 0) return Ret(r, 0);
	return Emit(a, {Pm4Header(size, Pm4::IT_NOP, Pm4::R_ZERO)}, r, size);
}
HLE(AgcCbNopGetSize) {
	return Ret(r, static_cast<uint32_t>(4u * U32(a[0])));
}

HLE(AgcCbDispatch) { // (buf, x, y, z, modifier)
	return Emit(a, {Pm4Header(5, Pm4::IT_DISPATCH_DIRECT, 0u), U32(a[1]), U32(a[2]), U32(a[3]), (U32(a[4]) & 0xa038u) | 0x41u}, r);
}
HLE(AgcCbDispatchGetSize) {
	return Ret(r, 20);
}

constexpr uint32_t kBranchDw = 14;

void BranchTarget(uint32_t* words, uint64_t address, uint32_t cache_policy, uint32_t size_in_dwords) {
	words[0] = (words[0] & 0x3u) | (Lo(address) & ~0x3u);
	words[1] = Hi(address);
	words[2] = (words[2] & 0xcff00000u) | (size_in_dwords & 0xfffffu) | ((cache_policy & 0x3u) << 28u);
}

// (buf, mode, compare_function, compare_addr, mask, reference, cache_policy1, buffer1, size1,
// cache_policy2, buffer2, size2): a 14-dword INDIRECT_BUFFER that runs one of two buffers.
HLE(AgcCbBranch) {
	if (a[0] == 0) return Ret(r, 0);
	const uint64_t compare = a[3], mask = a[4], reference = a[5];
	const uint64_t then_buffer = StackArg(7), else_buffer = StackArg(10);
	std::vector<uint32_t> dw(kBranchDw, 0u);
	dw[0] = Pm4Header(kBranchDw, Pm4::IT_INDIRECT_BUFFER, 0u);
	dw[1] = (U8(a[1]) & 0x3u) | ((U8(a[2]) & 0x7u) << 8u);
	dw[2] = Lo(compare) & 0xfffffff8u;
	dw[3] = Hi(compare);
	dw[4] = Lo(mask);
	dw[5] = Hi(mask);
	dw[6] = Lo(reference);
	dw[7] = Hi(reference);
	if (then_buffer != 0) BranchTarget(dw.data() + 8, then_buffer, U8(StackArg(6)), U32(StackArg(8)));
	if (else_buffer != 0) BranchTarget(dw.data() + 11, else_buffer, U8(StackArg(9)), U32(StackArg(11)));
	return Emit(a, dw, r);
}
HLE(AgcCbBranchGetSize) {
	return Ret(r, 4ull * kBranchDw);
}
HLE(AgcBranchPatchSetThenTarget) { // (cmd, cache_policy, target, size_in_dwords)
	uint32_t dw[kBranchDw];
	if (!ReadDwords(a[0], dw, kBranchDw) || PacketOp(dw[0]) != Pm4::IT_INDIRECT_BUFFER) return Ret(r, kErrInvalidPacket);
	BranchTarget(dw + 8, a[2], U8(a[1]), U32(a[3]));
	WriteDwords(a[0] + 32, dw + 8, 3);
	return Ret(r, kOk);
}

constexpr uint64_t kMaxPayloadDw = 1u << 22u; // larger payloads are refused, not read

HLE(AgcCbSetShRegisterRangeDirect) { // (buf, offset, values, num_values)
	const uint32_t num = U32(a[3]);
	if (a[0] == 0 || num > kMaxPayloadDw) return Ret(r, 0);
	std::vector<uint32_t> dw {Pm4Header(num + 2, Pm4::IT_SET_SH_REG, 0u), U32(a[1]) & 0xffffu};
	if (a[2] != 0) {
		dw.resize(2ull + num);
		ReadDwords(a[2], dw.data() + 2, num);
	}
	return Emit(a, dw, r, 2ull + num);
}
HLE(AgcCbSetShRegisterRangeDirectGetSize) {
	return Ret(r, static_cast<uint32_t>(4u * U32(a[0]) + 8u));
}

// set_registers_direct: one packet per run of consecutive offsets; the result is the first.
Action SetRegistersDirect(const uint64_t* a, uint64_t* r, uint32_t op) {
	const uint32_t num = U32(a[2]);
	if (num == 0) return Ret(r, 0);
	Regs regs;
	if (a[0] == 0 || num > kMaxPayloadDw || !ReadRegs(a[1], num, &regs)) return Ret(r, 0);
	std::vector<uint32_t> dw;
	for (uint32_t start = 0; start < num;) {
		uint32_t end = start + 1;
		while (end < num && regs[end].offset == regs[end - 1].offset + 1u) end++;
		dw.push_back(Pm4Header(end - start + 2u, op, 0u));
		dw.push_back(regs[start].offset & 0xffffu);
		for (uint32_t i = start; i < end; i++) dw.push_back(regs[i].value);
		start = end;
	}
	return Emit(a, dw, r);
}
HLE(AgcCbSetShRegistersDirect) { // (buf, regs, num_regs)
	return SetRegistersDirect(a, r, Pm4::IT_SET_SH_REG);
}
HLE(AgcCbSetShRegistersDirectGetSize) {
	return Ret(r, static_cast<uint32_t>(12u * U32(a[0])));
}
HLE(AgcCbSetUcRegistersDirect) {
	return SetRegistersDirect(a, r, Pm4::IT_SET_UCONFIG_REG);
}

// (buf, action, gcr_cntl, dst, cache_policy, Label* address, data_sel, data, gds_offset, gds_size,
// interrupt, interrupt_ctx_id)
HLE(AgcCbReleaseMem) {
	if (a[0] == 0) return Ret(r, 0);
	const uint8_t  action = U8(a[1]), dst = U8(a[3]), cache_policy = U8(a[4]);
	const uint8_t  data_sel = U8(StackArg(6)), interrupt = U8(StackArg(10));
	uint32_t       gcr     = static_cast<uint16_t>(a[2]);
	uint64_t       address = a[5], data = StackArg(7);
	if ((gcr & 0x300u) == 0x100u) gcr |= 0x200u;
	if ((interrupt & 0x7u) == 4u) {
		address = data = 0;
	} else if ((data_sel & 0x7u) == 5u) {
		data = static_cast<uint16_t>(StackArg(8)) | (static_cast<uint64_t>(static_cast<uint16_t>(StackArg(9))) << 16u);
	}
	const uint32_t event_index = action >= 0x2fu ? 6u : 5u;
	return Emit(a,
	            {Pm4Header(8, Pm4::IT_RELEASE_MEM, 0),
	             (action & 0x3fu) | (event_index << 8u) | ((gcr & 0xfffu) << 12u) | ((cache_policy & 0x3u) << 25u),
	             ((dst & 0x3u) << 16u) | ((interrupt & 0x7u) << 24u) | ((data_sel & 0x7u) << 29u), Lo(address) & 0xfffffffcu,
	             Hi(address), Lo(data), Hi(data), U32(StackArg(11)) & 0x07ffffffu},
	            r);
}
HLE(AgcCbQueueEndOfPipeActionGetSize) {
	return Ret(r, 32);
}

// AgcDcbAcquireMem's packet.
std::array<uint32_t, 8> AcquireMemPacket(uint8_t engine, uint32_t cb_db_op, uint32_t gcr_cntl, uint64_t base, uint64_t size_bytes, uint32_t poll_cycles) {
	constexpr uint64_t kAddressMask = 0xffffffffffffull;
	uint64_t           vaddr        = base;
	// A DB flush (DB_ACTION_ENA) is global: DB_DEST_BASE_ENA over the whole address range,
	// GL1_RANGE and GL2_RANGE drop their range bit, and a ranged GLI_INV invalidates all.
	if ((cb_db_op & 0x04000000u) != 0u) {
		cb_db_op |= 0x4000u;
		vaddr      = 0x100u;
		size_bytes = kAddressMask;
		gcr_cntl   = (gcr_cntl & ~0x100bu) | std::min(gcr_cntl & 3u, 1u);
	}
	// The byte range in 256-byte units, bounded by the 48-bit address space.
	const uint64_t size = std::min((((vaddr & 0xffu) + size_bytes) & kAddressMask) + 0xffu, (kAddressMask & ~uint64_t {0xff}) - vaddr) >> 8u;
	gcr_cntl |= (gcr_cntl & 0x4000u) << 1u; // GL2_INV adds GL2_WB
	return {Pm4Header(8, Pm4::IT_ACQUIRE_MEM, 0u),
	        (static_cast<uint32_t>(engine) << 31u) | (cb_db_op & 0x06007fc0u),
	        static_cast<uint32_t>(size),
	        static_cast<uint32_t>((size >> 32u) & 0xffu),
	        static_cast<uint32_t>(vaddr >> 8u),
	        static_cast<uint32_t>(vaddr >> 40u),
	        std::min(poll_cycles >> 4u, 0xffffu),
	        gcr_cntl & 0x7ffffu};
}

HLE(AgcAcbResetQueue) { // (buf, op)
	if (a[0] == 0) return Ret(r, 0);
	const uint32_t        op = U32(a[1]);
	std::vector<uint32_t> dw {Pm4Header(3, Pm4::IT_SET_UCONFIG_REG, 0u), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                          Pm4::USERDATA_TAG_RESET_QUEUE | op};
	// Cache flushes: 0x40 invalidates the instruction and scalar caches and writes the scalar one
	// back; 0x100 instead invalidates every cache and writes GL2 back.
	if ((op & 0x140u) != 0u) {
		const auto acquire = AcquireMemPacket(0, 0, (op & 0x100u) != 0u ? 0xc3a1u : 0xc1u, 0, 0, 0);
		dw.insert(dw.end(), acquire.begin(), acquire.end());
	}
	return Emit(a, dw, r);
}

// (buf, op, state): the marker carries the operations; caches flush, the rest reset.
HLE(AgcDcbResetQueue) {
	namespace Op = Pm4::ResetQueueOp;
	if (a[0] == 0) return Ret(r, 0);
	const uint32_t        op = U32(a[1]);
	std::vector<uint32_t> dw {Pm4Header(3, Pm4::IT_SET_UCONFIG_REG, 1u), Pm4::SQ_THREAD_TRACE_USERDATA_2, Pm4::USERDATA_TAG_RESET_QUEUE | op};
	const auto emit = [&](uint32_t bit, std::initializer_list<uint32_t> words) {
		if ((op & bit) != 0) dw.insert(dw.end(), words);
	};
	emit(Op::InstanceCount, {Pm4Header(2, Pm4::IT_NUM_INSTANCES, 0u), 1});
	emit(Op::IndexAttributes, {Pm4Header(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u), 0x20000000u | Pm4::VGT_INDEX_TYPE, 0x480,
	                           Pm4Header(3, Pm4::IT_INDEX_BASE, 0u), 0, 0, Pm4Header(2, Pm4::IT_INDEX_BUFFER_SIZE, 0u), 0xffffffffu});
	emit(Op::BaseIndirectPointers, {Pm4Header(4, Pm4::IT_SET_BASE, 0u) | 2u, 1, 0, 0, Pm4Header(4, Pm4::IT_SET_BASE, 0u), 1, 0, 0});
	// GL2 writeback and invalidation of every cache over the whole address space.
	emit(Op::FlushCaches, {Pm4Header(8, Pm4::IT_ACQUIRE_MEM, 0u), 0x86007fc0u, 0xfffffffeu, 0xff, 1, 0, 0x19, 0xc3e1});
	return Emit(a, dw, r);
}

// write_workload_atomic: an ATOMIC_MEM on the stream's slot (a DCB runs it on the PFP).
void WorkloadAtomic(std::vector<uint32_t>& dw, bool compute, uint32_t atomic, uint32_t stream, uint64_t value) {
	if (g_workload_slots == 0) g_workload_slots = AllocObject(8ull * (kWorkloadStreamMax + 1));
	const uint64_t slot = g_workload_slots + 8ull * stream;
	dw.insert(dw.end(), {Pm4Header(9, Pm4::IT_ATOMIC_MEM, 0u), atomic | 0x200u | (compute ? 0u : 0x40000000u), Lo(slot), Hi(slot),
	                     Lo(value), Hi(value), 0, 0, 0});
}

// (buf, stream_id, workload_ids, workload_count)
Action SetWorkloadsActive(const uint64_t* a, uint64_t* r, bool compute) {
	const uint32_t stream = U32(a[1]), count = U32(a[3]);
	if (a[0] == 0 || a[2] == 0 || count == 0 || count > kWorkloadActiveMax || stream < kWorkloadStreamMin ||
	    stream > kWorkloadStreamMax || (g_workload_streams & (1u << stream)) == 0) {
		return Ret(r, 0);
	}
	std::vector<uint32_t> ids(count);
	if (!ReadDwords(a[2], ids.data(), count)) return Ret(r, 0);
	uint64_t mask = 0;
	for (const uint32_t id: ids) {
		if (id > kWorkloadIdMax || (mask & (1ull << id)) != 0) return Ret(r, 0);
		mask |= 1ull << id;
	}
	const uint32_t        user_r = compute ? 0u : 1u;
	std::vector<uint32_t> dw {Pm4Header(4, Pm4::IT_SET_UCONFIG_REG, user_r), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                          Pm4::USERDATA_TAG_WORKLOAD_ACTIVE | stream, Lo(mask),
	                          // WRITE_DATA puts the mask's high dword into SQ_THREAD_TRACE_USERDATA_3.
	                          Pm4Header(5, Pm4::IT_WRITE_DATA, user_r), 0x06010000u, 0xc343u, 0, Hi(mask)};
	WorkloadAtomic(dw, compute, 0x67u, stream, mask); // the swap replaces the stream's mask
	return Emit(a, dw, r);
}
// (buf, stream_id, workload_id)
Action SetWorkloadComplete(const uint64_t* a, uint64_t* r, bool compute) {
	const uint32_t stream = U32(a[1]), id = U32(a[2]);
	if (a[0] == 0 || stream < kWorkloadStreamMin || stream > kWorkloadStreamMax || id > kWorkloadIdMax ||
	    (g_workload_streams & (1u << stream)) == 0) {
		return Ret(r, 0);
	}
	std::vector<uint32_t> dw {Pm4Header(3, Pm4::IT_SET_UCONFIG_REG, compute ? 0u : 1u), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                          Pm4::USERDATA_TAG_WORKLOAD_COMPLETE | (id << 5u) | stream};
	WorkloadAtomic(dw, compute, 0x75u, stream, ~(1ull << id)); // the AND clears the workload's bit
	return Emit(a, dw, r);
}
HLE(AgcDcbSetWorkloadsActive) { return SetWorkloadsActive(a, r, false); }
HLE(AgcAcbSetWorkloadsActive) { return SetWorkloadsActive(a, r, true); }
HLE(AgcDcbSetWorkloadComplete) { return SetWorkloadComplete(a, r, false); }
HLE(AgcAcbSetWorkloadComplete) { return SetWorkloadComplete(a, r, true); }

// (buf, ShaderRegister reg): the register comes in one 64-bit argument, offset in the low half.
Action SetRegisterDirect(const uint64_t* a, uint64_t* r, uint32_t op) {
	return Emit(a, {Pm4Header(3, op, 0u), Lo(a[1]) & 0xffffu, Hi(a[1])}, r);
}
HLE(AgcDcbSetShRegisterDirect) { return SetRegisterDirect(a, r, Pm4::IT_SET_SH_REG); }
HLE(AgcDcbSetCxRegisterDirect) { return SetRegisterDirect(a, r, Pm4::IT_SET_CONTEXT_REG); }
HLE(AgcDcbSetUcRegisterDirect) { return SetRegisterDirect(a, r, Pm4::IT_SET_UCONFIG_REG); }
HLE(AgcReturn12) { // the size of a three-dword packet
	return Ret(r, 12);
}

// (buf, regs, num_regs)
HLE(AgcDcbSetCxRegistersIndirect) { return Emit(a, IndirectPacket(a[1], U32(a[2]), Indirect::Cx), r); }
HLE(AgcDcbSetShRegistersIndirect) { return Emit(a, IndirectPacket(a[1], U32(a[2]), Indirect::Sh), r); }
HLE(AgcDcbSetUcRegistersIndirect) { return Emit(a, IndirectPacket(a[1], U32(a[2]), Indirect::Uc), r); }
HLE(AgcDcbSetRegistersIndirectGetSize) {
	return Ret(r, 4ull * kRegIndirectDw);
}

HLE(AgcDcbSetIndexSize) { // (buf, index_size, cache_policy)
	return Emit(a, {Pm4Header(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u), 0x20000000u | Pm4::VGT_INDEX_TYPE, 0x400u | (U8(a[1]) & 0x3u) | ((U8(a[2]) & 0x3u) << 6u)}, r);
}
HLE(AgcDcbSetIndexSize_0600) { // (buf, index_size, cache_policy, flag)
	return Emit(a, {0xc0017a00u, 0x20000243u, 0x400u | (U32(a[1]) & 0x3u) | ((U32(a[2]) & 0x3u) << 6u) | ((U32(a[3]) & 0x1u) << 14u)}, r);
}
HLE(AgcDcbSetIndexBuffer) { // (buf, index_addr)
	return Emit(a, {Pm4Header(3, Pm4::IT_INDEX_BASE, 0u), Lo(a[1]), Hi(a[1])}, r);
}
HLE(AgcDcbSetIndexCount) { // (buf, index_count)
	return Emit(a, {Pm4Header(2, Pm4::IT_INDEX_BUFFER_SIZE, 0u), std::max(U32(a[1]), 1u)}, r);
}
HLE(AgcDcbSetNumInstances) { // (buf, num_instances)
	return Emit(a, {Pm4Header(2, Pm4::IT_NUM_INSTANCES, 0u), U32(a[1])}, r);
}
HLE(AgcReturn8) {
	return Ret(r, 8);
}

// decode_draw_index_initiator and the indirect-draw helpers
uint32_t DrawInitiator(uint64_t modifier) {
	return (modifier & (1ull << 32u)) != 0 ? 0u : (Lo(modifier) >> 3u) & 0x20u;
}
uint32_t IndirectInitiator(uint64_t modifier) {
	return (modifier & (1ull << 32u)) == 0 ? ((Lo(modifier) >> 3u) & 0x20u) | 2u : 2u;
}
uint32_t ModifierBits(uint32_t modifier, uint32_t start, uint32_t count) {
	return (modifier >> start) & ((1u << count) - 1u);
}
uint32_t IndirectSgprBase(uint32_t modifier) {
	const uint32_t stage = modifier >> 29u;
	return ((stage == 3u || stage == 5u) ? 0x80u : 0u) + 0x8cu;
}
uint64_t IndirectPatchOffsets(uint64_t modifier, bool indexed) {
	const uint32_t low  = Lo(modifier);
	const uint32_t base = IndirectSgprBase(low);
	uint64_t       base_vtx_loc = (low & 0x1u) != 0 ? base + ModifierBits(low, 9u, 5u) : 0x280u;
	const uint64_t start_inst_loc = (low & 0x4u) != 0 ? base + ModifierBits(low, 19u, 5u) : 0x280u;
	if (indexed && (low & 0x2u) != 0) base_vtx_loc |= static_cast<uint64_t>(base + ModifierBits(low, 14u, 5u)) << 16u;
	return base_vtx_loc | (start_inst_loc << 32u);
}

constexpr uint32_t kDrawIndexIndirectMultiTag = 0xc6000005u; // AGC_DRAW_INDEX_IND_MULTI_BEGIN_TAG
constexpr uint32_t kDrawIndexMultiInstTag     = 0xc6000006u;
constexpr uint32_t kDrawIndirectMultiTag      = 0xc6000008u;
constexpr uint32_t kDrawEndTag                = 0xc6000000u;
constexpr uint32_t kWaitBegin32Tag            = 0xc8010000u;
constexpr uint32_t kWaitBegin64Tag            = 0xc8020000u;
constexpr uint32_t kWaitEndTag                = 0xc8000000u;
constexpr uint32_t kSemaphoreSignalTag        = 0xc9010000u;
constexpr uint32_t kSemaphoreWaitTag          = 0xc9020000u;
constexpr uint32_t kSemaphoreEndTag           = 0xc9000000u;
constexpr uint32_t kWaitBeginDw               = 4u;
constexpr uint32_t kInternalDw                = 3u;

// write_agc_internal_data_packet: driver user data, R = 1 in a DCB and 0 in an ACB.
void InternalPacket(std::vector<uint32_t>& dw, uint32_t tag, uint32_t r = 1u) {
	dw.insert(dw.end(), {Pm4Header(kInternalDw, Pm4::IT_SET_UCONFIG_REG, r), Pm4::SQ_THREAD_TRACE_USERDATA_2, tag});
}
// allocate_tagged_draw: a begin tag naming the draw, the draw, and the end tag.
Action TaggedDraw(const uint64_t* a, uint64_t* r, uint32_t tag, std::initializer_list<uint32_t> draw) {
	std::vector<uint32_t> dw;
	InternalPacket(dw, tag);
	dw.insert(dw.end(), draw);
	InternalPacket(dw, kDrawEndTag);
	return Emit(a, dw, r);
}

HLE(AgcDcbDrawIndex) { // (buf, index_count, index_addr, modifier)
	const uint32_t count = U32(a[1]);
	return Emit(a, {Pm4Header(6, Pm4::IT_DRAW_INDEX_2, 0u), count == 0 ? 1u : count, Lo(a[2]), Hi(a[2]), count, DrawInitiator(a[3])}, r);
}
HLE(AgcDcbDrawIndexGetSize) {
	return Ret(r, 24);
}
HLE(AgcDcbDrawIndexMultiInstanced) { // (buf, instance_count, object_ids, index_addr, index_count, modifier)
	const uint32_t count = U32(a[4]);
	return TaggedDraw(a, r, kDrawIndexMultiInstTag,
	                  {Pm4Header(9, Pm4::IT_DRAW_INDEX_MULTI_INST, 0u), U32(a[1]), Lo(a[2]), Hi(a[2]), std::max(count, 1u), Lo(a[3]),
	                   Hi(a[3]), count, DrawInitiator(a[5]) | 0x80u});
}
HLE(AgcDcbDrawIndexMultiInstancedGetSize) {
	return Ret(r, (9u + 2u * kInternalDw) * 4u);
}
HLE(AgcDcbDrawIndexAuto) { // (buf, index_count, modifier)
	return Emit(a, {Pm4Header(3, Pm4::IT_DRAW_INDEX_AUTO, 0u), U32(a[1]), DrawInitiator(a[2]) | 0x2u}, r);
}
HLE(AgcDcbDrawIndexOffset) { // (buf, index_offset, index_count, modifier)
	const uint32_t count = U32(a[2]);
	return Emit(a, {Pm4Header(5, Pm4::IT_DRAW_INDEX_OFFSET_2, 0u), count == 0 ? 1u : count, U32(a[1]), count, DrawInitiator(a[3])}, r);
}
HLE(AgcReturn20) {
	return Ret(r, 20);
}
HLE(AgcDcbSetBaseIndirectArgs) { // (buf, shader_type, indirect_base_addr)
	return Emit(a, {Pm4Header(4, Pm4::IT_SET_BASE, 0u) | (U32(a[1]) << 1u), 1u, Lo(a[2]) & ~0x7u, Hi(a[2])}, r);
}
HLE(AgcDcbDrawIndexIndirect) { // (buf, data_offset_in_bytes, modifier)
	// Single indexed draws keep the index-offset enable in word 3, bit 28.
	const uint64_t offsets = IndirectPatchOffsets(a[2], true) | ((a[2] & 0x2ull) << 59u);
	return Emit(a, {Pm4Header(5, Pm4::IT_DRAW_INDEX_INDIRECT, 0u), U32(a[1]), Lo(offsets), Hi(offsets), DrawInitiator(a[2])}, r);
}
HLE(AgcDcbDrawIndirect) {
	const uint64_t offsets = IndirectPatchOffsets(a[2], false);
	return Emit(a, {Pm4Header(5, Pm4::IT_DRAW_INDIRECT, 0u), U32(a[1]), Lo(offsets), Hi(offsets), IndirectInitiator(a[2])}, r);
}

// (buf, data_offset_in_bytes, count_indirect, max_count_or_count, count_addr, stride, modifier)
Action DrawIndirectMulti(const uint64_t* a, uint64_t* r, bool indexed) {
	const uint64_t modifier = StackArg(6);
	const uint32_t low      = Lo(modifier);
	const uint32_t base     = IndirectSgprBase(low);
	const uint64_t offsets  = IndirectPatchOffsets(modifier, indexed);
	const uint32_t draw_index_location = (low & 0x8u) != 0 ? base + ModifierBits(low, 24u, 5u) : 0x280u;
	// Multi indexed draws keep the index-offset enable in word 4, bit 28.
	const uint32_t control = draw_index_location | ((low & 0x10u) << 23u) | (indexed ? ((low & 0x2u) << 27u) : 0u) |
	                         ((U32(a[2]) & 0x1u) << 30u) | ((low & 0x8u) << 28u);
	return TaggedDraw(a, r, indexed ? kDrawIndexIndirectMultiTag : kDrawIndirectMultiTag,
	                  {Pm4Header(10, indexed ? Pm4::IT_DRAW_INDEX_INDIRECT_MULTI : Pm4::IT_DRAW_INDIRECT_MULTI, 0u), U32(a[1]),
	                   Lo(offsets), Hi(offsets), control, U32(a[3]), Lo(a[4]) & ~0x3u, Hi(a[4]), U32(a[5]),
	                   indexed ? DrawInitiator(modifier) : IndirectInitiator(modifier)});
}
HLE(AgcDcbDrawIndirectMulti) { return DrawIndirectMulti(a, r, false); }
HLE(AgcDcbDrawIndexIndirectMulti) { return DrawIndirectMulti(a, r, true); }
HLE(AgcDcbDrawIndirectMultiGetSize) {
	return Ret(r, (10u + 2u * kInternalDw) * 4u);
}

HLE(AgcDcbDispatchIndirect) { // (buf, data_offset_in_bytes, flags)
	return Emit(a, {Pm4Header(3, Pm4::IT_DISPATCH_INDIRECT, 0u), U32(a[1]), (U32(a[2]) & 0xa038u) | 0x41u}, r);
}
HLE(AgcAcbDispatchIndirect) { // (buf, indirect_args, modifier)
	return Emit(a, {Pm4Header(4, Pm4::IT_DISPATCH_INDIRECT, 0u), Lo(a[1]), Hi(a[1]), (U32(a[2]) & 0xa038u) | 0x41u}, r);
}
HLE(AgcReturn16) {
	return Ret(r, 16);
}

HLE(AgcDcbEventWrite) { // (buf, event_type, address)
	const uint8_t type      = U8(a[1]);
	const bool    addressed = (type & 0xfeu) == 0x38u;
	if (type == 7u || type == 15u || type == 16u) {
		return Emit(a, {Pm4Header(2, Pm4::IT_EVENT_WRITE, 0u), 0x400u | type}, r);
	}
	if (addressed) {
		return Emit(a, {Pm4Header(4, Pm4::IT_EVENT_WRITE, 0u), 0x100u | type, Lo(a[2]) & 0xfffffff8u, Hi(a[2])}, r);
	}
	return Emit(a, {Pm4Header(2, Pm4::IT_EVENT_WRITE, 0u), type & 0x3fu}, r);
}
HLE(AgcDcbEventWriteGetSize) { // (event_type)
	return Ret(r, (U8(a[0]) & 0xfeu) == 0x38u ? 16u : 8u);
}
HLE(AgcAcbEventWrite) { // (buf, event_type, address)
	const uint8_t type = U8(a[1]);
	return Emit(a, {Pm4Header(2, Pm4::IT_EVENT_WRITE, 0u), (type & 0x3fu) | (type == 7u ? 0x400u : 0u)}, r);
}
HLE(AgcAtomicMemGetSize) {
	return Ret(r, 36);
}
HLE(AgcAtomicGdsGetSize) {
	return Ret(r, 44);
}

HLE(AgcDcbAcquireMem) { // (buf, engine, cb_db_op, gcr_cntl, base, size_bytes, poll_cycles)
	const auto p = AcquireMemPacket(U8(a[1]), U32(a[2]), U32(a[3]), a[4], a[5], U32(StackArg(6)));
	return Emit(a, std::vector<uint32_t>(p.begin(), p.end()), r);
}
HLE(AgcAcbAcquireMem) { // (buf, gcr_cntl, base, size_bytes, poll_cycles)
	const auto p = AcquireMemPacket(0, 0, U32(a[1]), a[2], a[3], U32(a[4]));
	return Emit(a, std::vector<uint32_t>(p.begin(), p.end()), r);
}
HLE(AgcReturn32) {
	return Ret(r, 32);
}

HLE(AgcCondExec) { // (buf, address, num_dwords)
	return Emit(a, {Pm4Header(5, Pm4::IT_COND_EXEC, 0u), Lo(a[1]) & 0xfffffffcu, Hi(a[1]), 0, U32(a[2]) & 0x3fffu}, r);
}

HLE(AgcAcbJump) { // (buf, cache_policy, target, size_in_dwords)
	return Emit(a, {Pm4Header(4, Pm4::IT_INDIRECT_BUFFER, 0u), Lo(a[2]) & ~0x3u, Hi(a[2]), 0x0f900000u | ((U8(a[1]) & 0x3u) << 28u) | (U32(a[3]) & 0xfffffu)}, r);
}
HLE(AgcDcbJump) { // (buf, mode, cache_policy, target, size_in_dwords)
	return Emit(a, {Pm4Header(4, Pm4::IT_INDIRECT_BUFFER, 0u), Lo(a[3]) & ~0x3u, Hi(a[3]),
	                0x0f200000u | ((U8(a[2]) & 0x3u) << 28u) | ((U8(a[1]) & 0x1u) << 20u) | (U32(a[4]) & 0xfffffu)},
	            r);
}

HLE(AgcDcbRewind) { // (buf, initial_state)
	return Emit(a, {Pm4Header(2, Pm4::IT_REWIND, 0u), (U32(a[1]) & 0x1u) << 31u}, r);
}
HLE(AgcAcbRewind) { // (buf, initial_state, offload)
	return Emit(a, {Pm4Header(2, Pm4::IT_REWIND, 0u), ((U8(a[1]) & 0x1u) << 31u) | ((U8(a[2]) & 0x1u) << 24u)}, r);
}

// mem_semaphore (buf, address, mailbox, signal_type, op): the begin tag has R = 0 on both queues;
// only a DCB's end marker has R = 1. A signal pads with a NOP where a wait has its end marker.
Action MemSemaphore(const uint64_t* a, uint64_t* r, uint32_t end_r) {
	const uint64_t address = a[1];
	const uint8_t  op = U8(a[4]);
	if (op != 6u && op != 7u) return Ret(r, 0);
	const bool            signal = op == 6u;
	std::vector<uint32_t> dw {Pm4Header(kWaitBeginDw, Pm4::IT_SET_UCONFIG_REG, 0u), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                          (signal ? kSemaphoreSignalTag : kSemaphoreWaitTag) | (Hi(address) & 0xffffu), Lo(address)};
	if (signal) dw.insert(dw.end(), {Pm4Header(kInternalDw, Pm4::IT_NOP, 0u), 0, 0});
	dw.insert(dw.end(), {Pm4Header(4, Pm4::IT_MEM_SEMAPHORE, 0u), Lo(address) & ~0x7u, Hi(address),
	                     (static_cast<uint32_t>(op) << 29u) | ((U8(a[3]) & 0x1u) << 20u) | ((U8(a[2]) & 0x1u) << 16u)});
	if (!signal) InternalPacket(dw, kSemaphoreEndTag, end_r);
	return Emit(a, dw, r);
}
HLE(AgcDcbMemSemaphore) { return MemSemaphore(a, r, 1u); }
HLE(AgcAcbMemSemaphore) { return MemSemaphore(a, r, 0u); }

// (buf, perm, mode, address, num_4k_pages)
Action PrimeUtcl2(const uint64_t* a, uint64_t* r, uint32_t engine_pfp) {
	return Emit(a, {Pm4Header(5, Pm4::IT_PRIME_UTCL2, 0u), (U8(a[1]) & 0x7u) | ((U8(a[2]) & 0x1u) << 3u) | (engine_pfp << 30u),
	                Lo(a[3]) & 0xffffc000u, Hi(a[3]), U32(a[4]) & 0x3fffu},
	            r);
}
HLE(AgcDcbPrimeUtcl2) { return PrimeUtcl2(a, r, 1u); }
HLE(AgcAcbPrimeUtcl2) { return PrimeUtcl2(a, r, 0u); }

uint32_t DmaControl2(uint32_t num_bytes, uint8_t src, uint8_t dst, uint8_t wait, uint8_t confirm) {
	return (num_bytes & 0x03ffffffu) | ((src & 0x4u) << 24u) | ((dst & 0x4u) << 25u) | ((src & 0x8u) << 25u) | ((dst & 0x8u) << 26u) |
	       ((wait & 0x1u) << 30u) | (static_cast<uint32_t>(confirm & 0x1u) << 31u);
}
// (buf, dst, dst_cache_policy, dst_address_or_offset, src, src_cache_policy,
// src_address_or_offset_or_immediate, num_bytes, wait_for_previous, write_confirm)
HLE(AgcAcbDmaData) {
	const uint8_t dst = U8(a[1]), dst_cp = U8(a[2]), src = U8(a[4]), src_cp = U8(a[5]);
	uint64_t      src_address = StackArg(6);
	switch (src) {
		case 0x14: src_address = 0x30174u; break;
		case 0x24: src_address = 0x3017cu; break;
		case 0x25: src_address = 0x30184u; break;
		default: break;
	}
	return Emit(a, {Pm4Header(7, Pm4::IT_DMA_DATA, 0u), ((src_cp & 0x3u) << 13u) | ((dst & 0x3u) << 20u) | ((dst_cp & 0x3u) << 25u) | ((src & 0x3u) << 29u),
	                Lo(src_address), Hi(src_address), Lo(a[3]), Hi(a[3]), DmaControl2(U32(StackArg(7)), src, dst, U8(StackArg(8)), U8(StackArg(9)))},
	            r);
}
// (buf, engine, dst, dst_cache_policy, dst_address_or_offset, src, src_cache_policy,
// src_address_or_offset_or_immediate, num_bytes, wait_for_previous, write_confirm, block_engine)
HLE(AgcDcbDmaData) {
	const uint8_t engine = U8(a[1]), dst = U8(a[2]), dst_cp = U8(a[3]), src = U8(a[5]), src_cp = U8(StackArg(6));
	uint64_t      src_address = StackArg(7);
	switch (src) {
		case 0x14: src_address = engine == 1u ? 0x30148u : 0x30174u; break;
		case 0x24: src_address = engine == 1u ? 0x30150u : 0x3017cu; break;
		case 0x64: src_address = engine == 1u ? 0x30158u : 0x30184u; break;
		default: break;
	}
	return Emit(a, {Pm4Header(7, Pm4::IT_DMA_DATA, 0u),
	                (engine & 0x1u) | ((src_cp & 0x3u) << 13u) | ((dst & 0x3u) << 20u) | ((dst_cp & 0x3u) << 25u) | ((src & 0x3u) << 29u) |
	                    (static_cast<uint32_t>(U8(StackArg(11)) & 0x1u) << 31u),
	                Lo(src_address), Hi(src_address), Lo(a[4]), Hi(a[4]), DmaControl2(U32(StackArg(8)), src, dst, U8(StackArg(9)), U8(StackArg(10)))},
	            r);
}
HLE(AgcReturn28) {
	return Ret(r, 28);
}

// (buf, dst, dst_cache_policy, dst_address, src, src_cache_policy, src_address_or_immediate,
// item_size, write_confirm). An ACB's selectors are the packet's; a DCB's are shifted by one.
HLE(AgcAcbCopyData) {
	const uint8_t dst = U8(a[1]), src = U8(a[4]);
	return Emit(a, {Pm4Header(6, Pm4::IT_COPY_DATA, 0u),
	                (src & 0xfu) | ((dst & 0xfu) << 8u) | ((U8(a[5]) & 0x3u) << 13u) | ((U8(StackArg(7)) & 0x1u) << 16u) |
	                    ((U8(StackArg(8)) & 0x1u) << 20u) | ((U8(a[2]) & 0x3u) << 25u),
	                Lo(StackArg(6)), Hi(StackArg(6)), Lo(a[3]), Hi(a[3])},
	            r);
}
HLE(AgcDcbCopyData) {
	const uint8_t dst = U8(a[1]), src = U8(a[4]);
	return Emit(a, {Pm4Header(6, Pm4::IT_COPY_DATA, 0u),
	                ((src >> 1u) & 0xfu) | (((dst >> 1u) & 0xfu) << 8u) | ((U8(a[5]) & 0x3u) << 13u) | ((U8(StackArg(7)) & 0x1u) << 16u) |
	                    ((U8(StackArg(8)) & 0x1u) << 20u) | ((U8(a[2]) & 0x3u) << 25u) | ((src & 0x1u) << 30u),
	                Lo(StackArg(6)), Hi(StackArg(6)), Lo(a[3]), Hi(a[3])},
	            r);
}
HLE(AgcReturn24) {
	return Ret(r, 24);
}

// (buf, dst, cache_policy, address_or_offset, data, num_dwords, increment, write_confirm)
HLE(AgcAcbWriteData) {
	const uint8_t  dst = U8(a[1]);
	const uint32_t num = U32(a[5]);
	if (a[0] == 0 || a[4] == 0 || num == 0u || num > 0x3ffdu) return Ret(r, 0);
	std::vector<uint32_t> dw {Pm4Header(4u + num, Pm4::IT_WRITE_DATA, 0u),
	                          ((dst & 0xfu) << 8u) | ((U8(StackArg(6)) & 0x1u) << 16u) | ((dst == 0u ? 0u : U8(StackArg(7)) & 0x1u) << 20u) |
	                              ((U8(a[2]) & 0x3u) << 25u),
	                          Lo(a[3]), Hi(a[3])};
	dw.resize(4ull + num);
	if (!ReadDwords(a[4], dw.data() + 4, num)) return Ret(r, 0);
	return Emit(a, dw, r);
}
HLE(AgcDcbWriteData) {
	const uint8_t  dst = U8(a[1]);
	const uint32_t num = U32(a[5]);
	if (a[0] == 0 || a[4] == 0 || num > 0x3ffdu) return Ret(r, 0); // KytyPS5: 4 + num - 2 > 0x3fff
	std::vector<uint32_t> dw {Pm4Header(4u + num, Pm4::IT_WRITE_DATA, 0u),
	                          ((dst & 0x1u) << 30u) | ((dst & 0x1eu) << 7u) | ((U8(StackArg(6)) & 0x1u) << 16u) |
	                              ((dst == 0u ? 0u : U8(StackArg(7)) & 0x1u) << 20u) | ((U8(a[2]) & 0x3u) << 25u),
	                          Lo(a[3]) & ~0x3u, Hi(a[3])};
	dw.resize(4ull + num);
	if (!ReadDwords(a[4], dw.data() + 4, num)) return Ret(r, 0);
	return Emit(a, dw, r);
}
HLE(AgcDcbWriteDataGetSize) { // (num_dwords)
	return Ret(r, static_cast<uint32_t>(4u * U32(a[0]) + 16u));
}

HLE(AgcDcbStallCommandBufferParser) { // (buf)
	return Emit(a, {Pm4Header(2, Pm4::IT_PFP_SYNC_ME, 0u), 0}, r);
}

HLE(AgcDcbSetPredication) { // (buf, condition, op, wait_op, address, count_in_dwords)
	return Emit(a, {Pm4Header(4, Pm4::IT_SET_PREDICATION, 0u), ((U8(a[1]) & 0x1u) << 8u) | ((U8(a[3]) & 0x1u) << 12u) | ((U8(a[2]) & 0x7u) << 16u),
	                Lo(a[4]) & ~0xfu, Hi(a[4])},
	            r);
}

// (buf, cache_policy, buffer, buffer_size_in_bytes, reset_count, force_reset, report_and_reset,
// reporting_interval_in_100k_clocks)
HLE(AgcDcbGetLodStats) {
	return Emit(a, {Pm4Header(5, Pm4::IT_GET_LOD_STATS, 0u), U32(a[3]), Lo(a[2]) & 0xffffffc0u, Hi(a[2]),
	                ((U8(a[1]) & 0x3u) << 28u) | ((U8(StackArg(6)) & 0x1u) << 19u) | ((U8(a[5]) & 0x1u) << 18u) |
	                    ((U32(a[4]) & 0xffu) << 10u) | ((U32(StackArg(7)) & 0xffu) << 2u)},
	            r);
}

// --- Patching packets already written ---

uint32_t PatchDmaAddress(uint64_t cmd, uint64_t value, uint64_t dword) {
	uint32_t header = 0;
	if (!ReadDwords(cmd, &header, 1) || PacketOp(header) != Pm4::IT_DMA_DATA) return kErrInvalidPacket;
	const uint32_t v[2] = {Lo(value), Hi(value)};
	WriteDwords(cmd + 4 * dword, v, 2);
	return kOk;
}
HLE(AgcDmaDataPatchSetDstAddressOrOffset) { return Ret(r, PatchDmaAddress(a[0], a[1], 4)); }
HLE(AgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate) { return Ret(r, PatchDmaAddress(a[0], a[1], 2)); }

HLE(AgcGetPacketSize) { // (packet)
	return Ret(r, Pm4::PacketSizeDw(Read32(a[0])));
}
HLE(AgcSetPacketPredication) { // (packet, predication)
	const uint32_t header = Read32(a[0]);
	Write32(a[0], (header & ~1u) | (U8(a[1]) == 1 ? 1u : 0u));
	return Ret(r, kOk);
}
HLE(AgcSetNop) { // (packet)
	const uint32_t header = Read32(a[0]);
	Write32(a[0], (header & 0xffff0003u) | (Pm4::IT_NOP << 8u));
	return Ret(r, kOk);
}
HLE(AgcSetRangePredication) { // (start, end, predication): every packet header in [start, end)
	const uint32_t bit = U8(a[2]) == 1 ? 1u : 0u;
	for (uint64_t packet = a[0]; packet < a[1];) {
		uint32_t header = 0;
		if (!ReadDwords(packet, &header, 1)) break;
		Write32(packet, (header & ~1u) | bit);
		packet += 4ull * Pm4::PacketSizeDw(header);
	}
	return Ret(r, kOk);
}

// patch_packet_control_bit31
uint32_t PatchControlBit31(uint64_t cmd, uint32_t op, uint8_t value) {
	uint32_t dw[2];
	if (!ReadDwords(cmd, dw, 2) || PacketOp(dw[0]) != op) return kErrInvalidPacket;
	Write32(cmd + 4, (dw[1] & 0x7fffffffu) | (static_cast<uint32_t>(value) << 31u));
	return kOk;
}
HLE(AgcRewindPatchSetRewindState) { return Ret(r, PatchControlBit31(a[0], Pm4::IT_REWIND, U8(a[1]))); }
HLE(AgcAcquireMemSetEngine) { return Ret(r, PatchControlBit31(a[0], Pm4::IT_ACQUIRE_MEM, U8(a[1]))); }

HLE(AgcCondExecPatchSetEnd) { // (cmd, buffer): the packet skips up to `buffer`
	uint32_t dw[5];
	if (!ReadDwords(a[0], dw, 5) || PacketOp(dw[0]) != Pm4::IT_COND_EXEC) return Ret(r, kErrInvalidPacket);
	const uint64_t bytes = a[1] - a[0];
	Write32(a[0] + 16, (dw[4] & ~0x3fffu) | (static_cast<uint32_t>(bytes / 4u - 5u) & 0x3fffu));
	return Ret(r, kOk);
}
HLE(AgcCondExecPatchSetCommandAddress) { // (cmd, command)
	uint32_t dw[3];
	if (!ReadDwords(a[0], dw, 3) || PacketOp(dw[0]) != Pm4::IT_COND_EXEC) return Ret(r, kErrInvalidPacket);
	dw[1] = (dw[1] & 0x3u) | (Lo(a[1]) & 0xfffffffcu);
	dw[2] = Hi(a[1]);
	WriteDwords(a[0], dw, 3);
	return Ret(r, kOk);
}

// AgcIsInternalDataPacket
bool IsInternalPacket(uint32_t header, const uint32_t* payload) {
	if (PacketOp(header) != Pm4::IT_SET_UCONFIG_REG || payload[0] != Pm4::SQ_THREAD_TRACE_USERDATA_2) return false;
	const uint32_t size = KYTY_PM4_LEN(header);
	if (size == kWaitBeginDw) {
		const uint32_t tag = payload[1] & 0xffff0000u;
		return tag == kWaitBegin32Tag || tag == kWaitBegin64Tag || tag == kSemaphoreSignalTag || tag == kSemaphoreWaitTag;
	}
	return size == kInternalDw && (payload[1] == kWaitEndTag || payload[1] == kSemaphoreEndTag || payload[1] == kDrawIndexIndirectMultiTag ||
	                               payload[1] == kDrawIndexMultiInstTag || payload[1] == kDrawIndirectMultiTag || payload[1] == kDrawEndTag);
}

// get_agc_wait_packet: a wait-reg-mem block is a begin tag, then the wait (dw[4..]).
bool ReadWaitBlock(uint64_t cmd, uint32_t (&dw)[13]) {
	if (!ReadDwords(cmd, dw, 4) || KYTY_PM4_LEN(dw[0]) != kWaitBeginDw || !IsInternalPacket(dw[0], dw + 1)) return false;
	if (!ReadDwords(cmd + 16, dw + 4, 9)) return false;
	const uint32_t op = PacketOp(dw[4]), len = KYTY_PM4_LEN(dw[4]), tag = dw[2] & 0xffff0000u;
	return KYTY_PM4_R(dw[4]) == 0u && ((op == Pm4::IT_WAIT_REG_MEM && len == 7u && tag == kWaitBegin32Tag) ||
	                                   (op == Pm4::IT_WAIT_REG_MEM_64 && len == 9u && tag == kWaitBegin64Tag));
}
HLE(AgcWaitRegMemPatchAddress) { // (cmd, address)
	uint32_t dw[13];
	if (!ReadWaitBlock(a[0], dw)) return Ret(r, kErrInvalidPacket);
	const uint64_t address = a[1];
	const uint32_t align   = PacketOp(dw[4]) == Pm4::IT_WAIT_REG_MEM ? 0x3u : 0x7u;
	dw[2] = (dw[2] & 0xffff0000u) | (Hi(address) & 0xffffu);
	dw[3] = Lo(address);
	dw[6] = (dw[6] & align) | (Lo(address) & ~align);
	dw[7] = (dw[7] & 0xfffc0000u) | (Hi(address) & 0x3ffffu);
	WriteDwords(a[0], dw, 8);
	return Ret(r, kOk);
}
HLE(AgcWaitRegMemPatchReference) { // (cmd, reference): only the low dword, for both sizes
	uint32_t dw[13];
	if (!ReadWaitBlock(a[0], dw)) return Ret(r, kErrInvalidPacket);
	Write32(a[0] + 4 * 8, Lo(a[1]));
	return Ret(r, kOk);
}
HLE(AgcWaitRegMemPatchCompareFunction) { // (cmd, compare_function)
	uint32_t dw[13];
	if (!ReadWaitBlock(a[0], dw)) return Ret(r, kErrInvalidPacket);
	Write32(a[0] + 4 * 5, (dw[5] & ~0x7u) | (U8(a[1]) & 0x7u));
	return Ret(r, kOk);
}

HLE(AgcQueueEndOfPipeActionPatchAddress) { // (cmd, Label* address)
	uint32_t dw[5];
	if (!ReadDwords(a[0], dw, 5) || PacketOp(dw[0]) != Pm4::IT_RELEASE_MEM) return Ret(r, kErrInvalidPacket);
	if (((dw[2] >> 24u) & 0x7u) != 4u) { // a kSendIntCtx release has no address
		dw[3] = (dw[3] & 0x3u) | (Lo(a[1]) & ~0x3u);
		dw[4] = Hi(a[1]);
		WriteDwords(a[0] + 12, dw + 3, 2);
	}
	return Ret(r, kOk);
}
HLE(AgcQueueEndOfPipeActionPatchData) { // (cmd, data)
	uint32_t dw[3];
	if (!ReadDwords(a[0], dw, 3) || PacketOp(dw[0]) != Pm4::IT_RELEASE_MEM) return Ret(r, kErrInvalidPacket);
	if (((dw[2] >> 24u) & 0x7u) != 4u && ((dw[2] >> 29u) & 0x7u) != 5u) {
		const uint32_t v[2] = {Lo(a[1]), Hi(a[1])};
		WriteDwords(a[0] + 20, v, 2);
	}
	return Ret(r, kOk);
}

// --- Waits ---

uint32_t Wait32Control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (compare_function & 0x7u) | ((op & 0x3u) << 8u) | ((op & 0xcu) << 4u) | ((cache_policy & 0x3u) << 25u);
}
uint32_t Wait64Control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (compare_function & 0x7u) | ((op & 0x1u) << 8u) | ((op & 0x6u) << 5u) | ((cache_policy & 0x3u) << 25u);
}

// wait_reg_mem: a begin tag with the address, the wait, and an end tag.
Action WaitRegMem(const uint64_t* a, uint64_t* r, uint8_t size, uint8_t compare_function, uint8_t op, uint8_t cache_policy,
                  uint64_t address, uint64_t reference, uint64_t mask, uint32_t poll_cycles, uint32_t tag_r) {
	if (a[0] == 0 || (size != 0 && size != 1)) return Ret(r, 0);
	const bool            wait32 = size == 0;
	const uint32_t        poll   = std::min(poll_cycles >> 4u, 0xffffu);
	std::vector<uint32_t> dw {Pm4Header(kWaitBeginDw, Pm4::IT_SET_UCONFIG_REG, tag_r), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                          (wait32 ? kWaitBegin32Tag : kWaitBegin64Tag) | (Hi(address) & 0xffffu), Lo(address)};
	if (wait32) {
		dw.insert(dw.end(), {Pm4Header(7, Pm4::IT_WAIT_REG_MEM, 0u), Wait32Control(compare_function, op, cache_policy), Lo(address) & ~0x3u,
		                     Hi(address) & 0x3ffffu, Lo(reference), Lo(mask), poll});
	} else {
		dw.insert(dw.end(), {Pm4Header(9, Pm4::IT_WAIT_REG_MEM_64, 0u), Wait64Control(compare_function, op, cache_policy), Lo(address) & ~0x7u,
		                     Hi(address) & 0x3ffffu, Lo(reference), Hi(reference), Lo(mask), Hi(mask), poll});
	}
	InternalPacket(dw, kWaitEndTag, tag_r);
	return Emit(a, dw, r);
}
// (buf, size, compare_function, op, cache_policy, address, reference, mask, poll_cycles)
HLE(AgcDcbWaitRegMem) {
	return WaitRegMem(a, r, U8(a[1]), U8(a[2]), U8(a[3]), U8(a[4]), a[5], StackArg(6), StackArg(7), U32(StackArg(8)), 1u);
}
// (buf, size, compare_function, cache_policy, address, reference, mask, poll_cycles)
HLE(AgcAcbWaitRegMem) {
	return WaitRegMem(a, r, U8(a[1]), U8(a[2]), 0, U8(a[3]), a[4], a[5], StackArg(6), U32(StackArg(7)), 0u);
}
HLE(AgcWaitOnAddressGetSize) { // (size)
	switch (U32(a[0]) & 0xffu) {
		case 0: return Ret(r, 56);
		case 1: return Ret(r, 64);
		default: return Ret(r, 0);
	}
}
HLE(AgcDcbWaitOnAddressGetSize) { // (uint32_t size)
	switch (U32(a[0])) {
		case 0: return Ret(r, 56);
		case 1: return Ret(r, 64);
		default: return Ret(r, 0);
	}
}

// --- Markers ---

HLE(AgcPushMarker) { // (buf, str, color): the string in a NOP the command processor names
	const std::string str = a[1] != 0 ? ReadString(a[1], 1u << 16u) : std::string();
	const uint32_t    payload = static_cast<uint32_t>((str.size() + 1 + 3) / 4);
	std::vector<uint32_t> dw(1ull + payload, 0u);
	dw[0] = Pm4Header(1u + payload, Pm4::IT_NOP, Pm4::R_PUSH_MARKER);
	std::memcpy(dw.data() + 1, str.c_str(), str.size() + 1);
	return Emit(a, dw, r);
}
HLE(AgcPopMarker) { // (buf)
	return Emit(a, {Pm4Header(2, Pm4::IT_NOP, Pm4::R_POP_MARKER), 0}, r);
}

// --- Flips ---

// set_flip (buf, video_out_handle, display_buffer_index, flip_mode, flip_arg): a tagged block the
// command processor shows; the queues differ in R and in the release event.
Action SetFlip(const uint64_t* a, uint64_t* r, bool compute) {
	const uint32_t handle = U32(a[1]), mode = U32(a[3]);
	const int32_t  index  = static_cast<int32_t>(a[2]);
	int            bus    = 0;
	const uint64_t labels = VideoOutLabels(static_cast<int>(handle), &bus);
	if (a[0] == 0 || labels == 0 || index < -2 || index > 15) return Ret(r, 0);
	const bool     shown  = index >= 0;
	const uint64_t label  = shown ? labels + 8ull * static_cast<uint32_t>(index) : 0;
	const uint32_t user_r = compute ? 0u : 1u;
	const uint64_t arg    = a[4];
	return Emit(a,
	            {Pm4Header(4, Pm4::IT_SET_UCONFIG_REG, user_r), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	             Pm4::USERDATA_TAG_FLIP | 0x10000u | ((mode & 0xfu) << 8u) | ((static_cast<uint32_t>(index) & 0x1fu) << 3u) | 0x7u,
	             static_cast<uint32_t>(bus),
	             // WRITE_DATA puts both flip-argument dwords into SQ_THREAD_TRACE_USERDATA_3.
	             Pm4Header(6, Pm4::IT_WRITE_DATA, user_r), 0x06010000u, 0xc343u, 0, Lo(arg), Hi(arg),
	             // An end-of-pipe release writes 1 to a shown buffer's label, then interrupts with
	             // the port as context id.
	             Pm4Header(8, Pm4::IT_RELEASE_MEM, 0u), compute ? 0x0620062fu : 0x06200504u, shown ? 0x42010000u : 0x02010000u,
	             Lo(label) & ~0x3u, Hi(label), shown ? 1u : 0u, 0, handle & 0x0fffffffu,
	             Pm4Header(Pm4::FLIP_PACKET_DW - 18u, Pm4::IT_NOP, 0u)},
	            r, Pm4::FLIP_PACKET_DW);
}
HLE(AgcDcbSetFlip) { return SetFlip(a, r, false); }
HLE(AgcAcbSetFlip) { return SetFlip(a, r, true); }

// (buf, video_out_handle, display_buffer_index): waits until the buffer's label is 0 again.
HLE(AgcDcbWaitUntilSafeForRendering) {
	const int32_t  index  = static_cast<int32_t>(a[2]);
	const uint64_t labels = VideoOutLabels(static_cast<int>(U32(a[1])), nullptr);
	const bool     shown  = index >= 0;
	if (a[0] == 0 || (shown && labels == 0) || index < -2 || index > 15) return Ret(r, 0);
	const uint32_t        tag_index = static_cast<uint32_t>(index) & 0x1fu;
	std::vector<uint32_t> dw;
	InternalPacket(dw, Pm4::USERDATA_TAG_WAIT_FLIP_DONE | tag_index);
	if (shown) {
		const uint64_t label = labels + 8ull * static_cast<uint32_t>(index);
		dw.insert(dw.end(), {Pm4Header(9, Pm4::IT_WAIT_REG_MEM_64, 0u), Wait64Control(3, 1, 3), Lo(label) & ~0x7u, Hi(label) & 0x3ffffu,
		                     0, 0, 0xffffffffu, 0xffffffffu, 0x40u});
	} else {
		dw.insert(dw.end(), {Pm4Header(9, Pm4::IT_NOP, 0u), 0, 0, 0, 0, 0, 0, 0, 0});
	}
	InternalPacket(dw, Pm4::USERDATA_TAG_WAIT_FLIP_DONE | 0x20u | tag_index);
	dw.push_back(Pm4Header(Pm4::WAIT_FLIP_DONE_PACKET_DW - 15u, Pm4::IT_NOP, 0u));
	return Emit(a, dw, r, Pm4::WAIT_FLIP_DONE_PACKET_DW);
}

// The NIDs are libAgcDriver.cpp's. The submit functions hle_kernel.cpp serves aren't here.

// --- Psml (src/libs/libPsml.cpp) ---
//
// PSSR and MFSR2, the PS5 Pro's upscalers, which run only in Trinity mode. Like KytyPS5 with its
// PS5 Pro option off (the default), this build is a base PS5: Initialize fails, so every other
// call fails as not initialized, each with its library's code.

HLE(PsmlInitialize) {
	return Ret(r, 0x8a810012u); // NOT_TRINITY_MODE
}
HLE(PsmlNotInitialized) {
	return Ret(r, 0x8a810001u);
}
HLE(PsmlMfsr2Initialize) {
	return Ret(r, 0x8a8a0012u); // NOT_AVAILABLE
}
HLE(PsmlMfsr2NotInitialized) {
	return Ret(r, 0x8a8a0001u);
}

const HandlerTable kTable = {
    {"23LRUSvYu1M", AgcInit},
    {"2JtWUUiYBXs", AgcGetRegisterDefaults2},
    {"wRbq6ZjNop4", AgcGetRegisterDefaults2Internal},
    {"f3dg2CSgRKY", AgcCreateShader},
    {"dolOmWH+huQ", AgcGetFusedShaderSize},
    {"fd5Bp5tGTgo", AgcFuseShaderHalves_0200},
    {"nApJjpKNBl4", AgcFuseShaderHalves},
    {"vcmNN+AAXnY", AgcSetCxRegIndirectPatchSetAddress},
    {"Qrj4c+61z4A", AgcSetShRegIndirectPatchSetAddress},
    {"6lNcCp+fxi4", AgcSetUcRegIndirectPatchSetAddress},
    {"whb1RL7K4Ss", AgcSetCxRegIndirectPatchSetNumRegisters},
    {"nCUgItdN2ms", AgcSetShRegIndirectPatchSetNumRegisters},
    {"fRG-JOH5+sI", AgcSetUcRegIndirectPatchSetNumRegisters},
    {"d-6uF9sZDIU", AgcSetCxRegIndirectPatchAddRegisters},
    {"z2duB-hHQSM", AgcSetShRegIndirectPatchAddRegisters},
    {"vRoArM9zaIk", AgcSetUcRegIndirectPatchAddRegisters},
    {"D9sr1xGUriE", AgcCreatePrimState},
    {"Y3ymLfZ1384", AgcUpdatePrimState},
    {"NKIzURsgV7I", AgcGetGsOversubscription},
    {"HV4j+E0MBHE", AgcCreateInterpolantMapping},
    {"V++UgBtQhn0", AgcGetDataPacketPayloadAddress},
    {"s+VGAMDQ0AQ", AgcGetDataPacketPayloadRange},
    {"fPSCdQxgpSw", AgcWriteDataPatchSetAddressOrOffset},
    {"2BS4EtAaF28", AgcJumpPatchSetTarget},
    {"h9z6+0hEydk", AgcSuspendPoint},
    {"qj7QZpgr9Uw", AgcDcbContextStateOp},
    {"H6vHS5cidSA", AgcDcbContextStateOpGetSize},
    {"BfBDZGbti7A", AgcGetIsTrinityMode},
    {"dbOlWdppb4o", AgcCreateInterpolantMapping2},

    {"LtTouSCZjHM", AgcCbNop},
    {"t7PlZ9nt5Lc", AgcCbNopGetSize},
    {"k3GhuSNmBLU", AgcCbDispatch},
    {"Abendgtz+3o", AgcCbDispatchGetSize},
    {"w1KFAHVqpaU", AgcCbBranch},
    {"uZW-mqsxkrM", AgcCbBranchGetSize},
    {"7Wa3aeJgeVU", AgcBranchPatchSetThenTarget},
    {"n2fD4A+pb+g", AgcCbSetShRegisterRangeDirect},
    {"bxGoVxpdSPQ", AgcCbSetShRegisterRangeDirectGetSize},
    {"UZbQjYAwwXM", AgcCbSetShRegistersDirect},
    {"yUBESvCCJ4I", AgcCbSetShRegistersDirectGetSize},
    {"03RZmELWWzw", AgcCbSetUcRegistersDirect},
    {"wr23dPKyWc0", AgcCbReleaseMem},
    {"hL7C0IRpWZI", AgcCbQueueEndOfPipeActionGetSize},
    {"T6xuVw0KUJo", AgcDebugRaiseException},
    {"JrtiDtKeS38", AgcAcbResetQueue},
    {"da1Sm8-QDoU", AgcAtomicMemGetSize},   // sceAgcAcbAtomicMemGetSize
    {"hcIxS8pmXF4", AgcAtomicGdsGetSize},   // sceAgcAcbAtomicGdsGetSize
    {"cFazmnXpJOE", AgcAcbEventWrite},
    {"Y-5vneiBtzk", AgcReturn8},            // sceAgcAcbEventWriteGetSize
    {"KT-hTp-Ch14", AgcAcbAcquireMem},
    {"ewobAQeMo5k", AgcReturn32},           // sceAgcAcbAcquireMemGetSize
    {"qyM2bxYFPAk", AgcCondExec},           // sceAgcAcbCondExec
    {"ozKzBP4aki4", AgcReturn20},           // sceAgcAcbCondExecGetSize
    {"e1DFTg+Sd8U", AgcAcbJump},
    {"b-oySn+G2tE", AgcReturn16},           // sceAgcAcbJumpGetSize
    {"DwICrVxerkY", AgcAcbRewind},
    {"0ZOG0jc9nRg", AgcReturn8},            // sceAgcAcbRewindGetSize
    {"htn36gPnBk4", AgcAcbWaitRegMem},
    {"q4VuU-QsLOE", AgcAcbMemSemaphore},
    {"szG7hz2yEhA", AgcAcbPrimeUtcl2},
    {"eCjKaqeeQ5s", AgcReturn20},           // sceAgcAcbPrimeUtcl2GetSize
    {"idlaArvdXEs", AgcWaitOnAddressGetSize}, // sceAgcAcbWaitOnAddressGetSize
    {"-RnpfpxIhec", AgcAcbDmaData},
    {"M0ttm8h7SKA", AgcReturn28},           // sceAgcAcbDmaDataGetSize
    {"qzMN2XKGA4k", AgcAcbCopyData},
    {"CbQh3DKMSno", AgcReturn24},           // sceAgcAcbCopyDataGetSize
    {"j3EtxFkSIhQ", AgcAcbDispatchIndirect},
    {"PxKWV2fVAps", AgcReturn16},           // sceAgcAcbDispatchIndirectGetSize
    {"eZ4+17OQz4Q", AgcAcbWriteData},
    {"xAeBOa0A3kk", AgcPushMarker},         // sceAgcAcbSetMarker
    {"cpCILPya5Zk", AgcPushMarker},         // sceAgcAcbPushMarker
    {"6mFxkVqdmbQ", AgcPopMarker},          // sceAgcAcbPopMarker
    {"TRO721eVt4g", AgcDcbResetQueue},
    {"MWiElSNE8j8", AgcDcbWaitUntilSafeForRendering},
    {"LFSPFmGc9Hg", AgcDcbSetWorkloadsActive},
    {"hEK26Wdny6s", AgcDcbSetWorkloadComplete},
    {"rVOmPz2RBlg", AgcAcbSetWorkloadsActive},
    {"opR1JeJZCBU", AgcAcbSetWorkloadComplete},
    {"QhCbS4X9Rl8", AgcPushMarker},         // sceAgcDcbSetMarker
    {"pFLArOT53+w", AgcDcbSetShRegisterDirect},
    {"QhPDD513V0w", AgcReturn12},           // sceAgcDcbSetShRegisterDirectGetSize
    {"LHFXRrlTPD8", AgcDcbSetCxRegisterDirect},
    {"1DeUNpRIDDA", AgcReturn12},           // sceAgcDcbSetCxRegisterDirectGetSize
    {"w4-d0n60hdo", AgcDcbSetUcRegisterDirect},
    {"aP1Ki9G3++4", AgcReturn12},           // sceAgcDcbSetUcRegisterDirectGetSize
    {"ZvwO9euwYzc", AgcDcbSetCxRegistersIndirect},
    {"GBCh3zCihoU", AgcDcbSetRegistersIndirectGetSize},
    {"-HOOCn0JY48", AgcDcbSetShRegistersIndirect},
    {"nNlUtdDDvZ0", AgcDcbSetRegistersIndirectGetSize},
    {"hvUfkUIQcOE", AgcDcbSetUcRegistersIndirect},
    {"GIIW2J37e70", AgcDcbSetIndexSize},
    {"ca4KPvp0qLQ", AgcReturn12},           // sceAgcDcbSetIndexSizeGetSize
    {"l4fM9K-Lyks", AgcDcbSetIndexBuffer},
    {"j4emHHndCPY", AgcReturn12},           // sceAgcDcbSetIndexBufferGetSize
    {"8N2tmT3jmC8", AgcDcbSetIndexCount},
    {"mljzuGDZRQ4", AgcReturn8},            // sceAgcDcbSetIndexCountGetSize
    {"tSBxhAPyytQ", AgcDcbSetNumInstances},
    {"6DFuRKT4C9w", AgcReturn8},            // sceAgcDcbSetNumInstancesGetSize
    {"q88lQ+GP5Yk", AgcDcbDrawIndex},
    {"6ee9Hd3EWXQ", AgcDcbDrawIndexGetSize},
    {"Ikfdt-rIqCE", AgcJumpPatchSetTarget_0300},
    {"Rlx+bykm0r0", AgcDcbDrawIndexMultiInstanced},
    {"mR9j7+SfM34", AgcDcbDrawIndexMultiInstancedGetSize},
    {"Yw0jKSqop+E", AgcDcbDrawIndexAuto},
    {"WrdP9Zxx3lQ", AgcReturn12},           // sceAgcDcbDrawIndexAutoGetSize
    {"B+aG9DUnTKA", AgcDcbDrawIndexOffset},
    {"qMlfB1ZhMDc", AgcReturn20},           // sceAgcDcbDrawIndexOffsetGetSize
    {"RmaJwLtc8rY", AgcDcbSetBaseIndirectArgs},
    {"1q1titRBL6o", AgcDcbDrawIndirect},
    {"cxPZ4Wgvdj8", AgcReturn20},           // sceAgcDcbDrawIndirectGetSize
    {"kUlvghKs-mA", AgcDcbDrawIndirectMulti},
    {"pYoKs3lPy88", AgcDcbDrawIndirectMultiGetSize},
    {"t1vNu082-jM", AgcDcbDrawIndexIndirect},
    {"mStuvI0zOtc", AgcReturn20},           // sceAgcDcbDrawIndexIndirectGetSize
    {"ypVBz4uPKcQ", AgcDcbDrawIndexIndirectMulti},
    {"r98I08t+LOg", AgcDcbDrawIndirectMultiGetSize}, // sceAgcDcbDrawIndexIndirectMultiGetSize
    {"CtB+A9-VxO0", AgcDcbDispatchIndirect},
    {"w8HVkEeXPv8", AgcReturn12},           // sceAgcDcbDispatchIndirectGetSize
    {"aJf+j5yntiU", AgcDcbEventWrite},
    {"C4l9fB17t8w", AgcDcbEventWriteGetSize},
    {"57labkp+rSQ", AgcDcbAcquireMem},
    {"-vnlTPPXPrw", AgcReturn32},           // sceAgcDcbAcquireMemGetSize
    {"W0WEyog0f74", AgcAcquireMemSetEngine},
    {"oz6zQq1JwCE", AgcAtomicMemGetSize},   // sceAgcDcbAtomicMemGetSize
    {"1tB0xkLNjcw", AgcAtomicGdsGetSize},   // sceAgcDcbAtomicGdsGetSize
    {"1rZSWUv1IRc", AgcDcbCopyData},
    {"b5u0Jzm8TF8", AgcReturn24},           // sceAgcDcbCopyDataGetSize
    {"WmAc2MEj6Io", AgcDcbDmaData},
    {"xSAR0LTcRKM", AgcDcbJump},
    {"VEGu4dixjUg", AgcReturn16},           // sceAgcDcbJumpGetSize
    {"QIXCsbipds0", AgcReturn8},            // sceAgcDcbRewindGetSize
    {"zfcxg-ewMK8", AgcDcbRewind},
    {"BIPexNBSGog", AgcCondExec},           // sceAgcDcbCondExec
    {"ou16V5hh5sg", AgcReturn20},           // sceAgcDcbCondExecGetSize
    {"bbFueFP+J4k", AgcDcbSetPredication},
    {"-KRzWekV120", AgcDcbSetIndexSize_0600},
    {"IxYiarKlXxM", AgcDmaDataPatchSetDstAddressOrOffset},
    {"cdDRpqcFGbU", AgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate},
    {"Lkf86B98qPc", AgcGetPacketSize},
    {"w6Dj1VJt5qY", AgcSetPacketPredication},
    {"n8vgpaQg6dA", AgcSetRangePredication},
    {"K2mciNVxUCE", AgcSetNop},
    {"i1jyy49AjXU", AgcDcbWriteData},
    {"p9tI+yTvx68", AgcDcbWriteDataGetSize},
    {"vuSXe69VILM", AgcDcbGetLodStats},
    {"rUuVjyR+Rd4", AgcReturn20},           // sceAgcDcbGetLodStatsGetSize
    {"VmW0Tdpy420", AgcDcbWaitRegMem},
    {"G0jrLdvEqDw", AgcDcbMemSemaphore},
    {"43WJ08sSugE", AgcDcbWaitOnAddressGetSize},
    {"+kSrjIVxKFE", AgcPushMarker},         // sceAgcDcbPushMarker
    {"H7uZqCoNuWk", AgcPopMarker},          // sceAgcDcbPopMarker
    {"u2T2DiA5hRI", AgcDcbStallCommandBufferParser},
    {"+u6dKSLWM2o", AgcReturn8},            // sceAgcDcbStallCommandBufferParserGetSize
    {"jt3pl7EN17o", AgcDcbPrimeUtcl2},
    {"KjPeVduz6jU", AgcReturn20},           // sceAgcDcbPrimeUtcl2GetSize
    {"3KDcnM3lrcU", AgcWaitRegMemPatchAddress},
    {"7nOoijNPvEU", AgcWaitRegMemPatchReference},
    {"n485EBnIWmk", AgcWaitRegMemPatchCompareFunction},
    {"0fWWK5uG9rQ", AgcQueueEndOfPipeActionPatchAddress},
    {"MlEw1feXcjg", AgcQueueEndOfPipeActionPatchData},
    {"ORWsxIbk4TE", AgcCondExecPatchSetEnd},
    {"YWTKOju587o", AgcCondExecPatchSetCommandAddress},
    {"k-JpyR2dYAM", AgcCondExecPatchSetEnd},            // sceAgcAsyncCondExecPatchSetEnd
    {"3ZWa3AoyWZQ", AgcCondExecPatchSetCommandAddress}, // sceAgcAsyncCondExecPatchSetCommandAddress
    {"ziVA3whp3p4", AgcRewindPatchSetRewindState},
    {"eWaWyFegzgQ", AgcRewindPatchSetRewindState},      // sceAgcAsyncRewindPatchSetRewindState
    {"YUeqkyT7mEQ", AgcDcbSetFlip},
    {"ebixW91gpPw", AgcAcbSetFlip},

    // AgcDriver
    {"AhGvpITrf4M", AgcDriverAgrSubmit}, // sceAgcDriverAgrSubmitDcb
    {"+T8Xo6LtFJI", AgcDriverAgrSubmit}, // sceAgcDriverAgrSubmitMultiDcbs
    {"HF3YllT3mXU", AgcDriverSubmitMultiAcbs},
    {"Zw7uUVPulbw", AgcDriverGetEqContextId},
    {"XlNp7jzGiPo", AgcDriverSetTFRing},
    {"MM4IZSEYytQ", AgcDriverSetHsOffchipParam},
    {"U9ueyEhSkF4", AgcDriverNoResourceRegistration}, // sceAgcDriverRegisterDefaultOwner
    {"F0ZXt5q0ZTA", AgcDriverNoResourceRegistration}, // sceAgcDriverGetDefaultOwner
    {"F0Y42t-3e18", AgcDriverNoResourceRegistration}, // sceAgcDriverInitResourceRegistration
    {"AOLcoIkQDgM", AgcDriverQueryResourceRegistrationUserMemoryRequirements},
    {"uJziRsODk1c", AgcDriverNoResourceRegistration}, // sceAgcDriverGetResourceRegistrationMaxNameLength
    {"X-Nm5KLREeg", AgcDriverNoResourceRegistration}, // sceAgcDriverRegisterOwner
    {"W5z4eZrjEas", AgcDriverNoResourceRegistration}, // sceAgcDriverRegisterResource
    {"ZLJk9r2+2Aw", AgcDriverNoResourceRegistration}, // sceAgcDriverUnregisterOwnerAndResources
    {"pWLG7WOpVcw", AgcDriverNoResourceRegistration}, // sceAgcDriverUnregisterResource
    {"3AyTaWcF-H8", AgcDriverRegisterWorkloadStream},
    // Psml
    {"3WVD91e12ZQ", PsmlInitialize},
    {"+2KpvixvL6E", PsmlNotInitialized}, // GetSharedRequirements
    {"eWoKNeB6V-k", PsmlNotInitialized}, // CreateSharedResources
    {"jEevBXmagOQ", PsmlNotInitialized}, // ReleaseSharedResources
    {"EO9YQXmJEN8", PsmlNotInitialized}, // GetContextRequirements
    {"IMlj247LdTo", PsmlNotInitialized}, // GetContextRequirements
    {"sjTyYheKTrU", PsmlNotInitialized}, // GetContextRequirements
    {"ArakEpzsZo0", PsmlNotInitialized}, // GetContextRequirements
    {"VGjrQa-WqdU", PsmlNotInitialized}, // GetContextRequirements
    {"2ecEbQaf9VU", PsmlNotInitialized}, // CreateFixedContext
    {"vUk2pWMx3KQ", PsmlNotInitialized}, // CreatePrivateContext
    {"gxv3i+MTEzU", PsmlNotInitialized}, // CreateSharedContext
    {"fccGInHrj8A", PsmlNotInitialized}, // CreateSharedContext
    {"JaLBe0P3jSU", PsmlNotInitialized}, // ReleaseContext
    {"AHalTX9wFZY", PsmlNotInitialized}, // GetPacketSize
    {"RUNLFro+qok", PsmlNotInitialized}, // LegacyDispatch
    {"94iBp3KvIuI", PsmlNotInitialized}, // Dispatch
    {"GHna9-DvnUk", PsmlNotInitialized}, // GetMipmapBias
    {"GJY0MvuTcs8", PsmlNotInitialized}, // ValidateContext
    {"LXq+6mIxpCw", PsmlNotInitialized}, // ValidateContext
    {"FSGaTQze0UY", PsmlNotInitialized}, // ValidateContext
    {"o+NM86gEwFE", PsmlMfsr2Initialize},
    {"1ic5q-kdOsc", PsmlMfsr2NotInitialized}, // GetSharedRequirements
    {"gMduXCLYrNg", PsmlMfsr2NotInitialized}, // CreateSharedResources
    {"0GAw7SmkwII", PsmlMfsr2NotInitialized}, // ReleaseSharedResources
    {"5z2gBlqxJ+0", PsmlMfsr2NotInitialized}, // GetContextRequirements
    {"m9JLPc3wOQw", PsmlMfsr2NotInitialized}, // CreateContext
    {"Kyy1baXgaVU", PsmlMfsr2NotInitialized}, // ReleaseContext
    {"ZLL31lzzxr4", PsmlMfsr2NotInitialized}, // GetDispatchDwords
    {"lrJwpLjKXRc", PsmlMfsr2NotInitialized}, // GetDispatchPackets
};

} // namespace

const HandlerTable& AgcTable() {
	return kTable;
}

void ResetAgc() {
	g_defaults_data.clear();
	std::fill(&g_defaults[0][0], &g_defaults[0][0] + 2 * (kMaxDefaultsVersion + 1), 0);
	g_workload_streams = 0;
	g_workload_slots   = 0;
}

} // namespace WebHle
