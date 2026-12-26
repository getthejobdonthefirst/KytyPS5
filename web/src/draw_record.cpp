// What draws and dispatches take from a queue's registers (draw_record.h).

#include "draw_record.h"

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace WebHle {
namespace {

using namespace Libs::Graphics;
namespace P = Libs::Graphics::Pm4;

// An address from its two registers: bits 8 to 39 and 40 to 47.
uint64_t Address(const uint32_t* file, uint32_t lo, uint32_t hi) {
	return (static_cast<uint64_t>(file[lo]) << 8u) | (static_cast<uint64_t>(file[hi] & 0xffu) << 40u);
}

float Float(uint32_t bits) {
	float f = 0;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

// The scissor rectangle a draw ends up with, as KytyPS5's calc_final_scissor (debug.cpp):
// screen, window and generic scissors, viewport 0's scissor when PA_SC_MODE_CNTL_0 enables it,
// then the clip rectangles PA_SC_CLIPRECT_RULE selects. {left, top, right, bottom}.
std::array<int32_t, 4> FinalScissor(const DrawRegisters& regs) {
	const auto or_default = [&](uint32_t reg, uint32_t fallback) { return regs.cx_set[reg] ? regs.cx[reg] : fallback; };
	constexpr uint32_t kFull = (16384u << 16u) | 16384u;
	const auto xy = [](uint32_t v, uint32_t mask) {
		return std::array<int32_t, 2> {static_cast<int16_t>(static_cast<uint16_t>(v & mask)),
		                               static_cast<int16_t>(static_cast<uint16_t>((v >> 16u) & mask))};
	};
	const auto win = xy(or_default(P::PA_SC_WINDOW_OFFSET, 0), 0xffffu);
	std::array<int32_t, 4> rect {0, 0, 16384, 16384};
	const auto intersect = [&](uint32_t tl_reg, uint32_t br_reg, uint32_t mask, bool has_offset_bit) {
		const uint32_t tl = or_default(tl_reg, 0), br = or_default(br_reg, kFull);
		const auto a = xy(tl, mask), b = xy(br, mask);
		std::array<int32_t, 4> r {a[0], a[1], b[0], b[1]};
		if (has_offset_bit && (tl >> 31u) == 0u) {
			r[0] += win[0], r[2] += win[0];
			r[1] += win[1], r[3] += win[1];
		}
		rect = {std::max(rect[0], r[0]), std::max(rect[1], r[1]), std::min(rect[2], r[2]), std::min(rect[3], r[3])};
	};
	intersect(P::PA_SC_SCREEN_SCISSOR_TL, P::PA_SC_SCREEN_SCISSOR_BR, 0xffffu, false);
	intersect(P::PA_SC_WINDOW_SCISSOR_TL, P::PA_SC_WINDOW_SCISSOR_BR, 0x7fffu, true);
	intersect(P::PA_SC_GENERIC_SCISSOR_TL, P::PA_SC_GENERIC_SCISSOR_BR, 0x7fffu, true);
	if ((or_default(P::PA_SC_MODE_CNTL_0, 2u) & 2u) != 0) // VPORT_SCISSOR_ENABLE
		intersect(P::PA_SC_VPORT_SCISSOR_0_TL, P::PA_SC_VPORT_SCISSOR_0_BR, 0x7fffu, true);
	const uint32_t rule = or_default(P::PA_SC_CLIPRECT_RULE, 0xffffu) & 0xffffu;
	if (rule == 0) {
		rect = {0, 0, 0, 0};
	} else if (rule != 0xffffu) {
		// The rule is a truth table over the four clip rectangles; KytyPS5 handles the ones that
		// mean "inside all of the rectangles in a set" (debug.cpp ScissorClipRuleToIntersectionMask).
		for (uint32_t set = 0; set < 16; ++set) {
			uint32_t table = 0;
			for (uint32_t combination = 0; combination < 16; ++combination)
				if ((combination & set) == set) table |= 1u << combination;
			if (table != rule) continue;
			for (uint32_t i = 0; i < 4; ++i)
				if ((set & (1u << i)) != 0)
					intersect(P::PA_SC_CLIPRECT_0_TL + i * 2u, P::PA_SC_CLIPRECT_0_TL + i * 2u + 1u, 0x7fffu, true);
			break;
		}
	}
	return rect;
}

// DccAlphaOnMsb in colorRenderTarget.cpp.
bool DccAlphaOnMsb(Prospero::ChannelLayout layout, Prospero::ChannelOrder order, uint32_t components) {
	switch (layout) {
		case Prospero::ChannelLayout::k10_10_10_2:
		case Prospero::ChannelLayout::k10_10_10_2Float:
		case Prospero::ChannelLayout::k5_5_5_1: return true;
		case Prospero::ChannelLayout::k2_10_10_10:
		case Prospero::ChannelLayout::k1_5_5_5: return false;
		default: break;
	}
	if (components == 1) return order != Prospero::ChannelOrder::kStandard;
	return components == 3 || order == Prospero::ChannelOrder::kStandard || order == Prospero::ChannelOrder::kAlt;
}

ColorTarget ResolveColorTarget(const uint32_t* cx, uint32_t slot) {
	const auto per_target = [&](uint32_t reg) { return cx[reg + slot * 15u]; }; // CB_COLOR0_BASE to _DCC_BASE
	const auto extension  = [&](uint32_t reg) { return cx[reg + slot]; };       // the ones after them
	const auto address    = [&](uint32_t lo, uint32_t hi) {
		return (static_cast<uint64_t>(per_target(lo)) << 8u) | (static_cast<uint64_t>(extension(hi) & 0xffu) << 40u);
	};
	ColorTarget t;
	t.base    = address(P::CB_COLOR0_BASE, P::CB_COLOR0_BASE_EXT);
	t.info    = per_target(P::CB_COLOR0_INFO);
	t.attrib  = per_target(P::CB_COLOR0_ATTRIB);
	t.attrib3 = extension(P::CB_COLOR0_ATTRIB3);
	t.blend   = cx[P::CB_BLEND0_CONTROL + slot];
	const uint32_t attrib2 = extension(P::CB_COLOR0_ATTRIB2);
	t.width  = ((attrib2 >> 14u) & 0x3fffu) + 1u;
	t.height = (attrib2 & 0x3fffu) + 1u;
	if (t.base == 0) return t;
	t.levels = ((attrib2 >> 28u) & 0xfu) + 1u;
	t.volume = ((t.attrib3 >> 24u) & 3u) == 2u;
	t.depth  = t.volume != 0 ? (t.attrib3 & 0x1fffu) + 1u : 1u;
	const uint32_t view = per_target(P::CB_COLOR0_VIEW);
	t.layer = view & 0x1fffu;
	t.level = (view >> 26u) & 0xfu;
	uint32_t last = (view >> 13u) & 0x1fffu;
	// A volume's view says which slices are exported to; the level drawn to may have fewer.
	if (t.volume != 0) last = std::min(last, std::max(t.depth >> t.level, 1u) - 1u);
	t.layers = last >= t.layer ? last - t.layer + 1u : 1u;

	const auto layout = static_cast<Prospero::ChannelLayout>((t.info >> 2u) & 0x1fu);
	const auto type   = static_cast<Prospero::ChannelType>((t.info >> 8u) & 7u);
	const auto order  = static_cast<Prospero::ChannelOrder>((t.info >> 11u) & 3u);
	const auto tile   = static_cast<Prospero::TileMode>((t.attrib3 >> 14u) & 0x1fu);
	const uint32_t samples_log2 = (t.attrib >> 12u) & 7u, fragments_log2 = (t.attrib >> 15u) & 3u;
	const auto format = Prospero::ResolveRenderTargetFormat(layout, type);
	// A surface with one stored level starts every level at its address, so a level with level 0's
	// padded pitch is level 0's top left corner.
	if (t.level != 0 && t.levels == 1 && samples_log2 == 0 && t.volume == 0 &&
	    TileGetTexturePitch(format.buffer_format, std::max(t.width >> t.level, 1u), tile) ==
	        TileGetTexturePitch(format.buffer_format, t.width, tile))
		t.level = 0;

	const uint64_t dcc = address(P::CB_COLOR0_DCC_BASE, P::CB_COLOR0_DCC_BASE_EXT);
	const uint64_t cmask = address(P::CB_COLOR0_CMASK, P::CB_COLOR0_CMASK_BASE_EXT);
	const bool dcc_enabled = (t.info & (1u << 28u)) != 0;
	const bool has_dcc = dcc_enabled && dcc != 0;
	const bool has_cmask = !dcc_enabled && (t.info & (1u << 13u)) != 0 && cmask != 0 && (t.attrib3 >> 31u) == 0;
	if (has_dcc || has_cmask) {
		TileSizeAlign  size {};
		const uint32_t slices = t.volume != 0 ? t.depth : last + 1u;
		const bool     ok = has_dcc ? TileGetDccSize(t.width, t.height, slices, Prospero::RenderTargetBytesPerElement(format.buffer_format),
		                                             t.levels, tile, size, fragments_log2)
		                            : TileGetCmaskSize(t.width, t.height, slices, t.levels, size);
		if (ok) {
			t.meta_kind      = has_dcc ? 1u : 2u;
			t.meta_base      = has_dcc ? dcc : cmask;
			t.meta_size      = size.size;
			t.meta_slices    = slices;
			t.meta_alpha_msb = DccAlphaOnMsb(layout, order, format.components);
			t.clear_word[0]  = per_target(P::CB_COLOR0_CLEAR_WORD0);
			t.clear_word[1]  = per_target(P::CB_COLOR0_CLEAR_WORD1);
		}
	}
	return t;
}

} // namespace

bool IsPrimitiveShader(uint32_t shader_stages, uint32_t gs_rsrc2, uint8_t program_type) {
	const bool merged  = (shader_stages & 0x20u) != 0; // with a geometry shader
	const bool program = program_type == static_cast<uint8_t>(Prospero::ShaderBinaryType::kGs) || program_type == 0xffu;
	return merged || (program && ((gs_rsrc2 >> 19u) & 0xffu) != 0); // LDS_SIZE
}

void SetDrawState(DrawRecord& d, const DrawRegisters& regs) {
	const uint32_t *sh = regs.sh, *cx = regs.cx, *uc = regs.uc;
	const auto or_default = [&](uint32_t reg, uint32_t fallback) { return regs.cx_set[reg] ? cx[reg] : fallback; };

	// PS5 runs vertex shaders as NGG primitive shaders: the GS stage's program and user data.
	d.gs_addr = Address(sh, P::SPI_SHADER_PGM_LO_GS, P::SPI_SHADER_PGM_HI_GS);
	d.vs_addr = Address(sh, P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES);
	if (d.vs_addr == 0) d.vs_addr = d.gs_addr;
	d.ps_addr = Address(sh, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS);
	std::copy_n(&sh[P::SPI_SHADER_USER_DATA_GS_0], 32, d.vs_user_data);
	std::copy_n(&sh[P::SPI_SHADER_USER_DATA_PS_0], 32, d.ps_user_data);
	d.gs_user_data_addr = sh[P::SPI_SHADER_USER_DATA_ADDR_LO_GS] | (static_cast<uint64_t>(sh[P::SPI_SHADER_USER_DATA_ADDR_HI_GS]) << 32u);
	d.shader_stages    = cx[P::VGT_SHADER_STAGES_EN];
	d.gs_rsrc1         = sh[P::SPI_SHADER_PGM_RSRC1_GS];
	d.gs_rsrc2         = sh[P::SPI_SHADER_PGM_RSRC2_GS];
	d.ge_cntl          = uc[P::GE_CNTL];
	d.ge_max_output    = cx[P::GE_MAX_OUTPUT_PER_SUBGROUP];
	d.ngg_subgrp_cntl  = cx[P::GE_NGG_SUBGRP_CNTL];
	d.gs_out_prim_type = cx[P::VGT_GS_OUT_PRIM_TYPE];
	d.gs_max_vert_out  = cx[P::VGT_GS_MAX_VERT_OUT];
	d.primitive_id_en  = cx[P::VGT_PRIMITIVEID_EN] & 1u;
	d.ge_user_vgpr_en  = uc[P::GE_USER_VGPR_EN];
	d.vs_out_cntl      = cx[P::PA_CL_VS_OUT_CNTL];
	d.primitive_shader = IsPrimitiveShader(d.shader_stages, d.gs_rsrc2, FindShaderProgram(d.vs_addr).type);
	d.prim_type        = uc[P::VGT_PRIMITIVE_TYPE] & 0x3fu;
	d.index_offset     = uc[P::GE_INDX_OFFSET];
	d.reset_control    = uc[P::GE_MULTI_PRIM_IB_RESET_EN];
	d.reset_index      = or_default(P::VGT_MULTI_PRIM_IB_RESET_INDX, 0xffffffffu);

	d.ps_in_control = cx[P::SPI_PS_IN_CONTROL];
	d.ps_input_ena  = cx[P::SPI_PS_INPUT_ENA];
	d.ps_input_addr = cx[P::SPI_PS_INPUT_ADDR];
	d.baryc_control = cx[P::SPI_BARYC_CNTL];
	std::copy_n(&cx[P::SPI_PS_INPUT_CNTL_0], 32, d.ps_input_cntl);
	d.ps_rsrc1       = sh[P::SPI_SHADER_PGM_RSRC1_PS];
	d.ps_rsrc2       = sh[P::SPI_SHADER_PGM_RSRC2_PS];
	d.shader_control = cx[P::DB_SHADER_CONTROL];
	d.alpha_to_mask  = cx[P::DB_ALPHA_TO_MASK];
	d.shader_mask    = or_default(P::CB_SHADER_MASK, 0xffffffffu);
	d.col_format     = cx[P::SPI_SHADER_COL_FORMAT];
	d.target_mask    = cx[P::CB_TARGET_MASK];
	d.color_control  = or_default(P::CB_COLOR_CONTROL, 0xcc0010u);
	for (uint32_t i = 0; i < 8 && ((d.color_control >> 4u) & 7u) != 0; ++i) { // MODE 0 writes no colour
		const uint32_t slot = ShaderPixelExportTarget(d.shader_mask, i);
		if (slot >= 8) break;
		if (((d.col_format >> (i * 4u)) & 0xfu) != 0 && ((d.target_mask & d.shader_mask) >> (slot * 4u) & 0xfu) != 0)
			d.color_outputs |= 1u << slot;
	}
	// Without colour outputs, a pixel shader still runs for its depth or coverage side effects:
	// Z_EXPORT, KILL, MASK_EXPORT, DUAL_EXPORT and EXEC_ON_NOOP, or alpha to mask unless disabled.
	d.pixel_active = d.ps_addr != 0 && (d.color_outputs != 0 || (d.shader_control & 0x741u) != 0 ||
	                                    ((d.alpha_to_mask & 1u) != 0 && (d.shader_control & 0x800u) == 0));

	for (uint32_t i = 0; i < 8; ++i) d.targets[i] = ResolveColorTarget(cx, i);
	for (uint32_t i = 0; i < 4; ++i) d.blend_const[i] = Float(cx[P::CB_BLEND_RED + i]);

	for (uint32_t i = 0; i < 6; ++i) d.viewport[i] = Float(cx[P::PA_CL_VPORT_XSCALE + i]);
	d.clip_control      = cx[P::PA_CL_CLIP_CNTL];
	d.mode_control      = cx[P::PA_SU_SC_MODE_CNTL];
	d.depth_bias_format = or_default(P::PA_SU_POLY_OFFSET_DB_FMT_CNTL, 0x1e9u); // float, -23 bits
	for (uint32_t i = 0; i < 5; ++i) d.depth_bias[i] = Float(cx[P::PA_SU_POLY_OFFSET_CLAMP + i]);
	const auto scissor = FinalScissor(regs);
	std::copy(scissor.begin(), scissor.end(), d.scissor);
	d.aa_config = cx[P::PA_SC_AA_CONFIG];

	d.depth_control      = cx[P::DB_DEPTH_CONTROL];
	d.render_control     = cx[P::DB_RENDER_CONTROL];
	d.render_override    = cx[P::DB_RENDER_OVERRIDE];
	d.depth_view         = cx[P::DB_DEPTH_VIEW];
	d.z_info             = cx[P::DB_Z_INFO];
	d.z_read_base        = Address(cx, P::DB_Z_READ_BASE, P::DB_Z_READ_BASE_HI);
	d.z_write_base       = Address(cx, P::DB_Z_WRITE_BASE, P::DB_Z_WRITE_BASE_HI);
	d.htile_base         = Address(cx, P::DB_HTILE_DATA_BASE, P::DB_HTILE_DATA_BASE_HI);
	d.depth_width        = (cx[P::DB_DEPTH_SIZE_XY] & 0x3fffu) + 1u;
	d.depth_height       = ((cx[P::DB_DEPTH_SIZE_XY] >> 16u) & 0x3fffu) + 1u;
	d.depth_clear        = Float(cx[P::DB_DEPTH_CLEAR]);
	d.depth_bounds[0]    = Float(cx[P::DB_DEPTH_BOUNDS_MIN]);
	d.depth_bounds[1]    = Float(cx[P::DB_DEPTH_BOUNDS_MAX]);
	d.stencil_info       = cx[P::DB_STENCIL_INFO];
	d.stencil_control    = cx[P::DB_STENCIL_CONTROL];
	d.stencil_ref_mask   = cx[P::DB_STENCILREFMASK];
	d.stencil_ref_mask_bf = cx[P::DB_STENCILREFMASK_BF];
	d.stencil_clear      = cx[P::DB_STENCIL_CLEAR] & 0xffu;
	d.stencil_read_base  = Address(cx, P::DB_STENCIL_READ_BASE, P::DB_STENCIL_READ_BASE_HI);
	d.stencil_write_base = Address(cx, P::DB_STENCIL_WRITE_BASE, P::DB_STENCIL_WRITE_BASE_HI);
}

void SetDispatchState(DrawRecord& d, const DrawRegisters& regs) {
	const uint32_t* sh = regs.sh;
	d.kind    = 1;
	d.vs_addr = Address(sh, P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI);
	std::copy_n(&sh[P::COMPUTE_USER_DATA_0], 16, d.vs_user_data);
	for (uint32_t i = 0; i < 3; ++i) d.threads[i] = sh[P::COMPUTE_NUM_THREAD_X + i] & 0x3ffu;
	d.cs_rsrc1 = sh[P::COMPUTE_PGM_RSRC1];
	d.cs_rsrc2 = sh[P::COMPUTE_PGM_RSRC2];
}

} // namespace WebHle
