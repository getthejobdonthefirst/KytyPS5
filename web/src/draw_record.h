// The draws, dispatches and memory operations of a game's command buffers, as the page gets them
// (takeDraws in guest_loader.cpp): each with the registers it was made with, named as in KytyPS5's
// pm4.h.
#ifndef KYTY_WEB_DRAW_RECORD_H_
#define KYTY_WEB_DRAW_RECORD_H_

#include <cstdint>
#include <vector>

namespace WebHle {

// One of a draw's colour targets (CB_COLORn_*), worked out as KytyPS5's ResolveRenderColorTarget
// (colorRenderTarget.cpp) does. base 0: none.
struct ColorTarget {
	uint64_t base = 0;
	uint32_t width = 0, height = 0, depth = 1; // of level 0; depth is a volume's
	uint32_t levels = 1, level = 0;            // stored, and the one drawn to
	uint32_t layer = 0, layers = 1;            // the first one drawn to, and how many
	uint32_t info    = 0;                      // CB_COLORn_INFO
	uint32_t attrib = 0, attrib3 = 0;          // CB_COLORn_ATTRIB, _ATTRIB3
	uint32_t blend   = 0;                      // CB_BLENDn_CONTROL
	uint32_t volume  = 0;                      // a 3D texture, whose slices are the layers
	// Fast clears: the compression metadata (0: none, 1: DCC, 2: CMASK) whose value says that the
	// target is one colour, and the colour some of those values stand for.
	uint32_t meta_kind = 0, meta_size = 0, meta_slices = 0;
	uint64_t meta_base = 0;
	uint32_t meta_alpha_msb = 0; // DCC: alpha is the last stored channel (DccAlphaOnMsb)
	uint32_t clear_word[2] {};   // CB_COLORn_CLEAR_WORD0/1
};

struct DrawRecord {
	// 0: a draw. 1: a compute dispatch (DISPATCH_DIRECT): vs_addr / vs_user_data hold the compute
	// shader (COMPUTE_PGM_*, COMPUTE_USER_DATA_*), plus the compute fields. 2: a memory operation
	// (WRITE_DATA, DMA_DATA, COPY_DATA) for RunGpuMemoryOp: only the memory_ fields.
	uint32_t kind = 0;
	uint32_t id   = 0; // which record this is, for FindDraw
	uint64_t vs_addr = 0, ps_addr = 0;
	uint32_t vs_user_data[32] {}, ps_user_data[32] {};
	uint32_t vertex_count = 0, instance_count = 1;
	uint64_t index_addr   = 0; // 0: not indexed
	uint32_t index_type   = 0; // 0: 16-bit, 1: 32-bit, 2: 8-bit
	uint32_t index_offset = 0; // GE_INDX_OFFSET: added to each index, or the first vertex
	uint32_t reset_control = 0, reset_index = 0; // GE_MULTI_PRIM_IB_RESET_EN, VGT_MULTI_PRIM_IB_RESET_INDX
	uint32_t prim_type    = 4; // VGT_PRIMITIVE_TYPE

	// Pixel shader inputs and outputs.
	uint32_t ps_in_control = 0, ps_input_ena = 0, ps_input_addr = 0, baryc_control = 0;
	uint32_t ps_input_cntl[32] {};
	uint32_t ps_rsrc1 = 0, ps_rsrc2 = 0;
	uint32_t shader_control = 0; // DB_SHADER_CONTROL
	uint32_t alpha_to_mask  = 0; // DB_ALPHA_TO_MASK
	uint32_t shader_mask    = 0; // CB_SHADER_MASK (all ones until set)
	uint32_t col_format     = 0; // SPI_SHADER_COL_FORMAT
	// A bit per colour target that some export of the pixel shader goes to, and whether the shader
	// runs at all (GetGraphicsPrograms in pipelineCache.cpp).
	uint32_t color_outputs = 0, pixel_active = 0;

	// Colour targets.
	ColorTarget targets[8];
	uint32_t target_mask    = 0;    // CB_TARGET_MASK, 4 bits per target
	uint32_t color_control  = 0x10; // CB_COLOR_CONTROL (mode 1, normal, until set)
	float    blend_const[4] {};     // CB_BLEND_RED..ALPHA

	// Rasterizer.
	float    viewport[6] {}; // x scale, x offset, y scale, y offset, z scale, z offset
	uint32_t clip_control = 0;                    // PA_CL_CLIP_CNTL
	uint32_t mode_control = 0;                    // PA_SU_SC_MODE_CNTL (culling, front face, depth bias on or off)
	uint32_t depth_bias_format = 0;               // PA_SU_POLY_OFFSET_DB_FMT_CNTL
	float    depth_bias[5] {};                    // PA_SU_POLY_OFFSET_CLAMP, _FRONT_SCALE, _FRONT_OFFSET, _BACK_SCALE, _BACK_OFFSET
	int32_t  scissor[4] {};                       // final scissor rectangle: left, top, right, bottom
	uint32_t aa_config = 0;                       // PA_SC_AA_CONFIG

	// Depth and stencil.
	uint32_t depth_control = 0, render_control = 0, render_override = 0, depth_view = 0, z_info = 0;
	uint64_t z_write_base = 0, z_read_base = 0, htile_base = 0;
	uint32_t depth_width = 0, depth_height = 0;
	float    depth_clear = 0; // DB_DEPTH_CLEAR
	float    depth_bounds[2] {};
	uint32_t stencil_info = 0, stencil_control = 0, stencil_ref_mask = 0, stencil_ref_mask_bf = 0;
	uint32_t stencil_clear = 0;
	uint64_t stencil_write_base = 0, stencil_read_base = 0;

	// Compute: workgroups, COMPUTE_NUM_THREAD_X/Y/Z, COMPUTE_PGM_RSRC1/2, DISPATCH_INITIATOR.
	uint32_t groups[3] {}, threads[3] {}, cs_rsrc1 = 0, cs_rsrc2 = 0, initiator = 0;

	// Indirect draws and dispatches: the records' address (draws: indirect_count of them,
	// indirect_stride bytes apart, at most the count at indirect_count_addr if that is set), and
	// the SH registers a draw writes each record's vertex offset, first instance, first index and
	// draw number into (0 or SH_NOP: not written). An indexed one draws from index_addr, whose
	// INDEX_BUFFER_SIZE is in vertex_count.
	uint64_t indirect_args = 0, indirect_count_addr = 0;
	uint32_t indirect_count = 0, indirect_stride = 0;
	uint32_t indirect_regs[4] {};

	// The vertex stage (an NGG shader, or the front half of one, whose back half is at gs_addr and
	// finds its user data at gs_user_data_addr): VGT_SHADER_STAGES_EN, SPI_SHADER_PGM_RSRC1/2_GS, GE_CNTL,
	// GE_MAX_OUTPUT_PER_SUBGROUP, GE_NGG_SUBGRP_CNTL, VGT_GS_OUT_PRIM_TYPE, VGT_GS_MAX_VERT_OUT,
	// VGT_PRIMITIVEID_EN, GE_USER_VGPR_EN and PA_CL_VS_OUT_CNTL; primitive_shader: it assembles
	// primitives itself (IsPrimitiveShader).
	uint64_t gs_addr = 0, gs_user_data_addr = 0;
	uint32_t primitive_shader = 0;
	uint32_t shader_stages = 0, gs_rsrc1 = 0, gs_rsrc2 = 0, ge_cntl = 0, ge_max_output = 0;
	uint32_t ngg_subgrp_cntl = 0, gs_out_prim_type = 0, gs_max_vert_out = 0, primitive_id_en = 0;
	uint32_t ge_user_vgpr_en = 0, vs_out_cntl = 0;

	// A memory operation: its number, the bytes it writes, the ones it copies (0: none) and, for
	// one that fills them with a DWORD, that it does and with which.
	uint64_t memory_dst = 0, memory_src = 0;
	uint32_t memory_op = 0, memory_size = 0;
	uint32_t memory_fill = 0, memory_value = 0;
};

// A shader as sceAgcCreateShader was given it.
struct ShaderProgram {
	uint8_t  type           = 0xff; // ShaderBinaryType (0xff: not seen)
	uint32_t code_size      = 0;    // in bytes (0: not known)
	uint32_t scratch_dwords = 0;    // scratch memory per thread
	uint32_t custom_inputs  = 0;    // pixel shaders: a bit per input the shader interpolates itself
	uint32_t version        = 0;    // a new number each time an address is given a shader
};
void                 NoteShaderProgram(uint64_t address, ShaderProgram program);
const ShaderProgram& FindShaderProgram(uint64_t address);

// Whether a draw's vertex stage picks its own output primitives, so that KytyPS5 runs it as a mesh
// shader (and the port as compute work): PrepareProgram in shader.cpp. A program that
// sceAgcCreateShader never saw (0xff) counts as a GS one.
bool IsPrimitiveShader(uint32_t shader_stages, uint32_t gs_rsrc2, uint8_t program_type);

// The registers of a graphics queue, as SET_SH_REG and its like left them. cx_set: the context
// registers written so far (the others have the defaults of KytyPS5's HardwareContext).
struct DrawRegisters {
	const uint32_t* sh;
	const uint32_t* cx;
	const bool*     cx_set;
	const uint32_t* uc;
};
// What a draw or dispatch takes from the registers.
void SetDrawState(DrawRecord& d, const DrawRegisters& regs);
void SetDispatchState(DrawRecord& d, const DrawRegisters& regs);

// Draws recorded since the last call (at most 4096 are kept).
const std::vector<DrawRecord>& TakeDraws();
// The record with this id, or nullptr: records are kept until their batch is complete, or the next
// one is taken when nobody says when batches are (SetGpuFenceDeferral).
const DrawRecord* FindDraw(uint32_t id);

} // namespace WebHle

#endif // KYTY_WEB_DRAW_RECORD_H_
