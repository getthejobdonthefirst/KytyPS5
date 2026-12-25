#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// Storage buffers can be viewed as 8 and 16-bit elements. Hosts without that (WebGPU) read and
	// write narrow elements through the 32-bit view.
	bool narrow_storage = true;
	// OpAtomicSMin and OpAtomicSMax compare as signed on the unsigned words of a buffer or of LDS.
	// Hosts whose atomics go by the word's type (WebGPU) get a compare-exchange loop instead.
	bool signed_atomics = true;
	// For hosts without mesh shaders (WebGPU): a Mesh program becomes a compute shader that reads
	// the draw's parameters and indices from storage buffers and writes each workgroup's vertices
	// and primitives to a third (MeshComputeLayout), for an ordinary draw to rasterize.
	bool mesh_as_compute = false;
};

inline constexpr Profile DefaultProfile {};

// mesh_as_compute's storage buffers, bound past every stage's descriptors. The draw buffer holds
// MeshDrawParameter 0-4, then the dispatch's workgroups in x (a workgroup's record is number
// WorkgroupId.x + WorkgroupId.y * that), then the first workgroup's x and y: a draw too big for
// one records buffer runs as several dispatches, which the program sees as one. The indices are
// the guest's, MeshDrawParameter 3 giving the first one's byte offset in the buffer.
inline constexpr uint32_t MeshComputeDrawBinding     = 4u * static_cast<uint32_t>(IR::DescriptorBindingKind::Count);
inline constexpr uint32_t MeshComputeRecordsBinding  = MeshComputeDrawBinding + 1u;
inline constexpr uint32_t MeshComputeIndicesBinding  = MeshComputeDrawBinding + 2u;
inline constexpr uint32_t MeshComputeGroupsDword     = 5u;
inline constexpr uint32_t MeshComputeFirstGroupDword = 6u;
inline constexpr uint32_t MeshComputeDrawDwords      = 8u;

// A workgroup's record in mesh_as_compute's records buffer, in DWORDs: its vertex count and
// primitive count, its primitives (vertex numbers in bits 0, 10 and 20, culled if bit 31 is set),
// their primitive IDs when the mesh exports them, then its vertices, each output of a vertex
// (program.info.outputs order) at output_offsets: four DWORDs for a position or parameter, one
// for a clip or cull distance, none for a layer (UINT32_MAX).
struct MeshComputeLayout {
	uint32_t              primitives    = 2;
	uint32_t              primitive_ids = 0; // 0: no primitive IDs
	uint32_t              vertices      = 0;
	uint32_t              vertex_dwords = 0;
	uint32_t              record_dwords = 0;
	std::vector<uint32_t> output_offsets;
};
[[nodiscard]] MeshComputeLayout GetMeshComputeLayout(const std::vector<IR::StageOutput>& outputs,
                                                     uint32_t max_vertices, uint32_t max_primitives,
                                                     bool primitive_ids);

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
