// Browser entry point to KytyPS5's shader recompiler: RDNA shader binary in, SPIR-V out. The
// page turns the SPIR-V into WGSL (spirv_to_wgsl.wasm, built from naga) for WebGPU.

#include "draw_record.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "guest_cpu.h"
#include "srt_walker_web.h"
#include "texture_web.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <utility>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace Libs::Graphics;

// Memory the page lends to shaders when no game is running (self tests): base and DWORDs.
uint64_t              g_test_base = 0;
std::vector<uint32_t> g_test_words;

// The SRT walker's loads: the running game's memory, else the test region, else zero.
uint32_t ReadShaderMemory(uint64_t address) {
	uint32_t word = 0;
	if (kyty_cpu_read(address, &word, sizeof(word)) == 0) return word;
	if (address >= g_test_base && (address - g_test_base) / 4u < g_test_words.size())
		return g_test_words[(address - g_test_base) / 4u];
	return 0;
}

// Guest memory that shaders of the batch being encoded write, whose results only the GPU has yet:
// start -> end, apart from each other. Descriptors read from there would be old ones.
std::map<uint64_t, uint64_t> g_gpu_only;
bool                         g_read_gpu_only = false;

void NoteGpuOnly(double start_js, double end_js) {
	auto start = static_cast<uint64_t>(start_js), end = static_cast<uint64_t>(end_js);
	auto it    = g_gpu_only.upper_bound(start);
	if (it != g_gpu_only.begin() && std::prev(it)->second >= start) --it;
	while (it != g_gpu_only.end() && it->first <= end) {
		start = std::min(start, it->first);
		end   = std::max(end, it->second);
		it    = g_gpu_only.erase(it);
	}
	g_gpu_only.emplace(start, end);
}

void ForgetGpuOnly() { g_gpu_only.clear(); }

uint32_t ReadDescriptorMemory(uint64_t address) {
	if (!g_gpu_only.empty()) {
		const auto it = g_gpu_only.upper_bound(address);
		if (it != g_gpu_only.begin() && std::prev(it)->second > address) g_read_gpu_only = true;
	}
	return ReadShaderMemory(address);
}

void SetShaderMemory(double base, const emscripten::val& words) {
	g_test_base  = static_cast<uint64_t>(base);
	g_test_words = emscripten::convertJSArrayToNumberVector<uint32_t>(words);
}
using namespace Libs::Graphics::ShaderRecompiler;

// Guest bytes in bulk: the running game's memory, else (per DWORD) the test region, else zeros.
void ReadGuestBytes(uint64_t address, uint8_t* out, uint64_t size) {
	if (size == 0 || kyty_cpu_read(address, out, size) == 0) return;
	const uint64_t start = address & ~3ull;
	for (uint64_t a = start; a < address + size; a += 4) {
		const uint32_t word = ReadShaderMemory(a);
		for (uint32_t i = 0; i < 4; ++i)
			if (a + i >= address && a + i < address + size) out[a + i - address] = static_cast<uint8_t>(word >> (8u * i));
	}
}

emscripten::val ReadShaderMemoryRange(double address, double size) {
	std::vector<uint8_t> out(static_cast<size_t>(size));
	ReadGuestBytes(static_cast<uint64_t>(address), out.data(), out.size());
	return emscripten::val(emscripten::typed_memory_view(out.size(), out.data())).call<emscripten::val>("slice");
}

// XXH3 of guest memory, to tell whether a cached texture's source changed.
std::string HashGuestMemory(double address, double size) {
	XXH3_state_t* state = XXH3_createState();
	XXH3_64bits_reset(state);
	const auto                  total = static_cast<uint64_t>(size);
	static std::vector<uint8_t> chunk;
	chunk.resize(1u << 20u);
	for (uint64_t at = 0; at < total; at += chunk.size()) {
		const uint64_t n = std::min<uint64_t>(chunk.size(), total - at);
		ReadGuestBytes(static_cast<uint64_t>(address) + at, chunk.data(), n);
		XXH3_64bits_update(state, chunk.data(), n);
	}
	const uint64_t h = XXH3_64bits_digest(state);
	XXH3_freeState(state);
	char text[17];
	std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
	return text;
}

// What the page must bind, following KytyPS5's RenderExecutor (descriptors.cpp): the
// shader_data words (user-data registers, then per-buffer byte offsets and sizes) and, per
// buffer descriptor, the guest range to upload. A buffer is uploaded from its address rounded
// down to 256 bytes; the remainder is the offset the shader adds.
emscripten::val PrepareBindings(const IR::Program& program, const IR::ResourceSnapshot& resources,
                                const uint32_t* dispatch_threads = nullptr) {
	using Kind = IR::DescriptorBindingKind;
	const auto& layout = program.bindings;
	const auto  stage  = program.stage;
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	// userDataRegisters[i]: the user-data register (counted from the stage's first one) that
	// shader_data[i] holds, so the page can patch one per draw (indirect draws' offsets).
	auto user_registers = emscripten::val::array();
	// A mesh program counts its user data from s0 (its first eight registers are the GE's), the
	// page from the first user SGPR, s8.
	const uint32_t page_base = stage == ShaderType::Mesh ? 8u : 0u;
	for (size_t i = 0; i < program.info.user_data_registers.size() && i < shader_data.size(); ++i) {
		const auto reg = program.info.user_data_registers[i] - program.user_data_base;
		shader_data[i] = reg < resources.user_data.size() ? resources.user_data[reg] : 0u;
		user_registers.call<void>("push", static_cast<int>(reg) - static_cast<int>(page_base));
	}
	// A dispatch counted in threads (DISPATCH_INITIATOR USE_THREAD_DIMENSIONS): the shader turns
	// off threads past these extents (renderCompute.cpp fills the same words).
	if (dispatch_threads != nullptr && layout.dispatch_thread_dword != IR::PushData::NoStart &&
	    layout.dispatch_thread_dword + 3u <= shader_data.size()) {
		std::copy_n(dispatch_threads, 3, shader_data.begin() + layout.dispatch_thread_dword);
	}
	auto buffers = emscripten::val::array();
	for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
		const auto& metadata = program.info.buffers[resource];
		if (metadata.descriptor_index == UINT32_MAX || resource >= resources.buffers.size()) continue;
		ShaderBufferResource descriptor {};
		std::memcpy(&descriptor, resources.buffers[resource].dwords.data(), sizeof(descriptor));
		const uint64_t address = descriptor.Base48();
		uint64_t       size    = IR::BufferBindingSize(metadata, descriptor);
		if (address == 0 || size == 0) size = 0;
		// Unbounded descriptors are clamped like the desktop renderer's 256 MiB cap, but smaller.
		size                 = std::min<uint64_t>(size, uint64_t {16} * 1024 * 1024);
		const uint64_t start = address & ~uint64_t {255};
		const auto     offset = static_cast<uint32_t>(address - start);
		const auto     index  = metadata.descriptor_index;
		shader_data[layout.memory_offset_dword + index / 4u] |= offset << ((index % 4u) * 8u);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(size + offset);
		auto entry = emscripten::val::object();
		entry.set("element", index);
		entry.set("address", static_cast<double>(start));
		entry.set("start", static_cast<double>(address));
		entry.set("size", static_cast<double>(size + offset));
		entry.set("read", metadata.read);
		entry.set("written", metadata.written);
		buffers.call<void>("push", entry);
	}
	auto images = emscripten::val::array();
	for (uint32_t index = 0; index < program.info.images.size() && index < resources.images.size(); ++index) {
		const auto& image = program.info.images[index];
		const auto  kind  = IR::DescriptorBindingForImage(image);
		if (!kind || image.descriptor_index == UINT32_MAX) continue;
		const auto& d = resources.images[index];
		std::array<uint32_t, 8> words {};
		std::copy_n(d.dwords.begin(), std::min<size_t>(d.dword_count, words.size()), words.begin());
		const bool storage = image.resource_class == IR::ImageResourceClass::Storage;
		// A shader that picks the mip at run time (IMAGE_LOAD_MIP, IMAGE_STORE_MIP) has one
		// descriptor per level of the view, as KytyPS5's renderer binds them (mip_views).
		const bool     dynamic = image.mip_mode == IR::ImageMipMode::Dynamic;
		const uint32_t mips    = dynamic ? std::max(image.mip_count, 1u) : 1u;
		for (uint32_t mip = 0; mip < mips; ++mip) {
			auto entry = emscripten::val::object();
			entry.set("binding", IR::NativeBinding(stage, *kind));
			entry.set("element", image.descriptor_index + mip);
			entry.set("storage", storage);
			entry.set("dimension", static_cast<int>(image.dimension)); // Decoder::ImageDimension
			entry.set("tsharp", emscripten::val::array(d.dwords.begin(), d.dwords.begin() + d.dword_count));
			if (dynamic) {
				entry.set("mip", mip);
				entry.set("mipCount", mips);
			}
			entry.set("format", KytyWeb::TextureFormatName(words.data())); // "" if not readable
			if (storage) {
				entry.set("uint", image.numeric_class == Prospero::TextureNumericClass::Uint);
				entry.set("read", image.read);
				entry.set("written", image.written);
				entry.set("atomic", image.atomic);
			}
			images.call<void>("push", entry);
		}
	}
	auto samplers = emscripten::val::array();
	for (uint32_t index = 0; index < program.info.samplers.size(); ++index) {
		const auto& sampler = program.info.samplers[index];
		const auto  snapshot = sampler.snapshot_index < resources.samplers.size() ? sampler.snapshot_index : index;
		if (snapshot >= resources.samplers.size()) continue;
		auto entry = emscripten::val::object();
		entry.set("binding", IR::NativeBinding(stage, Kind::Samplers));
		entry.set("element", index);
		entry.set("pointFiltering", sampler.force_point_filtering);
		const auto& d = resources.samplers[snapshot];
		entry.set("ssharp", emscripten::val::array(d.dwords.begin(), d.dwords.begin() + d.dword_count));
		samplers.call<void>("push", entry);
	}
	auto out = emscripten::val::object();
	out.set("images", images);
	out.set("samplers", samplers);
	out.set("buffersBinding", IR::NativeBinding(stage, Kind::Buffers));
	out.set("shaderDataBinding", IR::NativeBinding(stage, Kind::ShaderData));
	out.set("flattenedSrtBinding", IR::NativeBinding(stage, Kind::FlattenedSrt));
	out.set("shaderData", emscripten::val(emscripten::typed_memory_view(shader_data.size(), shader_data.data()))
	                          .call<emscripten::val>("slice"));
	out.set("flattenedSrt", emscripten::val(emscripten::typed_memory_view(resources.flattened_srt.size(),
	                                                                       resources.flattened_srt.data()))
	                            .call<emscripten::val>("slice"));
	out.set("buffers", buffers);
	out.set("userDataRegisters", user_registers);
	return out;
}

// dimension_js: how the shader declares the image (Decoder::ImageDimension), or undefined.
emscripten::val ReadTextureJs(const emscripten::val& words_js, const emscripten::val& dimension_js) {
	auto words = emscripten::convertJSArrayToNumberVector<uint32_t>(words_js);
	words.resize(8, 0u);
	KytyWeb::SetTextureGuestRead(ReadGuestBytes);
	KytyWeb::TextureData texture;
	auto out = emscripten::val::object();
	const int dimension = dimension_js.isNumber() ? dimension_js.as<int>() : 0;
	if (!KytyWeb::ReadTexture(words.data(), texture, dimension)) {
		out.set("ok", false);
		out.set("error", texture.error);
		return out;
	}
	out.set("ok", true);
	out.set("width", texture.width);
	out.set("height", texture.height);
	out.set("bytesPerRow", texture.bytes_per_row);
	out.set("format", texture.format);
	out.set("sourceAddress", static_cast<double>(texture.source_address));
	out.set("sourceSize", static_cast<double>(texture.source_size));
	char hash[17];
	std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(texture.source_hash));
	out.set("sourceHash", std::string(hash));
	out.set("data", emscripten::val(emscripten::typed_memory_view(texture.data.size(), texture.data.data())).call<emscripten::val>("slice"));
	out.set("slices", texture.slices);
	out.set("dimension", texture.dimension);
	out.set("view", texture.view);
	auto levels = emscripten::val::array();
	for (const auto& lv: texture.levels) {
		auto l = emscripten::val::object();
		l.set("width", lv.width);
		l.set("height", lv.height);
		l.set("slices", lv.slices);
		l.set("rows", lv.rows);
		l.set("columns", lv.columns);
		l.set("bytesPerRow", lv.bytes_per_row);
		l.set("data", emscripten::val(emscripten::typed_memory_view(lv.data.size(), lv.data.data())).call<emscripten::val>("slice"));
		levels.call<void>("push", l);
	}
	out.set("levels", levels);
	out.set("swizzle", texture.swizzle);
	out.set("decoded", texture.decoded);
	return out;
}

// What the page needs to run a mesh program as compute work and draw its results
// (Spirv::MeshComputeLayout).
emscripten::val MeshLayoutJs(const IR::Program& program, const ShaderMeshInputInfo& mesh) {
	const auto layout = Spirv::GetMeshComputeLayout(program.info.outputs, mesh.max_vertices, mesh.max_primitives,
	                                                mesh.output_primitive_id);
	auto out = emscripten::val::object();
	out.set("drawBinding", Spirv::MeshComputeDrawBinding);
	out.set("recordsBinding", Spirv::MeshComputeRecordsBinding);
	out.set("indicesBinding", Spirv::MeshComputeIndicesBinding);
	out.set("drawDwords", Spirv::MeshComputeDrawDwords);
	out.set("groupsDword", Spirv::MeshComputeGroupsDword);
	out.set("firstGroupDword", Spirv::MeshComputeFirstGroupDword);
	out.set("recordDwords", layout.record_dwords);
	out.set("primitives", layout.primitives);
	out.set("primitiveIds", layout.primitive_ids);
	out.set("vertices", layout.vertices);
	out.set("vertexDwords", layout.vertex_dwords);
	out.set("maxVertices", mesh.max_vertices);
	out.set("maxPrimitives", mesh.max_primitives);
	out.set("primitivesPerGroup", mesh.primitives_per_group);
	out.set("inputPrimitiveSize", mesh.InputPrimitiveSize());
	out.set("inputPrimitiveStep", mesh.InputPrimitiveStep());
	out.set("outputPrimitiveSize", mesh.output_primitive_size);
	out.set("threads", mesh.threads_num[0]);
	out.set("waveSize", mesh.wave_size);
	out.set("ldsBytes", mesh.lds_size_dwords * 4u);
	out.set("readsIndices", program.info.uses_device_address);
	auto outputs = emscripten::val::array();
	for (size_t i = 0; i < program.info.outputs.size(); ++i) {
		const auto& o = program.info.outputs[i];
		if (layout.output_offsets[i] == UINT32_MAX) continue;
		auto entry = emscripten::val::object();
		entry.set("kind", o.kind == IR::StageOutputKind::Position       ? "position"
		                  : o.kind == IR::StageOutputKind::Parameter    ? "parameter"
		                  : o.kind == IR::StageOutputKind::ClipDistance ? "clip"
		                                                                : "cull");
		entry.set("location", o.location);
		entry.set("index", o.index);
		entry.set("offset", layout.output_offsets[i]);
		outputs.call<void>("push", entry);
	}
	out.set("outputs", outputs);
	return out;
}

// --- Stage inputs ---
// What a stage's shader is compiled with, from its draw's or dispatch's registers, as KytyPS5's
// PrepareProgram and ShaderGetStaticInputInfo* (shader.cpp) and GetGraphicsPrograms
// (pipelineCache.cpp) work it out.

using WebHle::DrawRecord;
using WebHle::ShaderProgram;

constexpr uint32_t kFloatModeShift = 12; // of SPI_SHADER_PGM_RSRC1_* and COMPUTE_PGM_RSRC1

void MeshInput(const DrawRecord& d, const ShaderProgram& program, uint32_t host_subgroup_size, ShaderVertexInputInfo& info) {
	const uint32_t stages = d.shader_stages, rsrc1 = d.gs_rsrc1, rsrc2 = d.gs_rsrc2;
	const bool     merged   = (stages & 0x20u) != 0;
	const uint32_t lds_size = (rsrc2 >> 19u) & 0xffu;
	const auto     type     = static_cast<Prospero::ShaderBinaryType>(program.type);
	const bool     native_ngg = !merged && lds_size != 0;
	info.logical_stage     = ShaderType::Mesh;
	info.float_mode        = static_cast<uint8_t>(rsrc1 >> kFloatModeShift);
	info.pa_cl_vs_out_cntl = d.vs_out_cntl;
	auto& mesh             = info.mesh;
	const uint32_t gs_vgprs = (rsrc1 >> 29u) & 3u, es_vgprs = (rsrc2 >> 16u) & 3u;
	mesh.input_primitive       = d.prim_type;
	mesh.input_primitive_id    = d.primitive_id_en != 0 && gs_vgprs >= 2u;
	mesh.wave_size             = (stages & 0x00400000u) != 0 ? 32u : 64u;
	mesh.max_vertices          = d.ge_max_output;
	mesh.lds_size_dwords       = lds_size * 128u;
	mesh.scratch_size_dwords   = program.scratch_dwords;
	mesh.output_primitive_size = d.gs_out_prim_type + 1u;
	mesh.provoking_vertex      = ((d.mode_control >> 19u) & 1u) != 0 ? mesh.output_primitive_size - 1u : 0u;
	const uint32_t fast_launch = (stages >> 19u) & 3u;
	if (fast_launch > 1u) throw std::runtime_error("primitive shader fast launch mode " + std::to_string(fast_launch) + " not supported");
	mesh.fast_launch = fast_launch != 0;
	const uint32_t prim_group = d.ge_cntl & 0x1ffu, vert_group = (d.ge_cntl >> 9u) & 0x1ffu;
	using Prospero::PrimitiveType;
	const auto prim = static_cast<PrimitiveType>(d.prim_type);
	if (mesh.fast_launch) {
		if (gs_vgprs != 0u || es_vgprs != 1u || prim != PrimitiveType::kPointList || prim_group != 1u || vert_group != 1u ||
		    (d.ge_user_vgpr_en & 7u) != 0u || mesh.max_vertices != d.gs_max_vert_out)
			throw std::runtime_error("primitive shader fast launch with this setup not supported");
	} else if (merged && (gs_vgprs != 3u || es_vgprs != 3u)) {
		throw std::runtime_error("merged geometry shader inputs not supported");
	}
	if ((prim != PrimitiveType::kPointList && prim != PrimitiveType::kLineList && prim != PrimitiveType::kTriFan &&
	     prim != PrimitiveType::kTriStrip && prim != PrimitiveType::kTriList) ||
	    d.gs_out_prim_type > 2u || (!native_ngg && d.gs_max_vert_out < mesh.output_primitive_size) ||
	    vert_group < mesh.InputPrimitiveSize() || mesh.max_vertices == 0u)
		throw std::runtime_error("primitive shader assembly not supported: input " + std::to_string(d.prim_type) +
		                         ", output " + std::to_string(d.gs_out_prim_type) + ", GE_CNTL " + std::to_string(prim_group) +
		                         "/" + std::to_string(vert_group) + ", max output " + std::to_string(mesh.max_vertices));
	mesh.primitives_per_group = std::min({prim_group, mesh.InputPrimitiveCount(vert_group),
	                                      native_ngg ? mesh.InputPrimitiveCount(mesh.max_vertices)
	                                                 : mesh.max_vertices / std::max(d.gs_max_vert_out, 1u)});
	if (mesh.primitives_per_group == 0u) throw std::runtime_error("primitive shader groups hold no primitives");
	mesh.vertices_per_group = mesh.InputVertexCount(mesh.primitives_per_group);
	mesh.max_primitives     = mesh.primitives_per_group * (d.ngg_subgrp_cntl & 0x1ffu);
	const auto threads = std::max(native_ngg && !mesh.fast_launch ? mesh.vertices_per_group : mesh.max_vertices,
	                              mesh.max_primitives);
	mesh.threads_num[0] = ((threads + mesh.wave_size - 1u) / mesh.wave_size) * mesh.wave_size;
	mesh.threads_num[1] = mesh.threads_num[2] = 1u;
	if (host_subgroup_size != 0) mesh.host_subgroup_size = host_subgroup_size;
	info.wave_size = mesh.wave_size;
	if (type == Prospero::ShaderBinaryType::kGsFront && d.gs_addr == 0) throw std::runtime_error("a primitive shader without its back half");
}

void VertexInput(const DrawRecord& d, const ShaderProgram& program, ShaderVertexInputInfo& info) {
	info.float_mode          = static_cast<uint8_t>(d.gs_rsrc1 >> kFloatModeShift);
	info.wave_size           = (d.shader_stages & 0x00400000u) != 0 ? 32u : 64u;
	info.lds_size_dwords     = ((d.gs_rsrc2 >> 19u) & 0xffu) * 128u;
	info.scratch_size_dwords = program.scratch_dwords;
	// WebGPU's vertex shaders set no point size, layer, viewport or cull distance.
	info.pa_cl_vs_out_cntl = d.vs_out_cntl & ~((1u << 16u) | (1u << 18u) | (1u << 19u) | 0xff00u);
}

// CB_BLENDn_CONTROL.
HW::BlendControl DecodeBlend(uint32_t control) {
	const auto field = [&](uint32_t shift, uint32_t mask) { return static_cast<uint8_t>((control >> shift) & mask); };
	return {.color_srcblend       = field(0, 0x1f),
	        .color_comb_fcn       = field(5, 7),
	        .color_destblend      = field(8, 0x1f),
	        .alpha_srcblend       = field(16, 0x1f),
	        .alpha_comb_fcn       = field(21, 7),
	        .alpha_destblend      = field(24, 0x1f),
	        .separate_alpha_blend = field(29, 1) != 0,
	        .enable               = field(30, 1) != 0};
}

void PixelInput(const DrawRecord& d, const ShaderProgram& program, ShaderPixelInputInfo& info) {
	info.float_mode          = static_cast<uint8_t>(d.ps_rsrc1 >> kFloatModeShift);
	info.scratch_size_dwords = program.scratch_dwords;
	info.lds_size_dwords     = ((d.ps_rsrc2 >> 8u) & 0xffu) * 128u;
	info.input_num           = std::min<uint32_t>(d.ps_in_control & 0x3fu, std::size(info.interpolator_settings));
	info.wave_size           = (d.ps_in_control & 0x8000u) != 0 ? 32u : 64u;
	// ShaderCalcPsSystemInputBase: the VGPRs of the inputs SPI_PS_INPUT_ADDR makes room for.
	constexpr std::array<uint8_t, 8> kInputRegisters {2, 2, 2, 3, 2, 2, 2, 1};
	info.ps_system_input_base = 0;
	for (uint32_t i = 0; i < kInputRegisters.size(); ++i)
		if ((d.ps_input_addr & (1u << i)) != 0) info.ps_system_input_base += kInputRegisters[i];
	const uint32_t active = d.ps_input_ena & d.ps_input_addr;
	if ((active & 1u) != 0) info.ps_perspective_sample_vgpr = 0;
	if ((active & 2u) != 0) info.ps_perspective_center_vgpr = (active & 1u) != 0 ? 2u : 0u;
	if ((active & 4u) != 0) info.ps_perspective_centroid_vgpr = 2u * std::popcount(active & 3u);
	info.custom_interpolation_mask = program.custom_inputs & static_cast<uint32_t>((uint64_t {1} << info.input_num) - 1u);
	info.ps_pos_x               = (active & 0x100u) != 0;
	info.ps_pos_y               = (active & 0x200u) != 0;
	info.ps_pos_z               = (active & 0x400u) != 0;
	info.ps_pos_w               = (active & 0x800u) != 0;
	info.ps_front_face          = (active & 0x1000u) != 0;
	info.ps_front_face_all_bits = (d.baryc_control & 0x01000000u) != 0;
	info.ps_ancillary           = (active & 0x2000u) != 0;
	info.ps_no_perspective      = (active & 0x20u) != 0;
	info.ps_pixel_kill_enable         = ((d.shader_control >> 6u) & 1u) != 0;
	info.ps_depth_export_enable       = (d.shader_control & 1u) != 0;
	info.ps_sample_mask_export_enable = ((d.shader_control >> 8u) & 1u) != 0;
	// (ps_sample_shading needs samples and ps_early_z an early depth test, which WGSL doesn't have.)
	std::copy_n(d.ps_input_cntl, info.input_num, info.interpolator_settings);

	info.target_shader_mask = d.shader_mask;
	for (uint32_t i = 0; i < 8; ++i) {
		const uint32_t slot = ShaderPixelExportTarget(d.shader_mask, i);
		const uint32_t mode = (d.col_format >> (i * 4u)) & 0xfu;
		info.target_output_mode[i] = static_cast<uint8_t>(mode);
		if (slot >= 8 || mode == 0) continue;
		const auto& target = d.targets[slot];
		if (target.base == 0) continue;
		if ((d.color_outputs & (1u << slot)) != 0) info.target_export_mapping[i] = KytyWeb::ColorTargetFormat(target.info).mapping;
		if (((d.target_mask >> (slot * 4u)) & 0xfu) == 0) continue;
		const auto type = static_cast<Prospero::ChannelType>((target.info >> 8u) & 7u);
		if (type == Prospero::ChannelType::kUInt) info.target_uint_mask |= 1u << i;
		if (type == Prospero::ChannelType::kSInt) info.target_sint_mask |= 1u << i;
		if (Prospero::ResolveRenderTargetFormat(static_cast<Prospero::ChannelLayout>((target.info >> 2u) & 0x1fu), type).buffer_format ==
		    Prospero::BufferFormat::k11_11_10UNorm) {
			// Drawn as R32 UInt, which the shader packs the colour into.
			if (mode != 9u) throw std::runtime_error("an 11_11_10 UNorm target exported to in format " + std::to_string(mode) + " not supported");
			info.target_packed_unorm_mask |= 1u << i;
			info.target_round_mode |= static_cast<uint8_t>(((target.info >> 18u) & 1u) << i);
		}
	}
	info.parameter_mode = d.primitive_shader == 0 && Prospero::IsRectList(static_cast<Prospero::PrimitiveType>(d.prim_type))
	                          ? ShaderPixelParameterMode::Rectangle
	                      : ((d.mode_control >> 19u) & 1u) != 0 ? ShaderPixelParameterMode::LastVertex
	                                                            : ShaderPixelParameterMode::FirstVertex;

	// Blending with a second colour, or with an alpha that the target's channel order moves away
	// from the last channel: the shader's second output carries it.
	const auto blend = DecodeBlend(d.targets[0].blend);
	if (!blend.enable || (d.targets[0].info & 0x10000u) != 0) return; // BLEND_BYPASS
	const auto dual = [](uint8_t factor) { return BlendFactorIsDualSource(factor); };
	info.dual_source_blending = dual(blend.color_srcblend) || dual(blend.color_destblend) ||
	                            (blend.separate_alpha_blend && (dual(blend.alpha_srcblend) || dual(blend.alpha_destblend)));
	if (info.dual_source_blending) {
		info.target_output_mode[1]    = info.target_output_mode[0];
		info.target_export_mapping[1] = info.target_export_mapping[0];
		info.target_uint_mask &= ~2u;
		info.target_sint_mask &= ~2u;
	} else if (info.target_output_mode[0] != 0 && info.target_output_mode[0] != 7 &&
	           std::all_of(std::begin(info.target_output_mode) + 1, std::end(info.target_output_mode), [](uint8_t mode) { return mode == 0; })) {
		switch (ClassifyBlendMapping(blend, info.target_export_mapping[0])) {
			case BlendMappingSupport::SourceAlpha: info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha; break;
			case BlendMappingSupport::SourceAlphaOne: info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne; break;
			case BlendMappingSupport::SourceAlphaZero: info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero; break;
			default: break;
		}
		if (info.alpha_blend_source != ShaderAlphaBlendSource::None) {
			info.dual_source_blending     = true;
			info.target_output_mode[1]    = info.target_output_mode[0];
			info.target_export_mapping[1] = {};
		}
	}
}

void ComputeInput(const DrawRecord& d, const ShaderProgram& program, uint32_t host_subgroup_size, ShaderComputeInputInfo& info) {
	const uint32_t rsrc2 = d.cs_rsrc2;
	for (uint32_t i = 0; i < 3; ++i) info.threads_num[i] = std::max(d.threads[i], 1u);
	info.lds_size_dwords     = ((rsrc2 >> 15u) & 0x1ffu) * 128u;
	info.scratch_size_dwords = program.scratch_dwords;
	info.float_mode          = static_cast<uint8_t>(d.cs_rsrc1 >> kFloatModeShift);
	info.group_id[0]         = ((rsrc2 >> 7u) & 1u) != 0;
	info.group_id[1]         = ((rsrc2 >> 8u) & 1u) != 0;
	info.group_id[2]         = ((rsrc2 >> 9u) & 1u) != 0;
	info.tg_size_en          = ((rsrc2 >> 10u) & 1u) != 0;
	info.thread_ids_num      = static_cast<int>((rsrc2 >> 11u) & 3u) + 1;
	info.workgroup_register  = static_cast<int>((rsrc2 >> 1u) & 0x1fu);
	// DISPATCH_INITIATOR: CS_W32_EN is bit 15, USE_THREAD_DIMENSIONS bit 5.
	info.wave_size = (d.initiator & 0x8000u) != 0 ? 32u : 64u;
	// The GPU's subgroup size, when the page runs waves on subgroups: 32 for a 64-lane wave runs
	// two lanes per invocation, as KytyPS5 does on such GPUs.
	if (host_subgroup_size != 0) info.host_subgroup_size = host_subgroup_size;
	for (uint32_t i = 0; i < 3; ++i) info.workgroup_counts[i] = d.groups[i];
	// A dispatch counted in threads, whose shader masks off the threads of the last groups that
	// lie past them.
	if ((d.initiator & 0x20u) != 0) {
		info.dispatch_thread_dimensions = true;
		for (uint32_t i = 0; i < 3; ++i) {
			info.dispatch_threads_num[i] = d.groups[i];
			info.workgroup_counts[i]     = (d.groups[i] + info.threads_num[i] - 1u) / info.threads_num[i];
		}
	}
}

// A dispatch whose shader only stores one DWORD all over a buffer, as the ones games clear memory
// with do (ResolveComputeBufferFill in renderCompute.cpp): sets { address, size, value }. Or all over
// a stencil plane (UniformFillKind::Image in TryConsumeComputeFill): { stencil (its address), width,
// height, first, last (its slices), value }. DISPATCH_INITIATOR may only say how the shader is run:
// COMPUTE_SHADER_EN and FORCE_START_AT_000, thread dimensions, 32-lane waves.
bool ResolveComputeFill(const DrawRecord& d, const ShaderComputeInputInfo& input, const IR::ResourceSnapshot& resources,
                        emscripten::val& out) {
	const auto& fill    = resources.uniform_fill;
	const auto& threads = input.threads_num;
	const bool  counts_threads = input.dispatch_thread_dimensions;
	if (fill.kind == IR::UniformFillKind::None || (d.initiator & ~0x8000u) != (counts_threads ? 0x61u : 0x41u)) return false;
	const auto disjoint = [&](uint64_t address, uint64_t size, uint32_t except) {
		for (uint32_t i = 0; i < resources.buffers.size(); ++i) {
			ShaderBufferResource source {};
			std::memcpy(&source, resources.buffers[i].dwords.data(), sizeof(source));
			if (i != except && source.Base48() < address + size && address < source.Base48() + source.GetSize()) return false;
		}
		return true;
	};
	out = emscripten::val::object();
	out.set("value", fill.value);
	if (fill.kind == IR::UniformFillKind::Image) {
		ShaderTextureResource t {};
		if (resources.images.empty() || counts_threads || fill.value > 255) return false;
		std::memcpy(&t, resources.images[0].dwords.data(), sizeof(t));
		if (t.IsNull() || t.Format() != Prospero::BufferFormat::k8UInt || t.Type() != Prospero::ImageType::kColor2DArray || t.MetaCompress() ||
		    t.WriteCompress() || t.BaseLevel() != 0 || t.BaseArray5() > t.Depth() || t.DstSelX() != 4)
			return false;
		const std::array<uint32_t, 3> extents {t.Width5() + 1u, t.Height5() + 1u, t.Depth() - t.BaseArray5() + 1u};
		for (uint32_t i = 0; i < 3; ++i)
			if (threads[i] != fill.group_stride[i] || d.groups[i] != (extents[i] + threads[i] - 1u) / threads[i]) return false;
		if (!disjoint(t.Base40(), uint64_t {extents[0]} * extents[1] * (t.Depth() + 1u), UINT32_MAX)) return false;
		out.set("stencil", static_cast<double>(t.Base40()));
		out.set("width", extents[0]);
		out.set("height", extents[1]);
		out.set("first", t.BaseArray5());
		out.set("last", t.Depth());
		return true;
	}
	ShaderBufferResource b {};
	std::memcpy(&b, resources.buffers[fill.resource].dwords.data(), sizeof(b));
	constexpr std::array formats {Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt, Prospero::BufferFormat::k32_32_32UInt,
	                              Prospero::BufferFormat::k32_32_32_32UInt};
	if (b.Stride() != fill.words * 4u || b.Format() != formats[fill.words - 1] || b.SwizzleEnabled() || b.IndexStride() != 0 || b.AddTid() ||
	    b.OutOfBounds() == 3 || b.Base48() == 0 || (b.Base48() & 3u) != 0)
		return false;
	if (threads[0] != fill.group_stride[0] || threads[1] != 1 || threads[2] != 1 || d.groups[0] == 0 || d.groups[1] != 1 || d.groups[2] != 1 ||
	    (counts_threads && d.groups[0] % threads[0] != 0))
		return false;
	const uint64_t invocations = counts_threads ? d.groups[0] : uint64_t {d.groups[0]} * threads[0];
	const uint64_t elements = b.NumRecords(), size = b.GetSize();
	const bool     covered = fill.bounded_elements != 0 ? fill.bounded_elements == elements && invocations >= elements : invocations == elements;
	if (!covered || size == 0 || size > UINT32_MAX || !disjoint(b.Base48(), size, fill.resource)) return false;
	out.set("address", static_cast<double>(b.Base48()));
	out.set("size", static_cast<double>(size));
	return true;
}

// Every input a compiled shader depends on besides its code (BuildStageStaticKey in shader.cpp).
void AddToKey(std::vector<uint32_t>& key, const ShaderVertexInputInfo& info) {
	const auto& m = info.mesh;
	key.insert(key.end(), {info.wave_size, info.float_mode, info.scratch_size_dwords, info.lds_size_dwords, info.pa_cl_vs_out_cntl,
	                       m.input_primitive, m.output_primitive_size, m.primitives_per_group, m.vertices_per_group, m.max_vertices,
	                       m.max_primitives, m.provoking_vertex, static_cast<uint32_t>(m.fast_launch),
	                       static_cast<uint32_t>(m.input_primitive_id), m.threads_num[0], m.lds_size_dwords, m.scratch_size_dwords,
	                       m.host_subgroup_size, m.wave_size});
}
void AddToKey(std::vector<uint32_t>& key, const ShaderPixelInputInfo& info) {
	const std::array<bool, 13> flags {info.ps_pos_x, info.ps_pos_y, info.ps_pos_z, info.ps_pos_w, info.ps_front_face,
	                                  info.ps_front_face_all_bits, info.ps_ancillary, info.ps_no_perspective,
	                                  info.ps_pixel_kill_enable, info.ps_depth_export_enable, info.ps_sample_mask_export_enable,
	                                  info.dual_source_blending, false};
	uint32_t bits = 0;
	for (size_t i = 0; i < flags.size(); ++i) bits |= static_cast<uint32_t>(flags[i]) << i;
	key.insert(key.end(), {bits, info.wave_size, info.float_mode, info.scratch_size_dwords, info.lds_size_dwords, info.input_num,
	                       info.ps_system_input_base, info.custom_interpolation_mask, info.ps_perspective_center_vgpr,
	                       info.ps_perspective_sample_vgpr, info.ps_perspective_centroid_vgpr,
	                       static_cast<uint32_t>(info.parameter_mode), static_cast<uint32_t>(info.alpha_blend_source),
	                       info.target_shader_mask, info.target_packed_unorm_mask, info.target_round_mode, info.target_uint_mask,
	                       info.target_sint_mask});
	for (uint32_t i = 0; i < 8; ++i) key.push_back(info.target_output_mode[i] | (static_cast<uint32_t>(info.target_export_mapping[i].packed) << 8u));
	key.insert(key.end(), std::begin(info.interpolator_settings), std::begin(info.interpolator_settings) + info.input_num);
}
void AddToKey(std::vector<uint32_t>& key, const ShaderComputeInputInfo& info) {
	key.insert(key.end(), {info.wave_size, info.float_mode, info.scratch_size_dwords, info.lds_size_dwords, info.host_subgroup_size,
	                       static_cast<uint32_t>(info.thread_ids_num), static_cast<uint32_t>(info.workgroup_register),
	                       static_cast<uint32_t>(info.dispatch_thread_dimensions), static_cast<uint32_t>(info.tg_size_en)});
	for (uint32_t i = 0; i < 3; ++i) key.insert(key.end(), {info.threads_num[i], static_cast<uint32_t>(info.group_id[i])});
}

// --- Programs ---

// A shader's code in guest memory and its hash, read again when sceAgcCreateShader gave its
// address another one. For one that it was never called for, up to its end and each time.
struct ProgramCode {
	std::vector<uint32_t> code;
	uint64_t              hash    = 0;
	uint32_t              version = 0;
};
std::unordered_map<uint64_t, ProgramCode> g_program_code;

constexpr size_t kMaxProgramDwords = 1u << 18u;

// Whether the S_ENDPGM at the end of `code` ends the program: no branch before it goes past it.
bool ProgramEnds(const std::vector<uint32_t>& code, size_t* furthest) {
	const size_t   at   = code.size() - 1;
	const uint32_t word = code[at];
	if (word == 0xbf810000u) return *furthest <= at;
	const uint32_t op = word >> 16u; // SOPP: S_BRANCH, S_CBRANCH_*
	if (op == 0xbf82u || (op >= 0xbf84u && op <= 0xbf89u)) {
		const auto target = static_cast<int64_t>(at) + 1 + static_cast<int16_t>(word & 0xffffu);
		if (target > static_cast<int64_t>(*furthest)) *furthest = static_cast<size_t>(target);
	}
	return false;
}

std::vector<uint32_t> ScanProgram(uint64_t address) {
	std::vector<uint32_t> code;
	size_t                furthest = 0;
	uint32_t              word     = 0;
	for (uint64_t a = address; code.size() < kMaxProgramDwords && kyty_cpu_read(a, &word, 4) == 0; a += 4) {
		code.push_back(word);
		if (ProgramEnds(code, &furthest)) break;
	}
	return code;
}

const ProgramCode& ReadProgram(uint64_t address, const ShaderProgram& program) {
	ProgramCode& p = g_program_code[address];
	if (program.version != 0 && p.version == program.version) return p;
	std::vector<uint32_t> code;
	if (program.code_size >= 4 && program.code_size / 4 <= kMaxProgramDwords) {
		code.resize(program.code_size / 4);
		if (kyty_cpu_read(address, code.data(), code.size() * 4) != 0) code.clear();
	}
	if (code.empty()) code = ScanProgram(address);
	if (code.empty()) throw std::runtime_error("a shader that isn't in memory");
	p.version = program.version;
	if (code != p.code) {
		p.code = std::move(code);
		p.hash = XXH3_64bits(p.code.data(), p.code.size() * 4);
	}
	return p;
}

// Shaders compiled so far, as KytyPS5's shader cache keeps them: the resource plan is extracted
// once per shader, then every draw re-materializes resources from its user data, and a new
// SPIR-V variant is compiled only when the resource specialization (formats, strides, image
// kinds) differs from the ones seen before. Constant changes then only refresh bindings.
struct ShaderVariant {
	IR::ResourceSpecialization specialization;
	std::vector<uint32_t>      function_code; // of the functions it calls
	CompileResult              compiled;
	uint32_t                   id = 0;
};
struct CachedShader {
	IR::ResourcePlan              plan;
	std::unique_ptr<ShaderSource> calls; // a shader that calls functions its data points at
	std::vector<std::unique_ptr<ShaderVariant>> variants;

	[[nodiscard]] std::span<const uint32_t> FunctionCode() const {
		return calls ? std::span<const uint32_t>(calls->linked->code).subspan(calls->code.size()) : std::span<const uint32_t> {};
	}
};
std::unordered_map<std::string, CachedShader> g_shader_cache;
uint32_t                                      g_next_variant = 1;
uint64_t                                      g_variant_hits = 0;

// --- compileShader ---

// The registers of a shader compiled without a draw, as tests give them: a pixel shader's
// { inputNum, settings, inputAddr, shaderMask, colFormat, uintMask, sintMask (exports to
// integer targets) }, a compute shader's { threads, rsrc2, waveSize, dispatchThreads } or a
// primitive shader's { stages, rsrc1, rsrc2, ... }.
struct Registers {
	const emscripten::val& js;
	[[nodiscard]] uint32_t operator()(const char* name, uint32_t fallback = 0) const {
		const auto v = js[name];
		return v.isUndefined() || v.isNull() ? fallback : v.as<uint32_t>();
	}
	void Copy(const char* name, uint32_t* out, size_t count) const {
		const auto v = js[name];
		if (v.isUndefined() || v.isNull()) return;
		const auto given = emscripten::convertJSArrayToNumberVector<uint32_t>(v);
		std::copy_n(given.begin(), std::min(given.size(), count), out);
	}
};

DrawRecord RecordFromOptions(const emscripten::val& options, ShaderProgram& program) {
	const auto option = [&](const char* name) {
		return options.isUndefined() || options.isNull() ? emscripten::val::undefined() : options[name];
	};
	constexpr uint32_t kFloatMode = 0xc0u << kFloatModeShift; // no flushing
	DrawRecord d;
	d.gs_rsrc1 = d.ps_rsrc1 = d.cs_rsrc1 = kFloatMode;
	d.ps_in_control = 1;
	d.ps_input_ena = d.ps_input_addr = 2;
	for (uint32_t i = 0; i < 32; ++i) d.ps_input_cntl[i] = i;
	d.shader_mask = d.target_mask = 0xffffffffu;
	std::fill_n(d.threads, 3, 1u);
	std::fill_n(d.groups, 3, 1u);
	if (const auto js = option("pixel"); !js.isUndefined() && !js.isNull()) {
		const Registers r {js};
		d.ps_in_control = r("inputNum");
		d.ps_input_ena = d.ps_input_addr = r("inputAddr");
		r.Copy("settings", d.ps_input_cntl, 32);
		d.shader_mask    = r("shaderMask", 0xffffffffu);
		d.col_format     = r("colFormat");
		d.shader_control = r("shaderControl");
		d.target_mask    = d.shader_mask;
		const uint32_t uints = r("uintMask"), sints = r("sintMask");
		for (uint32_t i = 0; i < 8; ++i) {
			const uint32_t slot = ShaderPixelExportTarget(d.shader_mask, i);
			if (slot >= 8) break;
			d.targets[slot].base = 1;
			d.targets[slot].info = ((uints >> i) & 1u) != 0 ? 4u << 8u : ((sints >> i) & 1u) != 0 ? 5u << 8u : 0u;
		}
	}
	if (const auto js = option("compute"); !js.isUndefined() && !js.isNull()) {
		const Registers r {js};
		r.Copy("threads", d.threads, 3);
		d.cs_rsrc2  = r("rsrc2");
		d.initiator = r("waveSize", 64) == 32 ? 0x8000u : 0u;
		if (const auto dims = js["dispatchThreads"]; !dims.isUndefined() && !dims.isNull()) {
			r.Copy("dispatchThreads", d.groups, 3);
			d.initiator |= 0x20u;
		}
	}
	if (const auto js = option("mesh"); !js.isUndefined() && !js.isNull()) {
		const Registers r {js};
		d.shader_stages    = r("stages");
		d.gs_rsrc1         = r("rsrc1") | kFloatMode;
		d.gs_rsrc2         = r("rsrc2");
		d.prim_type        = r("primType");
		d.ge_cntl          = r("geCntl");
		d.ge_max_output    = r("maxOutput");
		d.ngg_subgrp_cntl  = r("subgroups");
		d.gs_out_prim_type = r("outPrimType");
		d.gs_max_vert_out  = r("maxVertOut");
		d.primitive_id_en  = r("primitiveId");
		d.ge_user_vgpr_en  = r("userVgprEn");
		d.vs_out_cntl      = r("vsOutCntl");
		d.mode_control     = r("provokingLast") << 19u;
		program.type       = static_cast<uint8_t>(r("type", 0xff));
	}
	return d;
}

bool ReadForSpecialization(void*, uint64_t address, std::span<uint32_t> values) {
	for (size_t i = 0; i < values.size(); ++i) values[i] = ReadDescriptorMemory(address + 4 * i);
	return !values.empty();
}

// compileShader(code, stage, wantIr, options): RDNA code (a Uint32Array, or a guest address) to
// SPIR-V and what to bind for it. stage: 1 vertex, 2 pixel, 3 compute, 4 a primitive shader (for
// a mesh shader). options: user data (a Uint32Array), or { userData, draw (the id of the
// takeDraws record it is for; without one, the registers above), groups (a dispatch's
// workgroups, or threads, in place of the record's), hostSubgroupSize, shaderBase (the guest
// address of code given as an array), spirvIfNew (leave out SPIR-V the caller has seen, by
// variant, and what only tests look at) }. A dispatch that does no more than fill memory has `fill`
// (ResolveComputeFill).
emscripten::val CompileShader(const emscripten::val& code_js, int stage, bool want_ir,
                              const emscripten::val& options_js) {
	auto result = emscripten::val::object();
	IR::SetSrtGuestRead(ReadDescriptorMemory);
	g_read_gpu_only = false;
	try {
		const bool has_options = !options_js.isUndefined() && !options_js.isNull() && options_js["length"].isUndefined();
		const auto option      = [&](const char* name) { return has_options ? options_js[name] : emscripten::val::undefined(); };
		const auto given       = [](const emscripten::val& v) { return !v.isUndefined() && !v.isNull(); };
		const bool brief       = given(option("spirvIfNew")) && option("spirvIfNew").as<bool>();

		// The draw or dispatch it is for, and its code.
		ShaderProgram     program;
		DrawRecord        record;
		const DrawRecord* d = nullptr;
		if (const auto id = option("draw"); given(id)) {
			d = WebHle::FindDraw(id.as<uint32_t>());
			if (d == nullptr) throw std::runtime_error("a draw that is over");
		}
		const bool     by_address  = code_js.isNumber();
		const uint64_t address     = by_address ? static_cast<uint64_t>(code_js.as<double>()) : 0;
		uint64_t       shader_base = address;
		if (by_address) program = WebHle::FindShaderProgram(address);
		if (d == nullptr) {
			record = RecordFromOptions(has_options ? options_js : emscripten::val::undefined(), program);
			d      = &record;
		}
		ProgramCode        own;
		const ProgramCode* source = &own;
		if (by_address) {
			source = &ReadProgram(address, program);
		} else {
			own.code    = emscripten::convertJSArrayToNumberVector<uint32_t>(code_js);
			own.hash    = XXH3_64bits(own.code.data(), own.code.size() * 4);
			shader_base = given(option("shaderBase")) ? static_cast<uint64_t>(option("shaderBase").as<double>())
			                                          : reinterpret_cast<uint64_t>(own.code.data());
		}
		const bool options_have_groups = given(option("groups"));
		if (options_have_groups) {
			record = *d;
			Registers {options_js}.Copy("groups", record.groups, 3);
			d = &record;
		}
		// Counts that only the GPU has are read when descriptors depend on them.
		const uint64_t indirect_args = options_have_groups || stage != static_cast<int>(ShaderType::Compute) ? 0 : d->indirect_args;
		const uint32_t host_subgroup_size = given(option("hostSubgroupSize")) ? option("hostSubgroupSize").as<uint32_t>() : 0u;

		CompileOptions options;
		options.stage   = static_cast<ShaderType>(stage);
		options.dump_ir = want_ir;
		// WebGPU has no mesh shaders (KytyPS5's emitter makes them compute shaders instead), no 8 or
		// 16-bit storage buffer elements (narrow loads and stores go through 32-bit words) and no
		// signed atomics on unsigned words.
		static constexpr Spirv::Profile kWebProfile {
		    .narrow_storage = false, .signed_atomics = false, .mesh_as_compute = true};
		options.profile = &kWebProfile;
		std::vector<uint32_t>  key {static_cast<uint32_t>(stage), static_cast<uint32_t>(source->hash), static_cast<uint32_t>(source->hash >> 32u),
		                            static_cast<uint32_t>(source->code.size())};
		ShaderVertexInputInfo  vertex {};
		ShaderPixelInputInfo   pixel {};
		ShaderComputeInputInfo compute {};
		std::array<uint32_t, 64> user_data {};
		uint32_t                 user_first = 0;
		switch (options.stage) {
			case ShaderType::Mesh:
				MeshInput(*d, program, host_subgroup_size, vertex);
				options.input_info.vertex = &vertex;
				options.wave_size         = vertex.mesh.wave_size;
				// The program reads its user SGPRs from s8 up with user data counted from s0; one compiled
				// in two halves also finds its back half's user data at the address in s0 and s1.
				user_first = 8;
				if (static_cast<Prospero::ShaderBinaryType>(program.type) == Prospero::ShaderBinaryType::kGsFront) {
					const ShaderProgram back      = WebHle::FindShaderProgram(d->gs_addr);
					const ProgramCode&  back_code = ReadProgram(d->gs_addr, back);
					options.back_code             = back_code.code;
					user_data[0]                  = static_cast<uint32_t>(d->gs_user_data_addr);
					user_data[1]                  = static_cast<uint32_t>(d->gs_user_data_addr >> 32u);
					vertex.mesh.scratch_size_dwords = std::max(vertex.mesh.scratch_size_dwords, back.scratch_dwords);
					key.insert(key.end(), {static_cast<uint32_t>(back_code.hash), static_cast<uint32_t>(back_code.hash >> 32u)});
				}
				AddToKey(key, vertex);
				break;
			case ShaderType::Vertex:
				VertexInput(*d, program, vertex);
				options.input_info.vertex = &vertex;
				options.wave_size         = vertex.wave_size;
				options.user_data_base    = 8; // PS5 vertex (NGG) shaders get their user data in s8 up (pipelineCache.cpp)
				AddToKey(key, vertex);
				break;
			case ShaderType::Pixel:
				PixelInput(*d, program, pixel);
				options.input_info.pixel = &pixel;
				options.wave_size        = pixel.wave_size;
				AddToKey(key, pixel);
				break;
			case ShaderType::Compute:
				ComputeInput(*d, program, host_subgroup_size, compute);
				options.input_info.compute = &compute;
				options.wave_size          = compute.wave_size;
				AddToKey(key, compute);
				break;
			default: throw std::runtime_error("shader stage " + std::to_string(stage) + " not supported");
		}
		const auto user_data_js = has_options ? options_js["userData"] : options_js;
		if (given(user_data_js)) {
			const auto words = emscripten::convertJSArrayToNumberVector<uint32_t>(user_data_js);
			std::copy_n(words.begin(), std::min(words.size(), user_data.size() - user_first), user_data.begin() + user_first);
		} else {
			std::copy_n(options.stage == ShaderType::Pixel ? d->ps_user_data : d->vs_user_data, 32, user_data.begin() + user_first);
		}
		options.user_data   = user_data;
		options.shader_hash = source->hash;

		const IR::SrtRuntime runtime {.user_data                  = options.user_data,
		                              .shader_base                = shader_base,
		                              .read_specialization_memory = ReadForSpecialization,
		                              .workgroup_counts           = compute.workgroup_counts,
		                              .indirect_args_address      = indirect_args};
		IR::ResourceSnapshot       resources;
		IR::ResourceSpecialization specialization;
		const std::string cache_key(reinterpret_cast<const char*>(key.data()), key.size() * 4);
		auto              it = want_ir ? g_shader_cache.end() : g_shader_cache.find(cache_key);
		CachedShader      uncached;
		std::optional<TranslateResult> translated;
		// As PipelineCache::GetProgram: a shader that calls functions is linked with the ones its data
		// points at now, and compiled again when those change.
		const auto translate = [&](ShaderSource* calls) {
			if (calls == nullptr) return TranslateProgram(std::span<const uint32_t>(source->code), options);
			auto out                 = TranslateProgram(calls->linked->decoded, options);
			out.program.source_reads = calls->reads;
			return out;
		};
		if (it == g_shader_cache.end()) {
			ShaderSource prepared = PrepareShaderSource(source->code, options);
			if (prepared.unsupported_call_pc != UINT32_MAX) throw std::runtime_error("a shader that calls functions the GPU picks not supported");
			if (!prepared.calls.empty()) {
				uncached.calls = std::make_unique<ShaderSource>(std::move(prepared));
				RefreshShaderSource(*uncached.calls, runtime);
				translated = translate(uncached.calls.get());
			} else {
				translated = TranslateProgram(prepared.decoded, options);
			}
			uncached.plan = IR::ExtractResourcePlan(translated->program);
		} else if (it->second.calls) {
			const auto revision = it->second.calls->revision;
			RefreshShaderSource(*it->second.calls, runtime);
			it->second.plan.source_reads = it->second.calls->reads;
			if (revision != it->second.calls->revision) {
				translated      = translate(it->second.calls.get());
				it->second.plan = IR::ExtractResourcePlan(translated->program);
			}
		}
		CachedShader& shader = it != g_shader_cache.end() ? it->second
		                       : want_ir                  ? uncached
		                                                  : g_shader_cache.emplace(cache_key, std::move(uncached)).first->second;
		if (!IR::MaterializeResources(shader.plan, runtime, resources, specialization))
			throw std::runtime_error("shader resources could not be resolved in the browser yet");
		ShaderVariant* variant      = nullptr;
		bool           compiled_now = false;
		for (auto& v: shader.variants)
			if (v->specialization == specialization && std::ranges::equal(v->function_code, shader.FunctionCode())) variant = v.get();
		if (variant == nullptr) {
			if (!translated) translated = translate(shader.calls.get());
			auto fresh            = std::make_unique<ShaderVariant>();
			fresh->specialization = specialization;
			fresh->function_code.assign(shader.FunctionCode().begin(), shader.FunctionCode().end());
			// WebGPU has no push constants: an empty push window moves the shader's data (user-data
			// registers and the like) into its "shader_data" storage buffer.
			fresh->compiled = CompileProgram(std::move(*translated), options, specialization, IR::PushData::Window {.begin = 0, .end = 0});
			fresh->id       = g_next_variant++;
			variant         = shader.variants.emplace_back(std::move(fresh)).get();
			compiled_now    = true;
		} else {
			g_variant_hits++;
		}
		const auto& compiled = variant->compiled;
		result.set("ok", true);
		result.set("variant", variant->id);
		if (compiled_now || !brief) {
			result.set("spirv", emscripten::val(emscripten::typed_memory_view(compiled.spirv.size(), compiled.spirv.data()))
			                        .call<emscripten::val>("slice"));
		}
		result.set("bindings", PrepareBindings(compiled.program, resources,
		                                       compute.dispatch_thread_dimensions ? compute.dispatch_threads_num : nullptr));
		if (options.stage == ShaderType::Mesh) result.set("mesh", MeshLayoutJs(compiled.program, vertex.mesh));
		if (options.stage == ShaderType::Compute && indirect_args == 0 && resources.specialization_reads.empty()) {
			// For a dispatch that may do no more than clear or fill something. clearsMetadata: its shader
			// can (TryConsumeComputeMetaClear in renderCompute.cpp), if the page finds that the buffers it
			// writes are metadata. A whole-surface clear needs no XOR-swizzled tile addresses.
			const auto& info = compiled.program.info;
			result.set("clearsMetadata", !info.has_bitwise_xor && !compiled.program.has_address_writes &&
			                                 std::ranges::none_of(info.images, [](const auto& image) { return image.written; }));
			auto fill = emscripten::val::undefined();
			if (ResolveComputeFill(*d, compute, resources, fill)) result.set("fill", fill);
		}
		if (options.stage == ShaderType::Pixel && pixel.dual_source_blending) {
			// 0: the shader's own second colour. Else the first one's alpha (1), with which factor for
			// alpha (2: one, 3: zero).
			result.set("secondSource", static_cast<int>(pixel.alpha_blend_source));
		}
		if (!brief) {
			result.set("buffers", static_cast<int>(compiled.program.info.buffers.size()));
			result.set("images", static_cast<int>(compiled.program.info.images.size()));
			result.set("samplers", static_cast<int>(compiled.program.info.samplers.size()));
			result.set("srtWords", emscripten::val::array(resources.flattened_srt.begin(), resources.flattened_srt.end()));
			auto buffers = emscripten::val::array();
			for (const auto& buffer: resources.buffers)
				buffers.call<void>("push", emscripten::val::array(buffer.dwords.begin(), buffer.dwords.begin() + buffer.dword_count));
			result.set("bufferDescriptors", buffers);
		}
		if (want_ir) {
			result.set("ir", compiled.ir_dump);
			result.set("decoded", compiled.decoded_dump);
		}
	} catch (const std::exception& e) {
		result.set("ok", false);
		result.set("error", std::string(e.what()));
	}
	if (g_read_gpu_only) result.set("readGpuOnly", true);
	return result;
}

// What a colour target (CB_COLORn_INFO) is drawn as: its WebGPU format ("" if there is none), the
// guest's BufferFormat, and for each of the WebGPU format's channels the exported one it gets
// (mapping) and the guest's stored one it is (storage), two bits each (ColorComponentMapping).
emscripten::val ColorTargetFormatJs(uint32_t info) {
	const auto format = KytyWeb::ColorTargetFormat(info);
	auto       out    = emscripten::val::object();
	out.set("format", std::string(format.name));
	out.set("guest", static_cast<uint32_t>(format.guest));
	out.set("mapping", static_cast<uint32_t>(format.mapping.packed));
	out.set("storage", static_cast<uint32_t>(format.storage.packed));
	return out;
}

} // namespace

EMSCRIPTEN_BINDINGS(kyty_shader) {
	emscripten::function("compileShader", &CompileShader);
	emscripten::function("colorTargetFormat", &ColorTargetFormatJs);
	emscripten::function("shaderCacheStats", +[]() {
		size_t variants = 0;
		for (const auto& [key, shader]: g_shader_cache) variants += shader.variants.size();
		return std::to_string(g_shader_cache.size()) + "/" + std::to_string(variants) + "/" + std::to_string(g_variant_hits);
	});
	emscripten::function("setShaderMemory", &SetShaderMemory);
	emscripten::function("readShaderMemory", &ReadShaderMemoryRange);
	emscripten::function("noteGpuOnly", &NoteGpuOnly);
	emscripten::function("forgetGpuOnly", &ForgetGpuOnly);
	emscripten::function("readTexture", &ReadTextureJs);
	emscripten::function("readTexture", +[](const emscripten::val& words) { return ReadTextureJs(words, emscripten::val::undefined()); });
	emscripten::function("hashGuestMemory", &HashGuestMemory);
	emscripten::function("setTextureCompression", &KytyWeb::SetTextureCompression);
}
