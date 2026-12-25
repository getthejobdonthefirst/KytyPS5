// Browser entry point to KytyPS5's shader recompiler: RDNA shader binary in, SPIR-V out. The
// page turns the SPIR-V into WGSL (spirv_to_wgsl.wasm, built from naga) for WebGPU.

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

// stage: 1 vertex, 2 pixel, 3 compute (ShaderType values).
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

// A primitive (NGG) shader's mesh input from its draw's registers, as KytyPS5's PrepareProgram
// (shader.cpp) reads them ({ stages: VGT_SHADER_STAGES_EN, rsrc1 / rsrc2: SPI_SHADER_PGM_RSRC1/2_GS,
// primType: VGT_PRIMITIVE_TYPE, geCntl: GE_CNTL, maxOutput: GE_MAX_OUTPUT_PER_SUBGROUP,
// subgroups: GE_NGG_SUBGRP_CNTL, outPrimType: VGT_GS_OUT_PRIM_TYPE, maxVertOut:
// VGT_GS_MAX_VERT_OUT, primitiveId: VGT_PRIMITIVEID_EN, provokingLast, userVgprEn:
// GE_USER_VGPR_EN, vsOutCntl: PA_CL_VS_OUT_CNTL, type: the program's ShaderBinaryType (0xff
// unknown), hostSubgroupSize }). Throws for what KytyPS5 doesn't run either.
void PrepareMeshInput(const emscripten::val& mesh_js, ShaderVertexInputInfo& info) {
	const auto u = [&](const char* name) {
		const auto v = mesh_js[name];
		return v.isUndefined() || v.isNull() ? 0u : v.as<uint32_t>();
	};
	const uint32_t stages = u("stages"), rsrc1 = u("rsrc1"), rsrc2 = u("rsrc2");
	const bool     merged     = (stages & 0x20u) != 0;
	const uint32_t lds_size   = (rsrc2 >> 19u) & 0xffu;
	const auto     type       = static_cast<Prospero::ShaderBinaryType>(u("type"));
	// KytyPS5 asks for a GS program (sceAgcCreateShader's type); a program the page saw no type
	// for counts as one.
	const bool native_ngg = !merged && lds_size != 0 &&
	                        (type == Prospero::ShaderBinaryType::kGs || u("type") == 0xffu);
	// A separately compiled front half runs with its back half (SPI_SHADER_PGM_LO_GS), which the
	// page does not pass yet.
	if (type == Prospero::ShaderBinaryType::kGsFront) throw std::runtime_error("primitive shaders in two halves are not supported yet");
	info.logical_stage     = ShaderType::Mesh;
	info.pa_cl_vs_out_cntl = u("vsOutCntl");
	auto& mesh             = info.mesh;
	const uint32_t gs_vgprs = (rsrc1 >> 29u) & 3u, es_vgprs = (rsrc2 >> 16u) & 3u;
	mesh.input_primitive       = u("primType");
	mesh.input_primitive_id    = u("primitiveId") != 0 && gs_vgprs >= 2u;
	mesh.wave_size             = (stages & 0x00400000u) != 0 ? 32u : 64u;
	mesh.max_vertices          = u("maxOutput");
	mesh.lds_size_dwords       = lds_size * 128u;
	mesh.output_primitive_size = u("outPrimType") + 1u;
	mesh.provoking_vertex      = u("provokingLast") != 0 ? mesh.output_primitive_size - 1u : 0u;
	const uint32_t fast_launch = (stages >> 19u) & 3u;
	if (fast_launch > 1u) throw std::runtime_error("primitive shader fast launch mode " + std::to_string(fast_launch) + " not supported");
	mesh.fast_launch = fast_launch != 0;
	const uint32_t ge_cntl = u("geCntl"), user_vgpr = u("userVgprEn"), max_vert_out = u("maxVertOut");
	const uint32_t prim_group = ge_cntl & 0x1ffu, vert_group = (ge_cntl >> 9u) & 0x1ffu;
	using Prospero::PrimitiveType;
	const auto prim = static_cast<PrimitiveType>(mesh.input_primitive);
	if (mesh.fast_launch &&
	    (gs_vgprs != 0u || es_vgprs != 1u || prim != PrimitiveType::kPointList || prim_group != 1u || vert_group != 1u ||
	     (user_vgpr & 7u) != 0u || mesh.max_vertices != max_vert_out))
		throw std::runtime_error("primitive shader fast launch with this setup not supported");
	if (!mesh.fast_launch && merged && (gs_vgprs != 3u || es_vgprs != 3u))
		throw std::runtime_error("merged geometry shader inputs not supported");
	if ((prim != PrimitiveType::kPointList && prim != PrimitiveType::kLineList && prim != PrimitiveType::kTriFan &&
	     prim != PrimitiveType::kTriStrip && prim != PrimitiveType::kTriList) ||
	    u("outPrimType") > 2u || (!native_ngg && max_vert_out < mesh.output_primitive_size) ||
	    vert_group < mesh.InputPrimitiveSize() || mesh.max_vertices == 0u)
		throw std::runtime_error("primitive shader assembly not supported: input " + std::to_string(mesh.input_primitive) +
		                         ", output " + std::to_string(u("outPrimType")) + ", GE_CNTL " + std::to_string(prim_group) +
		                         "/" + std::to_string(vert_group) + ", max output " + std::to_string(mesh.max_vertices));
	mesh.primitives_per_group = std::min({prim_group, mesh.InputPrimitiveCount(vert_group),
	                                      native_ngg ? mesh.InputPrimitiveCount(mesh.max_vertices)
	                                                 : mesh.max_vertices / std::max(max_vert_out, 1u)});
	if (mesh.primitives_per_group == 0u) throw std::runtime_error("primitive shader groups hold no primitives");
	mesh.vertices_per_group = mesh.InputVertexCount(mesh.primitives_per_group);
	mesh.max_primitives     = mesh.primitives_per_group * (u("subgroups") & 0x1ffu);
	const auto threads = std::max(native_ngg && !mesh.fast_launch ? mesh.vertices_per_group : mesh.max_vertices,
	                              mesh.max_primitives);
	mesh.threads_num[0] = ((threads + mesh.wave_size - 1u) / mesh.wave_size) * mesh.wave_size;
	mesh.threads_num[1] = mesh.threads_num[2] = 1u;
	if (u("hostSubgroupSize") != 0) mesh.host_subgroup_size = u("hostSubgroupSize");
	info.wave_size = mesh.wave_size;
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

// user_data_js: the stage's user SGPRs (up to 64), or undefined.
// Shaders compiled so far, as KytyPS5's shader cache keeps them: the resource plan is extracted
// once per shader, then every draw re-materializes resources from its user data, and a new
// SPIR-V variant is compiled only when the resource specialization (formats, strides, image
// kinds) differs from the ones seen before. Constant changes then only refresh bindings.
struct ShaderVariant {
	IR::ResourceSpecialization specialization;
	CompileResult              compiled;
	uint32_t                   id = 0;
};
struct CachedShader {
	IR::ResourcePlan           plan;
	std::vector<ShaderVariant> variants;
};
std::unordered_map<std::string, CachedShader> g_shader_cache;
uint32_t                                      g_next_variant = 1;
uint64_t                                      g_variant_hits = 0;

std::string ShaderKey(int stage, const std::vector<uint32_t>& code, const ShaderPixelInputInfo* pixel, uint32_t input_addr) {
	std::string key(reinterpret_cast<const char*>(&stage), sizeof(stage));
	key.append(reinterpret_cast<const char*>(code.data()), code.size() * 4);
	if (pixel != nullptr) {
		key.append(reinterpret_cast<const char*>(&pixel->input_num), sizeof(pixel->input_num));
		key.append(reinterpret_cast<const char*>(pixel->interpolator_settings), sizeof(pixel->interpolator_settings));
		key.append(reinterpret_cast<const char*>(&input_addr), sizeof(input_addr));
		key.append(reinterpret_cast<const char*>(pixel->target_output_mode), sizeof(pixel->target_output_mode));
		key.append(reinterpret_cast<const char*>(&pixel->target_shader_mask), sizeof(pixel->target_shader_mask));
		key.append(reinterpret_cast<const char*>(&pixel->target_uint_mask), sizeof(pixel->target_uint_mask));
		key.append(reinterpret_cast<const char*>(&pixel->target_sint_mask), sizeof(pixel->target_sint_mask));
	}
	return key;
}

emscripten::val CompileShader(const emscripten::val& code_js, int stage, bool want_ir,
                              const emscripten::val& options_js) {
	auto result = emscripten::val::object();
	IR::SetSrtGuestRead(ReadDescriptorMemory);
	g_read_gpu_only = false;
	try {
		const auto            code = emscripten::convertJSArrayToNumberVector<uint32_t>(code_js);
		// options_js: user data (a Uint32Array), or { userData, shaderBase, pixel: { inputNum,
		// settings, inputAddr } } with the registers KytyPS5's shader.cpp reads for pixel inputs.
		emscripten::val user_data_js = options_js;
		emscripten::val pixel_js     = emscripten::val::undefined();
		emscripten::val compute_js   = emscripten::val::undefined();
		emscripten::val mesh_js      = emscripten::val::undefined();
		uint64_t        shader_base  = 0;
		bool            spirv_if_new = false; // leave out SPIR-V the caller has seen (by variant id)
		if (!options_js.isUndefined() && !options_js.isNull() && options_js["length"].isUndefined()) {
			user_data_js = options_js["userData"];
			spirv_if_new = !options_js["spirvIfNew"].isUndefined() && options_js["spirvIfNew"].as<bool>();
			pixel_js     = options_js["pixel"];
			compute_js   = options_js["compute"];
			mesh_js      = options_js["mesh"];
			if (!options_js["shaderBase"].isUndefined()) shader_base = static_cast<uint64_t>(options_js["shaderBase"].as<double>());
		}
		// A mesh program (stage 4) reads its user SGPRs from s8 up with user data counted from s0, as
		// KytyPS5's GetShaderParams places them.
		const uint32_t           user_first = stage == static_cast<int>(ShaderType::Mesh) ? 8u : 0u;
		std::array<uint32_t, 64> user_data {};
		if (!user_data_js.isUndefined() && !user_data_js.isNull()) {
			const auto given = emscripten::convertJSArrayToNumberVector<uint32_t>(user_data_js);
			std::copy_n(given.begin(), std::min(given.size(), user_data.size() - user_first), user_data.begin() + user_first);
		}
		uint32_t             input_addr = 0;
		ShaderPixelInputInfo pixel {};
		pixel.input_num            = 1;
		pixel.ps_system_input_base = 2;
		for (uint32_t i = 0; i < std::size(pixel.interpolator_settings); i++)
			pixel.interpolator_settings[i] = i;
		if (!pixel_js.isUndefined() && !pixel_js.isNull()) {
			pixel.input_num = pixel_js["inputNum"].as<uint32_t>() & 0x3fu;
			const auto settings = emscripten::convertJSArrayToNumberVector<uint32_t>(pixel_js["settings"]);
			for (uint32_t i = 0; i < settings.size() && i < std::size(pixel.interpolator_settings); i++)
				pixel.interpolator_settings[i] = settings[i];
			// shader.cpp ShaderCalcPsSystemInputBase and the VGPR positions after it.
			const uint32_t in = input_addr = pixel_js["inputAddr"].as<uint32_t>();
			uint32_t base = 0;
			for (const auto [bit, regs]: std::array<std::pair<uint32_t, uint32_t>, 8> {{{1u, 2u}, {2u, 2u}, {4u, 2u}, {8u, 3u}, {0x10u, 2u}, {0x20u, 2u}, {0x40u, 2u}, {0x80u, 1u}}})
				if ((in & bit) != 0) base += regs;
			pixel.ps_system_input_base = base;
			if ((in & 1u) != 0) pixel.ps_perspective_sample_vgpr = 0;
			if ((in & 2u) != 0) pixel.ps_perspective_center_vgpr = (in & 1u) != 0 ? 2u : 0u;
			if ((in & 4u) != 0) pixel.ps_perspective_centroid_vgpr = 2u * std::popcount(in & 3u);
			pixel.ps_pos_x          = (in & 0x100u) != 0;
			pixel.ps_pos_y          = (in & 0x200u) != 0;
			pixel.ps_pos_z          = (in & 0x400u) != 0;
			pixel.ps_pos_w          = (in & 0x800u) != 0;
			pixel.ps_front_face     = (in & 0x1000u) != 0;
			pixel.ps_ancillary      = (in & 0x2000u) != 0;
			pixel.ps_no_perspective = (in & 0x20u) != 0;
			// Colour exports (shader.cpp): CB_SHADER_MASK picks which target each MRT export
			// lands in, SPI_SHADER_COL_FORMAT how it is packed, and integer targets take integer
			// outputs (pipelineCache.cpp's target_uint_mask / target_sint_mask, by export).
			const auto u32_or = [&](const char* name, uint32_t fallback) {
				return pixel_js[name].isUndefined() ? fallback : pixel_js[name].as<uint32_t>();
			};
			pixel.target_shader_mask = u32_or("shaderMask", UINT32_MAX);
			const uint32_t col_format = u32_or("colFormat", 0);
			for (uint32_t i = 0; i < 8; ++i)
				pixel.target_output_mode[i] = static_cast<uint8_t>((col_format >> (i * 4u)) & 0xfu);
			pixel.target_uint_mask = static_cast<uint8_t>(u32_or("uintMask", 0));
			pixel.target_sint_mask = static_cast<uint8_t>(u32_or("sintMask", 0));
		}
		// Compute: as KytyPS5's ShaderGetStaticInputInfoCS, from COMPUTE_NUM_THREAD_* and
		// COMPUTE_PGM_RSRC2 ({ threads: [x, y, z], rsrc2, waveSize }).
		ShaderComputeInputInfo compute {};
		compute.threads_num[0] = compute.threads_num[1] = compute.threads_num[2] = 1;
		std::string compute_key;
		if (!compute_js.isUndefined() && !compute_js.isNull()) {
			const auto threads = emscripten::convertJSArrayToNumberVector<uint32_t>(compute_js["threads"]);
			for (size_t i = 0; i < 3 && i < threads.size(); ++i) compute.threads_num[i] = std::max(threads[i], 1u);
			const uint32_t rsrc2 = compute_js["rsrc2"].as<uint32_t>();
			compute.lds_size_dwords    = ((rsrc2 >> 15u) & 0x1ffu) * 128u;
			compute.group_id[0]        = ((rsrc2 >> 7u) & 1u) != 0;
			compute.group_id[1]        = ((rsrc2 >> 8u) & 1u) != 0;
			compute.group_id[2]        = ((rsrc2 >> 9u) & 1u) != 0;
			compute.tg_size_en         = ((rsrc2 >> 10u) & 1u) != 0;
			compute.thread_ids_num     = static_cast<int>((rsrc2 >> 11u) & 3u) + 1;
			compute.workgroup_register = static_cast<int>((rsrc2 >> 1u) & 0x1fu);
			compute.lds_storage        = compute.lds_size_dwords != 0;
			if (!compute_js["waveSize"].isUndefined()) compute.wave_size = compute_js["waveSize"].as<uint32_t>();
			// The GPU's subgroup size, when the page runs waves on subgroups: 32 for a 64-lane wave
			// runs two lanes per invocation, as KytyPS5 does on such GPUs.
			if (!compute_js["hostSubgroupSize"].isUndefined()) compute.host_subgroup_size = compute_js["hostSubgroupSize"].as<uint32_t>();
			// dispatchThreads: [x, y, z] threads for a dispatch counted in threads, whose shader
			// masks off the threads of the last groups that lie past them.
			if (const auto dims = compute_js["dispatchThreads"]; !dims.isUndefined() && !dims.isNull()) {
				const auto counts = emscripten::convertJSArrayToNumberVector<uint32_t>(dims);
				compute.dispatch_thread_dimensions = true;
				for (size_t i = 0; i < 3 && i < counts.size(); ++i) compute.dispatch_threads_num[i] = counts[i];
			}
			compute_key = std::to_string(compute.threads_num[0]) + "," + std::to_string(compute.threads_num[1]) + "," +
			              std::to_string(compute.threads_num[2]) + "," + std::to_string(rsrc2) + "," + std::to_string(compute.wave_size) +
			              "," + std::to_string(compute.host_subgroup_size) +
			              (compute.dispatch_thread_dimensions ? ",threads" : "");
		}
		CompileOptions options;
		options.stage     = static_cast<ShaderType>(stage);
		options.dump_ir   = want_ir;
		options.user_data = user_data;
		// WebGPU has no mesh shaders (KytyPS5's emitter makes them compute shaders instead), no 8 or
		// 16-bit storage buffer elements (narrow loads and stores go through 32-bit words) and no
		// signed atomics on unsigned words.
		static constexpr Spirv::Profile kWebProfile {
		    .narrow_storage = false, .signed_atomics = false, .mesh_as_compute = true};
		options.profile   = &kWebProfile;
		ShaderVertexInputInfo vertex {};
		std::string           mesh_key;
		if (options.stage == ShaderType::Mesh) {
			if (mesh_js.isUndefined() || mesh_js.isNull()) throw std::runtime_error("a mesh program needs its draw's registers");
			PrepareMeshInput(mesh_js, vertex);
			options.input_info.vertex = &vertex;
			options.user_data_base    = 0;
			options.wave_size         = vertex.mesh.wave_size;
			const auto& m = vertex.mesh;
			for (const uint32_t v: {m.input_primitive, m.output_primitive_size, m.primitives_per_group, m.vertices_per_group,
			                        m.max_vertices, m.max_primitives, m.provoking_vertex, static_cast<uint32_t>(m.fast_launch),
			                        static_cast<uint32_t>(m.input_primitive_id), m.threads_num[0], m.lds_size_dwords,
			                        m.host_subgroup_size, m.wave_size, vertex.pa_cl_vs_out_cntl})
				mesh_key += "," + std::to_string(v);
		}
		if (options.stage == ShaderType::Pixel) options.input_info.pixel = &pixel;
		if (options.stage == ShaderType::Vertex) {
			options.input_info.vertex = &vertex;
			options.user_data_base    = 8; // PS5 vertex (NGG) shaders get their user data in s8 up (pipelineCache.cpp)
		}
		if (options.stage == ShaderType::Compute) {
			options.input_info.compute = &compute;
			options.wave_size          = compute.wave_size;
		}
		IR::ResourceSnapshot       resources;
		IR::ResourceSpecialization specialization;
		const IR::SrtRuntime       runtime {.user_data = options.user_data,
		                                    .shader_base = shader_base != 0 ? shader_base : reinterpret_cast<uint64_t>(code.data())};
		const auto translate = [&] { return TranslateProgram(std::span<const uint32_t>(code), options); };
		// WebGPU has no push constants: an empty push window moves the shader's data (user-data
		// registers and the like) into its "shader_data" storage buffer.
		const auto compile = [&](TranslateResult translated) {
			return CompileProgram(std::move(translated), options, specialization, IR::PushData::Window {.begin = 0, .end = 0});
		};
		const auto key = ShaderKey(stage, code, options.stage == ShaderType::Pixel ? &pixel : nullptr, input_addr) + compute_key + mesh_key;
		auto       it  = want_ir ? g_shader_cache.end() : g_shader_cache.find(key);
		std::optional<TranslateResult> translated;
		IR::ResourcePlan               fresh_plan;
		if (it == g_shader_cache.end()) {
			translated = translate();
			fresh_plan = IR::ExtractResourcePlan(translated->program);
			if (!want_ir) it = g_shader_cache.emplace(key, CachedShader {.plan = std::move(fresh_plan)}).first;
		}
		const IR::ResourcePlan& plan = want_ir ? fresh_plan : it->second.plan;
		if (!IR::MaterializeResources(plan, runtime, resources, specialization))
			throw std::runtime_error("shader resources could not be resolved in the browser yet");
		ShaderVariant* variant = nullptr;
		ShaderVariant  uncached;
		bool           compiled_now = false;
		if (!want_ir) {
			for (auto& v: it->second.variants)
				if (v.specialization == specialization) variant = &v;
		}
		if (variant == nullptr) {
			if (!translated) translated = translate();
			auto& slot = want_ir ? uncached : it->second.variants.emplace_back();
			slot.specialization = specialization;
			slot.compiled       = compile(std::move(*translated));
			slot.id             = g_next_variant++;
			variant             = &slot;
			compiled_now        = true;
		} else {
			g_variant_hits++;
		}
		const auto& compiled = variant->compiled;
		result.set("ok", true);
		result.set("variant", variant->id);
		result.set("compiled", compiled_now);
		if (compiled_now || !spirv_if_new) {
			result.set("spirv", emscripten::val(emscripten::typed_memory_view(compiled.spirv.size(),
			                                                                   compiled.spirv.data()))
			                        .call<emscripten::val>("slice"));
		}
		result.set("buffers", static_cast<int>(compiled.program.info.buffers.size()));
		result.set("images", static_cast<int>(compiled.program.info.images.size()));
		result.set("samplers", static_cast<int>(compiled.program.info.samplers.size()));
		result.set("srtWords", emscripten::val::array(resources.flattened_srt.begin(), resources.flattened_srt.end()));
		result.set("bindings", PrepareBindings(compiled.program, resources,
		                                       compute.dispatch_thread_dimensions ? compute.dispatch_threads_num : nullptr));
		auto buffers = emscripten::val::array();
		for (const auto& buffer: resources.buffers)
			buffers.call<void>("push", emscripten::val::array(buffer.dwords.begin(), buffer.dwords.begin() + buffer.dword_count));
		result.set("bufferDescriptors", buffers);
		if (options.stage == ShaderType::Mesh) result.set("mesh", MeshLayoutJs(compiled.program, vertex.mesh));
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

} // namespace

EMSCRIPTEN_BINDINGS(kyty_shader) {
	emscripten::function("compileShader", &CompileShader);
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
