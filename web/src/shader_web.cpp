// Browser entry point to KytyPS5's shader recompiler: RDNA shader binary in, SPIR-V out. The
// page turns the SPIR-V into WGSL (spirv_to_wgsl.wasm, built from naga) for WebGPU.

#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "guest_cpu.h"
#include "srt_walker_web.h"
#include "texture_web.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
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

void SetShaderMemory(double base, const emscripten::val& words) {
	g_test_base  = static_cast<uint64_t>(base);
	g_test_words = emscripten::convertJSArrayToNumberVector<uint32_t>(words);
}
using namespace Libs::Graphics::ShaderRecompiler;

// stage: 1 vertex, 2 pixel, 3 compute (ShaderType values).
emscripten::val ReadShaderMemoryRange(double address, double size) {
	const auto base  = static_cast<uint64_t>(address);
	const auto bytes = static_cast<uint32_t>(size);
	std::vector<uint8_t> out((bytes + 3u) & ~3u);
	for (uint32_t i = 0; i < out.size(); i += 4) {
		const uint32_t word = ReadShaderMemory(base + i);
		std::memcpy(out.data() + i, &word, 4);
	}
	out.resize(bytes);
	return emscripten::val(emscripten::typed_memory_view(out.size(), out.data())).call<emscripten::val>("slice");
}

// What the page must bind, following KytyPS5's RenderExecutor (descriptors.cpp): the
// shader_data words (user-data registers, then per-buffer byte offsets and sizes) and, per
// buffer descriptor, the guest range to upload. A buffer is uploaded from its address rounded
// down to 256 bytes; the remainder is the offset the shader adds.
emscripten::val PrepareBindings(const IR::Program& program, const IR::ResourceSnapshot& resources) {
	using Kind = IR::DescriptorBindingKind;
	const auto& layout = program.bindings;
	const auto  stage  = program.stage;
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < program.info.user_data_registers.size() && i < shader_data.size(); ++i) {
		const auto reg = program.info.user_data_registers[i] - program.user_data_base;
		shader_data[i] = reg < resources.user_data.size() ? resources.user_data[reg] : 0u;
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
		entry.set("size", static_cast<double>(size + offset));
		entry.set("written", metadata.written);
		buffers.call<void>("push", entry);
	}
	auto images = emscripten::val::array();
	for (uint32_t index = 0; index < program.info.images.size() && index < resources.images.size(); ++index) {
		const auto& image = program.info.images[index];
		const auto  kind  = IR::DescriptorBindingForImage(image);
		if (!kind || image.descriptor_index == UINT32_MAX) continue;
		auto entry = emscripten::val::object();
		entry.set("binding", IR::NativeBinding(stage, *kind));
		entry.set("element", image.descriptor_index);
		entry.set("storage", image.resource_class == IR::ImageResourceClass::Storage);
		const auto& d = resources.images[index];
		entry.set("tsharp", emscripten::val::array(d.dwords.begin(), d.dwords.begin() + d.dword_count));
		images.call<void>("push", entry);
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
	return out;
}

emscripten::val ReadTextureJs(const emscripten::val& words_js) {
	auto words = emscripten::convertJSArrayToNumberVector<uint32_t>(words_js);
	words.resize(8, 0u);
	KytyWeb::SetTextureGuestRead(ReadShaderMemory);
	KytyWeb::TextureData texture;
	auto out = emscripten::val::object();
	if (!KytyWeb::ReadTexture(words.data(), texture)) {
		out.set("ok", false);
		out.set("error", texture.error);
		return out;
	}
	out.set("ok", true);
	out.set("width", texture.width);
	out.set("height", texture.height);
	out.set("bytesPerRow", texture.bytes_per_row);
	out.set("format", texture.format);
	out.set("data", emscripten::val(emscripten::typed_memory_view(texture.data.size(), texture.data.data())).call<emscripten::val>("slice"));
	return out;
}

// user_data_js: the stage's user SGPRs (up to 64), or undefined.
emscripten::val CompileShader(const emscripten::val& code_js, int stage, bool want_ir,
                              const emscripten::val& user_data_js) {
	auto result = emscripten::val::object();
	IR::SetSrtGuestRead(ReadShaderMemory);
	try {
		const auto            code = emscripten::convertJSArrayToNumberVector<uint32_t>(code_js);
		std::array<uint32_t, 64> user_data {};
		if (!user_data_js.isUndefined() && !user_data_js.isNull()) {
			const auto given = emscripten::convertJSArrayToNumberVector<uint32_t>(user_data_js);
			std::copy_n(given.begin(), std::min(given.size(), user_data.size()), user_data.begin());
		}
		ShaderPixelInputInfo     pixel {};
		pixel.input_num            = 1;
		pixel.ps_system_input_base = 2;
		for (uint32_t i = 0; i < std::size(pixel.interpolator_settings); i++)
			pixel.interpolator_settings[i] = i;
		CompileOptions options;
		options.stage     = static_cast<ShaderType>(stage);
		options.dump_ir   = want_ir;
		options.user_data = user_data;
		ShaderVertexInputInfo vertex {};
		if (options.stage == ShaderType::Pixel) options.input_info.pixel = &pixel;
		if (options.stage == ShaderType::Vertex) options.input_info.vertex = &vertex;
		auto translated = TranslateProgram(std::span<const uint32_t>(code), options);
		IR::ResourceSnapshot       resources;
		IR::ResourceSpecialization specialization;
		const IR::SrtRuntime       runtime {.user_data = options.user_data,
		                                    .shader_base = reinterpret_cast<uint64_t>(code.data())};
		const auto plan = IR::ExtractResourcePlan(translated.program);
		if (!IR::MaterializeResources(plan, runtime, resources, specialization))
			throw std::runtime_error("shader resources could not be resolved in the browser yet");
		// WebGPU has no push constants: an empty push window moves the shader's data (user-data
		// registers and the like) into its "shader_data" storage buffer.
		auto compiled = CompileProgram(std::move(translated), options, specialization,
		                               IR::PushData::Window {.begin = 0, .end = 0});
		result.set("ok", true);
		result.set("spirv", emscripten::val(emscripten::typed_memory_view(compiled.spirv.size(),
		                                                                   compiled.spirv.data()))
		                        .call<emscripten::val>("slice"));
		result.set("buffers", static_cast<int>(compiled.program.info.buffers.size()));
		result.set("images", static_cast<int>(compiled.program.info.images.size()));
		result.set("samplers", static_cast<int>(compiled.program.info.samplers.size()));
		result.set("srtWords", emscripten::val::array(resources.flattened_srt.begin(), resources.flattened_srt.end()));
		result.set("bindings", PrepareBindings(compiled.program, resources));
		auto buffers = emscripten::val::array();
		for (const auto& buffer: resources.buffers)
			buffers.call<void>("push", emscripten::val::array(buffer.dwords.begin(), buffer.dwords.begin() + buffer.dword_count));
		result.set("bufferDescriptors", buffers);
		if (want_ir) {
			result.set("ir", compiled.ir_dump);
			result.set("decoded", compiled.decoded_dump);
		}
	} catch (const std::exception& e) {
		result.set("ok", false);
		result.set("error", std::string(e.what()));
	}
	return result;
}

} // namespace

EMSCRIPTEN_BINDINGS(kyty_shader) {
	emscripten::function("compileShader", &CompileShader);
	emscripten::function("setShaderMemory", &SetShaderMemory);
	emscripten::function("readShaderMemory", &ReadShaderMemoryRange);
	emscripten::function("readTexture", &ReadTextureJs);
}
