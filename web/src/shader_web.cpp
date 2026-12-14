// Browser entry point to KytyPS5's shader recompiler: RDNA shader binary in, SPIR-V out. The
// page turns the SPIR-V into WGSL (spirv_to_wgsl.wasm, built from naga) for WebGPU.

#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <array>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderRecompiler;

// stage: 1 vertex, 2 pixel, 3 compute (ShaderType values).
emscripten::val CompileShader(const emscripten::val& code_js, int stage, bool want_ir) {
	auto result = emscripten::val::object();
	try {
		const auto            code = emscripten::convertJSArrayToNumberVector<uint32_t>(code_js);
		std::array<uint32_t, 64> user_data {};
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
		if (!IR::MaterializeResources(translated.program, runtime, resources, specialization))
			throw std::runtime_error("shader resources could not be resolved in the browser yet");
		const bool pixel_stage = options.stage == ShaderType::Pixel;
		const bool graphics    = pixel_stage || options.stage == ShaderType::Vertex;
		auto       compiled =
		    CompileProgram(std::move(translated), options, specialization,
		                   graphics ? IR::PushData::GraphicsWindow(false, false) : IR::PushData::Window {});
		result.set("ok", true);
		result.set("spirv", emscripten::val(emscripten::typed_memory_view(compiled.spirv.size(),
		                                                                   compiled.spirv.data()))
		                        .call<emscripten::val>("slice"));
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
}
