// Clears that no draw makes. A PS5 game clears a colour target by filling its compression metadata
// (DCC or CMASK) with a code that stands for one colour, or the target's own memory with a DWORD.
// KytyPS5 keeps no compressed images: it clears its image once the metadata says so
// (TextureCache::MaterializeColorClear). This works out for the page's renderer which slices of a
// target or texture that is, and with what colour.

#include "draw_record.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/shaderBindings.h"
#include "guest_cpu.h"
#include "texture_web.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace Libs::Graphics;
using Prospero::BufferFormat;
using ShaderRecompiler::Format::ComponentType;

// A texel's channels in the order the guest stores them.
using Channels = std::array<double, 4>;

// The format whose numbers a surface of this one holds here: sRGB ones hold encoded values, and
// 11_11_10 UNorm is packed into an integer (RemapTextureFormat).
BufferFormat StoredFormat(BufferFormat format) {
	switch (format) {
		case BufferFormat::k8Srgb: return BufferFormat::k8UNorm;
		case BufferFormat::k8_8Srgb: return BufferFormat::k8_8UNorm;
		case BufferFormat::k8_8_8_8Srgb: return BufferFormat::k8_8_8_8UNorm;
		default: return Prospero::RemapTextureFormat(format);
	}
}

// A 16-bit float, or an unsigned one of 11 or 10 bits. WebGPU clears to finite numbers only: NaN
// becomes zero, infinity the largest one.
double SmallFloat(uint32_t raw, uint32_t bits) {
	const uint32_t mantissa_bits = bits == 16 ? 10u : bits - 5u;
	const uint32_t mantissa      = raw & ((1u << mantissa_bits) - 1u);
	const uint32_t exponent      = (raw >> mantissa_bits) & 31u;
	const double   sign          = bits == 16 && (raw & 0x8000u) != 0 ? -1.0 : 1.0;
	const int      scale         = static_cast<int>(std::clamp(exponent, 1u, 30u)) - 15 - static_cast<int>(mantissa_bits);
	if (exponent == 31) return mantissa != 0 ? 0.0 : sign * std::ldexp((2u << mantissa_bits) - 1u, scale);
	return sign * std::ldexp(mantissa + (exponent != 0 ? 1u << mantissa_bits : 0u), scale);
}

// The channels of a texel with these bytes. False for formats that aren't made of channels.
bool DecodeTexel(BufferFormat format, const std::array<uint32_t, 4>& words, Channels& out) {
	const auto info = ShaderRecompiler::Format::GetFormatInfo(StoredFormat(format));
	if (info.component_count == 0) return false;
	out = {0, 0, 0, 1};
	for (uint32_t c = 0; c < info.component_count; ++c) {
		const uint32_t bits = info.component_bits[c], offset = info.component_bit_offset[c];
		const uint32_t mask = bits == 32 ? UINT32_MAX : (1u << bits) - 1u;
		const uint32_t raw  = (words[offset / 32u] >> (offset % 32u)) & mask;
		const auto     sign = static_cast<int32_t>(raw << (32u - bits)) >> (32u - bits);
		switch (info.type) {
			case ComponentType::Unorm: out[c] = raw / static_cast<double>(mask); break;
			case ComponentType::Snorm: out[c] = std::max(sign / static_cast<double>(mask >> 1u), -1.0); break;
			case ComponentType::Uint:
			case ComponentType::Uscaled: out[c] = raw; break;
			case ComponentType::Sint:
			case ComponentType::Sscaled: out[c] = sign; break;
			case ComponentType::Float: {
				if (bits != 32) {
					out[c] = SmallFloat(raw, bits);
					break;
				}
				const auto value = std::bit_cast<float>(raw);
				out[c] = std::isnan(value) ? 0.0 : std::clamp(value, -FLT_MAX, FLT_MAX);
				break;
			}
			default: return false;
		}
	}
	return true;
}

// Colour metadata slices consist of whole blocks of this many bytes.
constexpr uint32_t kMetadataBlock = 4096;

// The metadata of an image, and the part of each of its slices that is for the level in question.
struct Metadata {
	uint64_t        base = 0;
	uint32_t        size = 0, slices = 0;
	uint32_t        run_offset = 0, run_size = 0;
	BufferFormat    format     = BufferFormat::kInvalid;
	bool            cmask      = false;
	bool            alpha_msb  = false;   // DCC: alpha is the last stored channel
	const uint32_t* clear_word = nullptr; // CB_COLORn_CLEAR_WORD0/1, which textures don't have
};

// Finds the run of a level. DCC levels past the first one of the mip tail have none.
void FindRun(Metadata& m, uint32_t width, uint32_t height, uint32_t bytes, uint32_t levels, uint32_t level, Prospero::TileMode tile) {
	m.run_offset = 0;
	m.run_size   = m.slices != 0 ? m.size / m.slices : 0;
	if (m.cmask || levels <= 1) return;
	std::array<TileSizeOffset, 16> mips {};
	TileSizeAlign                  total {};
	if (level < mips.size() && TileGetDccSize(width, height, m.slices, bytes, levels, tile, total, 0, mips.data())) {
		m.run_offset = mips[level].offset;
		m.run_size   = mips[level].size;
	} else {
		m.run_size = 0;
	}
}

// The colour that metadata filled with `code` stands for (DecodeColorClear in textureCache.cpp).
bool DecodeCode(const Metadata& m, uint8_t code, Channels& out) {
	const auto info = ShaderRecompiler::Format::GetFormatInfo(StoredFormat(m.format));
	if (code == (m.cmask ? 0x00 : 0x20)) {
		return m.clear_word != nullptr && info.byte_size <= 8 && DecodeTexel(m.format, {m.clear_word[0], m.clear_word[1], 0, 0}, out);
	}
	if (m.cmask || (code & 0x3fu) != 0) return false;
	out = {};
	if (code == 0) return true;
	if (info.type != ComponentType::Unorm && info.type != ComponentType::Float) return false;
	const double rgb = (code & 0x80u) != 0 ? 1.0 : 0.0, alpha = (code & 0x40u) != 0 ? 1.0 : 0.0;
	out = m.alpha_msb ? Channels {rgb, rgb, rgb, alpha} : Channels {alpha, rgb, rgb, rgb};
	if (info.component_count <= 2) out[info.component_count - 1u] = out[3];
	return true;
}

bool FilledWith(uint64_t address, uint32_t size, uint8_t code) {
	std::array<uint8_t, kMetadataBlock> bytes, codes;
	codes.fill(code);
	for (uint32_t at = 0; at < size; at += kMetadataBlock) {
		const uint32_t n = std::min(kMetadataBlock, size - at);
		if (kyty_cpu_read(address + at, bytes.data(), n) != 0 || std::memcmp(bytes.data(), codes.data(), n) != 0) return false;
	}
	return true;
}

emscripten::val ChannelsJs(const Channels& channels) { return emscripten::val::array(channels.begin(), channels.end()); }

// The slices among `count` from `first` on that the metadata says are cleared: [{ slice, value (the
// stored channels), address and size (of the metadata) }], or null.
emscripten::val FindClears(const Metadata& m, uint32_t first, uint32_t count) {
	auto out = emscripten::val::null();
	if (m.run_size == 0 || m.base % kMetadataBlock != 0 || m.size % m.slices != 0 || first >= m.slices) return out;
	const uint32_t slice_size = m.size / m.slices;
	if (slice_size % kMetadataBlock != 0) return out;
	for (uint32_t slice = first; slice < first + std::min(count, m.slices - first); ++slice) {
		const uint64_t address = m.base + uint64_t {slice_size} * slice + m.run_offset;
		uint8_t        code    = 0;
		Channels       value {};
		if (kyty_cpu_read(address, &code, 1) != 0 || !DecodeCode(m, code, value) || !FilledWith(address, m.run_size, code)) continue;
		if (out.isNull()) out = emscripten::val::array();
		auto entry = emscripten::val::object();
		entry.set("slice", slice);
		entry.set("value", ChannelsJs(value));
		entry.set("address", static_cast<double>(address));
		entry.set("size", m.run_size);
		out.call<void>("push", entry);
	}
	return out;
}

// colorTargetClears(record, slot): the ones of the slices and level that a draw's colour target views.
emscripten::val ColorTargetClears(uint32_t record, uint32_t slot) {
	const auto* d = WebHle::FindDraw(record);
	if (d == nullptr || slot >= std::size(d->targets) || d->targets[slot].meta_kind == 0) return emscripten::val::null();
	const auto& t = d->targets[slot];
	Metadata    m;
	m.base       = t.meta_base;
	m.size       = t.meta_size;
	m.slices     = t.meta_slices;
	m.format     = KytyWeb::ColorTargetFormat(t.info).guest;
	m.cmask      = t.meta_kind == 2;
	m.alpha_msb  = t.meta_alpha_msb != 0;
	m.clear_word = t.clear_word;
	FindRun(m, t.width, t.height, Prospero::RenderTargetBytesPerElement(m.format), t.levels, t.level,
	        static_cast<Prospero::TileMode>((t.attrib3 >> 14u) & 0x1fu));
	// A volume's slices share a view.
	return t.volume != 0 ? FindClears(m, 0, std::max(t.depth >> t.level, 1u)) : FindClears(m, t.layer, t.layers);
}

// Where the metadata of a T# is and how the shader's view of it reads that (ResolveTexture in
// descriptors.cpp).
bool TextureMetadata(const emscripten::val& words_js, Metadata& m, ShaderTextureResource& t) {
	auto words = emscripten::convertJSArrayToNumberVector<uint32_t>(words_js);
	words.resize(8, 0u);
	std::memcpy(&t, words.data(), sizeof(t));
	const auto type = t.Type();
	// (A multisampled T#'s LAST_LEVEL is its number of samples.)
	if (!t.MetaCompress() || t.IsNull() || t.TileMode() == Prospero::TileMode::kDepth || type == Prospero::ImageType::kColor2DMsaa ||
	    type == Prospero::ImageType::kColor2DMsaaArray)
		return false;
	const uint32_t width = t.Width5() + 1u, height = t.Height5() + 1u, depth = t.Depth() + 1u, levels = t.MaxMip() + 1u;
	const uint32_t bytes = Prospero::NumBytesPerElement(t.Format());
	const bool     array = type == Prospero::ImageType::kColor1DArray || type == Prospero::ImageType::kColor2DArray;
	m.slices = type == Prospero::ImageType::kCube ? std::max(depth, 6u) : array || type == Prospero::ImageType::kColor3D ? depth : 1u;
	TileSizeAlign size {};
	if (bytes == 0 || !TileGetDccSize(width, height, m.slices, bytes, levels, t.TileMode(), size)) return false;
	m.base      = t.MetaAddr() << 8u;
	m.size      = size.size;
	m.format    = t.Format();
	m.alpha_msb = t.DccAlphaPos();
	FindRun(m, width, height, bytes, levels, t.BaseLevel(), t.TileMode());
	return true;
}

// textureMetadata(tsharp): { address, size } of a T#'s DCC, or null.
emscripten::val TextureMetadataJs(const emscripten::val& words) {
	Metadata              m;
	ShaderTextureResource t;
	if (!TextureMetadata(words, m, t)) return emscripten::val::null();
	auto out = emscripten::val::object();
	out.set("address", static_cast<double>(m.base));
	out.set("size", m.size);
	return out;
}

// textureClears(tsharp, layered): as colorTargetClears for the slices that a shader views through a
// T#, all from BASE_ARRAY on if layered. Only views of one level are cleared.
emscripten::val TextureClears(const emscripten::val& words, bool layered) {
	Metadata              m;
	ShaderTextureResource t;
	if (!TextureMetadata(words, m, t) || t.BaseLevel() != t.LastLevel()) return emscripten::val::null();
	if (t.Type() == Prospero::ImageType::kColor3D) return FindClears(m, 0, std::max(m.slices >> t.BaseLevel(), 1u));
	return FindClears(m, t.BaseArray5(), layered ? m.slices : 1u);
}

// fillColor(format, value): the stored channels of texels of a BufferFormat in memory filled with a
// DWORD, or null if they aren't all the same (DecodeColorDwordFill in imageInfo.h).
emscripten::val FillColor(uint32_t format, uint32_t value) {
	const auto     guest = static_cast<BufferFormat>(format);
	const uint32_t bytes = ShaderRecompiler::Format::GetFormatInfo(StoredFormat(guest)).byte_size;
	if ((bytes == 1 && value != (value & 0xffu) * 0x01010101u) || (bytes == 2 && (value & 0xffffu) != value >> 16u)) return emscripten::val::null();
	Channels channels {};
	return DecodeTexel(guest, {value, value, value, value}, channels) ? ChannelsJs(channels) : emscripten::val::null();
}

// surfaceBytes({ format, tile, width, height, depth, layers, levels, volume }): how much guest memory
// a colour surface takes, or 0.
double SurfaceBytes(const emscripten::val& js) {
	const auto number = [&](const char* name) { return js[name].as<uint32_t>(); };
	TileSurfaceDescription s;
	s.format    = static_cast<BufferFormat>(number("format"));
	s.tile_mode = static_cast<Prospero::TileMode>(number("tile"));
	s.dimension = js["volume"].as<bool>() ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D;
	s.width     = number("width");
	s.height    = number("height");
	s.depth     = number("depth");
	s.layers    = number("layers");
	s.levels    = number("levels");
	TileTextureElementLayout element;
	if (s.levels == 0 || s.levels > 16 || !TileGetTextureElementLayout(s.format, element)) return 0;
	if (s.tile_mode == Prospero::TileMode::kLinear) {
		if (s.dimension == TileSurfaceDimension::Dim3D) return 0;
		TileSizeAlign size {};
		TileGetTextureSize(s.format, s.width, s.height, s.levels, s.tile_mode, &size, nullptr, nullptr);
		return static_cast<double>(size.size) * s.layers;
	}
	TileSurfaceLayout layout {};
	TileMipLayout     mips[16];
	return TileGetTiledTextureLayout(s, layout, mips) ? static_cast<double>(layout.total_size) : 0;
}

// depthSliceBytes(width, height, bytes): how much a slice of a depth (2 or 4 bytes) or stencil (1)
// plane takes, or 0.
double DepthSliceBytes(uint32_t width, uint32_t height, uint32_t bytes) {
	TileSizeAlign size {};
	return TileGetRenderTargetSize(width, height, TileGetRenderTargetPitch(width, bytes), bytes, size) ? size.size : 0;
}

} // namespace

EMSCRIPTEN_BINDINGS(kyty_fast_clear) {
	emscripten::function("colorTargetClears", &ColorTargetClears);
	emscripten::function("textureMetadata", &TextureMetadataJs);
	emscripten::function("textureClears", &TextureClears);
	emscripten::function("fillColor", &FillColor);
	emscripten::function("surfaceBytes", &SurfaceBytes);
	emscripten::function("depthSliceBytes", &DepthSliceBytes);
}
