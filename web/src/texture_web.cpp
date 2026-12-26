// PS5 textures for WebGPU: decodes a T# (texture descriptor), reads the texture from guest
// memory and detiles it with KytyPS5's own tiling tables (graphics/guest_gpu/tile.cpp), the
// way KytyPS5's gpu_tiler_*.comp compute shaders do on the desktop: every level and layer the
// T# views, from 2D, array, cube and 3D textures.

#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shaderBindings.h"
#include "texture_web.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

#define BCDEC_IMPLEMENTATION
#define BCDEC_STATIC
#define BCDEC_BC4BC5_PRECISE
#include "third_party/bcdec/bcdec.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <string>
#include <vector>

namespace KytyWeb {

using namespace Libs::Graphics;
using Prospero::BufferFormat;

namespace {

// How texels change on upload: 16-bit UNorm and SNorm channels become half floats, since
// WebGPU has no 16-bit normalized formats without an optional feature.
enum class Convert : uint8_t { None, Unorm16, Snorm16 };

struct WebFormat {
	BufferFormat format;
	const char*  name;   // WebGPU texture format
	bool         swizzle; // 4-byte RGBA texels that the T#'s DST_SEL can reorder on upload
	Convert      convert = Convert::None;
	// Which of the guest's stored channels each channel of the WebGPU format is.
	Prospero::ColorComponentMapping storage {};
};

// 2_10_10_10 stores its two bits first, then what rgb10a2unorm has as red, green and blue.
constexpr Prospero::ColorComponentMapping kStorage2_10_10_10 {1u | 2u << 2u | 3u << 4u | 0u << 6u};

// As KytyPS5's Vulkan format table (host_gpu/vulkanCommon.cpp), where WebGPU has the format.
// 8 and 8_8 sRGB are stored as UNorm there too: the recompiler decodes them in the shader.
constexpr std::array kFormats {
    WebFormat {BufferFormat::k8_8_8_8UNorm, "rgba8unorm", true},
    WebFormat {BufferFormat::k8_8_8_8Srgb, "rgba8unorm-srgb", true},
    WebFormat {BufferFormat::k8_8_8_8UInt, "rgba8uint", false},
    WebFormat {BufferFormat::k8_8_8_8SNorm, "rgba8snorm", false},
    WebFormat {BufferFormat::k8_8_8_8SInt, "rgba8sint", false},
    WebFormat {BufferFormat::k8UNorm, "r8unorm", false},
    WebFormat {BufferFormat::k8Srgb, "r8unorm", false},
    WebFormat {BufferFormat::k8SNorm, "r8snorm", false},
    WebFormat {BufferFormat::k8UInt, "r8uint", false},
    WebFormat {BufferFormat::k8SInt, "r8sint", false},
    WebFormat {BufferFormat::k8_8UNorm, "rg8unorm", false},
    WebFormat {BufferFormat::k8_8Srgb, "rg8unorm", false},
    WebFormat {BufferFormat::k8_8SNorm, "rg8snorm", false},
    WebFormat {BufferFormat::k8_8UInt, "rg8uint", false},
    WebFormat {BufferFormat::k8_8SInt, "rg8sint", false},
    WebFormat {BufferFormat::k16Float, "r16float", false},
    WebFormat {BufferFormat::k16UNorm, "r16float", false, Convert::Unorm16},
    WebFormat {BufferFormat::k16SNorm, "r16float", false, Convert::Snorm16},
    WebFormat {BufferFormat::k16UInt, "r16uint", false},
    WebFormat {BufferFormat::k16SInt, "r16sint", false},
    WebFormat {BufferFormat::k16_16Float, "rg16float", false},
    WebFormat {BufferFormat::k16_16UNorm, "rg16float", false, Convert::Unorm16},
    WebFormat {BufferFormat::k16_16SNorm, "rg16float", false, Convert::Snorm16},
    WebFormat {BufferFormat::k16_16UInt, "rg16uint", false},
    WebFormat {BufferFormat::k16_16SInt, "rg16sint", false},
    WebFormat {BufferFormat::k16_16_16_16Float, "rgba16float", false},
    WebFormat {BufferFormat::k16_16_16_16UNorm, "rgba16float", false, Convert::Unorm16},
    WebFormat {BufferFormat::k16_16_16_16SNorm, "rgba16float", false, Convert::Snorm16},
    WebFormat {BufferFormat::k16_16_16_16UInt, "rgba16uint", false},
    WebFormat {BufferFormat::k16_16_16_16SInt, "rgba16sint", false},
    WebFormat {BufferFormat::k32Float, "r32float", false},
    WebFormat {BufferFormat::k32UInt, "r32uint", false},
    WebFormat {BufferFormat::k32SInt, "r32sint", false},
    WebFormat {BufferFormat::k32_32Float, "rg32float", false},
    WebFormat {BufferFormat::k32_32UInt, "rg32uint", false},
    WebFormat {BufferFormat::k32_32SInt, "rg32sint", false},
    WebFormat {BufferFormat::k32_32_32_32Float, "rgba32float", false},
    WebFormat {BufferFormat::k32_32_32_32UInt, "rgba32uint", false},
    WebFormat {BufferFormat::k32_32_32_32SInt, "rgba32sint", false},
    WebFormat {BufferFormat::k11_11_10Float, "rg11b10ufloat", false},
    WebFormat {BufferFormat::k10_11_11Float, "rg11b10ufloat", false, Convert::None, Prospero::ColorMappingBgra},
    WebFormat {BufferFormat::k10_10_10_2UNorm, "rgb10a2unorm", false},
    WebFormat {BufferFormat::k10_10_10_2UInt, "rgb10a2uint", false},
    WebFormat {BufferFormat::k9_9_9_5Float, "rgb9e5ufloat", false},
    WebFormat {BufferFormat::k2_10_10_10UNorm, "rgb10a2unorm", false, Convert::None, kStorage2_10_10_10},
    WebFormat {BufferFormat::kBc1UNorm, "bc1-rgba-unorm", false},
    WebFormat {BufferFormat::kBc1Srgb, "bc1-rgba-unorm-srgb", false},
    WebFormat {BufferFormat::kBc2UNorm, "bc2-rgba-unorm", false},
    WebFormat {BufferFormat::kBc2Srgb, "bc2-rgba-unorm-srgb", false},
    WebFormat {BufferFormat::kBc3UNorm, "bc3-rgba-unorm", false},
    WebFormat {BufferFormat::kBc3Srgb, "bc3-rgba-unorm-srgb", false},
    WebFormat {BufferFormat::kBc4UNorm, "bc4-r-unorm", false},
    WebFormat {BufferFormat::kBc4SNorm, "bc4-r-snorm", false},
    WebFormat {BufferFormat::kBc5UNorm, "bc5-rg-unorm", false},
    WebFormat {BufferFormat::kBc5SNorm, "bc5-rg-snorm", false},
    WebFormat {BufferFormat::kBc6UFloat, "bc6h-rgb-ufloat", false},
    WebFormat {BufferFormat::kBc6SFloat, "bc6h-rgb-float", false},
    WebFormat {BufferFormat::kBc7UNorm, "bc7-rgba-unorm", false},
    WebFormat {BufferFormat::kBc7Srgb, "bc7-rgba-unorm-srgb", false},
};

GuestRead g_read = nullptr;
bool      g_bc = true, g_bc_3d = true;

// A BC format's decoded form: its WebGPU format, bytes per texel, and the block decoder.
struct BcDecode {
	BufferFormat format;
	const char*  name;
	uint32_t     texel_bytes;
	void (*decode)(const uint8_t* block, uint8_t* texels); // 4x4 texels, rows of 4 * texel_bytes
};
constexpr uint32_t kHalfOne = 0x3c00u;
void DecodeBc6(const uint8_t* block, uint8_t* texels, int is_signed) {
	uint16_t rgb[16 * 3];
	bcdec_bc6h_half(block, rgb, 4 * 3, is_signed);
	auto* out = reinterpret_cast<uint16_t*>(texels);
	for (int i = 0; i < 16; ++i) {
		out[i * 4 + 0] = rgb[i * 3 + 0];
		out[i * 4 + 1] = rgb[i * 3 + 1];
		out[i * 4 + 2] = rgb[i * 3 + 2];
		out[i * 4 + 3] = kHalfOne;
	}
}
constexpr std::array kBcDecodes {
    BcDecode {BufferFormat::kBc1UNorm, "rgba8unorm", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc1(b, t, 16); }},
    BcDecode {BufferFormat::kBc1Srgb, "rgba8unorm-srgb", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc1(b, t, 16); }},
    BcDecode {BufferFormat::kBc2UNorm, "rgba8unorm", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc2(b, t, 16); }},
    BcDecode {BufferFormat::kBc2Srgb, "rgba8unorm-srgb", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc2(b, t, 16); }},
    BcDecode {BufferFormat::kBc3UNorm, "rgba8unorm", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc3(b, t, 16); }},
    BcDecode {BufferFormat::kBc3Srgb, "rgba8unorm-srgb", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc3(b, t, 16); }},
    BcDecode {BufferFormat::kBc4UNorm, "r8unorm", 1, [](const uint8_t* b, uint8_t* t) { bcdec_bc4(b, t, 4, 0); }},
    BcDecode {BufferFormat::kBc4SNorm, "r8snorm", 1, [](const uint8_t* b, uint8_t* t) { bcdec_bc4(b, t, 4, 1); }},
    BcDecode {BufferFormat::kBc5UNorm, "rg8unorm", 2, [](const uint8_t* b, uint8_t* t) { bcdec_bc5(b, t, 8, 0); }},
    BcDecode {BufferFormat::kBc5SNorm, "rg8snorm", 2, [](const uint8_t* b, uint8_t* t) { bcdec_bc5(b, t, 8, 1); }},
    BcDecode {BufferFormat::kBc6UFloat, "rgba16float", 8, [](const uint8_t* b, uint8_t* t) { DecodeBc6(b, t, 0); }},
    BcDecode {BufferFormat::kBc6SFloat, "rgba16float", 8, [](const uint8_t* b, uint8_t* t) { DecodeBc6(b, t, 1); }},
    BcDecode {BufferFormat::kBc7UNorm, "rgba8unorm", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc7(b, t, 16); }},
    BcDecode {BufferFormat::kBc7Srgb, "rgba8unorm-srgb", 4, [](const uint8_t* b, uint8_t* t) { bcdec_bc7(b, t, 16); }},
};

// A level of 4x4 blocks as texels: rows of `width` texels, cropped to the level's size.
void DecodeBcLevel(const BcDecode& bc, TextureLevel& lv) {
	const uint32_t block_bytes = lv.bytes_per_row / std::max(lv.columns, 1u);
	const uint32_t row_bytes   = lv.width * bc.texel_bytes;
	std::vector<uint8_t> out(static_cast<size_t>(row_bytes) * lv.height * lv.slices);
	std::array<uint8_t, 16 * 8> texels {};
	const uint32_t pitch = 4 * bc.texel_bytes;
	for (uint32_t s = 0; s < lv.slices; ++s) {
		const uint8_t* src = lv.data.data() + static_cast<size_t>(s) * lv.rows * lv.bytes_per_row;
		uint8_t*       dst = out.data() + static_cast<size_t>(s) * row_bytes * lv.height;
		for (uint32_t by = 0; by < lv.rows; ++by) {
			for (uint32_t bx = 0; bx < lv.columns; ++bx) {
				bc.decode(src + static_cast<size_t>(by) * lv.bytes_per_row + static_cast<size_t>(bx) * block_bytes, texels.data());
				for (uint32_t y = 0; y < 4 && by * 4 + y < lv.height; ++y) {
					const uint32_t x0 = bx * 4, count = std::min(4u, lv.width - std::min(lv.width, x0));
					std::memcpy(dst + static_cast<size_t>(by * 4 + y) * row_bytes + static_cast<size_t>(x0) * bc.texel_bytes,
					            texels.data() + y * pitch, static_cast<size_t>(count) * bc.texel_bytes);
				}
			}
		}
	}
	lv.data          = std::move(out);
	lv.rows          = lv.height;
	lv.columns       = lv.width;
	lv.bytes_per_row = row_bytes;
}

// The texture's guest bytes, read once in bulk; texels are copied out of it.
struct Source {
	uint64_t             base = 0;
	std::vector<uint8_t> bytes;
	void Load(uint64_t address, uint64_t size) {
		base = address;
		bytes.assign(size, 0u);
		if (g_read != nullptr && size != 0) g_read(address, bytes.data(), size);
	}
	void Copy(uint64_t address, uint8_t* out, uint32_t size) const {
		const uint64_t at = address - base;
		if (address < base || at >= bytes.size()) return;
		std::memcpy(out, bytes.data() + at, std::min<uint64_t>(size, bytes.size() - at));
	}
};

} // namespace

void SetTextureGuestRead(GuestRead read) { g_read = read; }

void SetTextureCompression(bool bc, bool bc_3d) {
	g_bc    = bc;
	g_bc_3d = bc && bc_3d;
}

std::string TextureFormatName(const uint32_t* words) {
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, sizeof(t.fields));
	if (t.IsNull()) return {};
	for (const auto& f: kFormats)
		if (f.format == t.Format()) return f.name;
	return {};
}

namespace {

// kRenderTargetColorMappings in textureCommon.cpp: which exported channel each stored one gets, by
// channel order and number of channels.
constexpr Prospero::ColorComponentMapping kTargetMappings[4][4] = {
    {Prospero::ColorMappingRgba, Prospero::ColorMappingRgba, Prospero::ColorMappingRgba, Prospero::ColorMappingRgba},
    {Prospero::ColorMappingGr, Prospero::ColorMappingRabg, Prospero::ColorMappingRgab, Prospero::ColorMappingBgra},
    {Prospero::ColorMappingBgra, Prospero::ColorMappingGr, Prospero::ColorMappingBgra, Prospero::ColorMappingAbgr},
    {Prospero::ColorMappingAgba, Prospero::ColorMappingArbg, Prospero::ColorMappingAgbr, Prospero::ColorMappingArgb},
};

} // namespace

TargetFormat ColorTargetFormat(uint32_t info) {
	const auto layout = static_cast<Prospero::ChannelLayout>((info >> 2u) & 0x1fu);
	const auto type   = static_cast<Prospero::ChannelType>((info >> 8u) & 7u);
	const auto order  = static_cast<Prospero::ChannelOrder>((info >> 11u) & 3u);
	const auto encoding = Prospero::ResolveRenderTargetFormat(layout, type);
	if (!encoding.SupportsOrder(order)) return {};
	TargetFormat out;
	out.guest = encoding.buffer_format;
	// (11_11_10 UNorm, which GPUs lack, is drawn as the R32 UInt that the shader packs it into.)
	const auto format = encoding.buffer_format == BufferFormat::k11_11_10UNorm ? BufferFormat::k32UInt : encoding.buffer_format;
	for (const auto& f: kFormats) {
		if (f.format != format) continue;
		out.name    = f.name;
		out.storage = f.storage;
	}
	// WebGPU has the BGRA order for 8-bit UNorm and sRGB alone, where blending reads alpha as stored
	// alpha; the others are stored as RGBA, with the exports reordered.
	if (order == Prospero::ChannelOrder::kAlt && (format == BufferFormat::k8_8_8_8UNorm || format == BufferFormat::k8_8_8_8Srgb)) {
		out.name    = format == BufferFormat::k8_8_8_8UNorm ? "bgra8unorm" : "bgra8unorm-srgb";
		out.storage = Prospero::ColorMappingBgra;
	}
	if (encoding.components != 0) out.mapping = out.storage.Then(kTargetMappings[static_cast<size_t>(order)][encoding.components - 1u]);
	return out;
}

namespace {

// IEEE half from a float in [-1, 1] (round to nearest even; no infinities or NaNs come in).
uint16_t HalfFromFloat(float f) {
	uint32_t x = 0;
	std::memcpy(&x, &f, 4);
	const uint16_t sign = static_cast<uint16_t>((x >> 16u) & 0x8000u);
	const int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xffu) - 127 + 15;
	uint32_t       mant = x & 0x7fffffu;
	if (exp <= 0) { // subnormal or zero
		if (exp < -10) return sign;
		mant |= 0x800000u;
		const uint32_t shift = static_cast<uint32_t>(14 - exp);
		uint32_t       half  = mant >> shift;
		const uint32_t rest  = mant & ((1u << shift) - 1u), middle = 1u << (shift - 1u);
		if (rest > middle || (rest == middle && (half & 1u) != 0)) half++;
		return static_cast<uint16_t>(sign | half);
	}
	uint32_t half = (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u);
	const uint32_t rest = mant & 0x1fffu;
	if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0)) half++;
	return static_cast<uint16_t>(sign | half);
}

uint32_t ShiftCeil(uint32_t value, uint32_t shift) {
	return static_cast<uint32_t>((static_cast<uint64_t>(value) + (1ull << shift) - 1ull) >> shift);
}

// ShaderRecompiler::Decoder::ImageDimension.
enum : int { kDimUnknown = 0, kDim1D, kDim1DArray, kDim2D, kDim3D, kDim2DArray, kDim2DMsaa, kDim2DMsaaArray };

constexpr uint64_t kMaxTextureBytes = uint64_t {512} << 20u;

} // namespace

// Reads the levels and layers a T# views, laid out as KytyPS5's ImageInfo::UpdateSize and
// RenderExecutor::ResolveTexture lay them out: MAX_MIP + 1 levels per array layer (or per block
// slice of a 3D texture), stored smallest first so that level 0 comes last, with the levels that
// fit in one tile block sharing it (the mip tail); linear textures run backwards the same way.
bool ReadTexture(const uint32_t* words, TextureData& out, int shader_dimension) {
	using Prospero::ImageType;
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, sizeof(t.fields));
	const auto format = t.Format();
	const WebFormat* web = nullptr;
	for (const auto& f: kFormats)
		if (f.format == format) web = &f;
	if (web == nullptr || t.IsNull()) {
		out.error = "texture format " + std::to_string(static_cast<uint32_t>(format)) + " not supported yet";
		return false;
	}
	const auto type = t.Type();
	if (type == ImageType::kColor2DMsaa || type == ImageType::kColor2DMsaaArray || shader_dimension == kDim2DMsaa ||
	    shader_dimension == kDim2DMsaaArray) {
		out.error = "multisampled textures not supported yet";
		return false;
	}
	const bool volume = type == ImageType::kColor3D;
	int        dim    = shader_dimension;
	if (dim == kDimUnknown) {
		dim = volume                                                          ? kDim3D
		      : type == ImageType::kColor1D                                    ? kDim1D
		      : type == ImageType::kColor1DArray                               ? kDim1DArray
		      : type == ImageType::kColor2DArray || type == ImageType::kCube ? kDim2DArray
		                                                                       : kDim2D;
	}
	if (dim == kDim1DArray) {
		out.error = "1D texture arrays not supported (WebGPU has none)";
		return false;
	}
	if ((dim == kDim3D) != volume) {
		out.error = "the shader and the T# disagree about a 3D texture";
		return false;
	}

	uint32_t       width  = t.Width5() + 1u;
	uint32_t       height = t.Height5() + 1u;
	const uint32_t depth  = t.Depth() + 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them.
	uint32_t layers = type == ImageType::kColor1DArray || type == ImageType::kColor2DArray ? depth : 1u;
	if (type == ImageType::kCube) layers = std::max(depth, 6u);

	// The layout holds MAX_MIP + 1 levels; the view runs from BASE_LEVEL to LAST_LEVEL within them.
	uint32_t       base_level      = t.BaseLevel();
	const uint32_t last_level      = std::max<uint32_t>(t.LastLevel(), base_level);
	uint32_t       view_levels     = last_level - base_level + 1u;
	uint32_t       physical_levels = t.MaxMip() + 1u;
	if (base_level >= physical_levels) {
		// A view entirely past MAX_MIP addresses its own chain starting at its base mip.
		width           = std::max(1u, width >> base_level);
		height          = std::max(1u, height >> base_level);
		physical_levels = view_levels;
		base_level      = 0;
	}
	view_levels = std::min(view_levels, physical_levels - base_level);
	if (dim == kDim1D) view_levels = 1; // WebGPU's 1D textures have one level

	uint32_t first_layer = 0, layer_count = 1;
	if (!volume) {
		first_layer = std::min<uint32_t>(t.BaseArray5(), layers - 1u);
		layer_count = dim == kDim2DArray ? layers - first_layer : 1u;
	}

	TileTextureElementLayout element;
	if (!TileGetTextureElementLayout(format, element)) {
		out.error = "texture format has no element layout";
		return false;
	}
	const uint32_t elements_w0 = std::max(ShiftCeil(width, std::countr_zero(element.texel_width)), 1u);
	const uint32_t elements_h0 = std::max(ShiftCeil(height, std::countr_zero(element.texel_height)), 1u);
	const uint32_t bpe         = element.bytes;
	const bool     linear      = t.TileMode() == Prospero::TileMode::kLinear;
	const uint64_t base        = t.Base40();

	std::array<TileSizeOffset, 16> linear_levels {};
	std::array<TileMipLayout, 16>  mips {};
	TileSurfaceLayout              layout {};
	uint64_t                       slice_stride = 0; // between array layers or 3D block slices
	uint64_t                       range_start = base, range_end = base;
	if (linear) {
		TileSizeAlign  total {};
		TilePaddedSize padded[16] {};
		TileGetTextureSize(format, width, height, physical_levels, Prospero::TileMode::kLinear, &total,
		                   linear_levels.data(), padded);
		slice_stride = total.size;
		if (volume) {
			for (uint32_t level = 0; level < physical_levels; ++level) {
				const uint64_t slices = std::max(1u, depth >> level);
				range_end = std::max(range_end, base + linear_levels[level].offset + slices * linear_levels[level].size);
			}
		}
	} else {
		TileSurfaceDescription description;
		description.format    = format;
		description.tile_mode = t.TileMode();
		description.dimension = volume ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D;
		description.width     = width;
		description.height    = height;
		description.depth     = volume ? depth : 1u;
		description.levels    = physical_levels;
		description.layers    = volume ? 1u : layers;
		if (!TileGetTiledTextureLayout(description, layout, mips.data())) {
			out.error = "tile mode " + std::to_string(static_cast<uint32_t>(description.tile_mode)) + " not supported";
			return false;
		}
		slice_stride = layout.block_slice_size;
		if (volume) range_end = base + layout.total_size;
	}
	if (!volume) {
		range_start = base + first_layer * slice_stride;
		range_end   = base + (static_cast<uint64_t>(first_layer) + layer_count) * slice_stride;
	}
	if (range_end <= range_start || range_end - range_start > kMaxTextureBytes) {
		out.error = "texture of " + std::to_string(range_end - range_start) + " bytes is too large";
		return false;
	}
	Source src;
	src.Load(range_start, range_end - range_start);
	out.source_address = src.base;
	out.source_size    = src.bytes.size();
	out.source_hash    = XXH3_64bits(src.bytes.data(), src.bytes.size());

	out.levels.clear();
	uint64_t output_bytes = 0;
	for (uint32_t i = 0; i < view_levels; ++i) {
		const uint32_t level = base_level + i;
		TextureLevel   lv;
		lv.width         = std::max(1u, width >> level);
		lv.height        = std::max(1u, height >> level);
		lv.rows          = std::max(1u, ShiftCeil(elements_h0, level));
		lv.columns       = std::max(1u, ShiftCeil(elements_w0, level));
		lv.bytes_per_row = lv.columns * bpe;
		lv.slices        = volume ? std::max(1u, depth >> level) : layer_count;
		const uint64_t slice_bytes = static_cast<uint64_t>(lv.rows) * lv.bytes_per_row;
		output_bytes += slice_bytes * lv.slices;
		if (output_bytes > kMaxTextureBytes) {
			out.error = "texture is too large";
			return false;
		}
		lv.data.assign(slice_bytes * lv.slices, 0u);
		const uint32_t columns = lv.columns;
		for (uint32_t s = 0; s < lv.slices; ++s) {
			const uint32_t layer = volume ? 0u : first_layer + s;
			const uint32_t z     = volume ? s : 0u;
			uint8_t*       dst   = &lv.data[s * slice_bytes];
			if (linear) {
				const auto&    li        = linear_levels[level];
				const uint64_t row_bytes = li.size / lv.rows;
				const uint64_t at        = base + layer * slice_stride + li.offset + static_cast<uint64_t>(z) * li.size;
				for (uint32_t y = 0; y < lv.rows; ++y)
					src.Copy(at + y * row_bytes, dst + static_cast<size_t>(y) * lv.bytes_per_row, lv.bytes_per_row);
				continue;
			}
			// As gpu_tiler_common.inc: the block slice, the block by pitch in blocks, then the
			// in-block swizzle.
			const auto&    mip            = mips[level];
			const auto&    block          = layout.texture.block;
			const uint32_t blocks_per_row = mip.pitch / block.block_width;
			const uint32_t block_z        = volume ? z / block.block_depth : layer;
			const uint64_t slice_base     = base + block_z * slice_stride + mip.offset;
			for (uint32_t y = 0; y < lv.rows; ++y) {
				for (uint32_t x = 0; x < columns; ++x) {
					const uint32_t bx = x / block.block_width, by = y / block.block_height;
					uint32_t       inside = 0, xored = 0;
					if (!TileGetBlockOffset(block, x % block.block_width + mip.tail_x, y % block.block_height + mip.tail_y,
					                        volume ? z % block.block_depth : 0u, inside) ||
					    !TileGetBlockXor(block, bx, by, block_z, xored)) {
						out.error = "texel outside its tile block";
						return false;
					}
					const uint64_t at = slice_base + static_cast<uint64_t>(by * blocks_per_row + bx) * block.block_size +
					                    (inside ^ xored);
					src.Copy(at, dst + static_cast<size_t>(y) * lv.bytes_per_row + static_cast<size_t>(x) * bpe, bpe);
				}
			}
		}
		out.levels.push_back(std::move(lv));
	}

	if (web->convert != Convert::None) {
		for (auto& lv: out.levels) {
			for (size_t i = 0; i + 2 <= lv.data.size(); i += 2) {
				uint16_t v = 0;
				std::memcpy(&v, &lv.data[i], 2);
				const float f = web->convert == Convert::Unorm16 ? static_cast<float>(v) / 65535.0f
				                                                 : std::max(static_cast<float>(static_cast<int16_t>(v)) / 32767.0f, -1.0f);
				const uint16_t h = HalfFromFloat(f);
				std::memcpy(&lv.data[i], &h, 2);
			}
		}
	}

	// BC blocks the device can't take become texels.
	const char* name = web->name;
	bool        rgba8 = web->swizzle;
	if (!g_bc || (volume && !g_bc_3d)) {
		for (const auto& bc: kBcDecodes) {
			if (bc.format != format) continue;
			for (auto& lv: out.levels) DecodeBcLevel(bc, lv);
			name        = bc.name;
			rgba8       = bc.texel_bytes == 4;
			out.decoded = true;
		}
	}

	// DST_SEL: 0 zero, 1 one, 4..7 = R, G, B, A. RGBA8 texels are reordered here; other formats
	// leave it to the view (WebGPU's texture-component-swizzle, where the device has it).
	const std::array sel {t.DstSelX(), t.DstSelY(), t.DstSelZ(), t.DstSelW()};
	if (!rgba8) {
		std::array<char, 4> stored {};
		for (uint32_t i = 0; i < 4; ++i) stored[web->storage.Map(i)] = "rgba"[i];
		out.swizzle.clear();
		for (const auto c: sel) out.swizzle += c >= 4 && c <= 7 ? stored[c - 4] : c == 1 ? '1' : '0';
	}
	if (rgba8) {
		if (sel != std::array<uint8_t, 4> {4, 5, 6, 7}) {
			for (auto& lv: out.levels) {
				for (size_t i = 0; i + 4 <= lv.data.size(); i += 4) {
					std::array<uint8_t, 4> in {};
					std::memcpy(in.data(), &lv.data[i], 4);
					for (int c = 0; c < 4; ++c)
						lv.data[i + c] = sel[c] >= 4 ? in[sel[c] - 4] : sel[c] == 1 ? 255 : 0;
				}
			}
		}
	}

	const auto& first = out.levels.front();
	out.width         = first.width;
	out.height        = first.height;
	out.bytes_per_row = first.bytes_per_row;
	out.slices        = first.slices;
	out.format        = name;
	out.dimension     = volume ? "3d" : dim == kDim1D ? "1d" : "2d";
	out.view          = volume ? "3d" : dim == kDim1D ? "1d" : dim == kDim2DArray ? "2d-array" : "2d";
	out.data.assign(first.data.begin(), first.data.begin() + static_cast<ptrdiff_t>(first.rows) * first.bytes_per_row);
	return true;
}

} // namespace KytyWeb
