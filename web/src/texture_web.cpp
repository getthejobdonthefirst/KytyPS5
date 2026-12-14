// PS5 textures for WebGPU: decodes a T# (texture descriptor), reads the texture from guest
// memory and detiles it with KytyPS5's own tiling tables (graphics/guest_gpu/tile.cpp), the
// way KytyPS5's gpu_tiler_*.comp compute shaders do on the desktop. Level 0, layer 0 only.

#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shaderBindings.h"
#include "texture_web.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace KytyWeb {

using namespace Libs::Graphics;
using Prospero::BufferFormat;

namespace {

struct WebFormat {
	BufferFormat format;
	const char*  name;   // WebGPU texture format
	bool         swizzle; // 4-byte RGBA texels that the T#'s DST_SEL can reorder on upload
};

constexpr std::array kFormats {
    WebFormat {BufferFormat::k8_8_8_8UNorm, "rgba8unorm", true},
    WebFormat {BufferFormat::k8_8_8_8Srgb, "rgba8unorm-srgb", true},
    WebFormat {BufferFormat::k8_8_8_8UInt, "rgba8uint", false},
    WebFormat {BufferFormat::k8UNorm, "r8unorm", false},
    WebFormat {BufferFormat::k8_8UNorm, "rg8unorm", false},
    WebFormat {BufferFormat::k16Float, "r16float", false},
    WebFormat {BufferFormat::k32Float, "r32float", false},
    WebFormat {BufferFormat::k16_16_16_16Float, "rgba16float", false},
    WebFormat {BufferFormat::k32_32_32_32Float, "rgba32float", false},
    WebFormat {BufferFormat::k2_10_10_10UNorm, "rgb10a2unorm", false},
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

bool ReadTexture(const uint32_t* words, TextureData& out) {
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
	TileSurfaceDescription description;
	description.format    = format;
	description.tile_mode = t.TileMode();
	description.width     = t.Width5() + 1u;
	description.height    = t.Height5() + 1u;
	if (description.tile_mode == Prospero::TileMode::kLinear) {
		TileTextureElementLayout element;
		if (!TileGetTextureElementLayout(format, element)) {
			out.error = "texture format has no element layout";
			return false;
		}
		const uint32_t columns = (description.width + element.texel_width - 1u) / element.texel_width;
		const uint32_t rows    = (description.height + element.texel_height - 1u) / element.texel_height;
		// The guest pitch counts texels; for block-compressed formats, blocks of four.
		const uint32_t pitch = TileGetTexturePitch(format, description.width, description.tile_mode) / element.texel_width;
		out.width         = description.width;
		out.height        = description.height;
		out.format        = web->name;
		out.bytes_per_row = columns * element.bytes;
		out.data.assign(static_cast<size_t>(out.bytes_per_row) * rows, 0u);
		const uint64_t row_stride = static_cast<uint64_t>(pitch) * element.bytes;
		Source src;
		src.Load(t.Base40(), row_stride * (rows - 1u) + out.bytes_per_row);
		out.source_address = src.base;
		out.source_size    = src.bytes.size();
		out.source_hash    = XXH3_64bits(src.bytes.data(), src.bytes.size());
		for (uint32_t y = 0; y < rows; ++y)
			src.Copy(t.Base40() + y * row_stride, &out.data[y * out.bytes_per_row], out.bytes_per_row);
	} else {
		TileSurfaceLayout layout;
		TileMipLayout     mip;
		if (!TileGetTiledTextureLayout(description, layout, &mip)) {
			out.error = "tile mode " + std::to_string(static_cast<uint32_t>(description.tile_mode)) + " not supported";
			return false;
		}
		const auto&    tex   = layout.texture;
		const auto&    block = tex.block;
		const uint32_t bpe   = block.bytes_per_element;
		// Elements are texels, or 4x4 blocks for BC formats.
		const uint32_t columns = (description.width + tex.texel_width - 1u) / tex.texel_width;
		const uint32_t rows    = (description.height + tex.texel_height - 1u) / tex.texel_height;
		out.width         = description.width;
		out.height        = description.height;
		out.format        = web->name;
		out.bytes_per_row = columns * bpe;
		out.data.assign(static_cast<size_t>(out.bytes_per_row) * rows, 0u);
		const uint64_t base = t.Base40() + mip.offset;
		// As gpu_tiler_common.inc: block index by pitch in blocks, then the in-block swizzle.
		const uint32_t blocks_per_row = mip.pitch / block.block_width;
		const uint32_t last_block     = ((rows - 1u + mip.tail_y) / block.block_height) * blocks_per_row +
		                                (columns - 1u + mip.tail_x) / block.block_width;
		Source src;
		src.Load(base, (static_cast<uint64_t>(last_block) + 1u) * block.block_size);
		out.source_address = src.base;
		out.source_size    = src.bytes.size();
		out.source_hash    = XXH3_64bits(src.bytes.data(), src.bytes.size());
		for (uint32_t y = 0; y < rows; ++y) {
			for (uint32_t x = 0; x < columns; ++x) {
				const uint32_t bx = x / block.block_width, by = y / block.block_height;
				uint32_t inside = 0, xored = 0;
				if (!TileGetBlockOffset(block, x % block.block_width + mip.tail_x,
				                        y % block.block_height + mip.tail_y, 0, inside) ||
				    !TileGetBlockXor(block, bx, by, 0, xored)) {
					out.error = "texel outside its tile block";
					return false;
				}
				const uint64_t at = base + static_cast<uint64_t>(by * blocks_per_row + bx) * block.block_size + (inside ^ xored);
				src.Copy(at, &out.data[y * out.bytes_per_row + x * bpe], bpe);
			}
		}
	}
	if (web->swizzle) {
		// DST_SEL: 0 zero, 1 one, 4..7 = R, G, B, A.
		const std::array sel {t.DstSelX(), t.DstSelY(), t.DstSelZ(), t.DstSelW()};
		if (sel != std::array<uint8_t, 4> {4, 5, 6, 7}) {
			for (size_t i = 0; i + 4 <= out.data.size(); i += 4) {
				std::array<uint8_t, 4> in {};
				std::memcpy(in.data(), &out.data[i], 4);
				for (int c = 0; c < 4; ++c)
					out.data[i + c] = sel[c] >= 4 ? in[sel[c] - 4] : sel[c] == 1 ? 255 : 0;
			}
		}
	}
	return true;
}

} // namespace KytyWeb
