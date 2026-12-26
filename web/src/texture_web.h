#pragma once

#include "graphics/guest_gpu/gpu_defs.h"

#include <cstdint>
#include <string>
#include <vector>

namespace KytyWeb {

// Copies size bytes of guest memory at address to out (zeros where nothing is mapped).
using GuestRead = void (*)(uint64_t address, uint8_t* out, uint64_t size);

// One mip level: `slices` images (array layers, or depth slices of a 3D texture) one after
// another, each `rows` rows of `bytes_per_row` bytes (rows of 4x4 blocks for BC formats).
struct TextureLevel {
	uint32_t             width = 0, height = 0; // texels
	uint32_t             slices = 1, rows = 0, columns = 0, bytes_per_row = 0; // elements: texels or blocks
	std::vector<uint8_t> data;
};

struct TextureData {
	uint32_t                  width = 0, height = 0, bytes_per_row = 0; // the first level
	uint32_t                  slices = 1;          // array layers or 3D depth of the first level
	std::string               format;              // WebGPU format name
	std::string               dimension = "2d";    // WebGPU texture dimension: 1d, 2d or 3d
	std::string               view      = "2d";    // view dimension: 1d, 2d, 2d-array or 3d
	std::vector<uint8_t>      data;                // the first level's first slice
	std::vector<TextureLevel> levels;              // the T#'s view levels, BASE_LEVEL first
	// What the T#'s DST_SEL still asks of a view of the texture, as WebGPU's swizzle (r, g, b, a,
	// 0, 1 for red, green, blue, alpha and the constants): "rgba" when nothing does, or when the
	// texels were reordered while read.
	std::string               swizzle = "rgba";
	bool                      decoded = false;     // BC blocks decoded here (SetTextureCompression)
	uint64_t                  source_address = 0, source_size = 0; // the guest bytes it was read from
	uint64_t                  source_hash = 0;                     // XXH3 of those bytes
	std::string               error;
};

void SetTextureGuestRead(GuestRead read);
// Whether the page's WebGPU device takes BC textures (texture-compression-bc) and 3D ones
// (texture-compression-bc-sliced-3d). ReadTexture decodes the ones it can't take: BC1-3 and BC7
// to RGBA8, BC4 and BC5 to R8 and RG8, BC6H to RGBA16F. Both are true until set.
void SetTextureCompression(bool bc, bool bc_3d);
// words: the eight DWORDs of a T#. shader_dimension: how the shader declares the image, as
// ShaderRecompiler::Decoder::ImageDimension (0 = unknown: from the T#'s type).
bool ReadTexture(const uint32_t* words, TextureData& out, int shader_dimension = 0);
// The WebGPU format ReadTexture gives the T#'s texels, or "" for formats it can't read.
std::string TextureFormatName(const uint32_t* words);

// What a colour target is drawn as (TextureGetRenderTargetFormat in textureCommon.cpp).
struct TargetFormat {
	const char* name = ""; // the WebGPU format, "" for ones it has no equal of
	Libs::Graphics::Prospero::BufferFormat guest = Libs::Graphics::Prospero::BufferFormat::kInvalid; // the guest's
	// Which of the exported channels each channel of that format stores.
	Libs::Graphics::Prospero::ColorComponentMapping mapping;
	// Which of the guest's stored channels it is.
	Libs::Graphics::Prospero::ColorComponentMapping storage;
};
TargetFormat ColorTargetFormat(uint32_t info); // of CB_COLORn_INFO

} // namespace KytyWeb
