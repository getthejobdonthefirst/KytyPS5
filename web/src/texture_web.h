#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace KytyWeb {

using GuestRead = uint32_t (*)(uint64_t address);

struct TextureData {
	uint32_t             width = 0, height = 0, bytes_per_row = 0;
	std::string          format; // WebGPU format name
	std::vector<uint8_t> data;   // linear rows, level 0
	std::string          error;
};

void SetTextureGuestRead(GuestRead read);
// words: the eight DWORDs of a T#.
bool ReadTexture(const uint32_t* words, TextureData& out);

} // namespace KytyWeb
