#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace KytyWeb {

// Copies size bytes of guest memory at address to out (zeros where nothing is mapped).
using GuestRead = void (*)(uint64_t address, uint8_t* out, uint64_t size);

struct TextureData {
	uint32_t             width = 0, height = 0, bytes_per_row = 0;
	std::string          format; // WebGPU format name
	std::vector<uint8_t> data;   // linear rows, level 0
	uint64_t             source_address = 0, source_size = 0; // the guest bytes it was read from
	uint64_t             source_hash = 0;                     // XXH3 of those bytes
	std::string          error;
};

void SetTextureGuestRead(GuestRead read);
// words: the eight DWORDs of a T#.
bool ReadTexture(const uint32_t* words, TextureData& out);

} // namespace KytyWeb
