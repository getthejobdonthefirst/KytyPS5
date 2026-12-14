// Browser build: the shader backend only needs the buffer cache page constants
// and the guest address layout, not the Vulkan buffer cache itself.
#pragma once
#include <cstdint>
namespace Libs::LibKernel::Memory {
constexpr uint64_t kExtendedMemoryBase = 0x080000000000ull;
constexpr uint64_t kExtendedMemorySize = 512ull * 1024 * 1024 * 1024;
} // namespace Libs::LibKernel::Memory
namespace Libs::Graphics {
constexpr uint64_t LOWER_ADDRESS_SIZE = 1ull << 40u;
class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS = 14;
	static constexpr uint64_t CACHING_PAGESIZE = uint64_t {1} << CACHING_PAGEBITS;
};
} // namespace Libs::Graphics
