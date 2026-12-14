// Browser build: Tracy profiling compiled out. Just enough for common/profiler.h's macros.
#pragma once
#include <cstdint>
#define TracyFunction  __func__
#define TracyFile      __FILE__
#define TRACY_CALLSTACK 0
namespace tracy {
struct SourceLocationData {
	const char* name;
	const char* function;
	const char* file;
	uint32_t    line;
	uint32_t    color;
};
struct ScopedZone {
	constexpr ScopedZone(const SourceLocationData*, int, bool) {}
};
constexpr bool ProfilerAvailable() { return false; }
} // namespace tracy
