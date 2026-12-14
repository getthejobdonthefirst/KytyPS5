// Logging and assertion back ends for the native SRT walker test builds (weak: some tests
// define their own).
#include "common/assert.h"
#include "common/logging/log.h"

#include <cstdio>
#include <cstdlib>

namespace Common {
[[gnu::weak]] void DbgExitHandler(char const* file, int line, std::string_view text) {
	std::fprintf(stderr, "EXIT %s:%d %.*s\n", file, line, int(text.size()), text.data());
	std::abort();
}
[[gnu::weak]] void DbgExitIfHandler(char const* expr, char const* file, int line) {
	std::fprintf(stderr, "EXIT_IF %s (%s:%d)\n", expr, file, line);
	std::abort();
}
[[gnu::weak]] void DbgNotImplementedHandler(char const* expr, char const* file, int line) {
	std::fprintf(stderr, "NOT IMPLEMENTED %s (%s:%d)\n", expr, file, line);
	std::abort();
}
} // namespace Common

namespace Log {
[[gnu::weak]] bool IsSilent() { return true; }
[[gnu::weak]] void Write(fmt::text_style, std::string_view) {}
[[gnu::weak]] void WriteToConsoleAndLog(std::string_view) {}
} // namespace Log
