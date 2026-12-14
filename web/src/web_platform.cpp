// Web replacements for the desktop logging and assertion back ends. The desktop versions pull in
// spdlog sinks, the subsystem manager and a crash handler; in the browser a fatal condition is
// turned into a C++ exception so the JavaScript caller gets an error instead of a dead module.

#include "common/assert.h"
#include "common/logging/log.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace Common {

void DbgExitHandler(char const* file, int line, std::string_view text) {
	throw std::runtime_error(std::string(text) + " (" + file + ":" + std::to_string(line) + ")");
}

void DbgExitIfHandler(char const* expr, char const* file, int line) {
	throw std::runtime_error(std::string("check failed: ") + expr + " (" + file + ":" +
	                         std::to_string(line) + ")");
}

void DbgNotImplementedHandler(char const* expr, char const* file, int line) {
	throw std::runtime_error(std::string("not implemented: ") + expr + " (" + file + ":" +
	                         std::to_string(line) + ")");
}

} // namespace Common

namespace Log {

bool IsSilent() {
	return false;
}

void Write(fmt::text_style /*style*/, std::string_view text) {
	std::fwrite(text.data(), 1, text.size(), stdout);
	std::fflush(stdout);
}

void WriteToConsoleAndLog(std::string_view text) {
	Write({}, text);
}

} // namespace Log

// Packed-game archives (zarchive) are not supported in the web build yet. Every path is treated as
// a plain file in the in-memory filesystem.
#include "common/archive.h"

namespace Common {

struct ArchiveFile::Private {};

ArchiveFile::ArchiveFile(std::unique_ptr<Private> p): m_p(std::move(p)) {}
ArchiveFile::~ArchiveFile() = default;
uint64_t ArchiveFile::Size() const {
	return 0;
}
uint64_t ArchiveFile::Tell() const {
	return 0;
}
bool ArchiveFile::Seek(uint64_t /*offset*/) {
	return false;
}
void ArchiveFile::Read(void* /*data*/, uint32_t /*size*/, uint32_t* bytes_read) {
	if (bytes_read != nullptr) {
		*bytes_read = 0;
	}
}

bool IsArchivePath(const std::filesystem::path& /*path*/) {
	return false;
}
std::unique_ptr<ArchiveFile> OpenArchiveFile(const std::filesystem::path& /*path*/) {
	return nullptr;
}

} // namespace Common
