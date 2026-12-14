// KytyPS5 web proof of concept: exposes the ELF/SELF parser and the PM4 command-stream
// decoder to JavaScript. No guest code is executed.

#include "common/file.h"
#include "graphics/guest_gpu/pm4.h"
#include "loader/elf.h"

#include <emscripten/bind.h>

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string Hex(uint64_t v) {
	char buf[32];
	std::snprintf(buf, sizeof(buf), "0x%" PRIx64, v);
	return buf;
}

std::string JsonEscape(const char* s) {
	std::string out;
	for (; s != nullptr && *s != '\0'; ++s) {
		const char c = *s;
		if (c == '"' || c == '\\') {
			out += '\\';
			out += c;
		} else if (static_cast<unsigned char>(c) < 0x20) {
			char buf[8];
			std::snprintf(buf, sizeof(buf), "\\u%04x", c);
			out += buf;
		} else {
			out += c;
		}
	}
	return out;
}

const char* SegmentTypeName(uint32_t type) {
	switch (type) {
		case 0x1: return "LOAD";
		case 0x2: return "DYNAMIC";
		case 0x3: return "INTERP";
		case 0x4: return "NOTE";
		case 0x6: return "PHDR";
		case 0x7: return "TLS";
		case 0x6474e550: return "GNU_EH_FRAME";
		case 0x61000000: return "SCE_DYNLIBDATA";
		case 0x61000001: return "SCE_PROCPARAM";
		case 0x61000002: return "SCE_MODULE_PARAM";
		case 0x61000010: return "SCE_RELRO";
		case 0x6fffff00: return "SCE_COMMENT";
		case 0x6fffff01: return "SCE_VERSION";
		default: return "OTHER";
	}
}

} // namespace

// Parses an ELF/SELF that JavaScript has written into the in-memory filesystem and returns a JSON
// summary. Errors are reported in the JSON instead of aborting the module.
static std::string InspectElfImpl(const std::string& path) {
	Loader::Elf64 elf;
	elf.Open(path);

	std::ostringstream j;
	j << "{";
	j << "\"valid\":" << (elf.IsValid() ? "true" : "false");
	j << ",\"self\":" << (elf.IsSelf() ? "true" : "false");
	if (!elf.IsValid()) {
		j << "}";
		return j.str();
	}
	j << ",\"shared\":" << (elf.IsShared() ? "true" : "false");
	j << ",\"nextGen\":" << (elf.IsNextGen() ? "true" : "false");
	j << ",\"entry\":\"" << Hex(elf.GetEntry()) << "\"";

	const auto* ehdr = elf.GetEhdr();
	const auto* phdr = elf.GetPhdr();
	j << ",\"type\":\"" << Hex(ehdr->e_type) << "\"";
	j << ",\"machine\":\"" << Hex(ehdr->e_machine) << "\"";
	j << ",\"segments\":[";
	for (int i = 0; phdr != nullptr && i < ehdr->e_phnum; i++) {
		const auto& p = phdr[i];
		if (i > 0) {
			j << ",";
		}
		j << "{\"type\":\"" << SegmentTypeName(p.p_type) << "\",\"rawType\":\"" << Hex(p.p_type)
		  << "\",\"vaddr\":\"" << Hex(p.p_vaddr) << "\",\"fileSize\":\"" << Hex(p.p_filesz)
		  << "\",\"memSize\":\"" << Hex(p.p_memsz) << "\",\"flags\":\""
		  << ((p.p_flags & 4u) != 0 ? "R" : "-") << ((p.p_flags & 2u) != 0 ? "W" : "-")
		  << ((p.p_flags & 1u) != 0 ? "X" : "-") << "\"}";
	}
	j << "]";

	// Needed libraries (DT_NEEDED), resolved through the dynamic string table.
	j << ",\"needed\":[";
	const auto* strtab = elf.GetDynValue(Loader::DT_OS_STRTAB);
	if (strtab == nullptr) {
		strtab = elf.GetDynValue(Loader::DT_STRTAB);
	}
	bool        first  = true;
	if (strtab != nullptr) {
		for (const auto* d : elf.GetDynList(Loader::DT_NEEDED)) {
			const char* name = elf.GetDynamicData<const char*>(strtab->d_un.d_ptr + d->d_un.d_val);
			if (name == nullptr || *name == '\0') {
				continue;
			}
			if (!first) {
				j << ",";
			}
			first = false;
			j << "\"" << JsonEscape(name) << "\"";
		}
	}
	j << "]";
	j << "}";
	return j.str();
}

std::string InspectElf(const std::string& path) {
	try {
		return InspectElfImpl(path);
	} catch (const std::exception& e) {
		return std::string("{\"valid\":false,\"error\":\"") + JsonEscape(e.what()) + "\"}";
	}
}

// Decodes a raw PM4 command buffer (little-endian dwords) and returns a text listing.
static std::string DumpPm4Impl(const std::vector<uint8_t>& bytes) {
	const auto num_dw = static_cast<uint32_t>(bytes.size() / 4);
	if (num_dw == 0) {
		return "empty buffer\n";
	}
	std::vector<uint32_t> buf(num_dw);
	std::memcpy(buf.data(), bytes.data(), num_dw * 4u);

	const std::string out_path = "/tmp/pm4_dump.txt";
	{
		Common::File f;
		f.Create(out_path);
		Libs::Graphics::Pm4::DumpPm4PacketStream(&f, buf.data(), 0, num_dw);
	}
	std::ifstream     in(out_path);
	std::stringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

std::string DumpPm4(const emscripten::val& data) {
	const auto bytes = emscripten::convertJSArrayToNumberVector<uint8_t>(data);
	try {
		return DumpPm4Impl(bytes);
	} catch (const std::exception& e) {
		return std::string("error: ") + e.what() + "\n";
	}
}

EMSCRIPTEN_BINDINGS(kyty_web) {
	emscripten::function("inspectElf", &InspectElf);
	emscripten::function("dumpPm4", &DumpPm4);
}
