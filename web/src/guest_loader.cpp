// Loads a PS5-style ELF into the guest CPU and exposes a step-by-step run API to JavaScript.
//
// The ELF headers are parsed with KytyPS5's own Loader::Elf64. Segments are copied into guest
// memory managed by the Blink interpreter (see guest_cpu.c). Imports are resolved through the
// fixed-address table described in web/guest/hle_abi.h, and the calls are serviced in JavaScript.

#include "guest/hle_abi.h"
#include "guest_cpu.h"
#include "common/file.h"
#include "loader/elf.h"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kPageSize   = 0x1000;
constexpr uint64_t kStackTop   = 0x0000000020000000ull;
constexpr uint64_t kStackSize  = 0x100000; // 1 MiB
constexpr uint32_t kElfPtLoad  = 1;
constexpr uint32_t kElfFlagW   = 2;
constexpr uint32_t kElfFlagX   = 1;

std::vector<uint8_t> g_scratch;
uint64_t             g_total_instructions = 0;

uint64_t AlignDown(uint64_t v) {
	return v & ~(kPageSize - 1);
}
uint64_t AlignUp(uint64_t v) {
	return (v + kPageSize - 1) & ~(kPageSize - 1);
}

std::string Hex(uint64_t v) {
	char buf[32];
	std::snprintf(buf, sizeof(buf), "0x%" PRIx64, v);
	return buf;
}

std::vector<uint8_t> ReadFile(const std::string& path) {
	std::ifstream f(path, std::ios::binary);
	if (!f) {
		throw std::runtime_error("cannot open " + path);
	}
	return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void Check(bool ok, const char* what) {
	if (!ok) {
		throw std::runtime_error(what);
	}
}

std::string LoadGuestImpl(const std::string& path) {
	Check(kyty_cpu_init() == 0, "failed to create the guest CPU");

	Loader::Elf64 elf;
	elf.Open(path);
	Check(elf.IsValid(), "not a loadable PS5-style ELF");
	Check(!elf.IsSelf(), "SELF containers are not supported in the web build yet; use a plain ELF");

	const auto  file = ReadFile(path);
	const auto* ehdr = elf.GetEhdr();
	const auto* phdr = elf.GetPhdr();

	// Map and fill every PT_LOAD segment.
	for (int i = 0; i < ehdr->e_phnum; i++) {
		const auto& p = phdr[i];
		if (p.p_type != kElfPtLoad || p.p_memsz == 0) {
			continue;
		}
		const uint64_t start = AlignDown(p.p_vaddr);
		const uint64_t end   = AlignUp(p.p_vaddr + p.p_memsz);
		int prot = KYTY_CPU_PROT_READ;
		prot |= (p.p_flags & kElfFlagW) != 0 ? KYTY_CPU_PROT_WRITE : 0;
		prot |= (p.p_flags & kElfFlagX) != 0 ? KYTY_CPU_PROT_EXEC : 0;
		// Map writable first so the segment can be filled; Blink checks guest permissions only for
		// guest accesses, and CopyToUser writes through the host view.
		Check(kyty_cpu_map(start, end - start, prot) == 0, "failed to map a segment");
		Check(p.p_offset + p.p_filesz <= file.size(), "segment extends past the end of the file");
		if (p.p_filesz != 0) {
			Check(kyty_cpu_write(p.p_vaddr, file.data() + p.p_offset, p.p_filesz) == 0,
			      "failed to copy a segment");
		}
	}

	// Trap stubs: each slot starts with `hlt`, which faults in user mode and is caught by the run
	// loop (see guest_cpu.c).
	const uint64_t stubs_size = AlignUp(uint64_t{KYTY_WEB_HLE_COUNT} * KYTY_WEB_STUB_STRIDE);
	Check(kyty_cpu_map(KYTY_WEB_STUB_BASE, stubs_size, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC) == 0,
	      "failed to map HLE stubs");
	std::vector<uint8_t> stubs(stubs_size, 0xf4);
	std::vector<uint64_t> table(KYTY_WEB_HLE_COUNT);
	for (uint32_t i = 0; i < KYTY_WEB_HLE_COUNT; i++) {
		stubs[i * KYTY_WEB_STUB_STRIDE] = 0xf4;
		table[i] = KYTY_WEB_STUB_BASE + uint64_t{i} * KYTY_WEB_STUB_STRIDE;
	}
	Check(kyty_cpu_write(KYTY_WEB_STUB_BASE, stubs.data(), stubs.size()) == 0, "stub write");
	kyty_cpu_set_stubs(KYTY_WEB_STUB_BASE, KYTY_WEB_STUB_STRIDE, KYTY_WEB_HLE_COUNT);

	// Import table.
	Check(kyty_cpu_map(KYTY_WEB_IMPORT_TABLE_ADDR, kPageSize, KYTY_CPU_PROT_READ) == 0,
	      "failed to map the import table");
	Check(kyty_cpu_write(KYTY_WEB_IMPORT_TABLE_ADDR, table.data(), table.size() * 8) == 0,
	      "import table write");

	// Stack, with the return address of the entry point pointing at the exit stub.
	Check(kyty_cpu_map(kStackTop - kStackSize, kStackSize,
	                   KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE) == 0,
	      "failed to map the stack");
	// At function entry the System V ABI expects rsp + 8 to be 16-byte aligned, as if the entry
	// point had just been called; SSE code relies on it for aligned stack spills.
	const uint64_t sp       = kStackTop - 64 - 8;
	const uint64_t ret_addr = table[KYTY_WEB_HLE_EXIT];
	Check(kyty_cpu_write(sp, &ret_addr, sizeof(ret_addr)) == 0, "stack write");

	kyty_cpu_set_sp(sp);
	kyty_cpu_set_ip(elf.GetEntry());
	g_total_instructions = 0;

	return std::string("{\"ok\":true,\"entry\":\"") + Hex(elf.GetEntry()) + "\"}";
}

std::string JsonEscape(const std::string& s) {
	std::string out;
	for (char c : s) {
		if (c == '"' || c == '\\') {
			out += '\\';
		}
		out += (static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
	}
	return out;
}

} // namespace

std::string LoadGuest(const std::string& path) {
	try {
		return LoadGuestImpl(path);
	} catch (const std::exception& e) {
		return std::string("{\"ok\":false,\"error\":\"") + JsonEscape(e.what()) + "\"}";
	}
}

// Runs up to `budget` instructions. Returns 0 (budget used), 1 (HLE call) or 2 (guest fault).
int RunGuest(double budget) {
	uint64_t executed = 0;
	const int status  = kyty_cpu_run(static_cast<uint64_t>(budget), &executed);
	g_total_instructions += executed;
	return status;
}

double GuestInstructions() {
	return static_cast<double>(g_total_instructions);
}

int HleIndex() {
	return static_cast<int>(kyty_cpu_hle_index());
}

double HleArg(int index) {
	return static_cast<double>(kyty_cpu_arg(index));
}

bool HleReturn(double value) {
	return kyty_cpu_return(static_cast<uint64_t>(value)) == 0;
}

std::string GuestIp() {
	return Hex(kyty_cpu_get_ip());
}

std::string FaultInfo() {
	return "signal " + std::to_string(kyty_cpu_fault_code()) + " at rip " +
	       Hex(kyty_cpu_get_ip()) + ", fault address " + Hex(kyty_cpu_fault_addr());
}

// Copies guest memory into a scratch buffer and returns a view of it. The view is only valid
// until the next call.
emscripten::val ReadGuest(double addr, double size) {
	const auto n = static_cast<uint64_t>(size);
	g_scratch.resize(n);
	if (n == 0 || kyty_cpu_read(static_cast<uint64_t>(addr), g_scratch.data(), n) != 0) {
		return emscripten::val::null();
	}
	return emscripten::val(emscripten::typed_memory_view(g_scratch.size(), g_scratch.data()));
}

std::string ReadGuestString(double addr) {
	std::string out;
	auto        a = static_cast<uint64_t>(addr);
	char        c = 0;
	while (out.size() < 4096 && kyty_cpu_read(a++, &c, 1) == 0 && c != '\0') {
		out += c;
	}
	return out;
}

void SetJit(bool enabled) {
	kyty_cpu_set_jit(enabled ? 1 : 0);
}

int JitBlocks() {
	return static_cast<int>(kyty_cpu_jit_blocks());
}

// rax..r15, rip, flags, then xmm0..15 as low/high halves, as hex strings (for comparing the translator with the interpreter).
emscripten::val GuestState() {
	uint64_t s[50];
	kyty_cpu_get_state(s);
	auto arr = emscripten::val::array();
	for (int i = 0; i < 50; i++) {
		arr.call<void>("push", Hex(s[i]));
	}
	return arr;
}

EMSCRIPTEN_BINDINGS(kyty_web_guest) {
	emscripten::function("setJit", &SetJit);
	emscripten::function("setJitMaxBlock", &kyty_jit_set_max_block);
	emscripten::function("jitBlocks", &JitBlocks);
	emscripten::function("guestState", &GuestState);
	emscripten::function("loadGuest", &LoadGuest);
	emscripten::function("runGuest", &RunGuest);
	emscripten::function("guestInstructions", &GuestInstructions);
	emscripten::function("hleIndex", &HleIndex);
	emscripten::function("hleArg", &HleArg);
	emscripten::function("hleReturn", &HleReturn);
	emscripten::function("guestIp", &GuestIp);
	emscripten::function("faultInfo", &FaultInfo);
	emscripten::function("readGuest", &ReadGuest);
	emscripten::function("readGuestString", &ReadGuestString);
}
