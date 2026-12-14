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

// One imported symbol, resolved to a trap stub.
struct Import {
	std::string nid;
	std::string library;
	std::string module;
};

std::vector<Import> g_imports;

// Encodes a library/module id the way PS5 symbol names do (see EncodeId64 in runtimeLinker.cpp).
std::string EncodeId(uint16_t id) {
	static const char* kChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
	std::string out;
	if (id < 0x40u) {
		out += kChars[id];
	} else if (id < 0x1000u) {
		out += kChars[(id >> 6u) & 0x3fu];
		out += kChars[id & 0x3fu];
	} else {
		out += kChars[(id >> 12u) & 0x3fu];
		out += kChars[(id >> 6u) & 0x3fu];
		out += kChars[id & 0x3fu];
	}
	return out;
}

struct Relocator {
	Loader::Elf64&                     elf;
	uint64_t                           base;
	const char*                        strtab   = nullptr;
	const Loader::Elf64_Sym*           symtab   = nullptr;
	uint64_t                           symcount = 0;
	std::vector<std::pair<std::string, std::string>> libs;    // id -> name
	std::vector<std::pair<std::string, std::string>> modules; // id -> name
	std::vector<std::string>           import_keys;           // full "nid#lib#module" names
	uint32_t                           unsupported = 0;

	template <class T>
	T Data(Loader::Elf64_Sxword tag) {
		const auto* d = elf.GetDynValue(tag);
		return d == nullptr ? nullptr : elf.GetDynamicData<T>(d->d_un.d_ptr);
	}
	uint64_t Value(Loader::Elf64_Sxword tag) {
		const auto* d = elf.GetDynValue(tag);
		return d == nullptr ? 0 : d->d_un.d_val;
	}
	void Ids(Loader::Elf64_Sxword tag, std::vector<std::pair<std::string, std::string>>* out) {
		for (const auto* d: elf.GetDynList(tag)) {
			const uint64_t v = d->d_un.d_val;
			out->emplace_back(EncodeId(static_cast<uint16_t>(v >> 48u)), strtab + (v & 0xffffffffu));
		}
	}
	static std::string Lookup(const std::vector<std::pair<std::string, std::string>>& v,
	                          const std::string& id) {
		for (const auto& [k, name]: v) {
			if (k == id) {
				return name;
			}
		}
		return id;
	}

	// Returns the stub address for an imported symbol name, adding it if new.
	uint64_t ImportStub(const std::string& name) {
		for (size_t i = 0; i < import_keys.size(); i++) {
			if (import_keys[i] == name) {
				return KYTY_WEB_STUB_BASE + (KYTY_WEB_HLE_COUNT + i) * KYTY_WEB_STUB_STRIDE;
			}
		}
		import_keys.push_back(name);
		Import imp;
		const auto a = name.find('#');
		const auto b = name.find('#', a == std::string::npos ? a : a + 1);
		imp.nid      = name.substr(0, a);
		if (a != std::string::npos && b != std::string::npos) {
			imp.library = Lookup(libs, name.substr(a + 1, b - a - 1));
			imp.module  = Lookup(modules, name.substr(b + 1));
		}
		g_imports.push_back(imp);
		return KYTY_WEB_STUB_BASE + (KYTY_WEB_HLE_COUNT + import_keys.size() - 1) * KYTY_WEB_STUB_STRIDE;
	}

	void Apply(const Loader::Elf64_Rela* table, uint64_t bytes) {
		for (uint64_t i = 0; table != nullptr && i < bytes / sizeof(Loader::Elf64_Rela); i++) {
			const auto& r     = table[i];
			const auto  type  = r.GetType();
			const auto  where = base + r.r_offset;
			uint64_t    value = 0;
			if (type == Loader::R_X86_64_RELATIVE) {
				value = base + static_cast<uint64_t>(r.r_addend);
			} else if (type == Loader::R_X86_64_DTPMOD64) {
				value = 1; // the main program's TLS module id
			} else if (type == Loader::R_X86_64_64 || type == Loader::R_X86_64_GLOB_DAT ||
			           type == Loader::R_X86_64_JUMP_SLOT) {
				if (symtab == nullptr || r.GetSymbol() >= symcount) {
					unsupported++;
					continue;
				}
				const auto&   sym    = symtab[r.GetSymbol()];
				const int64_t addend = type == Loader::R_X86_64_64 ? r.r_addend : 0;
				if ((sym.st_info >> 4u) == 0 /* STB_LOCAL */ || sym.st_shndx != 0) {
					value = base + sym.st_value + static_cast<uint64_t>(addend);
				} else {
					value = ImportStub(strtab + sym.st_name) + static_cast<uint64_t>(addend);
				}
			} else {
				unsupported++;
				continue;
			}
			Check(kyty_cpu_write(where, &value, sizeof(value)) == 0, "relocation target not mapped");
		}
	}
};

std::string LoadGuestImpl(const std::string& path) {
	Check(kyty_cpu_init() == 0, "failed to create the guest CPU");

	Loader::Elf64 elf;
	elf.Open(path);
	Check(elf.IsValid(), "not a loadable PS5-style ELF");

	const auto* ehdr = elf.GetEhdr();
	const auto* phdr = elf.GetPhdr();

	// PS5 executables are position independent and usually linked at 0; load them high so the
	// low addresses stay free for the HLE stubs and import table. Fixed-address programs (like
	// the bundled demos) load where they were linked.
	uint64_t lowest = ~0ull;
	for (int i = 0; i < ehdr->e_phnum; i++) {
		if (phdr[i].p_type == kElfPtLoad && phdr[i].p_memsz != 0 && phdr[i].p_vaddr < lowest) {
			lowest = phdr[i].p_vaddr;
		}
	}
	const uint64_t base = lowest < 0x100000 ? 0x0000000800000000ull : 0;

	// Map and fill every PT_LOAD segment. Elf64::LoadSegment reads plain ELF and (unencrypted)
	// SELF files, so both work.
	for (int i = 0; i < ehdr->e_phnum; i++) {
		const auto& p = phdr[i];
		if (p.p_type != kElfPtLoad || p.p_memsz == 0) {
			continue;
		}
		const uint64_t start = AlignDown(base + p.p_vaddr);
		const uint64_t end   = AlignUp(base + p.p_vaddr + p.p_memsz);
		int prot = KYTY_CPU_PROT_READ;
		prot |= (p.p_flags & kElfFlagW) != 0 ? KYTY_CPU_PROT_WRITE : 0;
		prot |= (p.p_flags & kElfFlagX) != 0 ? KYTY_CPU_PROT_EXEC : 0;
		Check(kyty_cpu_map(start, end - start, prot) == 0, "failed to map a segment");
		if (p.p_filesz != 0) {
			std::vector<uint8_t> data(p.p_filesz);
			elf.LoadSegment(reinterpret_cast<uint64_t>(data.data()), p.p_offset, p.p_filesz);
			Check(kyty_cpu_write(base + p.p_vaddr, data.data(), data.size()) == 0,
			      "failed to copy a segment");
		}
	}

	// Relocations and imports (PS5 dynamic info lives in the SCE dynlib data).
	g_imports.clear();
	Relocator rel{elf, base};
	rel.strtab = rel.Data<const char*>(Loader::DT_OS_STRTAB);
	if (rel.strtab != nullptr) {
		rel.symtab   = rel.Data<const Loader::Elf64_Sym*>(Loader::DT_OS_SYMTAB);
		rel.symcount = rel.Value(Loader::DT_OS_SYMTABSZ) / sizeof(Loader::Elf64_Sym);
		rel.Ids(Loader::DT_OS_IMPORT_LIB, &rel.libs);
		rel.Ids(Loader::DT_OS_IMPORT_LIB_1, &rel.libs);
		rel.Ids(Loader::DT_OS_NEEDED_MODULE, &rel.modules);
		rel.Ids(Loader::DT_OS_NEEDED_MODULE_1, &rel.modules);
		rel.Apply(rel.Data<const Loader::Elf64_Rela*>(Loader::DT_OS_RELA),
		          rel.Value(Loader::DT_OS_RELASZ));
		rel.Apply(rel.Data<const Loader::Elf64_Rela*>(Loader::DT_OS_JMPREL),
		          rel.Value(Loader::DT_OS_PLTRELSZ));
	}

	// Trap stubs: each slot starts with `hlt`, which faults in user mode and is caught by the run
	// loop (see guest_cpu.c). The first KYTY_WEB_HLE_COUNT slots are the web HLE calls, then one
	// per import.
	const uint32_t stub_count = KYTY_WEB_HLE_COUNT + static_cast<uint32_t>(g_imports.size());
	const uint64_t stubs_size = AlignUp(uint64_t{stub_count} * KYTY_WEB_STUB_STRIDE);
	Check(kyty_cpu_map(KYTY_WEB_STUB_BASE, stubs_size, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC) == 0,
	      "failed to map HLE stubs");
	std::vector<uint8_t>  stubs(stubs_size, 0xf4);
	std::vector<uint64_t> table(KYTY_WEB_HLE_COUNT);
	for (uint32_t i = 0; i < KYTY_WEB_HLE_COUNT; i++) {
		table[i] = KYTY_WEB_STUB_BASE + uint64_t{i} * KYTY_WEB_STUB_STRIDE;
	}
	Check(kyty_cpu_write(KYTY_WEB_STUB_BASE, stubs.data(), stubs.size()) == 0, "stub write");
	kyty_cpu_set_stubs(KYTY_WEB_STUB_BASE, KYTY_WEB_STUB_STRIDE, stub_count);

	// Import table for the bundled test programs.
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
	kyty_cpu_set_ip(base + elf.GetEntry());
	g_total_instructions = 0;

	return std::string("{\"ok\":true,\"entry\":\"") + Hex(base + elf.GetEntry()) +
	       "\",\"base\":\"" + Hex(base) + "\",\"self\":" + (elf.IsSelf() ? "true" : "false") +
	       ",\"imports\":" + std::to_string(g_imports.size()) +
	       ",\"unsupportedRelocations\":" + std::to_string(rel.unsupported) + "}";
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
// Import `i` (HLE index - KYTY_WEB_HLE_COUNT) as [nid, library, module].
emscripten::val ImportInfo(int i) {
	auto arr = emscripten::val::array();
	if (i >= 0 && static_cast<size_t>(i) < g_imports.size()) {
		arr.call<void>("push", g_imports[i].nid);
		arr.call<void>("push", g_imports[i].library);
		arr.call<void>("push", g_imports[i].module);
	}
	return arr;
}

int ImportCount() {
	return static_cast<int>(g_imports.size());
}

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
	emscripten::function("importInfo", &ImportInfo);
	emscripten::function("importCount", &ImportCount);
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
