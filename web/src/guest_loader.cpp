// Loads a PS5-style ELF into the guest CPU and exposes a step-by-step run API to JavaScript.
//
// The ELF headers are parsed with KytyPS5's own Loader::Elf64. Segments are copied into guest
// memory managed by the Blink interpreter (see guest_cpu.c). Imports are resolved through the
// fixed-address table described in web/guest/hle_abi.h, and the calls are serviced in JavaScript.

#include "guest/hle_abi.h"
#include "guest_cpu.h"
#include "hle_kernel.h"
#include "common/file.h"
#include "loader/elf.h"

#include <emscripten/bind.h>
#include <emscripten/em_js.h>
#include <emscripten/val.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <filesystem>
#include <map>
#include <set>
#include <memory>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kPageSize   = 0x1000;
constexpr uint64_t kStackTop   = 0x0000000020000000ull;
constexpr uint64_t kStackSize  = 0x800000; // 8 MiB (KytyPS5 gives the main thread 2 MiB)
constexpr uint32_t kElfPtLoad  = 1;
constexpr uint32_t kElfPtSceRelro = 0x61000010; // KytyPS5's PT_OS_RELRO
constexpr uint32_t kElfPtProcParam = 0x61000001;
constexpr uint32_t kElfPtGnuEhFrame = 0x6474e550;
constexpr uint32_t kElfFlagW   = 2;
constexpr uint32_t kElfFlagX   = 1;

std::vector<uint8_t> g_scratch;
uint64_t             g_total_instructions = 0;
// The thread whose turn it is, and how much of its turn it has used: instructions, plus kCallCost
// for each system call. A turn spans system calls, so a thread that keeps calling the system
// (polling a flag another thread sets, say) still hands the CPU on after kThreadSlice.
size_t   g_turn_thread = ~size_t{0};
uint64_t g_turn_used   = 0;

uint64_t AlignDown(uint64_t v) {
	return v & ~(kPageSize - 1);
}
uint64_t AlignUp(uint64_t v) {
	return (v + kPageSize - 1) & ~(kPageSize - 1);
}

// The PS5's 16 KiB pages (KytyPS5's GUEST_PAGE_SIZE).
constexpr uint64_t kGuestPage = 0x4000;

// Segments that take memory, as in KytyPS5's loader: PT_LOAD and PT_SCE_RELRO.
bool TakesMemory(const Loader::Elf64_Phdr& p) {
	return p.p_memsz != 0 && (p.p_type == kElfPtLoad || p.p_type == kElfPtSceRelro);
}

// A segment's size in memory rounded up to its alignment (KytyPS5's GetAlignedSize).
uint64_t AlignedSize(const Loader::Elf64_Phdr& p) {
	const uint64_t a = p.p_align;
	return a > 1 && a <= (1ull << 30u) && (a & (a - 1)) == 0 ? (p.p_memsz + a - 1) & ~(a - 1) : p.p_memsz;
}

// "rw-" for KYTY_CPU_PROT_* bits.
std::string ProtName(int prot) {
	return std::string((prot & KYTY_CPU_PROT_READ) != 0 ? "r" : "-") + ((prot & KYTY_CPU_PROT_WRITE) != 0 ? "w" : "-") +
	       ((prot & KYTY_CPU_PROT_EXEC) != 0 ? "x" : "-");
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

std::vector<Import>          g_imports;
std::vector<WebHle::Handler> g_import_handlers; // per import; nullptr when the web build has none

// Stub slots: KYTY_WEB_HLE_COUNT web HLE calls, then the internal "next" stub that starts the
// next queued call (module initializers before the entry point), then one per import.
constexpr uint32_t kNextStub        = KYTY_WEB_HLE_COUNT;
constexpr uint32_t kThreadExitStub  = KYTY_WEB_HLE_COUNT + 1; // a guest thread's entry returned
constexpr uint32_t kFiberExitStub   = KYTY_WEB_HLE_COUNT + 2; // a fiber's entry returned
constexpr uint32_t kFirstImportStub = KYTY_WEB_HLE_COUNT + 3;
constexpr uint64_t kThreadSlice     = 200000; // instructions per turn when several threads run
// What a system call counts for in a thread's turn, in instructions (it costs about as much time).
constexpr uint64_t kCallCost        = 200;

uint64_t StubAddress(uint64_t index) {
	return KYTY_WEB_STUB_BASE + index * KYTY_WEB_STUB_STRIDE;
}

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

using IdNames = std::vector<std::pair<std::string, std::string>>; // encoded id -> name

// One loaded executable or .prx, with what the linker needs from its SCE dynamic info. Mirrors
// Program in src/loader/runtimeLinker.cpp.
struct Module {
	std::string                    path;
	std::unique_ptr<Loader::Elf64> elf;
	uint64_t                       base     = 0;
	uint64_t                       end      = 0;
	uint64_t                       init     = 0; // DT_INIT, absolute
	const char*                    strtab   = nullptr;
	const Loader::Elf64_Sym*       symtab   = nullptr;
	uint64_t                       symcount = 0;
	const Loader::Elf64_Rela*      rela     = nullptr; // DT_RELA
	uint64_t                       rela_size = 0;
	const Loader::Elf64_Rela*      jmprel   = nullptr; // DT_JMPREL
	uint64_t                       jmprel_size = 0;
	std::vector<std::vector<uint8_t>> copies; // tables copied out of the loaded image
	// Relocations already applied for good (KytyPS5's rela_bits): DT_RELA entries, then DT_JMPREL
	// ones. An import that was left on a trap stub is retried when another module loads.
	std::vector<bool>              relocated;
	IdNames                        libs;    // imported and exported libraries
	IdNames                        modules; // needed modules and this module
	// PT_TLS
	uint64_t tls_image = 0, tls_init_size = 0, tls_size = 0, tls_align = 1;
	uint64_t proc_param = 0; // PT_SCE_PROCPARAM, absolute
	uint64_t image_start = 0, image_end = 0; // lowest and highest segment address (module info)
	uint64_t mapped_end = 0;                 // end of the memory the image occupies
	uint64_t eh_frame_hdr = 0, eh_frame_hdr_size = 0; // PT_GNU_EH_FRAME, absolute
	std::vector<WebHle::ModuleView::Segment> segments;

	template <class T>
	T Data(Loader::Elf64_Sxword tag) const {
		const auto* d = elf->GetDynValue(tag);
		return d == nullptr ? nullptr : elf->GetDynamicData<T>(d->d_un.d_ptr);
	}
	uint64_t Value(Loader::Elf64_Sxword tag) const {
		const auto* d = elf->GetDynValue(tag);
		return d == nullptr ? 0 : d->d_un.d_val;
	}
	uint64_t Value(Loader::Elf64_Sxword os_tag, Loader::Elf64_Sxword tag) const {
		return elf->GetDynValue(os_tag) != nullptr ? Value(os_tag) : Value(tag);
	}
	// A table the dynamic section names the way KytyPS5's ParseProgramDynamicInfo accepts: by a
	// DT_OS_* tag, as an offset into the SCE dynlib data, or by the standard tag (newer PS5
	// executables), as an address in the loaded image, which is copied out of guest memory.
	template <class T>
	const T* Table(Loader::Elf64_Sxword os_tag, Loader::Elf64_Sxword tag, uint64_t size) {
		if (elf->GetDynValue(os_tag) != nullptr) {
			return Data<const T*>(os_tag);
		}
		const auto* d = elf->GetDynValue(tag);
		if (d == nullptr || size == 0 || size > (256u << 20u)) {
			return nullptr;
		}
		std::vector<uint8_t> copy(size);
		if (kyty_cpu_read(base + d->d_un.d_ptr, copy.data(), size) != 0) {
			return nullptr;
		}
		copies.push_back(std::move(copy));
		return reinterpret_cast<const T*>(copies.back().data());
	}
	// Symbols in the table: DT_OS_SYMTABSZ, else the hash table's chain count, else the room
	// between the symbol and string tables (dynsym is laid out just before dynstr).
	uint64_t SymbolCount() const {
		if (elf->GetDynValue(Loader::DT_OS_SYMTABSZ) != nullptr) {
			return Value(Loader::DT_OS_SYMTABSZ) / sizeof(Loader::Elf64_Sym);
		}
		uint32_t hash[2] = {};
		if (const auto* h = Data<const uint32_t*>(Loader::DT_OS_HASH); h != nullptr) {
			return h[1];
		}
		if (const auto* d = elf->GetDynValue(Loader::DT_HASH); d != nullptr &&
		    kyty_cpu_read(base + d->d_un.d_ptr, hash, sizeof(hash)) == 0) {
			return hash[1];
		}
		const auto* sym = elf->GetDynValue(Loader::DT_SYMTAB);
		const auto* str = elf->GetDynValue(Loader::DT_STRTAB);
		if (sym != nullptr && str != nullptr && str->d_un.d_ptr > sym->d_un.d_ptr) {
			return std::min<uint64_t>((str->d_un.d_ptr - sym->d_un.d_ptr) / sizeof(Loader::Elf64_Sym), 1u << 20u);
		}
		return 0;
	}
	void Ids(Loader::Elf64_Sxword tag, IdNames* out) const {
		for (const auto* d: elf->GetDynList(tag)) {
			const uint64_t v = d->d_un.d_val;
			out->emplace_back(EncodeId(static_cast<uint16_t>(v >> 48u)), strtab + (v & 0xffffffffu));
		}
	}
	static std::string Lookup(const IdNames& v, const std::string& id) {
		for (const auto& [k, name]: v) {
			if (k == id) {
				return name;
			}
		}
		return id;
	}

	// Splits "NID#lib#module" into NID, library name and module name.
	bool Split(const std::string& name, std::string* nid, std::string* lib, std::string* mod) const {
		const auto a = name.find('#');
		const auto b = a == std::string::npos ? a : name.find('#', a + 1);
		if (b == std::string::npos) {
			return false;
		}
		*nid = name.substr(0, a);
		*lib = Lookup(libs, name.substr(a + 1, b - a - 1));
		*mod = Lookup(modules, name.substr(b + 1));
		return true;
	}
};

struct Linker {
	std::vector<std::unique_ptr<Module>>      modules;
	std::map<std::string, uint64_t>           exports; // "nid#library#module" -> address
	std::vector<std::string>                  import_keys;
	uint32_t                                  unsupported = 0;
	uint32_t                                  resolved    = 0;
	uint64_t                                  next_base   = 0x0000000800000000ull;

	static constexpr uint64_t kModuleAlign     = 0x100000;
	static constexpr uint64_t kUnresolvedData  = 0x0000000010100000ull; // zero page for data imports
	static constexpr uint64_t kUnresolvedSize  = 0x10000;

	Module* Load(const std::string& path) {
		auto m  = std::make_unique<Module>();
		m->path = path;
		m->elf  = std::make_unique<Loader::Elf64>();
		m->elf->Open(path);
		Check(m->elf->IsValid(), ("not a loadable PS5-style ELF: " + path).c_str());

		const auto* ehdr = m->elf->GetEhdr();
		const auto* phdr = m->elf->GetPhdr();

		// PS5 executables and modules are position independent and linked at 0; load them high,
		// one after another. Fixed-address programs (like the bundled demos) load where linked.
		uint64_t lowest = ~0ull, highest = 0, highest_aligned = 0;
		for (int i = 0; i < ehdr->e_phnum; i++) {
			const auto& p = phdr[i];
			if (TakesMemory(p)) {
				lowest          = std::min(lowest, p.p_vaddr);
				highest         = std::max(highest, p.p_vaddr + p.p_memsz);
				highest_aligned = std::max(highest_aligned, p.p_vaddr + AlignedSize(p));
			}
		}
		Check(lowest != ~0ull, "the file has no loadable segments");
		m->base = lowest < 0x100000 ? next_base : 0;
		const uint64_t map_start = AlignDown(m->base + lowest) & ~(kGuestPage - 1);
		const uint64_t map_end   = (m->base + highest_aligned + kGuestPage - 1) & ~(kGuestPage - 1);
		m->end         = map_end;
		m->image_start = m->base + lowest;
		m->image_end   = m->base + highest;
		m->mapped_end  = map_end;
		if (m->base != 0) {
			next_base = (m->end + kModuleAlign - 1) & ~(kModuleAlign - 1);
		}

		// Like KytyPS5's LoadProgramToMemory, the image is one block of memory from its first
		// segment to the end of its last one in 16 KiB pages, so the gaps between segments and
		// the rest of each segment's last page exist too. KytyPS5 keeps all of it writable on the
		// host (SetProgramMemoryProtection maps every segment to ReadWrite or ExecuteReadWrite)
		// and keeps each segment's own protection only for the game to query. Here everything
		// but code is writable, and code is writable only if its segment says so, so the
		// translator doesn't run code that a store has changed.
		Check(kyty_cpu_map(map_start, map_end - map_start, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE) == 0,
		      "failed to map the program's memory");
		for (int i = 0; i < ehdr->e_phnum; i++) {
			const auto& p = phdr[i];
			if (p.p_type == Loader::PT_TLS) {
				m->tls_image     = m->base + p.p_vaddr;
				m->tls_init_size = p.p_filesz;
				m->tls_align     = std::max<uint64_t>(p.p_align, 1);
				m->tls_size      = (p.p_memsz + m->tls_align - 1) & ~(m->tls_align - 1);
			}
			if (p.p_type == kElfPtProcParam) {
				m->proc_param = m->base + p.p_vaddr;
			}
			if (p.p_type == kElfPtGnuEhFrame) {
				m->eh_frame_hdr      = m->base + p.p_vaddr;
				m->eh_frame_hdr_size = p.p_memsz;
			}
			if (!TakesMemory(p)) {
				continue;
			}
			int prot = KYTY_CPU_PROT_READ;
			prot |= (p.p_flags & kElfFlagW) != 0 ? KYTY_CPU_PROT_WRITE : 0;
			prot |= (p.p_flags & kElfFlagX) != 0 ? KYTY_CPU_PROT_EXEC : 0;
			m->segments.push_back({m->base + p.p_vaddr, p.p_memsz, prot});
			// Elf64::LoadSegment reads plain ELF and decrypted, uncompressed SELF files.
			if (p.p_filesz != 0) {
				std::vector<uint8_t> data(p.p_filesz);
				m->elf->LoadSegment(reinterpret_cast<uint64_t>(data.data()), p.p_offset, p.p_filesz);
				Check(kyty_cpu_write(m->base + p.p_vaddr, data.data(), data.size()) == 0,
				      "failed to copy a segment");
			}
		}
		// Code pages: readable and executable, and writable only if the segment says so. A page
		// that code shares with data stays writable and becomes executable too.
		for (const auto& seg: m->segments) {
			if ((seg.prot & KYTY_CPU_PROT_EXEC) == 0) {
				continue;
			}
			uint64_t   a      = AlignDown(seg.addr);
			uint64_t   e      = AlignUp(seg.addr + seg.size);
			const auto shared = [&](uint64_t page) {
				for (const auto& d: m->segments) {
					if ((d.prot & KYTY_CPU_PROT_EXEC) == 0 && page < AlignUp(d.addr + d.size) &&
					    page + kPageSize > AlignDown(d.addr)) {
						return true;
					}
				}
				return false;
			};
			constexpr int kRwx = KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE | KYTY_CPU_PROT_EXEC;
			if (a < e && shared(a)) {
				kyty_cpu_protect(a, kPageSize, kRwx);
				a += kPageSize;
			}
			if (a < e && shared(e - kPageSize)) {
				kyty_cpu_protect(e - kPageSize, kPageSize, kRwx);
				e -= kPageSize;
			}
			if (a < e) {
				Check(kyty_cpu_protect(a, e - a, seg.prot) == 0, "failed to protect a code segment");
			}
		}

		m->strtab = m->Table<char>(Loader::DT_OS_STRTAB, Loader::DT_STRTAB,
		                           m->Value(Loader::DT_OS_STRSZ, Loader::DT_STRSZ));
		if (m->strtab != nullptr) {
			m->rela_size   = m->Value(Loader::DT_OS_RELASZ, Loader::DT_RELASZ);
			m->rela        = m->Table<Loader::Elf64_Rela>(Loader::DT_OS_RELA, Loader::DT_RELA, m->rela_size);
			m->jmprel_size = m->Value(Loader::DT_OS_PLTRELSZ, Loader::DT_PLTRELSZ);
			m->jmprel      = m->Table<Loader::Elf64_Rela>(Loader::DT_OS_JMPREL, Loader::DT_JMPREL, m->jmprel_size);
			m->symcount    = m->SymbolCount();
			if (m->symcount == 0) { // at least every symbol a relocation names
				for (const auto& [table, size]: {std::pair {m->rela, m->rela_size}, std::pair {m->jmprel, m->jmprel_size}}) {
					for (uint64_t i = 0; table != nullptr && i < size / sizeof(Loader::Elf64_Rela); i++) {
						m->symcount = std::max<uint64_t>(m->symcount, table[i].GetSymbol() + 1ull);
					}
				}
			}
			m->symtab = m->Table<Loader::Elf64_Sym>(Loader::DT_OS_SYMTAB, Loader::DT_SYMTAB,
			                                        m->symcount * sizeof(Loader::Elf64_Sym));
			for (auto tag: {Loader::DT_OS_IMPORT_LIB, Loader::DT_OS_IMPORT_LIB_1,
			                Loader::DT_OS_EXPORT_LIB, Loader::DT_OS_EXPORT_LIB_1}) {
				m->Ids(tag, &m->libs);
			}
			for (auto tag: {Loader::DT_OS_NEEDED_MODULE, Loader::DT_OS_NEEDED_MODULE_1,
			                Loader::DT_OS_MODULE_INFO, Loader::DT_OS_MODULE_INFO_1}) {
				m->Ids(tag, &m->modules);
			}
			// Exports: defined global or weak symbols named "NID#lib#module".
			for (uint64_t i = 0; m->symtab != nullptr && i < m->symcount; i++) {
				const auto& sym  = m->symtab[i];
				const auto  bind = sym.st_info >> 4u;
				std::string nid, lib, mod;
				if (sym.st_value != 0 && (bind == Loader::STB_GLOBAL || bind == Loader::STB_WEAK) &&
				    m->Split(m->strtab + sym.st_name, &nid, &lib, &mod)) {
					exports.emplace(nid + "#" + lib + "#" + mod, m->base + sym.st_value);
				}
			}
		}
		if (m->elf->HasDynValue(Loader::DT_INIT)) {
			m->init = m->base + m->Value(Loader::DT_INIT);
		}

		modules.push_back(std::move(m));
		return modules.back().get();
	}

	// Returns the stub address for an imported symbol name, adding it if new.
	uint64_t ImportStub(const Module& m, const std::string& name) {
		std::string nid, lib, mod;
		if (!m.Split(name, &nid, &lib, &mod)) {
			nid = name;
		}
		const std::string key = nid + "#" + lib + "#" + mod;
		for (size_t i = 0; i < import_keys.size(); i++) {
			if (import_keys[i] == key) {
				return StubAddress(kFirstImportStub + i);
			}
		}
		import_keys.push_back(key);
		g_imports.push_back({nid, lib, mod});
		g_import_handlers.push_back(WebHle::Find(nid));
		return StubAddress(kFirstImportStub + import_keys.size() - 1);
	}

	// Resolves an import against the loaded modules' exports, like RuntimeLinker::Resolve.
	uint64_t Resolve(const Module& m, const std::string& name) {
		std::string nid, lib, mod;
		if (!m.Split(name, &nid, &lib, &mod)) {
			return 0;
		}
		if (auto it = exports.find(nid + "#" + lib + "#" + mod); it != exports.end()) {
			return it->second;
		}
		// libc serves libSceLibcInternal imports that nothing else exports.
		if (lib == "libSceLibcInternal") {
			if (auto it = exports.find(nid + "#libc#libc"); it != exports.end()) {
				return it->second;
			}
		}
		return 0;
	}

	// Applies the relocations not yet done for good, like RuntimeLinker::Relocate: one that names
	// an import nothing exports gets a trap stub (or the zero page, for data) and is tried again
	// the next time a module is loaded.
	void Relocate(Module& m, const Loader::Elf64_Rela* table, uint64_t bytes, uint64_t first) {
		for (uint64_t i = 0; table != nullptr && i < bytes / sizeof(Loader::Elf64_Rela); i++) {
			if (m.relocated[first + i]) {
				continue;
			}
			m.relocated[first + i] = true;
			const auto& r     = table[i];
			const auto  type  = r.GetType();
			const auto  where = m.base + r.r_offset;
			uint64_t    value = 0;
			if (type == Loader::R_X86_64_RELATIVE) {
				value = m.base + static_cast<uint64_t>(r.r_addend);
			} else if (type == Loader::R_X86_64_DTPMOD64) {
				// The module's handle (its place in load order, 1 for the program). KytyPS5 stores
				// its Program*; either way __tls_get_addr finds the module's own block from it.
				value = 1;
				for (size_t k = 0; k < modules.size(); k++) {
					if (modules[k].get() == &m) {
						value = k + 1;
					}
				}
			} else if (type == Loader::R_X86_64_64 || type == Loader::R_X86_64_GLOB_DAT ||
			           type == Loader::R_X86_64_JUMP_SLOT) {
				if (m.symtab == nullptr || r.GetSymbol() >= m.symcount) {
					unsupported++;
					continue;
				}
				const auto&    sym    = m.symtab[r.GetSymbol()];
				const uint64_t addend = type == Loader::R_X86_64_64 ? r.r_addend : 0;
				if ((sym.st_info >> 4u) == Loader::STB_LOCAL) {
					value = m.base + sym.st_value + addend;
				} else if (uint64_t addr = Resolve(m, m.strtab + sym.st_name); addr != 0) {
					value = addr + addend;
					resolved++;
				} else if (sym.st_value != 0) {
					value = m.base + sym.st_value + addend;
				} else if ((sym.st_info & 0xfu) == Loader::STT_OBJECT) {
					value = kUnresolvedData; // like KytyPS5's invalid-memory placeholder
					m.relocated[first + i] = false;
				} else {
					value = ImportStub(m, m.strtab + sym.st_name) + addend;
					m.relocated[first + i] = false;
				}
			} else {
				unsupported++;
				continue;
			}
			Check(kyty_cpu_write(where, &value, sizeof(value)) == 0, "relocation target not mapped");
		}
	}

	void RelocateOne(Module& m) {
		if (m.strtab == nullptr) {
			return;
		}
		const uint64_t rela_count = m.rela == nullptr ? 0 : m.rela_size / sizeof(Loader::Elf64_Rela);
		const uint64_t jmp_count  = m.jmprel == nullptr ? 0 : m.jmprel_size / sizeof(Loader::Elf64_Rela);
		m.relocated.resize(rela_count + jmp_count);
		Relocate(m, m.rela, m.rela_size, 0);
		Relocate(m, m.jmprel, m.jmprel_size, rela_count);
	}

	void RelocateAll() {
		Check(kyty_cpu_map(kUnresolvedData, kUnresolvedSize,
		                   KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE) == 0,
		      "failed to map the unresolved-data page");
		for (const auto& m: modules) {
			RelocateOne(*m);
		}
	}
};

std::unique_ptr<Linker> g_linker;
WebHle::Frame           g_frame; // the last frame the program flipped to

// Room for this many trap stubs, so modules loaded at run time can add imports.
constexpr uint32_t kMaxStubs = 0x10000;

// sceKernelLoadStartModule: load, link against everything loaded so far, report the initializer.
uint64_t LoadModuleAtRuntime(const std::string& path, uint64_t* init, uint64_t* handle) {
	if (std::error_code ec; !std::filesystem::exists(path, ec)) {
		static std::set<std::string> reported;
		if (reported.insert(path).second) {
			std::printf("The program loads the module %s, which is not in the game folder.\n", path.c_str());
		}
		return 0x80020002u; // ENOENT
	}
	for (size_t i = 0; i < g_linker->modules.size(); i++) {
		if (g_linker->modules[i]->path == path) {
			*init   = 0;
			*handle = i + 1;
			return 0;
		}
	}
	try {
		Module* m = g_linker->Load(path);
		// Like RuntimeLinker::RelocateProgram: every module's imports that were left on trap stubs
		// are tried again, so the program's calls into the new module reach it.
		for (auto& other: g_linker->modules) {
			g_linker->RelocateOne(*other);
		}
		Check(kFirstImportStub + g_imports.size() <= kMaxStubs, "too many imports");
		*init   = m->init;
		*handle = g_linker->modules.size();
		return 0;
	} catch (const std::exception& e) {
		std::printf("sceKernelLoadStartModule(%s): %s\n", path.c_str(), e.what());
		return 0x80020016u; // EINVAL
	}
}

// --- Module lookups for sceKernelGetModuleInfo*, sceKernelDlsym and crash reports ---

const Module* ModuleAt(uint64_t addr) {
	for (const auto& m: g_linker->modules) {
		if (addr >= m->image_start && addr < m->mapped_end) {
			return m.get();
		}
	}
	return nullptr;
}

bool FindModule(uint64_t addr, uint64_t handle, WebHle::ModuleView* out) {
	const Module* m = nullptr;
	if (handle != 0) {
		m = handle <= g_linker->modules.size() ? g_linker->modules[handle - 1].get() : nullptr;
	} else {
		m = ModuleAt(addr);
	}
	if (m == nullptr) {
		return false;
	}
	out->name = m->path.substr(m->path.find_last_of('/') + 1);
	for (size_t i = 0; i < g_linker->modules.size(); i++) {
		if (g_linker->modules[i].get() == m) {
			out->handle = i + 1;
		}
	}
	out->start             = m->image_start;
	out->end               = m->image_end;
	out->eh_frame_hdr      = m->eh_frame_hdr;
	out->eh_frame_hdr_size = m->eh_frame_hdr_size;
	out->segments          = m->segments;
	out->tls_image         = m->tls_image;
	out->tls_init_size     = m->tls_init_size;
	out->tls_size          = m->tls_size;
	out->tls_align         = m->tls_align;
	return true;
}

uint64_t ModuleCount() {
	return g_linker->modules.size();
}

// SHA-1, for symbol name -> NID (sha1_digest in src/libs/libKernel.cpp).
std::array<uint8_t, 20> Sha1(const uint8_t* data, size_t size) {
	uint32_t h[5] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u, 0xc3d2e1f0u};
	std::vector<uint8_t> msg(data, data + size);
	const uint64_t bits = static_cast<uint64_t>(size) * 8u;
	msg.push_back(0x80u);
	while (msg.size() % 64u != 56u) {
		msg.push_back(0);
	}
	for (int i = 7; i >= 0; i--) {
		msg.push_back(static_cast<uint8_t>(bits >> (i * 8)));
	}
	const auto rotl = [](uint32_t v, int n) { return (v << n) | (v >> (32 - n)); };
	for (size_t off = 0; off < msg.size(); off += 64) {
		uint32_t w[80];
		for (int i = 0; i < 16; i++) {
			const uint8_t* b = &msg[off + i * 4];
			w[i] = (uint32_t {b[0]} << 24u) | (uint32_t {b[1]} << 16u) | (uint32_t {b[2]} << 8u) | b[3];
		}
		for (int i = 16; i < 80; i++) {
			w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
		for (int i = 0; i < 80; i++) {
			uint32_t f = 0, k = 0;
			if (i < 20) {
				f = (b & c) | (~b & d), k = 0x5a827999u;
			} else if (i < 40) {
				f = b ^ c ^ d, k = 0x6ed9eba1u;
			} else if (i < 60) {
				f = (b & c) | (b & d) | (c & d), k = 0x8f1bbcdcu;
			} else {
				f = b ^ c ^ d, k = 0xca62c1d6u;
			}
			const uint32_t t = rotl(a, 5) + f + e + k + w[i];
			e = d, d = c, c = rotl(b, 30), b = a, a = t;
		}
		h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
	}
	std::array<uint8_t, 20> out {};
	for (int i = 0; i < 20; i++) {
		out[i] = static_cast<uint8_t>(h[i / 4] >> (24 - (i % 4) * 8));
	}
	return out;
}

// The NID of a symbol name (kernel_symbol_to_nid in src/libs/libKernel.cpp).
std::string SymbolToNid(const std::string& symbol) {
	static const uint8_t kSalt[16] = {0x51, 0x8d, 0x64, 0xa6, 0x35, 0xde, 0xd8, 0xc1,
	                                  0xe6, 0xb0, 0x39, 0xb1, 0xc3, 0xe5, 0x52, 0x30};
	static const char*   kCodes    = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
	std::vector<uint8_t> input(symbol.begin(), symbol.end());
	input.insert(input.end(), kSalt, kSalt + 16);
	const auto hash   = Sha1(input.data(), input.size());
	uint64_t   digest = 0;
	std::memcpy(&digest, hash.data(), sizeof(digest));
	std::string nid;
	for (int i = 0; i < 10; i++) {
		nid += kCodes[(digest >> (58 - i * 6)) & 0x3fu];
	}
	nid += kCodes[(digest & 0xfu) * 4u];
	return nid;
}

// sceKernelDlsym: a symbol the module exports, by name (KernelDlsym in src/libs/libKernel.cpp).
uint64_t Dlsym(uint64_t handle, const std::string& symbol) {
	if (handle == 0 || handle > g_linker->modules.size()) {
		return 0;
	}
	const Module& m   = *g_linker->modules[handle - 1];
	const auto    nid = SymbolToNid(symbol);
	for (uint64_t i = 0; m.symtab != nullptr && i < m.symcount; i++) {
		const auto& sym  = m.symtab[i];
		const auto  bind = sym.st_info >> 4u;
		std::string sym_nid, lib, mod;
		if (sym.st_value != 0 && (bind == Loader::STB_GLOBAL || bind == Loader::STB_WEAK) &&
		    m.Split(m.strtab + sym.st_name, &sym_nid, &lib, &mod) && sym_nid == nid) {
			return m.base + sym.st_value;
		}
	}
	return 0;
}

// "eboot.bin+0x1234" for an address in a loaded module, else "".
std::string Where(uint64_t addr) {
	const Module* m = g_linker != nullptr ? ModuleAt(addr) : nullptr;
	if (m == nullptr) {
		return "";
	}
	return m->path.substr(m->path.find_last_of('/') + 1) + "+" + Hex(addr - m->base);
}

// What lies at an address, for crash reports: the module and segment holding it, and how its
// page is mapped. "libc.prx+0x19c0e0, in segment 3 (rw- +0x190000..+0x19c0d8), page rw-".
std::string DescribeAddress(uint64_t addr) {
	std::string   out;
	const Module* m = g_linker != nullptr ? ModuleAt(addr) : nullptr;
	if (m != nullptr) {
		out = Where(addr) + ", outside its segments";
		for (size_t i = 0; i < m->segments.size(); i++) {
			const auto& seg = m->segments[i];
			if (addr >= seg.addr && addr < seg.addr + seg.size) {
				out = Where(addr) + ", in segment " + std::to_string(i + 1) + " (" + ProtName(seg.prot) + " +" +
				      Hex(seg.addr - m->base) + "..+" + Hex(seg.addr + seg.size - m->base) + ")";
			}
		}
		out += ", ";
	}
	const int prot = kyty_cpu_query(addr);
	return out + (prot < 0 ? "page not mapped" : "page " + ProtName(prot));
}

// "r-x 0x0-0x14bf20, rw- 0x150000-0x19c0d8": a module's segments, as offsets from its base.
std::string SegmentList(const Module& m) {
	std::string out;
	for (const auto& seg: m.segments) {
		out += (out.empty() ? "" : ", ") + ProtName(seg.prot) + " " + Hex(seg.addr - m.base) + "-" +
		       Hex(seg.addr + seg.size - m.base);
	}
	return out;
}

// The last system calls the guest made, for crash reports.
struct CallRecord {
	uint32_t    import = 0; // index into g_imports
	uint64_t    args[4] {};
	uint64_t    result  = 0;
	bool        handled = false; // the browser build ran it (else it was skipped, returning 0)
	bool        pending = false; // waiting on a file read
	std::string note;            // the path or name it was given (WebHle::NoteCall), if any
};
constexpr size_t        kCallHistory = 24;
std::vector<CallRecord> g_calls; // ring buffer
size_t                  g_calls_next = 0;
uint32_t                g_wait_stub  = 0; // the stub of the call waiting on a file read

// How often each import was called (a call that blocked counts once, when it finishes), and each
// thread's call count and last call, for the report of what the program is doing.
std::vector<uint64_t> g_call_counts;
constexpr size_t kThreadCallHistory = 12;
struct ThreadCalls {
	uint64_t                count = 0;
	CallRecord              last;
	bool                    has_last = false;
	std::vector<CallRecord> recent; // ring buffer of its last kThreadCallHistory calls
	size_t                  recent_next = 0;
};
std::vector<ThreadCalls> g_thread_calls;

// The calls that failed: how often each function returned each error (a PS5 error code, 0x80......,
// or -1), and the last such call, in the order they first happened.
struct CallFailure {
	uint64_t    count = 0;
	uint64_t    caller = 0;
	size_t      thread = 0;
	CallRecord  last;
};
std::vector<CallFailure> g_failures;
constexpr size_t         kMaxFailures = 400;

void RecordFailure(const CallRecord& c, uint64_t caller) {
	const auto low = static_cast<uint32_t>(c.result);
	if ((low >> 24) != 0x80 && low != UINT32_MAX) {
		return;
	}
	const auto high = static_cast<uint32_t>(c.result >> 32);
	if (high != 0 && high != UINT32_MAX) {
		return;
	}
	for (auto& f: g_failures) {
		if (f.last.import == c.import && f.last.result == c.result) {
			f.count++;
			f.caller = caller;
			f.thread = WebHle::CurrentThreadIndex();
			f.last   = c;
			return;
		}
	}
	if (g_failures.size() < kMaxFailures) {
		g_failures.push_back({1, caller, WebHle::CurrentThreadIndex(), c});
	}
}

void RecordCall(uint32_t import, const uint64_t* args, uint64_t result, bool handled, bool pending = false) {
	CallRecord c;
	c.import = import;
	std::memcpy(c.args, args, sizeof(c.args));
	c.result  = result;
	c.handled = handled;
	c.pending = pending;
	c.note    = WebHle::TakeCallNote();
	if (handled && !pending) {
		uint64_t caller = 0;
		kyty_cpu_read(kyty_cpu_get_sp(), &caller, 8);
		RecordFailure(c, caller);
	}
	if (g_calls.size() < kCallHistory) {
		g_calls.push_back(c);
	} else {
		g_calls[g_calls_next] = c;
	}
	g_calls_next = (g_calls_next + 1) % kCallHistory;
	if (import >= g_call_counts.size()) {
		g_call_counts.resize(import + 1);
	}
	g_call_counts[import]++;
	const size_t thread = WebHle::CurrentThreadIndex();
	if (thread >= g_thread_calls.size()) {
		g_thread_calls.resize(thread + 1);
	}
	ThreadCalls& tc = g_thread_calls[thread];
	tc.count++;
	tc.last     = c;
	tc.has_last = true;
	if (tc.recent.size() < kThreadCallHistory) {
		tc.recent.push_back(c);
	} else {
		tc.recent[tc.recent_next] = c;
	}
	tc.recent_next = (tc.recent_next + 1) % kThreadCallHistory;
}

// Calls still to make before the program's entry point: module initializers (libc's DT_INIT),
// then the entry point itself. Each returns to the "next" stub, which starts the following one.
struct StartCall {
	uint64_t addr;
	uint64_t args[3];
};
std::vector<StartCall> g_start_queue;

void PushReturnAndJump(uint64_t addr, const uint64_t args[3], uint64_t ret) {
	const uint64_t sp = kStackTop - 64 - 8 - 0x2000; // below the entry parameters
	Check(kyty_cpu_write(sp, &ret, sizeof(ret)) == 0, "stack write");
	kyty_cpu_set_sp(sp);
	kyty_cpu_set_args(args[0], args[1], args[2]);
	kyty_cpu_set_ip(addr);
}

// Starts the next queued call. Returns false when there is none left.
bool StartNext() {
	if (g_start_queue.empty()) {
		return false;
	}
	const StartCall c = g_start_queue.front();
	g_start_queue.erase(g_start_queue.begin());
	const uint64_t ret = g_start_queue.empty() ? StubAddress(KYTY_WEB_HLE_EXIT) : StubAddress(kNextStub);
	PushReturnAndJump(c.addr, c.args, ret);
	return true;
}

// Thread-local storage for the main program, laid out like FreeBSD's x86-64 variant II (and
// CreateThreadTls in runtimeLinker.cpp): the TLS block sits right below the thread control block,
// fs points at the TCB, and the TCB's first qword points to itself.
constexpr uint64_t kTlsArea = 0x0000000010200000ull;

uint64_t SetupTls(const Module* main) {
	const uint64_t image = main != nullptr ? main->tls_size : 0;
	const uint64_t size  = AlignUp(image + 0x100);
	Check(kyty_cpu_map(kTlsArea, size, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE) == 0,
	      "failed to map TLS");
	const uint64_t tcb = kTlsArea + ((size - 0x100) & ~0xfull);
	const uint64_t block = tcb - image;
	if (main != nullptr && main->tls_init_size != 0) {
		std::vector<uint8_t> init(main->tls_init_size);
		Check(kyty_cpu_read(main->tls_image, init.data(), init.size()) == 0, "TLS image read");
		Check(kyty_cpu_write(block, init.data(), init.size()) == 0, "TLS image write");
	}
	const uint64_t self[2] = {tcb, 0};
	Check(kyty_cpu_write(tcb, self, sizeof(self)) == 0, "TCB write");
	kyty_cpu_set_fs_base(tcb);
	return block;
}

std::string LoadGuestImpl(const std::string& path) {
	Check(kyty_cpu_init() == 0, "failed to create the guest CPU");
	g_imports.clear();
	g_import_handlers.clear();
	g_start_queue.clear();
	g_calls.clear();
	g_calls_next = 0;
	g_call_counts.clear();
	g_thread_calls.clear();
	g_failures.clear();

	g_linker = std::make_unique<Linker>();
	Linker& linker = *g_linker;
	Module* main = linker.Load(path);

	// Like RuntimeLinker::Execute, also load the game's own libc.prx, which serves most of
	// libc's functions; KytyPS5 implements the rest.
	Module*    libc      = nullptr;
	const char libc_path[] = "/app0/sce_module/libc.prx";
	if (std::filesystem::exists(libc_path)) {
		libc = linker.Load(libc_path);
	}
	linker.RelocateAll();

	// Trap stubs: each slot starts with `hlt`, which faults in user mode and is caught by the run
	// loop (see guest_cpu.c). The first KYTY_WEB_HLE_COUNT slots are the web HLE calls, then the
	// internal "next" stub, then one per unresolved import.
	Check(kFirstImportStub + g_imports.size() <= kMaxStubs, "too many imports");
	const uint32_t stub_count = kMaxStubs;
	const uint64_t stubs_size = AlignUp(uint64_t{stub_count} * KYTY_WEB_STUB_STRIDE);
	Check(kyty_cpu_map(KYTY_WEB_STUB_BASE, stubs_size, KYTY_CPU_PROT_READ | KYTY_CPU_PROT_EXEC) == 0,
	      "failed to map HLE stubs");
	std::vector<uint8_t>  stubs(stubs_size, 0xf4);
	std::vector<uint64_t> table(KYTY_WEB_HLE_COUNT);
	for (uint32_t i = 0; i < KYTY_WEB_HLE_COUNT; i++) {
		table[i] = StubAddress(i);
	}
	Check(kyty_cpu_write(KYTY_WEB_STUB_BASE, stubs.data(), stubs.size()) == 0, "stub write");
	kyty_cpu_set_stubs(KYTY_WEB_STUB_BASE, KYTY_WEB_STUB_STRIDE, stub_count);

	// Import table for the bundled test programs.
	Check(kyty_cpu_map(KYTY_WEB_IMPORT_TABLE_ADDR, kPageSize, KYTY_CPU_PROT_READ) == 0,
	      "failed to map the import table");
	Check(kyty_cpu_write(KYTY_WEB_IMPORT_TABLE_ADDR, table.data(), table.size() * 8) == 0,
	      "import table write");

	// Stack. The entry parameters (argc, argv) go at the top, as in RuntimeLinker::Execute.
	Check(kyty_cpu_map(kStackTop - kStackSize, kStackSize,
	                   KYTY_CPU_PROT_READ | KYTY_CPU_PROT_WRITE) == 0,
	      "failed to map the stack");
	const uint64_t params = kStackTop - 0x1000;
	const uint64_t argv0  = params + 0x100;
	const char     name[] = "/app0/eboot.bin";
	const uint64_t entry_params[3] = {1, argv0, 0}; // argc, argv[0], argv[1]
	Check(kyty_cpu_write(params, entry_params, sizeof(entry_params)) == 0, "params write");
	Check(kyty_cpu_write(argv0, name, sizeof(name)) == 0, "argv write");

	WebHle::Context hle;
	hle.tls_block  = SetupTls(main);
	hle.proc_param = main->proc_param;
	hle.exit_stub  = StubAddress(KYTY_WEB_HLE_EXIT);
	hle.thread_exit_stub = StubAddress(kThreadExitStub);
	hle.fiber_exit_stub  = StubAddress(kFiberExitStub);
	hle.tls_image        = main->tls_image;
	hle.tls_init_size    = main->tls_init_size;
	hle.tls_size         = main->tls_size;
	hle.load_module      = &LoadModuleAtRuntime;
	hle.find_module      = &FindModule;
	hle.module_count     = &ModuleCount;
	hle.dlsym            = &Dlsym;
	hle.main_stack       = kStackTop - kStackSize;
	hle.main_stack_size  = kStackSize;
	hle.argc             = entry_params[0];
	hle.argv             = params + 8;
	WebHle::Reset(hle);

	if (libc != nullptr && libc->init != 0) {
		g_start_queue.push_back({libc->init, {0, 0, 0}});
	}
	// Plain programs (the demos) are entered with the System V convention: rsp + 8 aligned to 16,
	// and the return address pointing at the exit stub. PS5 programs also get the parameter
	// block in rdi and an exit handler in rsi; the exit stub serves as that too.
	const uint64_t entry = main->base + main->elf->GetEntry();
	if (g_start_queue.empty()) {
		const uint64_t sp       = kStackTop - 64 - 8 - 0x2000;
		const uint64_t ret_addr = StubAddress(KYTY_WEB_HLE_EXIT);
		Check(kyty_cpu_write(sp, &ret_addr, sizeof(ret_addr)) == 0, "stack write");
		kyty_cpu_set_sp(sp);
		kyty_cpu_set_args(params, StubAddress(KYTY_WEB_HLE_EXIT), 0);
		kyty_cpu_set_ip(entry);
	} else {
		g_start_queue.push_back({entry, {params, StubAddress(KYTY_WEB_HLE_EXIT), 0}});
		StartNext();
	}
	g_total_instructions = 0;
	g_turn_thread        = ~size_t{0};
	g_turn_used          = 0;

	std::string mods = "[";
	for (const auto& m: linker.modules) {
		// Which dynamic tags name its symbol, string and relocation tables: "sce" (DT_OS_*, in the
		// dynlib data), "standard" (DT_*, in the loaded image) or "none".
		const char* tables = m->elf->HasDynValue(Loader::DT_OS_STRTAB) ? "sce"
		                     : m->elf->HasDynValue(Loader::DT_STRTAB)  ? "standard"
		                                                                : "none";
		const uint64_t relocations = (m->rela_size + m->jmprel_size) / sizeof(Loader::Elf64_Rela);
		mods += (mods.size() > 1 ? "," : "") + std::string("{\"path\":\"") + m->path +
		        "\",\"base\":\"" + Hex(m->base) + "\",\"self\":" + (m->elf->IsSelf() ? "true" : "false") +
		        ",\"tls\":" + std::to_string(m->tls_size) + ",\"tables\":\"" + tables +
		        "\",\"relocations\":" + std::to_string(m->rela != nullptr || m->jmprel != nullptr ? relocations : 0) +
		        ",\"symbols\":" + std::to_string(m->symtab != nullptr ? m->symcount : 0) +
		        ",\"segments\":\"" + SegmentList(*m) + "\"}";
	}
	mods += "]";
	return std::string("{\"ok\":true,\"entry\":\"") + Hex(entry) + "\",\"base\":\"" + Hex(main->base) +
	       "\",\"self\":" + (main->elf->IsSelf() ? "true" : "false") +
	       ",\"imports\":" + std::to_string(g_imports.size()) +
	       ",\"resolvedImports\":" + std::to_string(linker.resolved) +
	       ",\"firstImport\":" + std::to_string(kFirstImportStub) +
	       ",\"unsupportedRelocations\":" + std::to_string(linker.unsupported) +
	       ",\"modules\":" + mods + "}";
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
std::string ReadGuestString(double addr);

// KYTY_WEB_HLE_RESOLVE: the stub for `nid` as a libkernel import, added if new; 0 if out of stubs.
uint64_t ResolveForTest(const std::string& nid) {
	for (size_t i = 0; i < g_imports.size(); i++) {
		if (g_imports[i].nid == nid) {
			return StubAddress(kFirstImportStub + i);
		}
	}
	if (kFirstImportStub + g_imports.size() + 1 > kMaxStubs) {
		return 0;
	}
	g_imports.push_back({nid, "libkernel", "libkernel"});
	g_import_handlers.push_back(WebHle::Find(nid));
	return StubAddress(kFirstImportStub + g_imports.size() - 1);
}

int RunGuest(double budget) {
	int idle_blocks = 0; // calls that blocked in a row, without any thread making progress
	for (;;) {
		WebHle::PumpBackground(); // command buffers waiting on what the guest writes
		if (!WebHle::EnsureRunnable()) {
			return KYTY_CPU_BUDGET_USED; // every thread sleeps or waits: try again next frame
		}
		if (const size_t cur = WebHle::CurrentThreadIndex(); cur != g_turn_thread) {
			g_turn_thread = cur;
			g_turn_used   = 0;
		}
		const bool several = WebHle::LiveThreads() > 1;
		if (several && g_turn_used >= kThreadSlice) {
			g_turn_used = 0;
			WebHle::Rotate();
			continue;
		}
		const uint64_t slice    = several ? std::min<uint64_t>(kThreadSlice - g_turn_used, budget) : budget;
		uint64_t       executed = 0;
		kyty_cpu_set_pause_yield(several ? 1 : 0); // a spin-wait ends the turn
		const int      status   = kyty_cpu_run(std::max<uint64_t>(slice, 1), &executed);
		g_total_instructions += executed;
		g_turn_used += executed;
		budget = std::max(0.0, budget - static_cast<double>(executed));
		if (status == KYTY_CPU_BUDGET_USED) {
			if (budget < 1) {
				return status; // the turn goes on in the next call
			}
			idle_blocks = 0;
			g_turn_used = 0;
			WebHle::Rotate();
			continue;
		}
		if (status != KYTY_CPU_HLE_CALL) {
			return status;
		}
		g_turn_used += kCallCost;
		const uint32_t index = kyty_cpu_hle_index();
		if (index == kNextStub && StartNext()) {
			continue;
		}
		if (index == kThreadExitStub) {
			WebHle::ExitCurrentThread(kyty_cpu_get_rax());
			continue;
		}
		if (index == kFiberExitStub) {
			WebHle::FiberEntryReturned();
			continue;
		}
		if (index == KYTY_WEB_HLE_RESOLVE) { // a test program asks for a PS5 function by NID
			kyty_cpu_return(ResolveForTest(ReadGuestString(static_cast<double>(kyty_cpu_arg(0)))));
			continue;
		}
		// Imports the web build implements are served here; the rest go to JavaScript.
		if (index >= kFirstImportStub && index - kFirstImportStub < g_import_handlers.size()) {
			if (auto* handler = g_import_handlers[index - kFirstImportStub]; handler != nullptr) {
				uint64_t args[6];
				for (int i = 0; i < 6; i++) {
					args[i] = kyty_cpu_arg(i);
				}
				uint64_t result = 0;
				WebHle::CountCall();
				const auto action = handler(args, &result);
				WebHle::MarkBlocked(action == WebHle::Action::Block);
				if (action != WebHle::Action::Block) {
					RecordCall(index - kFirstImportStub, args, result, true, action == WebHle::Action::Wait);
				} else {
					WebHle::TakeCallNote(); // recorded when the call finally returns
				}
				switch (action) {
					case WebHle::Action::Wait:
						g_wait_stub = index; // for a whole-file read, the call runs again from here
						return KYTY_CPU_IO_WAIT; // JavaScript reads the data, then calls completeRead
					case WebHle::Action::Block:
						// Rerun the call when this thread gets the CPU again.
						kyty_cpu_set_ip(StubAddress(index));
						WebHle::Rotate();
						if (++idle_blocks > 64) {
							return KYTY_CPU_BUDGET_USED;
						}
						continue;
					case WebHle::Action::Yield:
						kyty_cpu_return(result);
						idle_blocks = 0;
						WebHle::Rotate();
						continue;
					case WebHle::Action::Return:
						kyty_cpu_return(result);
						idle_blocks = 0;
						if (WebHle::TakeFrame(&g_frame)) {
							return KYTY_CPU_PRESENT; // the page shows the frame, then runs on
						}
						continue;
					case WebHle::Action::Jumped: idle_blocks = 0; continue;
				}
			}
		}
		return status;
	}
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
	const uint32_t index = kyty_cpu_hle_index();
	if (index >= kFirstImportStub && index - kFirstImportStub < g_imports.size()) {
		uint64_t args[4];
		for (int i = 0; i < 4; i++) {
			args[i] = kyty_cpu_arg(i);
		}
		RecordCall(index - kFirstImportStub, args, static_cast<uint64_t>(value), false);
	}
	return kyty_cpu_return(static_cast<uint64_t>(value)) == 0;
}

std::string GuestIp() {
	return Hex(kyty_cpu_get_ip());
}

std::string FaultInfo() {
	const uint64_t ip    = kyty_cpu_get_ip();
	const auto     where = Where(ip);
	return "signal " + std::to_string(kyty_cpu_fault_code()) + " at rip " + Hex(ip) +
	       (where.empty() ? "" : " (" + where + ")") + ", fault address " + Hex(kyty_cpu_fault_addr());
}

// Qwords on the stack that point into a module's executable segment: likely return addresses,
// as "[rsp+0x68] 0x80fc3a6b4 libc.prx+0x3a6b4" (long) or "libc.prx+0x3a6b4".
std::vector<std::string> LikelyReturns(uint64_t sp, int max, bool long_form) {
	std::vector<std::string> out;
	for (uint64_t off = 0; off < 0x2000 && static_cast<int>(out.size()) < max; off += 8) {
		uint64_t v = 0;
		if (kyty_cpu_read(sp + off, &v, 8) != 0) {
			break;
		}
		const Module* m = g_linker != nullptr ? ModuleAt(v) : nullptr;
		if (m == nullptr) {
			continue;
		}
		for (const auto& seg: m->segments) {
			if ((seg.prot & KYTY_CPU_PROT_EXEC) != 0 && v >= seg.addr && v < seg.addr + seg.size) {
				out.push_back(long_form ? "[rsp+" + Hex(off) + "] " + Hex(v) + " " + Where(v) : Where(v));
				break;
			}
		}
	}
	return out;
}

// What the program is doing, for the page's log: the functions it calls most, and where each
// thread is, what it waits for and the last function it called.
emscripten::val ActivityReport() {
	auto o = emscripten::val::object();
	std::vector<std::pair<uint64_t, uint32_t>> top;
	for (uint32_t i = 0; i < g_call_counts.size(); i++) {
		if (g_call_counts[i] != 0) {
			top.emplace_back(g_call_counts[i], i);
		}
	}
	std::sort(top.rbegin(), top.rend());
	auto calls = emscripten::val::array();
	for (size_t k = 0; k < top.size() && k < 12; k++) {
		auto e = emscripten::val::array();
		e.call<void>("push", top[k].second);
		e.call<void>("push", static_cast<double>(top[k].first));
		calls.call<void>("push", e);
	}
	o.set("calls", calls);

	auto       threads = emscripten::val::array();
	const auto info    = WebHle::GetThreadInfo();
	for (size_t i = 0; i < info.size(); i++) {
		const auto& t = info[i];
		auto        e = emscripten::val::object();
		e.set("number", static_cast<int>(i + 1));
		e.set("name", t.name);
		e.set("current", t.current);
		static const char* kStates[] = {"running", "waiting", "sleeping", "done"};
		e.set("state", std::string(kStates[t.state & 3]));
		// A thread waiting in a call sits on the call's trap stub, with its caller's address on
		// top of the stack.
		int import = -1;
		if (t.ip >= KYTY_WEB_STUB_BASE && (t.ip - KYTY_WEB_STUB_BASE) % KYTY_WEB_STUB_STRIDE == 0) {
			const uint64_t stub = (t.ip - KYTY_WEB_STUB_BASE) / KYTY_WEB_STUB_STRIDE;
			if (stub >= kFirstImportStub && stub - kFirstImportStub < g_imports.size()) {
				import = static_cast<int>(stub - kFirstImportStub);
			}
		}
		e.set("import", import);
		uint64_t ret = 0;
		kyty_cpu_read(t.sp, &ret, 8);
		const uint64_t at    = import >= 0 ? ret : t.ip;
		const auto     where = Where(at);
		e.set("where", where.empty() ? Hex(at) : where);
		auto args = emscripten::val::array();
		for (uint64_t a: t.args) {
			args.call<void>("push", Hex(a));
		}
		e.set("args", args);
		std::string detail;
		if (t.state == 2) {
			detail = "for " + std::to_string(static_cast<int64_t>(t.sleep_ms)) + " ms more";
		} else if (t.cond != 0) {
			detail = "on condition variable " + Hex(t.cond) + " (mutex " + Hex(t.cond_mutex) + ")";
		} else if (t.wait_key != 0) {
			detail = "on object " + Hex(t.wait_key);
		} else if (t.sync_addr != 0) {
			detail = "on address " + Hex(t.sync_addr);
		}
		e.set("detail", detail);
		auto stack = emscripten::val::array();
		for (const auto& line: LikelyReturns(t.sp + (import >= 0 ? 8 : 0), 4, false)) {
			stack.call<void>("push", line);
		}
		e.set("stack", stack);
		const ThreadCalls* tc = i < g_thread_calls.size() ? &g_thread_calls[i] : nullptr;
		e.set("calls", static_cast<double>(tc != nullptr ? tc->count : 0));
		if (tc != nullptr && tc->has_last) {
			auto last = emscripten::val::object();
			last.set("import", tc->last.import);
			auto last_args = emscripten::val::array();
			for (uint64_t a: tc->last.args) {
				last_args.call<void>("push", Hex(a));
			}
			last.set("args", last_args);
			last.set("result", Hex(tc->last.result));
			last.set("note", tc->last.note);
			e.set("last", last);
		}
		threads.call<void>("push", e);
	}
	o.set("threads", threads);

	// GPU queues held at a wait, with what they wait for and what is there now.
	auto waits = emscripten::val::array();
	for (const auto& w: WebHle::GetGpuWaits()) {
		auto e = emscripten::val::object();
		e.set("queue", w.queue);
		e.set("submissions", w.pending);
		static const char* kKinds[] = {"", "WAIT_REG_MEM", "WAIT_REG_MEM_64", "MEM_SEMAPHORE", "REWIND", "SET_PREDICATION"};
		e.set("kind", std::string(kKinds[w.kind < 6 ? w.kind : 0]));
		e.set("address", Hex(w.addr));
		const auto where = Where(w.addr);
		e.set("where", where);
		uint64_t value = 0;
		kyty_cpu_read(w.addr, &value, w.kind == WebHle::GpuWait::kRegMem32 || w.kind == WebHle::GpuWait::kRewind ? 4 : 8);
		e.set("value", Hex(value));
		static const char* kFuncs[] = {"always", "<", "<=", "==", "!=", ">=", ">", "?"};
		e.set("compare", std::string(kFuncs[w.func & 7]));
		e.set("reference", Hex(w.ref));
		e.set("mask", Hex(w.mask));
		e.set("ms", WebHle::NowMsForReport() - w.since);
		waits.call<void>("push", e);
	}
	o.set("gpuWaits", waits);
	const auto q = WebHle::GetGpuQueueStats();
	o.set("gpuQueued", static_cast<double>(q.queued));
	o.set("gpuWaitsTotal", static_cast<double>(q.waits));
	o.set("gpuWaitsTimedOut", static_cast<double>(q.waits_timed_out));
	auto missing = emscripten::val::array();
	for (const auto& [path, times]: WebHle::MissingPaths()) {
		auto e = emscripten::val::array();
		e.call<void>("push", path);
		e.call<void>("push", static_cast<double>(times));
		missing.call<void>("push", e);
	}
	o.set("missingPaths", missing);
	return o;
}

emscripten::val CallValue(const CallRecord& c);

// Guest memory the GPU changed (WebHle::GetGpuWrites) for the page's log.
emscripten::val GpuWrites() {
	auto arr = emscripten::val::array();
	for (const auto& w: WebHle::GetGpuWrites()) {
		auto e = emscripten::val::object();
		e.set("start", Hex(w.start));
		e.set("end", Hex(w.end));
		e.set("count", static_cast<double>(w.count));
		e.set("by", std::string(w.by));
		arr.call<void>("push", e);
	}
	return arr;
}

// The failed calls (g_failures) for the page's log.
emscripten::val FailedCalls() {
	auto arr = emscripten::val::array();
	for (const auto& f: g_failures) {
		auto e = CallValue(f.last);
		e.set("count", static_cast<double>(f.count));
		const auto where = Where(f.caller);
		e.set("caller", where.empty() ? Hex(f.caller) : where);
		e.set("thread", static_cast<int>(f.thread + 1));
		arr.call<void>("push", e);
	}
	return arr;
}

emscripten::val CallValue(const CallRecord& c) {
	auto e = emscripten::val::object();
	e.set("import", c.import);
	auto args = emscripten::val::array();
	for (uint64_t a: c.args) {
		args.call<void>("push", Hex(a));
	}
	e.set("args", args);
	e.set("result", Hex(c.result));
	e.set("handled", c.handled);
	e.set("pending", c.pending);
	e.set("note", c.note);
	return e;
}

std::string DisasmText(uint64_t addr) {
	char text[256] = {};
	if (kyty_cpu_disasm(addr, text, sizeof(text)) != 0) {
		return "?";
	}
	std::string d = text;
	d.erase(0, d.find_first_not_of(' '));
	return d;
}

// The call that returns to `ret`, with up to `before` instructions leading to it, disassembled
// and preceded by where the first of them is: "guest.elf+0x7edff80: mov 0x30(%rbx),%rdi;
// call 0x807edffc0". Empty if no call ends at `ret` (a stray code address on the stack).
std::string CallSiteText(uint64_t ret, size_t before) {
	uint64_t call = 0;
	for (uint64_t len: {5, 2, 3, 6, 7, 4}) {
		int is_call = 0;
		if (ret > len && kyty_cpu_insn_length(ret - len, &is_call) == len && is_call != 0) {
			call = ret - len;
			break;
		}
	}
	if (call < 64) {
		return "";
	}
	// The instructions before it: decoding from a little earlier falls in step with them.
	std::vector<uint64_t> chain;
	for (uint64_t start = call - 40; start < call && chain.empty(); start++) {
		std::vector<uint64_t> at;
		uint64_t              p = start;
		while (p < call) {
			const uint32_t n = kyty_cpu_insn_length(p, nullptr);
			if (n == 0) {
				break;
			}
			at.push_back(p);
			p += n;
		}
		if (p == call) {
			chain = at;
		}
	}
	const size_t from = chain.size() > before ? chain.size() - before : 0;
	std::string  text;
	for (size_t i = from; i < chain.size(); i++) {
		text += DisasmText(chain[i]) + "; ";
	}
	text += DisasmText(call);
	const uint64_t first = from < chain.size() ? chain[from] : call;
	const auto     where = Where(first);
	return (where.empty() ? Hex(first) : where) + ": " + text;
}

// --- The code and data around a crash ---

// The instruction at `p`, with where it jumps or the global it uses: "je +0x831d020" (from the
// base of the module it is in), "mov 0x50(%rip),%rdi {+0xd354d20 = 0x0}".
std::string CodeText(uint64_t p, const Module* m) {
	const auto place = [m](uint64_t a) {
		return m != nullptr && ModuleAt(a) == m ? "+" + Hex(a - m->base) : Where(a).empty() ? Hex(a) : Where(a);
	};
	std::string text = DisasmText(p);
	uint64_t    to   = 0;
	const int   kind = kyty_cpu_insn_reference(p, &to);
	if (kind == 1) {
		text = text.substr(0, text.find(' ')) + " " + place(to);
	} else if (kind == 2) {
		uint64_t   v       = 0;
		const bool is_code = m != nullptr && std::any_of(m->segments.begin(), m->segments.end(), [&](const auto& seg) {
			return (seg.prot & KYTY_CPU_PROT_EXEC) != 0 && to >= seg.addr && to < seg.addr + seg.size;
		});
		text += " {" + place(to) + (!is_code && kyty_cpu_read(to, &v, 8) == 0 ? " = " + Hex(v) : "") + "}";
	}
	return text;
}

// The start of the function `ip` is in: the nearest target of the direct calls that `returns`
// (return addresses) follow, or a "push %rbp; mov %rsp,%rbp" at a multiple of 16. 0 if not found.
uint64_t FunctionStart(uint64_t ip, const std::vector<uint64_t>& returns) {
	constexpr uint64_t kReach = 0x4000;
	uint64_t           best   = 0;
	for (const uint64_t ret: returns) {
		uint64_t to = 0;
		if (ret > 5 && kyty_cpu_insn_length(ret - 5, nullptr) == 5 && kyty_cpu_insn_reference(ret - 5, &to) == 1 && to <= ip &&
		    ip - to < kReach) {
			best = std::max(best, to);
		}
	}
	for (uint64_t p = ip & ~15ull; p > best && ip - p < kReach; p -= 16) {
		uint8_t b[4] = {};
		if (kyty_cpu_read(p, b, 4) != 0) {
			break;
		}
		if (b[0] == 0x55 && b[1] == 0x48 && b[2] == 0x89 && b[3] == 0xe5) {
			return p;
		}
	}
	return best;
}

// The code around `ip`, some instructions to a line, each line after its first one's address:
// from the function's start (at most `before` instructions back, leaving the middle out), to
// `after` instructions past ip, whose own is marked ">>".
std::vector<std::string> CodeAround(uint64_t ip, uint64_t start, size_t before, size_t after) {
	std::vector<uint64_t> at;
	const auto            decode = [&](uint64_t from) {
		at.clear();
		uint64_t p = from;
		while (p < ip) {
			const uint32_t n = kyty_cpu_insn_length(p, nullptr);
			if (n == 0) {
				return false;
			}
			at.push_back(p);
			p += n;
		}
		return p == ip;
	};
	bool whole = start != 0 && start <= ip && decode(start);
	if (!whole) {
		// Decoding from a little earlier falls in step with the instructions before ip.
		for (uint64_t from = ip - std::min<uint64_t>(ip, 4 * before); from <= ip && !decode(from); from++) {
		}
	}
	const size_t head = whole && at.size() > before ? before / 4 : 0;
	const size_t skip = at.size() > before ? at.size() - before + head : 0;
	if (skip > head) {
		at.erase(at.begin() + static_cast<ptrdiff_t>(head), at.begin() + static_cast<ptrdiff_t>(skip));
	}
	uint64_t p = ip;
	for (size_t i = 0; i <= after; i++) {
		// Up to where the next function starts, or the zeros after the last one.
		uint8_t b[4] = {};
		kyty_cpu_read(p, b, 4);
		const uint32_t n = kyty_cpu_insn_length(p, nullptr);
		if (n == 0 || (b[0] == 0 && b[1] == 0) || (i != 0 && p % 16 == 0 && b[0] == 0x55 && b[1] == 0x48 && b[2] == 0x89 && b[3] == 0xe5)) {
			break;
		}
		at.push_back(p);
		p += n;
	}
	const Module*      m = g_linker != nullptr ? ModuleAt(ip) : nullptr;
	std::set<uint64_t> targets;
	for (const uint64_t a: at) {
		uint64_t to = 0;
		if (kyty_cpu_insn_reference(a, &to) == 1) {
			targets.insert(to);
		}
	}
	std::vector<std::string> lines;
	size_t                   on_line = 0;
	uint64_t                 next    = 0;
	for (const uint64_t a: at) {
		if (next != 0 && a != next) {
			lines.push_back("...");
			on_line = 0;
		}
		next = a + kyty_cpu_insn_length(a, nullptr);
		if (on_line == 0 || on_line >= 6 || a == ip || targets.contains(a)) {
			lines.push_back((a == ip ? ">> " : "") + (m != nullptr ? "+" + Hex(a - m->base) : Hex(a)) + ": ");
			on_line = 0;
		} else {
			lines.back() += "; ";
		}
		lines.back() += CodeText(a, m);
		on_line = a == ip ? 6 : on_line + 1;
	}
	return lines;
}

// A qword in a crash report: 0, the module address it holds, or a number, and the text it points
// to or holds.
std::string ValueText(uint64_t v) {
	if (v == 0) {
		return "0";
	}
	const auto  where = Where(v);
	std::string out   = where.empty() ? Hex(v) : where;
	char        text[41] = {};
	size_t      n        = 0;
	const auto  printable = [](char c) { return c >= ' ' && c <= '~'; };
	while (v >= 0x10000 && n < sizeof(text) - 1 && kyty_cpu_read(v + n, &text[n], 1) == 0 && printable(text[n])) {
		n++;
	}
	if (n >= 4 && (n == sizeof(text) - 1 || text[n] == 0)) {
		return out + " \"" + std::string(text, n) + "\"";
	}
	std::memcpy(text, &v, 8);
	n = static_cast<size_t>(std::find_if_not(text, text + 8, printable) - text);
	const bool ends = std::all_of(text + n, text + 8, [](char c) { return c == 0; });
	return n >= 4 && ends ? out + " '" + std::string(text, n) + "'" : out;
}

// Memory from `start` to `end` as lines of four qwords, each after its address and the names of
// the registers that point into it. Runs of lines that are all zeros become one.
void MemoryLines(uint64_t start, uint64_t end, const std::vector<std::pair<uint64_t, std::string>>& names,
                 std::vector<std::string>* out) {
	uint64_t zeros = 0;
	for (uint64_t row = start; row < end; row += 32) {
		uint64_t q[4] = {};
		size_t   got  = 0;
		while (got < 4 && kyty_cpu_read(row + got * 8, &q[got], 8) == 0) {
			got++;
		}
		std::string label;
		for (const auto& [address, name]: names) {
			if (address >= row && address < row + 32) {
				label += (label.empty() ? " (" : ", ") + name + (address != row ? " +" + Hex(address - row) : "");
			}
		}
		if (got == 0) {
			break;
		}
		const bool zero = std::all_of(q, q + got, [](uint64_t v) { return v == 0; });
		if (zero && label.empty()) {
			zeros += got * 8;
			continue;
		}
		if (zeros != 0) {
			out->push_back("... " + Hex(zeros) + " bytes of zeros");
			zeros = 0;
		}
		std::string line = Hex(row) + (label.empty() ? "" : label + ")") + ":";
		for (size_t i = 0; i < got; i++) {
			line += " " + ValueText(q[i]) + (i + 1 < got ? "," : "");
		}
		out->push_back(line);
	}
	if (zeros != 0) {
		out->push_back("... " + Hex(zeros) + " bytes of zeros");
	}
}

struct Frame {
	uint64_t                                         ip    = 0; // where it is; a return address in callers
	uint64_t                                         start = 0; // its function's start, or 0
	std::vector<std::pair<uint64_t, std::string>>    registers; // values it had, as far as known
};

// The crashed function and the ones that called it, by frame pointers (rbp), which PS5 programs
// keep. A function's prologue tells where it saved its caller's registers.
std::vector<Frame> Frames(const uint64_t* st, size_t max) {
	static const char*    kNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
	                                    "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
	const uint64_t        sp         = st[4];
	std::vector<uint64_t> returns;
	const auto            after_call = [](uint64_t ret) {
		for (uint64_t len: {5, 2, 3, 6, 7, 4}) {
			int is_call = 0;
			if (ret > len && kyty_cpu_insn_length(ret - len, &is_call) == len && is_call != 0) {
				return true;
			}
		}
		return false;
	};
	for (uint64_t off = 0; off < 0x2000; off += 8) {
		uint64_t v = 0;
		if (kyty_cpu_read(sp + off, &v, 8) != 0) {
			break;
		}
		if (g_linker != nullptr && ModuleAt(v) != nullptr && after_call(v)) {
			returns.push_back(v);
		}
	}
	std::vector<Frame> frames(1);
	frames[0].ip    = st[16];
	frames[0].start = FunctionStart(st[16], returns);
	std::map<int, uint64_t> regs; // callee-saved registers, as the frame has them
	for (int r: {3, 5, 12, 13, 14, 15}) {
		regs[r] = st[r];
	}
	for (int r = 0; r < 16; r++) {
		if (r != 4) {
			frames[0].registers.emplace_back(st[r], kNames[r]);
		}
	}
	while (frames.size() < max) {
		const uint64_t start = frames.back().start;
		uint8_t        b[32] = {};
		uint64_t       ret   = 0;
		const bool     code  = start != 0 && kyty_cpu_read(start, b, sizeof(b)) == 0;
		std::map<int, uint64_t> caller = regs;
		if (code && b[0] != 0x55 && frames.size() == 1) {
			// A leaf function without a frame of its own: its return address is on top of the stack.
			if (kyty_cpu_read(sp, &ret, 8) != 0 || ModuleAt(ret) == nullptr || !after_call(ret)) {
				break;
			}
		} else {
			const uint64_t rbp = regs[5];
			uint64_t       up  = 0;
			if (rbp < sp || rbp - sp > 0x800000 || kyty_cpu_read(rbp, &up, 8) != 0 || kyty_cpu_read(rbp + 8, &ret, 8) != 0 ||
			    ModuleAt(ret) == nullptr || !after_call(ret)) {
				break;
			}
			caller[5] = up;
			if (code) {
				// push %rbp; mov %rsp,%rbp; push %r15; push %r14; ...
				uint64_t slot = rbp;
				size_t   i    = b[0] == 0x55 && b[1] == 0x48 && b[2] == 0x89 && b[3] == 0xe5 ? 4 : sizeof(b);
				while (i + 1 < sizeof(b)) {
					const int rex = b[i] == 0x41 ? 8 : 0;
					const int op  = b[i + (rex != 0 ? 1 : 0)];
					if (op < 0x50 || op > 0x57) {
						break;
					}
					slot -= 8;
					uint64_t v = 0;
					if (kyty_cpu_read(slot, &v, 8) == 0) {
						caller[rex + op - 0x50] = v;
					}
					i += rex != 0 ? 2 : 1;
				}
			}
		}
		regs = caller;
		Frame f;
		f.ip    = ret;
		f.start = FunctionStart(ret, returns);
		for (int r: {3, 12, 13, 14, 15}) {
			f.registers.emplace_back(regs[r], std::string(kNames[r]) + " " + std::to_string(frames.size()) + " up");
		}
		frames.push_back(std::move(f));
	}
	return frames;
}

// The code of the crashed function and its callers, and the memory their registers point to.
void DescribeFrames(const uint64_t* st, emscripten::val* o) {
	const auto frames = Frames(st, 5);
	auto       code   = emscripten::val::array();
	for (size_t i = 0; i < frames.size(); i++) {
		const auto& f = frames[i];
		auto        e = emscripten::val::object();
		e.set("where", Where(f.ip));
		e.set("start", f.start != 0 ? Where(f.start) : std::string());
		auto lines = emscripten::val::array();
		for (const auto& line: CodeAround(f.ip, f.start, i == 0 ? 160 : 48, i == 0 ? 24 : 6)) {
			lines.call<void>("push", line);
		}
		e.set("lines", lines);
		code.call<void>("push", e);
	}
	o->set("code", code);

	// The objects: what the registers point to in data, the crashed function's first. Ranges that
	// meet become one. The stack is shown apart.
	const uint64_t                                                                           sp = st[4], bp = st[5];
	std::vector<std::pair<uint64_t, std::string>>                                            names;
	std::vector<std::pair<uint64_t, uint64_t>>                                               ranges;
	for (size_t i = 0; i < frames.size() && i < 3; i++) {
		for (const auto& [v, name]: frames[i].registers) {
			if (v < 0x10000 || kyty_cpu_query(v) < 0 || (kyty_cpu_query(v) & KYTY_CPU_PROT_EXEC) != 0 ||
			    (v + 0x1000 >= sp && v < sp + 0x100000)) {
				continue;
			}
			const bool known = std::any_of(names.begin(), names.end(), [&](const auto& n) { return n.first == v; });
			if (!known) {
				ranges.emplace_back(v & ~31ull, (v & ~31ull) + (i == 0 ? 0x100 : 0x140));
			}
			names.emplace_back(v, name);
		}
	}
	std::sort(ranges.begin(), ranges.end());
	for (const auto& w: WebHle::GetGpuWrites()) {
		for (const auto& [from, to]: ranges) {
			if (w.start < to && w.end > from) {
				names.emplace_back(std::max(w.start, from), "written by the GPU, " + std::string(w.by) + " " + Hex(w.start) + " to " +
				                                                Hex(w.end) + ", " + std::to_string(w.count) + " times");
				break;
			}
		}
	}
	std::vector<std::string> lines;
	for (size_t i = 0; i < ranges.size() && lines.size() < 120;) {
		uint64_t end = ranges[i].second;
		size_t   k   = i + 1;
		while (k < ranges.size() && ranges[k].first <= end) {
			end = std::max(end, ranges[k++].second);
		}
		MemoryLines(ranges[i].first, end, names, &lines);
		i = k;
	}
	auto objects = emscripten::val::array();
	for (const auto& line: lines) {
		objects.call<void>("push", line);
	}
	o->set("objects", objects);
	lines.clear();
	MemoryLines(sp, bp > sp && bp - sp < 0x200 ? bp + 16 : sp + 0x100, {{sp, "rsp"}, {bp, "rbp"}}, &lines);
	auto locals = emscripten::val::array();
	for (const auto& line: lines) {
		locals.call<void>("push", line);
	}
	o->set("locals", locals);
}

// What the page shows after a crash: where it happened, the instruction, the registers, likely
// return addresses on the stack, the calls that led there, their code and the memory they work
// on, and the last system calls (as import indices for the page to name).
emscripten::val CrashReport() {
	auto           o  = emscripten::val::object();
	const uint64_t ip = kyty_cpu_get_ip();
	const int      sig = kyty_cpu_fault_code();
	o.set("signal", sig);
	o.set("signalName", std::string(sig == 4 ? "illegal instruction" : sig == 11 ? "bad memory access"
	                                : sig == 8  ? "arithmetic error"     : sig == 5  ? "breakpoint"
	                                : sig == 7  ? "bus error"            : "signal"));
	o.set("rip", Hex(ip));
	o.set("where", Where(ip));
	o.set("faultAddress", Hex(kyty_cpu_fault_addr()));
	o.set("faultWhere", DescribeAddress(kyty_cpu_fault_addr()));
	o.set("thread", WebHle::CurrentThreadName());
	// A bad access to memory the program has mapped, where Blink has no page, means Blink
	// couldn't get memory to back it: the browser ran out.
	const uint64_t fault = kyty_cpu_fault_addr();
	o.set("outOfMemory", sig == 11 && fault != ip && kyty_cpu_query(fault) < 0 && WebHle::HasMappedMemory(fault));
	// `int 0x41` is how PS5 programs abort on a fatal error of their own.
	uint8_t op[2] = {};
	o.set("gameAbort", kyty_cpu_read(ip, op, 2) == 0 && op[0] == 0xcd && op[1] == 0x41);

	uint8_t     bytes[16];
	std::string hex;
	size_t      got = 0;
	for (; got < sizeof(bytes) && kyty_cpu_read(ip + got, &bytes[got], 1) == 0; got++) {
		char b[4];
		std::snprintf(b, sizeof(b), "%s%02x", got != 0 ? " " : "", bytes[got]);
		hex += b;
	}
	o.set("bytes", hex);
	char dis[256] = {};
	if (got != 0 && kyty_cpu_disasm(ip, dis, sizeof(dis)) == 0) {
		std::string d = dis;
		d.erase(0, d.find_first_not_of(' '));
		o.set("disasm", d);
	}

	uint64_t st[82];
	kyty_cpu_get_state(st);
	static const char* kNames[18] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8",
	                                 "r9",  "r10", "r11", "r12", "r13", "r14", "r15", "rip", "rflags"};
	auto regs = emscripten::val::array();
	for (int i = 0; i < 18; i++) {
		regs.call<void>("push", std::string(kNames[i]) + "=" + Hex(st[i]));
	}
	o.set("registers", regs);
	auto xmm = emscripten::val::array();
	for (int i = 0; i < 4; i++) {
		char b[64];
		std::snprintf(b, sizeof(b), "xmm%d=%016" PRIx64 "%016" PRIx64, i, st[18 + i * 2 + 1], st[18 + i * 2]);
		xmm.call<void>("push", std::string(b));
	}
	o.set("xmm", xmm);

	auto stack = emscripten::val::array();
	for (const auto& line: LikelyReturns(kyty_cpu_get_sp(), 12, true)) {
		stack.call<void>("push", line);
	}
	o.set("stack", stack);

	// Return addresses with a call before them, innermost first: how the program got here.
	auto           sites = emscripten::val::array();
	const uint64_t sp    = kyty_cpu_get_sp();
	int            found = 0;
	for (uint64_t off = 0; off < 0x2000 && found < 6; off += 8) {
		uint64_t v = 0;
		if (kyty_cpu_read(sp + off, &v, 8) != 0) {
			break;
		}
		if (g_linker == nullptr || ModuleAt(v) == nullptr) {
			continue;
		}
		const std::string text = CallSiteText(v, 3);
		if (!text.empty()) {
			sites.call<void>("push", "[rsp+" + Hex(off) + "] " + text);
			found++;
		}
	}
	o.set("callSites", sites);
	DescribeFrames(st, &o);

	auto calls = emscripten::val::array();
	for (size_t k = 0; k < g_calls.size(); k++) {
		calls.call<void>("push", CallValue(g_calls[(g_calls_next + k) % g_calls.size()])); // oldest first
	}
	o.set("calls", calls);
	// The crashed thread's own last calls, oldest first.
	auto           own    = emscripten::val::array();
	const size_t   thread = WebHle::CurrentThreadIndex();
	if (thread < g_thread_calls.size()) {
		const ThreadCalls& tc = g_thread_calls[thread];
		for (size_t k = 0; k < tc.recent.size(); k++) {
			own.call<void>("push", CallValue(tc.recent[(tc.recent_next + k) % tc.recent.size()]));
		}
	}
	o.set("threadCalls", own);
	return o;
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
		arr.call<void>("push", g_import_handlers[i] != nullptr);
	}
	return arr;
}

void AddLazyFile(const std::string& path, double size) {
	WebHle::AddLazyFile(path, static_cast<uint64_t>(size));
}

// [path, offset, length, whole] of the file read the guest is waiting on, or null. `whole` is
// true when the whole file is read for a module load.
emscripten::val PendingRead() {
	std::string path;
	uint64_t    offset = 0, length = 0;
	bool        whole  = false;
	if (!WebHle::PendingRead(&path, &offset, &length, &whole)) {
		return emscripten::val::null();
	}
	auto arr = emscripten::val::array();
	arr.call<void>("push", path);
	arr.call<void>("push", static_cast<double>(offset));
	arr.call<void>("push", static_cast<double>(length));
	arr.call<void>("push", whole);
	return arr;
}

// A buffer in the module's memory for JavaScript to put read data in, then completeRead(n).
std::vector<uint8_t> g_io_buffer;
emscripten::val IoBuffer(double size) {
	g_io_buffer.resize(static_cast<size_t>(size));
	return emscripten::val(emscripten::typed_memory_view(g_io_buffer.size(), g_io_buffer.data()));
}

bool CompleteRead(double size) {
	const auto n     = std::min<uint64_t>(static_cast<uint64_t>(size), g_io_buffer.size());
	bool       rerun = false;
	const bool ok    = WebHle::CompleteRead(g_io_buffer.data(), n, &rerun);
	std::vector<uint8_t>().swap(g_io_buffer);
	if (rerun) {
		kyty_cpu_set_ip(StubAddress(g_wait_stub)); // the file is in place now: make the call again
	}
	return ok;
}

// [id, path, offset, length] of a read that doesn't hold up a guest call (an Ampr command
// buffer's) for JavaScript to start, or null. Each one is handed out once.
emscripten::val TakeBackgroundRead() {
	uint32_t    id = 0;
	std::string path;
	uint64_t    offset = 0, length = 0;
	if (!WebHle::TakeBackgroundRead(&id, &path, &offset, &length)) {
		return emscripten::val::null();
	}
	auto arr = emscripten::val::array();
	arr.call<void>("push", static_cast<double>(id));
	arr.call<void>("push", path);
	arr.call<void>("push", static_cast<double>(offset));
	arr.call<void>("push", static_cast<double>(length));
	return arr;
}

// The data of background read `id`, put in ioBuffer first; a negative size says it failed.
bool CompleteBackgroundRead(double id, double size) {
	const bool ok = size >= 0;
	const auto n  = ok ? std::min<uint64_t>(static_cast<uint64_t>(size), g_io_buffer.size()) : 0;
	const bool known = WebHle::CompleteBackgroundRead(static_cast<uint32_t>(id), g_io_buffer.data(), n, ok);
	std::vector<uint8_t>().swap(g_io_buffer);
	return known;
}

// "running/blocked/sleeping/finished" guest thread counts.
std::string ThreadStats() {
	const auto st = WebHle::GetThreadStats();
	return std::to_string(st.running) + "/" + std::to_string(st.blocked) + "/" +
	       std::to_string(st.sleeping) + "/" + std::to_string(st.finished);
}

std::vector<uint8_t> g_frame_rgba;

// The frame from the last PRESENT status, converted to RGBA: [width, height, Uint8Array] or null.
emscripten::val GetFrame() {
	const auto& f = g_frame;
	if (f.addr == 0 || f.width == 0 || f.height == 0 || f.width > 8192 || f.height > 8192) {
		return emscripten::val::null();
	}
	const uint32_t pitch = f.pitch != 0 ? f.pitch : f.width;
	std::vector<uint8_t> row(static_cast<size_t>(pitch) * 4);
	g_frame_rgba.resize(static_cast<size_t>(f.width) * f.height * 4);
	// 0x80002200 is A8B8G8R8 (RGBA in memory); the other 8-bit formats are A8R8G8B8 (BGRA).
	const bool rgba = f.format == 0x80002200ull;
	for (uint32_t y = 0; y < f.height; y++) {
		kyty_cpu_read(f.addr + static_cast<uint64_t>(y) * pitch * 4, row.data(), row.size());
		uint8_t* out = g_frame_rgba.data() + static_cast<size_t>(y) * f.width * 4;
		for (uint32_t x = 0; x < f.width; x++) {
			const uint8_t* p = row.data() + x * 4;
			out[x * 4 + 0]   = rgba ? p[0] : p[2];
			out[x * 4 + 1]   = p[1];
			out[x * 4 + 2]   = rgba ? p[2] : p[0];
			out[x * 4 + 3]   = 255;
		}
	}
	auto arr = emscripten::val::array();
	arr.call<void>("push", f.width);
	arr.call<void>("push", f.height);
	arr.call<void>("push", emscripten::val(emscripten::typed_memory_view(g_frame_rgba.size(), g_frame_rgba.data())));
	arr.call<void>("push", f.tiling);
	return arr;
}

// Guest address of the buffer the last flip showed (0 before the first flip).
double FrameAddress() {
	return static_cast<double>(g_frame.addr);
}

// A flip that came in while the guest was not running: one held until the browser GPU finished
// the draws before it (setGpuFenceDeferral) and released by completeDrawBatch after the program
// exited. runGuest reports the others itself (status PRESENT).
bool TakePendingFrame() {
	return WebHle::TakeFrame(&g_frame);
}

void SetPad(int buttons, int lx, int ly, int rx, int ry, int l2, int r2) {
	WebHle::PadState p;
	p.buttons = static_cast<uint32_t>(buttons);
	p.lx = static_cast<uint8_t>(lx), p.ly = static_cast<uint8_t>(ly);
	p.rx = static_cast<uint8_t>(rx), p.ry = static_cast<uint8_t>(ry);
	p.l2 = static_cast<uint8_t>(l2), p.r2 = static_cast<uint8_t>(r2);
	WebHle::SetPad(p);
}

// GPU command stats: "submits/packets/draws/dispatches/labels".
std::string GpuStats() {
	const auto g = WebHle::GetGpuStats();
	return std::to_string(g.submits) + "/" + std::to_string(g.packets) + "/" + std::to_string(g.draws) +
	       "/" + std::to_string(g.dispatches) + "/" + std::to_string(g.labels);
}

// Sound output since the last call: [{port, rate, samples: Float32Array (stereo, interleaved)}].
emscripten::val TakeAudio() {
	std::vector<WebHle::AudioChunk> chunks;
	WebHle::TakeAudio(&chunks);
	auto arr = emscripten::val::array();
	for (const auto& c: chunks) {
		auto o = emscripten::val::object();
		o.set("port", c.port);
		o.set("rate", c.rate);
		o.set("samples", emscripten::val(emscripten::typed_memory_view(c.samples.size(), c.samples.data()))
		                     .call<emscripten::val>("slice"));
		arr.call<void>("push", o);
	}
	return arr;
}

// "outputs/frames/open ports".
std::string AudioStats() {
	const auto a = WebHle::GetAudioStats();
	return std::to_string(a.outputs) + "/" + std::to_string(a.frames) + "/" + std::to_string(a.ports);
}

double HleCalls() {
	return static_cast<double>(WebHle::CallCount());
}

int ImportCount() {
	return static_cast<int>(g_imports.size());
}

// Copies a Uint8Array into guest memory (GPU results written back). True if all of it landed.
bool WriteGuest(double addr, const emscripten::val& bytes_js) {
	const auto bytes = emscripten::convertJSArrayToNumberVector<uint8_t>(bytes_js);
	return kyty_cpu_write(static_cast<uint64_t>(addr), bytes.data(), bytes.size()) == 0;
}

// Writes the bytes of a Uint8Array that differ from another one of its length: what shaders changed
// in a buffer, given its contents and those they started from. True if all of it landed.
bool WriteGuestChanges(double addr, const emscripten::val& bytes_js, const emscripten::val& base_js) {
	const auto bytes = emscripten::convertJSArrayToNumberVector<uint8_t>(bytes_js);
	const auto base  = emscripten::convertJSArrayToNumberVector<uint8_t>(base_js);
	const auto size  = std::min(bytes.size(), base.size());
	const auto start = static_cast<uint64_t>(addr);
	bool       ok    = true;
	size_t     at    = 0;
	size_t     first = 0, last = 0; // changes near each other, for crash reports
	while (at < size) {
		if (at + 64 <= size && std::memcmp(&bytes[at], &base[at], 64) == 0) {
			at += 64;
			continue;
		}
		if (bytes[at] == base[at]) {
			at++;
			continue;
		}
		size_t end = at + 1;
		while (end < size && bytes[end] != base[end]) end++;
		ok = kyty_cpu_write(start + at, &bytes[at], end - at) == 0 && ok;
		if (last != 0 && at - last >= 4096) {
			WebHle::NoteGpuWrite(start + first, last - first, "shaders");
			last = 0;
		}
		first = last == 0 ? at : first;
		last  = end;
		at    = end;
	}
	if (last != 0) {
		WebHle::NoteGpuWrite(start + first, last - first, "shaders");
	}
	return ok;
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

// Why regions returned to the run loop (counted only for code translated after
// setJitExitStats(true)): {direct, budget, ret, jmpInd, callInd, stop, interp, pause}.
emscripten::val JitExitStats() {
	static const char* const kNames[] = {"direct", "budget", "ret", "jmpInd", "callInd", "stop", "interp", "pause"};
	const uint64_t*          s        = kyty_jit_exit_stats();
	emscripten::val          o        = emscripten::val::object();
	for (int i = 0; i < 8; i++) {
		o.set(kNames[i], static_cast<double>(s[i]));
	}
	return o;
}

void SetJitExitStats(bool on) {
	kyty_jit_set_exit_stats(on ? 1 : 0);
}

void SetJitInlineCalls(bool on) {
	kyty_jit_set_inline_calls(on ? 1 : 0);
}

void SetJitIndirectDispatch(bool on) {
	kyty_jit_set_indirect_dispatch(on ? 1 : 0);
}

// How much of the guest's code ran translated, and the instructions the translator left to the
// interpreter that ran most often: {translated, interpreted, top: [{ip, where, count, text}]}.
emscripten::val JitProfile(int max) {
	uint64_t translated = 0, interpreted = 0;
	kyty_cpu_jit_counts(&translated, &interpreted);
	const auto             n = static_cast<uint32_t>(std::clamp(max, 0, 200));
	std::vector<uint64_t>  ips(n);
	std::vector<uint32_t>  counts(n);
	const uint32_t         found = kyty_cpu_jit_profile(ips.data(), counts.data(), n);
	auto                   top   = emscripten::val::array();
	for (uint32_t i = 0; i < found; i++) {
		char text[128] = {};
		if (kyty_cpu_disasm(ips[i], text, sizeof(text)) != 0) {
			snprintf(text, sizeof(text), "?");
		}
		if (strncmp(text, "wut", 3) == 0 || strcmp(text, "?") == 0) {
			// Blink's disassembler doesn't know the instructions kyty_ops.c adds (F16C, SHA,
			// AES in VEX form...): give the bytes instead, enough to identify it.
			uint8_t bytes[8] = {};
			if (kyty_cpu_read(ips[i], bytes, sizeof(bytes)) == 0) {
				snprintf(text, sizeof(text), "bytes %02x %02x %02x %02x %02x %02x %02x %02x", bytes[0], bytes[1], bytes[2], bytes[3],
				         bytes[4], bytes[5], bytes[6], bytes[7]);
			}
		}
		auto o = emscripten::val::object();
		o.set("ip", Hex(ips[i]));
		o.set("where", Where(ips[i]));
		o.set("count", counts[i]);
		o.set("text", std::string(text));
		top.call<void>("push", o);
	}
	auto out = emscripten::val::object();
	out.set("translated", static_cast<double>(translated));
	out.set("interpreted", static_cast<double>(interpreted));
	out.set("top", top);
	return out;
}

// rax..r15, rip, flags, xmm0..15 as low/high halves, then the upper halves of ymm0..15 the same
// way, as hex strings (for comparing the translator with the interpreter).
emscripten::val GuestState() {
	uint64_t s[82];
	kyty_cpu_get_state(s);
	auto arr = emscripten::val::array();
	for (int i = 0; i < 82; i++) {
		arr.call<void>("push", Hex(s[i]));
	}
	return arr;
}

// --- Draws ---
// The page gets records as objects whose properties read a copy of the records' memory when they
// are asked for: a frame can have thousands of draws of a few hundred numbers each, of which it
// needs some.

// name:offset in DWORDs:type:count, for each property: u, i and f are 32-bit numbers (typed arrays
// when there is more than one), a is a 64-bit address, as a number.
template <typename T>
std::string RecordProperty(const char* name, size_t offset, size_t size) {
	using Element    = std::remove_all_extents_t<T>;
	const char  type = std::is_same_v<Element, uint64_t> ? 'a' : std::is_same_v<Element, float> ? 'f' : std::is_same_v<Element, int32_t> ? 'i' : 'u';
	static_assert(sizeof(Element) == 8 || sizeof(Element) == 4);
	return std::string(name) + ":" + std::to_string(offset / 4) + ":" + type + ":" + std::to_string(size / sizeof(Element)) + ";";
}
#define PROPERTY(record, member, name) RecordProperty<decltype(record::member)>(name, offsetof(record, member), sizeof(record::member))

const std::string& TargetLayout() {
	using T = WebHle::ColorTarget;
	static const std::string layout =
	    PROPERTY(T, base, "base") + PROPERTY(T, width, "width") + PROPERTY(T, height, "height") + PROPERTY(T, depth, "depth") +
	    PROPERTY(T, levels, "levels") + PROPERTY(T, level, "level") + PROPERTY(T, layer, "layer") + PROPERTY(T, layers, "layers") +
	    PROPERTY(T, info, "info") + PROPERTY(T, attrib, "attrib") + PROPERTY(T, attrib3, "attrib3") + PROPERTY(T, blend, "blend") +
	    PROPERTY(T, volume, "volume") + PROPERTY(T, meta_kind, "metaKind") + PROPERTY(T, meta_size, "metaSize") +
	    PROPERTY(T, meta_slices, "metaSlices") + PROPERTY(T, meta_base, "metaBase") + PROPERTY(T, meta_alpha_msb, "metaAlphaMsb") +
	    PROPERTY(T, clear_word, "clearWord");
	return layout;
}

const std::string& DrawLayout() {
	using D = WebHle::DrawRecord;
	static const std::string layout =
	    PROPERTY(D, kind, "kind") + PROPERTY(D, id, "id") +
	    // Draws, and dispatches as csAddr and csUserData.
	    PROPERTY(D, vs_addr, "vsAddr") + PROPERTY(D, vs_addr, "csAddr") + PROPERTY(D, ps_addr, "psAddr") +
	    PROPERTY(D, vs_user_data, "vsUserData") + PROPERTY(D, vs_user_data, "csUserData") + PROPERTY(D, ps_user_data, "psUserData") +
	    PROPERTY(D, vertex_count, "vertexCount") + PROPERTY(D, instance_count, "instanceCount") + PROPERTY(D, index_addr, "indexAddr") +
	    PROPERTY(D, index_type, "indexType") + PROPERTY(D, index_offset, "indexOffset") + PROPERTY(D, reset_control, "resetControl") +
	    PROPERTY(D, reset_index, "resetIndex") + PROPERTY(D, prim_type, "primType") +
	    PROPERTY(D, ps_in_control, "psInControl") + PROPERTY(D, ps_input_ena, "psInputEna") + PROPERTY(D, ps_input_addr, "psInputAddr") +
	    PROPERTY(D, ps_input_cntl, "psInputCntl") + PROPERTY(D, shader_control, "shaderControl") + PROPERTY(D, shader_mask, "shaderMask") +
	    PROPERTY(D, col_format, "colFormat") + PROPERTY(D, color_outputs, "colorOutputs") + PROPERTY(D, pixel_active, "pixelActive") +
	    PROPERTY(D, target_mask, "targetMask") + PROPERTY(D, color_control, "colorControl") + PROPERTY(D, blend_const, "blendConst") +
	    PROPERTY(D, viewport, "viewport") + PROPERTY(D, clip_control, "clipControl") + PROPERTY(D, mode_control, "modeControl") +
	    PROPERTY(D, depth_bias_format, "depthBiasFormat") + PROPERTY(D, depth_bias, "depthBias") + PROPERTY(D, scissor, "scissor") +
	    PROPERTY(D, aa_config, "aaConfig") +
	    PROPERTY(D, depth_control, "depthControl") + PROPERTY(D, render_control, "renderControl") +
	    PROPERTY(D, render_override, "renderOverride") + PROPERTY(D, depth_view, "depthView") + PROPERTY(D, z_info, "zInfo") +
	    PROPERTY(D, z_write_base, "zWriteBase") + PROPERTY(D, z_read_base, "zReadBase") + PROPERTY(D, htile_base, "htileBase") +
	    PROPERTY(D, depth_width, "depthWidth") + PROPERTY(D, depth_height, "depthHeight") + PROPERTY(D, depth_clear, "depthClear") +
	    PROPERTY(D, depth_bounds, "depthBounds") + PROPERTY(D, stencil_info, "stencilInfo") +
	    PROPERTY(D, stencil_control, "stencilControl") + PROPERTY(D, stencil_ref_mask, "stencilRefMask") +
	    PROPERTY(D, stencil_ref_mask_bf, "stencilRefMaskBf") + PROPERTY(D, stencil_clear, "stencilClear") +
	    PROPERTY(D, stencil_write_base, "stencilWriteBase") + PROPERTY(D, stencil_read_base, "stencilReadBase") +
	    PROPERTY(D, groups, "groups") + PROPERTY(D, threads, "threads") + PROPERTY(D, cs_rsrc2, "csRsrc2") + PROPERTY(D, initiator, "initiator") +
	    PROPERTY(D, indirect_args, "indirectArgs") + PROPERTY(D, indirect_count_addr, "indirectCountAddr") +
	    PROPERTY(D, indirect_count, "indirectCount") + PROPERTY(D, indirect_stride, "indirectStride") + PROPERTY(D, indirect_regs, "indirectRegs") +
	    PROPERTY(D, primitive_shader, "primitiveShader") + PROPERTY(D, shader_stages, "shaderStages") + PROPERTY(D, gs_rsrc2, "gsRsrc2") +
	    PROPERTY(D, vs_out_cntl, "vsOutCntl") +
	    PROPERTY(D, memory_op, "op") + PROPERTY(D, memory_dst, "dst") + PROPERTY(D, memory_src, "src") + PROPERTY(D, memory_size, "size") +
	    PROPERTY(D, memory_fill, "fill") + PROPERTY(D, memory_value, "value");
	return layout;
}
#undef PROPERTY

// An array of `count` objects for the records at `records`, with the properties of `layout`, and
// `targets`: the draw's eight colour targets, from DWORD `targets_at` on.
EM_JS(emscripten::EM_VAL, kyty_draw_objects, (const void* records, uint32_t count, uint32_t record_size, const char* layout,
                                              const char* target_layout, uint32_t targets_at, uint32_t target_size), {
	const define = (text) => {
		class GuestRecord {
			constructor(memory, at) {
				Object.defineProperties(this, { memory: { value: memory }, at: { value: at } });
			}
		}
		for (const property of text.split(";")) {
			if (!property) continue;
			const [name, offset, type, length] = property.split(":");
			const from = Number(offset), n = Number(length);
			const get = type == "a" ? function() { return this.memory.u[this.at + from] + this.memory.u[this.at + from + 1] * 4294967296; }
				: n > 1 ? function() { return this.memory[type].subarray(this.at + from, this.at + from + n); }
				: function() { return this.memory[type][this.at + from]; };
			Object.defineProperty(GuestRecord.prototype, name, { get, enumerable: true });
		}
		return GuestRecord;
	};
	if (!Module.kytyDrawRecord) {
		const Target = define(UTF8ToString(target_layout)), Draw = Module.kytyDrawRecord = define(UTF8ToString(layout));
		Object.defineProperty(Draw.prototype, "targets", { enumerable: true, get() {
			const targets = [];
			for (let i = 0; i < 8; i++) targets.push(new Target(this.memory, this.at + targets_at + i * target_size / 4));
			Object.defineProperty(this, "targets", { value: targets });
			return targets;
		} });
	}
	const start = records >>> 0, out = [];
	const buffer = HEAPU8.slice(start, start + count * record_size).buffer;
	const memory = { u: new Uint32Array(buffer), i: new Int32Array(buffer), f: new Float32Array(buffer) };
	for (let i = 0; i < count; i++) out.push(new Module.kytyDrawRecord(memory, i * record_size / 4));
	return Emval.toHandle(out);
});

// The draws, dispatches and memory operations of the game's command buffers since the last call.
emscripten::val TakeDraws() {
	const auto& draws = WebHle::TakeDraws();
	return emscripten::val::take_ownership(kyty_draw_objects(
	    draws.data(), draws.size(), sizeof(WebHle::DrawRecord), DrawLayout().c_str(), TargetLayout().c_str(),
	    offsetof(WebHle::DrawRecord, targets) / 4, sizeof(WebHle::ColorTarget)));
}

// Memory operations takeDraws() gave (kind 2), see hle_kernel.h. `bytes` is a Uint8Array or null.
void RunGpuMemoryOp(uint32_t op, const emscripten::val& bytes) {
	if (bytes.isUndefined() || bytes.isNull()) {
		WebHle::RunGpuMemoryOp(op);
		return;
	}
	const auto data = emscripten::convertJSArrayToNumberVector<uint8_t>(bytes);
	WebHle::RunGpuMemoryOp(op, data.data(), data.size());
}
emscripten::val GpuMemoryOpData(uint32_t op) {
	const auto bytes = WebHle::GpuMemoryOpData(op);
	return emscripten::val(emscripten::typed_memory_view(bytes.size(), bytes.data())).call<emscripten::val>("slice");
}

// Fills guest memory with a DWORD (FillGpuMemory). metadata: with the code of a target's metadata after
// a clear, instead of what a shader wrote.
bool FillGuestMemory(double address, uint32_t size, uint32_t value, bool hold, bool metadata) {
	return WebHle::FillGpuMemory(static_cast<uint64_t>(address), size, value, hold, metadata ? "colour clears" : "shaders");
}

// A shader's code: DWORDs from addr up to and including the first S_ENDPGM (at most 64K).
emscripten::val ReadShaderCode(double addr) {
	std::vector<uint32_t> code;
	uint32_t word = 0;
	for (uint64_t a = static_cast<uint64_t>(addr); code.size() < 65536; a += 4) {
		if (kyty_cpu_read(a, &word, 4) != 0) break;
		code.push_back(word);
		if (word == 0xbf810000u) break;
	}
	return emscripten::val(emscripten::typed_memory_view(code.size(), code.data())).call<emscripten::val>("slice");
}

EMSCRIPTEN_BINDINGS(kyty_web_guest) {
	emscripten::function("setJit", &SetJit);
	emscripten::function("importInfo", &ImportInfo);
	emscripten::function("importCount", &ImportCount);
	emscripten::function("hleCalls", &HleCalls);
	emscripten::function("threadStats", &ThreadStats);
	emscripten::function("getFrame", &GetFrame);
	emscripten::function("frameAddress", &FrameAddress);
	emscripten::function("takePendingFrame", &TakePendingFrame);
	emscripten::function("gpuStats", &GpuStats);
	emscripten::function("takeAudio", &TakeAudio);
	emscripten::function("audioStats", &AudioStats);
	emscripten::function("takeDraws", &TakeDraws);
	emscripten::function("drawBatch", &WebHle::DrawBatch);
	emscripten::function("completeDrawBatch", &WebHle::CompleteDrawBatch);
	emscripten::function("setGpuFenceDeferral", &WebHle::SetGpuFenceDeferral);
	emscripten::function("runGpuMemoryOp", &RunGpuMemoryOp);
	emscripten::function("holdGpuMemoryOp", &WebHle::HoldGpuMemoryOp);
	emscripten::function("releaseGpuMemoryOps", &WebHle::ReleaseGpuMemoryOps);
	emscripten::function("gpuMemoryOpData", &GpuMemoryOpData);
	emscripten::function("fillGuestMemory", &FillGuestMemory);
	emscripten::function("readShaderCode", &ReadShaderCode);
	emscripten::function("setPad", &SetPad);
	emscripten::function("addLazyFile", &AddLazyFile);
	emscripten::function("clearLazyFiles", &WebHle::ClearLazyFiles);
	emscripten::function("pendingRead", &PendingRead);
	emscripten::function("ioBuffer", &IoBuffer);
	emscripten::function("completeRead", &CompleteRead);
	emscripten::function("takeBackgroundRead", &TakeBackgroundRead);
	emscripten::function("completeBackgroundRead", &CompleteBackgroundRead);
	emscripten::function("setJitMaxBlock", &kyty_jit_set_max_block);
	emscripten::function("setJitPreciseFlags", &kyty_jit_set_precise_flags);
	emscripten::function("setJitRegisterCache", &kyty_jit_set_register_cache);
	emscripten::function("setJitInlineInterp", &kyty_jit_set_inline_interp);
	emscripten::function("setJitRegionLimits", &kyty_jit_set_region_limits);
	emscripten::function("setJitExclude", emscripten::optional_override([](double start, double end) {
		kyty_jit_set_exclude(static_cast<uint64_t>(start), static_cast<uint64_t>(end));
	}));
	emscripten::function("jitBlocks", &JitBlocks);
	emscripten::function("jitCompileMs", &kyty_cpu_jit_compile_ms);
	emscripten::function("jitCodeBytes", &kyty_jit_code_bytes);
	emscripten::function("jitCalls", &kyty_cpu_jit_calls);
	emscripten::function("jitExitStats", &JitExitStats);
	emscripten::function("setJitExitStats", &SetJitExitStats);
	emscripten::function("setJitInlineCalls", &SetJitInlineCalls);
	emscripten::function("setJitIndirectDispatch", &SetJitIndirectDispatch);
	emscripten::function("jitProfile", &JitProfile);
	emscripten::function("guestState", &GuestState);
	emscripten::function("loadGuest", &LoadGuest);
	emscripten::function("runGuest", &RunGuest);
	emscripten::function("guestInstructions", &GuestInstructions);
	emscripten::function("hleIndex", &HleIndex);
	emscripten::function("hleArg", &HleArg);
	emscripten::function("hleReturn", &HleReturn);
	emscripten::function("guestIp", &GuestIp);
	emscripten::function("faultInfo", &FaultInfo);
	emscripten::function("crashReport", &CrashReport);
	emscripten::function("failedCalls", &FailedCalls);
	emscripten::function("gpuWrites", &GpuWrites);
	emscripten::function("activityReport", &ActivityReport);
	emscripten::function("readGuest", &ReadGuest);
	emscripten::function("writeGuest", &WriteGuest);
	emscripten::function("writeGuestChanges", &WriteGuestChanges);
	emscripten::function("readGuestString", &ReadGuestString);
}
