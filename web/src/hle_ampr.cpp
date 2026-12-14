// Ampr and the libkernel Apr functions (src/libs/libAmpr.cpp). A game records file reads, memory
// mappings, waits and writes in command buffers and submits them to the PS5's I/O engine (APR)
// or memory engine (AMM), which run them apart from the CPU. Here both engines run between guest
// instructions: when a buffer is submitted, as far as it can go, and again before each slice for
// what had to wait. A wait on an address or a counter waits for the guest to write it; a read
// from a file that stays in the picked folder waits for JavaScript, which reads it in the
// background (TakeBackgroundRead), a few megabytes at a time, while the guest runs on.

#include "hle_internal.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace WebHle {
namespace {

constexpr uint64_t kOk             = 0;
constexpr uint64_t kErrPerm        = 0x80020001u;
constexpr uint64_t kErrNoent       = 0x80020002u;
constexpr uint64_t kErrSrch        = 0x80020003u;
constexpr uint64_t kErrIo          = 0x80020005u;
constexpr uint64_t kErrFault       = 0x8002000Eu;
constexpr uint64_t kErrBusy        = 0x80020010u;
constexpr uint64_t kErrInval       = 0x80020016u;
constexpr uint64_t kErrNameTooLong = 0x8002003Fu;

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

// An int result, as the guest reads it from eax.
Action Ret(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}
Action Ret64(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}
// An int64_t result that may be an error code (sign-extended, as the guest reads it from rax).
Action RetSigned64(uint64_t* r, uint64_t v) {
	*r = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(v))));
	return Action::Return;
}
// The libkernel Apr functions return like system calls: -1 with errno set on failure.
Action RetSyscall(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(PosixResult(v));
	return Action::Return;
}

// --- Files by id (AprShared in libAmpr.cpp) ---

struct AprFile {
	std::string host; // path in the browser's file system, or of a lazy file
	uint64_t    size = 0;
	bool        lazy = false; // still in the picked folder: JavaScript reads it
};
std::vector<AprFile> g_files; // by id - 1; ids are never given back
std::unordered_map<std::string, uint32_t> g_file_ids; // guest path -> id
int g_missing_logged = 0;

// Resolves a guest path to its id and size (ResolveOnePath). Paths that don't exist aren't
// remembered, so a file the game writes later can be found then.
uint64_t ResolveOne(const std::string& guest, uint32_t* id, uint64_t* size) {
	if (guest.empty()) {
		return kErrInval;
	}
	auto known = g_file_ids.find(guest);
	if (known == g_file_ids.end()) {
		const std::string host = GuestHostPath(guest);
		AprFile           file {host, 0, false};
		bool              dir = false;
		struct stat       st {};
		if (LazyFileSize(host, &file.size)) {
			file.lazy = true;
		} else if (IsLazyDirectory(host)) {
			dir = true;
		} else if (::stat(host.c_str(), &st) == 0) {
			dir = S_ISDIR(st.st_mode);
			file.size = dir ? 0 : static_cast<uint64_t>(st.st_size);
		} else {
			if (g_missing_logged++ < 16) {
				std::printf("APR: %s isn't in the game folder\n", guest.c_str());
			}
			return kErrNoent;
		}
		g_files.push_back(file);
		known = g_file_ids.emplace(guest, static_cast<uint32_t>(g_files.size())).first;
		if (dir) {
			g_files.back().size = 0x10000; // what a directory reports as its size
		}
	}
	*id   = known->second;
	*size = g_files[known->second - 1].size;
	return kOk;
}

// A guest string of at most `max` bytes with its terminator, or ENAMETOOLONG.
uint64_t ReadGuestCString(uint64_t addr, size_t max, std::string* out) {
	if (addr == 0) {
		return kErrFault;
	}
	out->clear();
	for (size_t i = 0; i < max; i++) {
		char c = 0;
		if (kyty_cpu_read(addr + i, &c, 1) != 0) {
			return kErrFault;
		}
		if (c == '\0') {
			return kOk;
		}
		*out += c;
	}
	return kErrNameTooLong;
}

// ResolvePathsCommon: `count` paths (each after `prefix`) to ids and sizes. With `results` each
// path gets its own result and the call returns how many resolved; otherwise the first failure
// is the call's result and its index goes to `error_index`.
uint64_t ResolvePaths(uint64_t path_list, uint32_t count, uint64_t ids, uint64_t sizes, uint64_t error_index,
                      uint64_t prefix, uint64_t results) {
	if (path_list == 0 || count == 0 || count > 1024 || (ids == 0 && sizes == 0 && results == 0)) {
		return kErrInval;
	}
	std::string pre;
	if (prefix != 0) {
		if (const uint64_t err = ReadGuestCString(prefix, 1024, &pre); err != kOk) {
			return err;
		}
	}
	uint32_t success = 0;
	for (uint32_t i = 0; i < count; i++) {
		std::string path;
		uint32_t    id   = 0xffffffffu;
		uint64_t    size = 0;
		uint64_t    result = ReadGuestCString(Read64(path_list + 8ull * i), 1024 - pre.size(), &path);
		if (result == kOk) {
			result = ResolveOne(pre + path, &id, &size);
		}
		if (result != kOk) {
			id   = 0xffffffffu;
			size = 0;
		}
		if (ids != 0) {
			Write32(ids + 4ull * i, id);
		}
		if (sizes != 0) {
			Write64(sizes + 8ull * i, size);
		}
		if (results != 0) {
			Write32(results + 4ull * i, static_cast<uint32_t>(result));
		}
		if (result == kOk) {
			success++;
		} else {
			if (error_index != 0) {
				Write32(error_index, i);
			}
			if (results == 0) {
				return result;
			}
		}
	}
	return results != 0 ? success : kOk;
}

// --- Command buffers ---

constexpr uint64_t kTypeOffset   = 0x00; // u32: flags below
constexpr uint64_t kOffsetOffset = 0x04; // u32: bytes recorded
constexpr uint64_t kNumOffset    = 0x08; // i32: commands recorded
constexpr uint64_t kSizeOffset   = 0x0c; // u32: buffer size
constexpr uint64_t kDataOffset   = 0x10; // u64: buffer
constexpr uint64_t kHeaderSize   = 0x18;
constexpr uint64_t kAprMapOffset = 0x18;
constexpr uint64_t kAprSgOffset  = 0x20;
constexpr uint32_t kBufferSizeMax = 64u << 20;
constexpr uint64_t kReadFileSize        = 0x14;
constexpr uint64_t kReadFileSizeExt     = 0x18;
constexpr uint64_t kReadGatherSize      = 0x08;
constexpr uint64_t kReadGatherSizeExt   = 0x0c;
constexpr uint64_t kReadScatterSize     = 0x0c;
constexpr uint64_t kGatherScatterSize   = 0x10;
constexpr uint64_t kGatherScatterSizeExt = 0x14;
constexpr uint64_t kResetGatherScatterSize = 0x04;
constexpr uint64_t kKernelEventSize     = 0x20;
constexpr uint64_t kAprMapBeginSize     = 0x0c;
constexpr uint64_t kAprMapDirectBeginSize = 0x10;
constexpr uint64_t kAprMapEndSize       = 0x04;
constexpr uint64_t kAmmMapSize          = 0x20;
constexpr uint64_t kAmmMapDirectSize    = 0x30;
constexpr uint64_t kAmmUnmapSize        = 0x20;
constexpr uint64_t kAmmMapAsPrtSize     = 0x0c;
constexpr uint64_t kAmmPage             = 0x4000;
constexpr uint64_t kMaxReadLength       = 0x0000000100000000ull;
constexpr uint64_t kMaxFileOffset       = 0x0000010000000000ull;
constexpr uint64_t kMaxAppAddress       = 0x0000f00000000000ull;
constexpr uint32_t kTypeGatherScatterValid = 0x00010000;
constexpr uint32_t kTypeMapActive          = 0x00020000;
// How much of a lazy file one background read asks JavaScript for.
constexpr uint64_t kReadChunk = 4u << 20;

enum class AmmKind : uint8_t { MapAuto, MapDirect, MapAsPrt, RemapIntoPrt, AllocatePaForPrt, Unmap };

struct ReadCmd {
	uint32_t file_id = 0;
	uint64_t dest = 0, size = 0, offset = 0;
};
struct EventCmd {
	uint64_t eq = 0;
	int32_t  id = 0;
	uint64_t data = 0;
};
struct WriteAddressCmd {
	uint64_t address = 0, value = 0;
};
struct WaitCmd {
	uint64_t source = 0, value = 0;
	uint8_t  compare = 0;
	bool     counter = false;
};
struct WriteCounterCmd {
	uint8_t  index = 0;
	uint32_t value = 0;
};
struct AmmCmd {
	AmmKind  kind = AmmKind::MapAuto;
	uint64_t va = 0, old_va = 0, dmem_offset = 0, size = 0;
	int32_t  type = 0, prot = 0;
};
using CmdData = std::variant<ReadCmd, EventCmd, WriteAddressCmd, AmmCmd, WaitCmd, WriteCounterCmd>;
struct Command {
	uint64_t record_offset = 0;
	CmdData  data;
};

struct BufferState {
	uint64_t             buffer = 0, size = 0, write_offset = 0;
	std::vector<Command> commands;
	bool                 gs_valid = false; // gather/scatter: where the last read left off
	uint32_t             gs_file_id = 0;
	uint64_t             gs_dest = 0, gs_offset = 0;
};
std::unordered_map<uint64_t, BufferState> g_buffers;  // command buffer -> what it holds
std::unordered_map<uint64_t, uint64_t>    g_aliases;  // its data buffer -> command buffer
// AMM and APR share 256 counters; the first 128 are the application's.
std::array<uint32_t, 256> g_counters {};

void RegisterAlias(uint64_t cb, uint64_t buffer) {
	for (auto it = g_aliases.begin(); it != g_aliases.end();) {
		it = it->second == cb ? g_aliases.erase(it) : std::next(it);
	}
	if (buffer != 0 && buffer != cb) {
		g_aliases[buffer] = cb;
	}
}
void EraseState(uint64_t cb) {
	g_buffers.erase(cb);
	for (auto it = g_aliases.begin(); it != g_aliases.end();) {
		it = it->first == cb || it->second == cb ? g_aliases.erase(it) : std::next(it);
	}
}
bool LoadState(uint64_t cb, BufferState* out) {
	if (cb == 0) {
		return false;
	}
	BufferState st;
	st.buffer       = Read64(cb + kDataOffset);
	st.size         = Read32(cb + kSizeOffset);
	st.write_offset = Read32(cb + kOffsetOffset);
	*out            = st;
	return true;
}
// The state of `cb`, made from its header the first time.
BufferState* GetOrCreate(uint64_t cb) {
	auto it = g_buffers.find(cb);
	if (it == g_buffers.end()) {
		BufferState st;
		if (!LoadState(cb, &st)) {
			return nullptr;
		}
		it = g_buffers.emplace(cb, std::move(st)).first;
	}
	return &it->second;
}
// A copy of the state of `cb`, which may also be given by its data buffer (AMM submits).
bool TryGetState(uint64_t cb, BufferState* out) {
	const auto alias = g_aliases.find(cb);
	const auto it    = g_buffers.find(alias != g_aliases.end() ? alias->second : cb);
	if (it != g_buffers.end()) {
		*out = it->second;
		return true;
	}
	BufferState st;
	if (!LoadState(cb, &st)) {
		return false;
	}
	g_buffers[cb] = st;
	*out          = st;
	return true;
}
uint64_t CheckSpace(const BufferState& st, uint64_t record_size) {
	if (st.buffer == 0) {
		return kErrPerm;
	}
	if (record_size > st.size || st.write_offset > st.size - record_size) {
		return kErrBusy;
	}
	return kOk;
}
void Commit(uint64_t cb, BufferState& st, uint64_t record_size) {
	st.write_offset += record_size;
	Write32(cb + kOffsetOffset, static_cast<uint32_t>(st.write_offset));
	Write32(cb + kNumOffset, Read32(cb + kNumOffset) + 1);
}
void UpdateTypeFlags(uint64_t cb, uint32_t set, uint32_t clear) {
	Write32(cb + kTypeOffset, (Read32(cb + kTypeOffset) | set) & ~clear);
}
bool WritePointers(uint64_t cb, uint64_t buffer, uint64_t size, uint64_t write_offset = 0) {
	if (cb == 0 || size > 0xffffffffu || write_offset > 0xffffffffu) {
		return false;
	}
	Write64(cb + kDataOffset, buffer);
	Write32(cb + kSizeOffset, static_cast<uint32_t>(size));
	Write32(cb + kOffsetOffset, static_cast<uint32_t>(write_offset));
	BufferState& st = g_buffers[cb];
	st              = {};
	st.buffer       = buffer;
	st.size         = size;
	st.write_offset = write_offset;
	RegisterAlias(cb, buffer);
	return true;
}
// Writes a record (zeros, or `record`) at the end of the buffer and remembers its command.
uint64_t AppendRecord(uint64_t cb, CmdData data, uint64_t record_size, const void* record = nullptr) {
	BufferState* st = GetOrCreate(cb);
	if (st == nullptr) {
		return kErrFault;
	}
	if (const uint64_t err = CheckSpace(*st, record_size); err != kOk) {
		return err;
	}
	std::vector<uint8_t> bytes(record_size);
	if (record != nullptr) {
		std::memcpy(bytes.data(), record, record_size);
	}
	if (!WriteBytes(st->buffer + st->write_offset, bytes.data(), record_size)) {
		return kErrFault;
	}
	st->commands.push_back({st->write_offset, std::move(data)});
	Commit(cb, *st, record_size);
	return kOk;
}
uint64_t AppendRead(uint64_t cb, uint8_t opcode, uint32_t file_id, uint64_t dest, uint64_t size, uint64_t offset,
                    uint64_t record_size) {
	std::vector<uint8_t> record(record_size);
	record[0]          = opcode;
	const uint64_t err = AppendRecord(cb, ReadCmd {file_id, dest, size, offset}, record_size, record.data());
	if (err != kOk) {
		return err;
	}
	BufferState& st = g_buffers[cb];
	st.gs_valid     = true;
	st.gs_file_id   = file_id;
	st.gs_dest      = dest + size;
	st.gs_offset    = offset + size;
	UpdateTypeFlags(cb, kTypeGatherScatterValid, 0);
	return kOk;
}
// A record the engines skip (nops, markers, map begin/end).
uint64_t AppendNop(uint64_t cb, uint64_t size) {
	if (cb == 0) {
		return kErrInval;
	}
	BufferState* st = GetOrCreate(cb);
	if (st == nullptr || CheckSpace(*st, size) != kOk) {
		return kErrFault;
	}
	std::vector<uint8_t> zero(size);
	WriteBytes(st->buffer + st->write_offset, zero.data(), size);
	Commit(cb, *st, size);
	return kOk;
}

bool ValidReadSize(uint64_t size) {
	return size != 0 && size <= kMaxReadLength;
}
bool ValidReadRange(uint64_t dest, uint64_t size) {
	return ValidReadSize(size) && dest <= kMaxAppAddress && kMaxAppAddress - dest >= size;
}
bool ValidFileOffset(uint64_t offset) {
	return offset < kMaxFileOffset;
}
bool ValidAmmArgs(uint64_t va, uint64_t size) {
	return va != 0 && size != 0 && (va & (kAmmPage - 1)) == 0 && (size & (kAmmPage - 1)) == 0 && va + size >= va;
}
uint64_t ReadFileRecordSize(uint64_t offset) {
	return (offset >> 32) != 0 ? kReadFileSizeExt : kReadFileSize;
}
uint64_t WriteAddressRecordSize(uint64_t value) {
	return value <= 3 ? 8 : value < (uint64_t {1} << 34) ? 12 : 16;
}
uint64_t GatherRecordSize(uint64_t offset) {
	return offset > 0x3ffffu ? kReadGatherSizeExt : kReadGatherSize;
}
uint64_t GatherScatterRecordSize(uint64_t offset) {
	return (offset >> 32) != 0 ? kGatherScatterSizeExt : kGatherScatterSize;
}
uint64_t AlignUp4(uint64_t v) {
	return (v + 3) & ~uint64_t {3};
}
uint64_t MarkerSize(uint64_t msg, bool with_color) {
	const uint64_t n = msg == 0 ? 0 : ReadString(msg, 4096).size() + 1;
	return AlignUp4((with_color ? 8u : 4u) + n);
}

// --- The engines ---

struct Submission {
	std::vector<Command> commands;
	size_t   cursor = 0;
	uint64_t result = 0; // guest {int32 result, uint32 error offset}, or 0
	uint32_t id     = 0;
	// The read command in progress: bytes already in guest memory, whether it ended early, and
	// how it failed.
	uint64_t done  = 0;
	bool     eof   = false;
	uint64_t error = kOk;
};
struct Engine {
	std::vector<std::deque<Submission>> queues;
	Submission* reading = nullptr; // waiting for JavaScript; nothing else runs meanwhile
};
Engine g_apr {std::vector<std::deque<Submission>>(7)};
Engine g_amm {std::vector<std::deque<Submission>>(3)};
std::unordered_map<uint32_t, bool> g_submissions; // id -> complete
uint32_t                           g_next_submission = 1;
size_t                             g_queued = 0; // submissions not finished yet

struct BackgroundRead {
	uint32_t    id = 0;
	std::string path;
	uint64_t    offset = 0, length = 0, dest = 0;
	Engine*     engine = nullptr;
	bool        taken  = false;
};
std::vector<BackgroundRead> g_reads;
uint32_t g_next_read = 1; // not reset, so a read of an earlier run is recognised as stale

bool WaitSatisfied(const WaitCmd& w) {
	const uint64_t value = w.counter ? g_counters[w.source & 0xff] : Read64(w.source);
	const uint64_t sign  = uint64_t {1} << (w.counter ? 31 : 63);
	switch (w.compare) {
		case 0: return value == w.value;
		case 1: return value > w.value;
		case 2: return value < w.value;
		case 3: return value != w.value;
		case 4: return ((value - w.value) & sign) == 0;
		case 5: return (value ^ sign) > (w.value ^ sign);
		default: return (value ^ sign) < (w.value ^ sign);
	}
}

// Runs a read: from the browser's file system at once, from a lazy file one chunk at a time
// through JavaScript (false: the engine waits for it).
bool ExecuteRead(Engine& e, Submission& s, const ReadCmd& c, uint64_t* result) {
	if (s.error != kOk) {
		*result = s.error;
		return true;
	}
	if (c.file_id == 0 || c.file_id > g_files.size()) {
		std::printf("APR: read from unknown file id 0x%08x\n", c.file_id);
		*result = kErrNoent;
		return true;
	}
	const AprFile& f = g_files[c.file_id - 1];
	if (!f.lazy) {
		const int fd = ::open(f.host.c_str(), O_RDONLY);
		if (fd < 0) {
			*result = kErrNoent;
			return true;
		}
		std::vector<uint8_t> buf(static_cast<size_t>(std::min(c.size, kReadChunk)));
		for (uint64_t done = 0; done < c.size;) {
			const ssize_t n = ::pread(fd, buf.data(), std::min<uint64_t>(buf.size(), c.size - done),
			                          static_cast<off_t>(c.offset + done));
			if (n <= 0) {
				break;
			}
			if (!WriteBytes(c.dest + done, buf.data(), static_cast<uint64_t>(n))) {
				*result = kErrFault;
				break;
			}
			done += static_cast<uint64_t>(n);
		}
		::close(fd);
		return true;
	}
	if (c.offset >= f.size) {
		return true;
	}
	const uint64_t readable = std::min(c.size, f.size - c.offset);
	if (s.eof || s.done >= readable) {
		return true;
	}
	BackgroundRead rd;
	rd.id     = g_next_read++;
	rd.path   = f.host;
	rd.offset = c.offset + s.done;
	rd.length = std::min(kReadChunk, readable - s.done);
	rd.dest   = c.dest + s.done;
	rd.engine = &e;
	g_reads.push_back(rd);
	e.reading = &s;
	return false;
}

// Runs one command; false when it waits for a background read.
bool Execute(Engine& e, Submission& s, const Command& c, uint64_t* result) {
	if (const auto* rd = std::get_if<ReadCmd>(&c.data)) {
		return ExecuteRead(e, s, *rd, result);
	}
	if (const auto* ev = std::get_if<EventCmd>(&c.data)) {
		*result = TriggerAmprEvent(ev->eq, static_cast<uint32_t>(ev->id), ev->data);
		if (*result != kOk) {
			std::printf("APR: event %d on queue 0x%llx failed: 0x%08llx\n", ev->id,
			            static_cast<unsigned long long>(ev->eq), static_cast<unsigned long long>(*result));
		}
	} else if (const auto* wa = std::get_if<WriteAddressCmd>(&c.data)) {
		Write64(wa->address, wa->value);
	} else if (const auto* wc = std::get_if<WriteCounterCmd>(&c.data)) {
		g_counters[wc->index] = wc->value;
	} else if (const auto* m = std::get_if<AmmCmd>(&c.data)) {
		switch (m->kind) {
			case AmmKind::MapAuto: *result = AmmMapAutomatic(m->va, m->size, m->type, m->prot, false); break;
			case AmmKind::AllocatePaForPrt: *result = AmmMapAutomatic(m->va, m->size, m->type, m->prot, true); break;
			case AmmKind::MapAsPrt: *result = AmmMapPrt(m->va, m->size); break;
			case AmmKind::RemapIntoPrt: *result = AmmRemapIntoPrt(m->va, m->old_va, m->size, m->prot); break;
			case AmmKind::MapDirect: *result = AmmMapDirect(m->va, m->dmem_offset, m->size, m->type, m->prot); break;
			case AmmKind::Unmap: *result = AmmUnmap(m->va, m->size); break;
		}
		if (*result != kOk) {
			std::printf("AMM: command %d at 0x%llx (0x%llx bytes) failed: 0x%08llx\n", static_cast<int>(m->kind),
			            static_cast<unsigned long long>(m->va), static_cast<unsigned long long>(m->size),
			            static_cast<unsigned long long>(*result));
		}
	}
	return true;
}

void Finish(Submission& s, uint64_t result, uint32_t error_offset) {
	if (s.result != 0) {
		Write32(s.result, static_cast<uint32_t>(result));
		Write32(s.result + 4, error_offset);
	}
	if (s.id != 0) {
		g_submissions[s.id] = true;
	}
	g_queued--;
}

// The engine loop (CommandEngine::Run): the first queue, by priority, whose next command can
// run, one command at a time.
void Pump(Engine& e) {
	while (e.reading == nullptr) {
		std::deque<Submission>* ready = nullptr;
		for (auto& q: e.queues) {
			if (q.empty()) {
				continue;
			}
			const Submission& s = q.front();
			if (s.cursor < s.commands.size()) {
				const auto* w = std::get_if<WaitCmd>(&s.commands[s.cursor].data);
				if (w != nullptr && !WaitSatisfied(*w)) {
					continue;
				}
			}
			ready = &q;
			break;
		}
		if (ready == nullptr) {
			return;
		}
		Submission& s            = ready->front();
		uint64_t    result       = kOk;
		uint32_t    error_offset = 0;
		if (s.cursor < s.commands.size()) {
			const Command& c = s.commands[s.cursor];
			if (!Execute(e, s, c, &result)) {
				return; // JavaScript has a chunk to read
			}
			s.cursor++;
			s.done  = 0;
			s.eof   = false;
			s.error = kOk;
			if (result != kOk) {
				error_offset = static_cast<uint32_t>(c.record_offset);
			}
		}
		if (result != kOk || s.cursor == s.commands.size()) {
			Finish(s, result, error_offset);
			ready->pop_front();
		}
	}
}

void PumpAll() {
	if (g_queued != 0) {
		Pump(g_apr);
		Pump(g_amm);
	}
}

// QueueCommandBuffer: the commands recorded so far (AMM: the first `bytes` of them) go to an
// engine, which starts on them right away.
uint64_t Queue(bool amm, uint64_t cb, uint32_t bytes, uint32_t priority, uint64_t result, uint64_t out_id) {
	if (cb == 0 || priority > (amm ? 2u : 6u)) {
		return kErrInval;
	}
	BufferState st;
	if (!TryGetState(cb, &st)) {
		return kErrFault;
	}
	const uint64_t end = amm ? bytes : st.write_offset;
	if (end == 0 || end > st.write_offset) {
		return kErrInval;
	}
	st.commands.erase(std::lower_bound(st.commands.begin(), st.commands.end(), end,
	                                   [](const Command& c, uint64_t offset) { return c.record_offset < offset; }),
	                  st.commands.end());
	uint32_t id = 0;
	if (out_id != 0) {
		id = g_next_submission++;
		if (id == 0) {
			id = g_next_submission++;
		}
		g_submissions[id] = false;
		Write32(out_id, id);
	}
	Submission s;
	s.commands = std::move(st.commands);
	s.result   = result;
	s.id       = id;
	(amm ? g_amm : g_apr).queues[priority].push_back(std::move(s));
	g_queued++;
	PumpAll();
	return kOk;
}

// sceKernelAprWaitCommandBuffer / sceAmprAmmWaitCommandBufferCompletion: blocks the thread until
// the submission is done.
Action WaitSubmission(uint32_t id, bool syscall, uint64_t* r) {
	auto it = g_submissions.find(id);
	if (it == g_submissions.end()) {
		return syscall ? RetSyscall(r, kErrSrch) : Ret(r, kErrSrch);
	}
	if (!it->second) {
		PumpAll();
		it = g_submissions.find(id);
		if (!it->second) {
			return Action::Block;
		}
	}
	g_submissions.erase(it);
	return syscall ? RetSyscall(r, kOk) : Ret(r, kOk);
}

// --- libkernel Apr functions ---

HLE(AprResolveFilepathsToIds) { // (paths, count, ids, error_index)
	return RetSyscall(r, ResolvePaths(a[0], static_cast<uint32_t>(a[1]), a[2], 0, a[3], 0, 0));
}
HLE(AprResolveFilepathsToIdsAndFileSizes) { // (paths, count, ids, sizes, error_index)
	return RetSyscall(r, ResolvePaths(a[0], static_cast<uint32_t>(a[1]), a[2], a[3], a[4], 0, 0));
}
HLE(AprResolveFilepathsWithPrefixToIds) { // (prefix, paths, count, ids, error_index)
	return RetSyscall(r, ResolvePaths(a[1], static_cast<uint32_t>(a[2]), a[3], 0, a[4], a[0], 0));
}
HLE(AprResolveFilepathsWithPrefixToIdsAndFileSizes) { // (prefix, paths, count, ids, sizes, error_index)
	return RetSyscall(r, ResolvePaths(a[1], static_cast<uint32_t>(a[2]), a[3], a[4], a[5], a[0], 0));
}
HLE(AprResolveFilepathsToIdsForEach) { // (paths, count, ids, results)
	return RetSyscall(r, ResolvePaths(a[0], static_cast<uint32_t>(a[1]), a[2], 0, 0, 0, a[3]));
}
HLE(AprResolveFilepathsToIdsAndFileSizesForEach) { // (paths, count, ids, sizes, results)
	return RetSyscall(r, ResolvePaths(a[0], static_cast<uint32_t>(a[1]), a[2], a[3], 0, 0, a[4]));
}
HLE(AprResolveFilepathsWithPrefixToIdsForEach) { // (prefix, paths, count, ids, results)
	return RetSyscall(r, ResolvePaths(a[1], static_cast<uint32_t>(a[2]), a[3], 0, 0, a[0], a[4]));
}
HLE(AprResolveFilepathsWithPrefixToIdsAndFileSizesForEach) { // (prefix, paths, count, ids, sizes, results)
	return RetSyscall(r, ResolvePaths(a[1], static_cast<uint32_t>(a[2]), a[3], a[4], 0, a[0], a[5]));
}
HLE(AprGetFileStat) { // (id, stat*)
	const auto id = static_cast<uint32_t>(a[0]);
	if (a[1] == 0) {
		return RetSyscall(r, kErrInval);
	}
	if (id == 0 || id > g_files.size()) {
		return RetSyscall(r, kErrNoent);
	}
	return RetSyscall(r, StatHostPath(g_files[id - 1].host, a[1]));
}
HLE(AprGetFileSize) { // (id, u64* size)
	const auto id = static_cast<uint32_t>(a[0]);
	if (a[1] == 0) {
		return RetSyscall(r, kErrInval);
	}
	if (id == 0 || id > g_files.size()) {
		return RetSyscall(r, kErrNoent);
	}
	Write64(a[1], g_files[id - 1].size);
	return Ret(r, kOk);
}
HLE(AprSubmitCommandBufferAndGetResult) { // (cb, priority, result*, u32* id)
	return RetSyscall(r, Queue(false, a[0], 0, static_cast<uint32_t>(a[1]), a[2], a[3]));
}
HLE(AprSubmitCommandBuffer) { // (cb, priority)
	return RetSyscall(r, Queue(false, a[0], 0, static_cast<uint32_t>(a[1]), 0, 0));
}
HLE(AprSubmitCommandBufferAndGetId) { // (cb, priority, u32* id)
	if (a[2] == 0) {
		return RetSyscall(r, kErrInval);
	}
	return RetSyscall(r, Queue(false, a[0], 0, static_cast<uint32_t>(a[1]), 0, a[2]));
}
HLE(AprWaitCommandBuffer) { // (id)
	return WaitSubmission(static_cast<uint32_t>(a[0]), true, r);
}

// --- Ampr command buffers ---

HLE(CommandBufferConstructor) { // (cb)
	if (a[0] == 0) {
		return Ret(r, kOk);
	}
	const uint8_t zero[kHeaderSize] = {};
	if (!WriteBytes(a[0], zero, sizeof(zero))) {
		return Ret(r, kErrFault);
	}
	EraseState(a[0]);
	return Ret(r, kOk);
}
HLE(AprCommandBufferConstructor) { // (cb, reserved_state0, reserved_state1)
	if (a[0] == 0) {
		return Ret(r, kOk);
	}
	const uint64_t s0 = a[1] != 0 ? a[1] : a[0] + kAprMapOffset;
	const uint64_t s1 = a[2] != 0 ? a[2] : a[0] + kAprSgOffset;
	return Ret(r, Write64(s0, 0) && Write64(s1, 0) ? kOk : kErrFault);
}
HLE(CommandBufferDestructor) { // (cb)
	if (a[0] != 0) {
		EraseState(a[0]);
	}
	return Ret(r, kOk);
}
HLE(CommandBufferSetBuffer) { // (cb, buffer, u32 size)
	const auto size = static_cast<uint32_t>(a[2]);
	if (a[0] == 0) {
		return Ret(r, kErrInval);
	}
	if (a[1] == 0 || (a[1] & 3) != 0 || size == 0 || size > kBufferSizeMax || (size & 3) != 0) {
		return Ret(r, kErrInval);
	}
	if (Read64(a[0] + kDataOffset) != 0) {
		return Ret(r, kErrBusy);
	}
	if (!WritePointers(a[0], a[1], size)) {
		return Ret(r, kErrFault);
	}
	Write32(a[0] + kNumOffset, 0);
	return Ret(r, kOk);
}
HLE(CommandBufferReset) { // (cb)
	if (a[0] == 0) {
		return Ret(r, kErrPerm);
	}
	BufferState st;
	if (!TryGetState(a[0], &st)) {
		return Ret(r, kErrFault);
	}
	if (st.buffer == 0) {
		return Ret(r, kErrPerm);
	}
	WritePointers(a[0], st.buffer, st.size);
	Write32(a[0] + kNumOffset, 0);
	return Ret(r, kOk);
}
HLE(CommandBufferClearBuffer) { // (cb) -> the buffer it had
	if (a[0] == 0) {
		return Ret64(r, 0);
	}
	const uint64_t buffer = Read64(a[0] + kDataOffset);
	const uint32_t size   = Read32(a[0] + kSizeOffset);
	if (buffer == 0 || size == 0) {
		return Ret64(r, 0);
	}
	Write64(a[0] + kDataOffset, 0);
	Write32(a[0] + kSizeOffset, 0);
	EraseState(a[0]);
	return Ret64(r, buffer);
}
HLE(CommandBufferGetSize) {
	return Ret64(r, a[0] == 0 ? 0 : Read32(a[0] + kSizeOffset));
}
HLE(CommandBufferGetCurrentOffset) {
	return Ret64(r, a[0] == 0 ? 0 : Read32(a[0] + kOffsetOffset));
}
HLE(CommandBufferGetType) {
	return Ret(r, a[0] == 0 ? 0 : Read32(a[0] + kTypeOffset));
}
HLE(CommandBufferGetBufferBaseAddress) {
	return Ret64(r, a[0] == 0 ? 0 : Read64(a[0] + kDataOffset));
}
HLE(CommandBufferGetNumCommands) {
	return Ret(r, a[0] == 0 ? 0 : Read32(a[0] + kNumOffset));
}
HLE(CommandBufferNop) { // (cb, num_u32)
	const auto n = static_cast<uint32_t>(a[1]);
	if (n == 0 || n > 16) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendNop(a[0], AlignUp4(4ull * n)));
}
HLE(CommandBufferNopWithData) { // (cb, num_u32, data)
	const auto n = static_cast<uint32_t>(a[1]);
	if (n > 15) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendNop(a[0], AlignUp4(4ull * (n + 1))));
}
HLE(CommandBufferConstructNop) { // (cb, u32, data, bytes, ...)
	return Ret(r, AppendNop(a[0], AlignUp4(4 + static_cast<uint32_t>(a[3]))));
}
HLE(CommandBufferConstructMarker) { // (cb, u32, msg, const u32* color)
	return Ret(r, AppendNop(a[0], MarkerSize(a[2], a[3] != 0)));
}
HLE(CommandBufferSetMarker) { // (cb, msg); also PushMarker
	return Ret(r, AppendNop(a[0], MarkerSize(a[1], false)));
}
HLE(CommandBufferSetMarkerWithColor) { // (cb, msg, color); also PushMarkerWithColor
	return Ret(r, AppendNop(a[0], MarkerSize(a[1], true)));
}
HLE(CommandBufferPopMarker) {
	return Ret(r, AppendNop(a[0], 4));
}
HLE(CommandBufferWriteKernelEventQueue) { // (cb, eq, id, data, ...)
	if (a[0] == 0) {
		return Ret(r, kErrInval);
	}
	uint8_t        record[kKernelEventSize] = {};
	const uint32_t type                     = 2;
	const auto     id                       = static_cast<int32_t>(a[2]);
	std::memcpy(record, &type, 4);
	std::memcpy(record + 0x08, &a[1], 8);
	std::memcpy(record + 0x10, &id, 4);
	std::memcpy(record + 0x18, &a[3], 8);
	return Ret(r, AppendRecord(a[0], EventCmd {a[1], id, a[3]}, sizeof(record), record) == kOk ? kOk : kErrFault);
}

// Sizes the commands take (the Measure functions).
uint64_t WaitOnCounterSize(uint8_t access, uint64_t value, uint8_t compare, uint8_t mask_op, uint64_t mask,
                           uint8_t flush, bool* ok) {
	*ok = !(access > 7 || compare > 6 || mask_op > 1 || flush > 1);
	if (!*ok) {
		return 0;
	}
	if (mask_op != 0) {
		const uint64_t operands = value | mask;
		return operands <= 0xffff ? 8 : operands <= 0xffffffffu ? 12 : 20;
	}
	if (access == 1 && value <= 0xff) {
		return 4;
	}
	return value <= 0xffffffffu ? 8 : 12;
}
uint64_t WaitOnAddressSize(uint64_t address, uint64_t value, uint8_t compare, uint8_t flush, bool* ok) {
	*ok = !(address == 0 || (address & 7) != 0 || compare > 6 || flush > 1);
	if (!*ok) {
		return 0;
	}
	return value == 0 ? 8 : value <= 0xffffffffu ? 12 : 16;
}
uint64_t WriteCounterSize(uint8_t index, uint8_t access, uint64_t value, uint8_t operation, bool* ok) {
	*ok = !(index >= 128 || access > 7 || operation > 4);
	if (!*ok) {
		return 0;
	}
	if (access == 1 && operation == 0 && static_cast<uint32_t>(value) < 0x1000u) {
		return 4;
	}
	return access == 0 && value > 0xffffffffu ? 12 : 8;
}

HLE(CommandBufferWaitOnAddress) { // (cb, address, value, u8 compare, u8 flush)
	bool           ok   = false;
	const uint64_t size = WaitOnAddressSize(a[1], a[2], static_cast<uint8_t>(a[3]), static_cast<uint8_t>(a[4]), &ok);
	if (a[0] == 0 || !ok) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendRecord(a[0], WaitCmd {a[1], a[2], static_cast<uint8_t>(a[3]), false}, size));
}
// Counter records: a header word with the operand's low bits, then the rest of the operand.
uint64_t AppendCounterRecord(uint64_t cb, CmdData cmd, uint64_t size, uint32_t header, uint32_t high) {
	const uint32_t extra     = static_cast<uint32_t>(size / 4 - 1);
	uint32_t       record[5] = {header | (extra << 8), high, 0, 0, 0};
	return AppendRecord(cb, std::move(cmd), size, record);
}
// (cb, index, access, value, compare, mask_op, mask, flush): the last two are on the stack.
HLE(CommandBufferWaitOnCounter) {
	const auto index   = static_cast<uint8_t>(a[1]);
	const auto access  = static_cast<uint8_t>(a[2]);
	const auto compare = static_cast<uint8_t>(a[4]);
	const auto mask_op = static_cast<uint8_t>(a[5]);
	const uint64_t mask  = Read64(kyty_cpu_get_sp() + 8);
	const auto     flush = static_cast<uint8_t>(Read64(kyty_cpu_get_sp() + 16));
	bool           ok    = false;
	const uint64_t size  = WaitOnCounterSize(access, a[3], compare, mask_op, mask, flush, &ok);
	if (a[0] == 0 || !ok) {
		return Ret(r, kErrInval);
	}
	if (access != 1 || mask_op != 0 || flush != 0 || a[3] > 0xffffffffu) {
		std::printf("Ampr: WaitOnCounter with access %u, mask op %u, flush %u isn't supported\n", access, mask_op, flush);
		return Ret(r, kErrInval);
	}
	const auto     operand = static_cast<uint32_t>(a[3]);
	const uint32_t header  = (uint32_t {index} << 24) | ((operand & 0xffu) << 16) | (uint32_t {compare} << 13) | 2u;
	return Ret(r, AppendCounterRecord(a[0], WaitCmd {index, a[3], compare, true}, size, header, operand >> 8));
}
uint64_t AppendWriteAddress(uint64_t cb, uint64_t address, uint64_t value, uint64_t size) {
	if (cb == 0 || address == 0 || (address & 7) != 0) {
		return kErrInval;
	}
	return AppendRecord(cb, WriteAddressCmd {address, value}, size);
}
HLE(CommandBufferWriteAddress) { // (cb, address, value, ...); also OnCompletion
	return Ret(r, AppendWriteAddress(a[0], a[1], a[2], WriteAddressRecordSize(a[2])));
}
// The FromTimeCounter/FromCounter/FromCounterPair variants: the address gets 0 when they run.
HLE(CommandBufferWriteAddressFrom) { // (cb, address, ...)
	return Ret(r, AppendWriteAddress(a[0], a[1], 0, 0x20));
}
uint64_t WriteCounter(uint64_t cb, uint8_t index, uint8_t access, uint64_t value, uint8_t operation, uint32_t mode) {
	bool           ok   = false;
	const uint64_t size = WriteCounterSize(index, access, value, operation, &ok);
	if (cb == 0 || !ok || mode > 1) {
		return kErrInval;
	}
	if ((Read32(cb + kTypeOffset) & kTypeMapActive) != 0) {
		return kErrPerm;
	}
	if (access != 1 || operation != 0 || mode != 0) {
		std::printf("Ampr: WriteCounter with access %u, operation %u, mode %u isn't supported\n", access, operation, mode);
		return kErrInval;
	}
	const auto     operand = static_cast<uint32_t>(value);
	const uint32_t header  = (uint32_t {index} << 24) | ((operand & 0xfffu) << 12) | 6u;
	return AppendCounterRecord(cb, WriteCounterCmd {index, operand}, size, header, operand >> 12);
}
HLE(CommandBufferWriteCounter) { // (cb, index, access, value, operation, mode)
	return Ret(r, WriteCounter(a[0], static_cast<uint8_t>(a[1]), static_cast<uint8_t>(a[2]), a[3],
	                           static_cast<uint8_t>(a[4]), static_cast<uint32_t>(a[5])));
}
HLE(CommandBufferWriteCounterOnCompletion) { // (cb, index, value)
	return Ret(r, WriteCounter(a[0], static_cast<uint8_t>(a[1]), 1, static_cast<uint32_t>(a[2]), 0, 0));
}

HLE(AprCommandBufferReadFile) { // (cb, u64, u64, id, dest, size, offset): the offset is on the stack
	const uint64_t offset = Read64(kyty_cpu_get_sp() + 8);
	if (a[0] == 0 || !ValidReadRange(a[4], a[5]) || !ValidFileOffset(offset)) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendRead(a[0], 0x17, static_cast<uint32_t>(a[3]), a[4], a[5], offset, ReadFileRecordSize(offset)));
}
HLE(AprCommandBufferReadFileGather) { // (cb, u64, u64, size, offset)
	if (a[0] == 0 || !ValidReadSize(a[3]) || !ValidFileOffset(a[4])) {
		return Ret(r, kErrInval);
	}
	BufferState st;
	if (!TryGetState(a[0], &st)) {
		return Ret(r, kErrFault);
	}
	if (!st.gs_valid || !ValidReadRange(st.gs_dest, a[3])) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendRead(a[0], 0x18, st.gs_file_id, st.gs_dest, a[3], a[4], GatherRecordSize(a[4])));
}
HLE(AprCommandBufferReadFileScatter) { // (cb, u64, u64, dest, size)
	if (a[0] == 0 || !ValidReadRange(a[3], a[4])) {
		return Ret(r, kErrInval);
	}
	BufferState st;
	if (!TryGetState(a[0], &st)) {
		return Ret(r, kErrFault);
	}
	if (!st.gs_valid || !ValidFileOffset(st.gs_offset)) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendRead(a[0], 0x19, st.gs_file_id, a[3], a[4], st.gs_offset, kReadScatterSize));
}
HLE(AprCommandBufferReadFileGatherScatter) { // (cb, u64, u64, dest, size, offset)
	if (a[0] == 0 || !ValidReadRange(a[3], a[4]) || !ValidFileOffset(a[5])) {
		return Ret(r, kErrInval);
	}
	BufferState st;
	if (!TryGetState(a[0], &st)) {
		return Ret(r, kErrFault);
	}
	if (!st.gs_valid) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AppendRead(a[0], 0x1a, st.gs_file_id, a[3], a[4], a[5], GatherScatterRecordSize(a[5])));
}
HLE(AprCommandBufferResetGatherScatterState) { // (cb, u64, u64)
	if (a[0] == 0) {
		return Ret(r, kErrInval);
	}
	if (AppendNop(a[0], kResetGatherScatterSize) != kOk) {
		return Ret(r, kErrFault);
	}
	if (auto it = g_buffers.find(a[0]); it != g_buffers.end()) {
		it->second.gs_valid   = false;
		it->second.gs_file_id = 0;
		it->second.gs_dest = it->second.gs_offset = 0;
	}
	UpdateTypeFlags(a[0], 0, kTypeGatherScatterValid);
	return Ret(r, kOk);
}
HLE(AprCommandBufferMapBegin) { // (cb, va, size, type, prot)
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	if (AppendNop(a[0], kAprMapBeginSize) != kOk) {
		return Ret(r, kErrFault);
	}
	UpdateTypeFlags(a[0], kTypeMapActive, 0);
	return Ret(r, kOk);
}
HLE(AprCommandBufferMapDirectBegin) { // (cb, va, dmem_offset, size, type, prot)
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[3]) || (a[2] & (kAmmPage - 1)) != 0) {
		return Ret(r, kErrInval);
	}
	if (AppendNop(a[0], kAprMapDirectBeginSize) != kOk) {
		return Ret(r, kErrFault);
	}
	UpdateTypeFlags(a[0], kTypeMapActive, 0);
	return Ret(r, kOk);
}
HLE(AprCommandBufferMapEnd) { // (cb)
	if (a[0] == 0) {
		return Ret(r, kErrPerm);
	}
	if ((Read32(a[0] + kTypeOffset) & kTypeMapActive) == 0) {
		return Ret(r, kErrPerm);
	}
	if (AppendNop(a[0], kAprMapEndSize) != kOk) {
		return Ret(r, kErrFault);
	}
	UpdateTypeFlags(a[0], 0, kTypeMapActive);
	return Ret(r, kOk);
}

// Measure functions: the bytes a command takes in the buffer.
HLE(MeasureReadFile) { // (u64, dest, size, offset)
	return Ret64(r, ValidReadRange(a[1], a[2]) && ValidFileOffset(a[3]) ? ReadFileRecordSize(a[3])
	                                                                     : static_cast<uint32_t>(kErrInval));
}
HLE(MeasureKernelEvent) {
	return Ret64(r, kKernelEventSize);
}
HLE(MeasureFixed32) {
	return Ret64(r, 0x20);
}
HLE(MeasureWriteAddress) { // (address, value)
	return Ret64(r, WriteAddressRecordSize(a[1]));
}
HLE(MeasureWriteCounterOnCompletion) { // (index, value)
	bool           ok   = false;
	const uint64_t size = WriteCounterSize(static_cast<uint8_t>(a[0]), 1, static_cast<uint32_t>(a[1]), 0, &ok);
	return Ret(r, ok ? size : kErrInval);
}
HLE(MeasureWaitOnAddress) { // (address, value, compare, flush)
	bool           ok   = false;
	const uint64_t size = WaitOnAddressSize(a[0], a[1], static_cast<uint8_t>(a[2]), static_cast<uint8_t>(a[3]), &ok);
	return Ret(r, ok ? size : kErrInval);
}
HLE(MeasureWaitOnCounter) { // (index, access, value, compare, mask_op, mask, flush): flush on the stack
	bool           ok    = false;
	const auto     flush = static_cast<uint8_t>(Read64(kyty_cpu_get_sp() + 8));
	const uint64_t size  = WaitOnCounterSize(static_cast<uint8_t>(a[1]), a[2], static_cast<uint8_t>(a[3]),
	                                         static_cast<uint8_t>(a[4]), a[5], flush, &ok);
	return Ret(r, ok ? size : kErrInval);
}
HLE(MeasureWriteCounter) { // (index, access, value, operation, mode)
	bool           ok   = false;
	const uint64_t size = WriteCounterSize(static_cast<uint8_t>(a[0]), static_cast<uint8_t>(a[1]), a[2],
	                                       static_cast<uint8_t>(a[3]), &ok);
	return Ret(r, ok ? size : kErrInval);
}
HLE(MeasureAmmMap) {
	return Ret64(r, kAmmMapSize);
}
HLE(MeasureAmmMapDirect) {
	return Ret64(r, kAmmMapDirectSize);
}
HLE(MeasureAmmUnmap) {
	return Ret64(r, kAmmUnmapSize);
}
HLE(MeasureAprMapBegin) { // (va, size, type, prot)
	return ValidAmmArgs(a[0], a[1]) ? Ret64(r, kAprMapBeginSize) : RetSigned64(r, kErrInval);
}
HLE(MeasureAprMapDirectBegin) { // (va, dmem_offset, size, type, prot)
	return ValidAmmArgs(a[0], a[2]) && (a[1] & (kAmmPage - 1)) == 0 ? Ret64(r, kAprMapDirectBeginSize)
	                                                                : RetSigned64(r, kErrInval);
}
HLE(MeasureNop) { // (num_u32)
	const auto n = static_cast<uint32_t>(a[0]);
	return Ret64(r, n == 0 ? 4 : AlignUp4(4ull * n));
}
HLE(MeasureNopWithData) { // (num_u32, data)
	return Ret64(r, AlignUp4(4ull * (static_cast<uint32_t>(a[0]) + 1)));
}
HLE(MeasureReadFileGather) { // (size, offset)
	return Ret64(r, ValidReadSize(a[0]) && ValidFileOffset(a[1]) ? GatherRecordSize(a[1])
	                                                             : static_cast<uint32_t>(kErrInval));
}
HLE(MeasureReadFileScatter) { // (dest, size)
	return Ret64(r, ValidReadRange(a[0], a[1]) ? kReadScatterSize : static_cast<uint32_t>(kErrInval));
}
HLE(MeasureReadFileGatherScatter) { // (dest, size, offset)
	return Ret64(r, ValidReadRange(a[0], a[1]) && ValidFileOffset(a[2]) ? GatherScatterRecordSize(a[2])
	                                                                     : static_cast<uint32_t>(kErrInval));
}
HLE(MeasureMarkerWithColor) { // (msg, color)
	return Ret64(r, MarkerSize(a[0], true));
}
HLE(MeasureMarker) { // (msg)
	return Ret64(r, MarkerSize(a[0], false));
}
HLE(MeasurePopMarker) {
	return Ret64(r, 4);
}

// --- AMM command buffers ---

uint64_t AppendAmm(uint64_t cb, const AmmCmd& m, uint64_t size, const void* record = nullptr) {
	return AppendRecord(cb, m, size, record);
}
HLE(AmmCommandBufferMap) { // (cb, va, size, type, prot); also WithGpuMaskId
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind = AmmKind::MapAuto;
	m.va   = a[1];
	m.size = a[2];
	m.type = static_cast<int32_t>(a[3]);
	m.prot = static_cast<int32_t>(a[4]);
	return Ret(r, AppendAmm(a[0], m, kAmmMapSize));
}
HLE(AmmCommandBufferMapDirect) { // (cb, va, dmem_offset, size, type, prot); also WithGpuMaskId
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[3]) || (a[2] & (kAmmPage - 1)) != 0) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind        = AmmKind::MapDirect;
	m.va          = a[1];
	m.dmem_offset = a[2];
	m.size        = a[3];
	m.type        = static_cast<int32_t>(a[4]);
	m.prot        = static_cast<int32_t>(a[5]);
	return Ret(r, AppendAmm(a[0], m, kAmmMapDirectSize));
}
HLE(AmmCommandBufferMapAsPrt) { // (cb, va, size)
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind = AmmKind::MapAsPrt;
	m.va   = a[1];
	m.size = a[2];
	return Ret(r, AppendAmm(a[0], m, kAmmMapAsPrtSize));
}
HLE(AmmCommandBufferAllocatePaForPrt) { // (cb, va, size, type, prot)
	const auto type = static_cast<int32_t>(a[3]);
	auto       prot = static_cast<int32_t>(a[4]);
	if (a[0] == 0 || !IsAmmRange(a[1], a[2]) || type < 11 || type > 20 || (prot & ~0x3f3) != 0) {
		return Ret(r, kErrInval);
	}
	prot |= (prot >> 1) & 0x141; // CPU, AMPR and ACP writes also grant reads
	const uint32_t record[4] = {0x326u | static_cast<uint32_t>(type) << 27 | static_cast<uint32_t>(prot) << 12,
	                            static_cast<uint32_t>(a[1] >> 14),
	                            0x40000000u | static_cast<uint32_t>((a[2] >> 12) & 0x1ffffffc) |
	                                static_cast<uint32_t>((a[1] >> 46) & 3),
	                            0x3fbu};
	AmmCmd m;
	m.kind = AmmKind::AllocatePaForPrt;
	m.va   = a[1];
	m.size = a[2];
	m.type = type;
	m.prot = prot;
	return Ret(r, AppendAmm(a[0], m, sizeof(record), record));
}
// KernelWriteRemapIntoPrtCommand / KernelWriteUnmapToPrtCommand (src/kernel/memory.cpp).
bool RemapIntoPrtRecord(uint32_t* record, uint64_t va, uint64_t old_va, uint64_t size, int prot, int prot_mask) {
	if (!IsAmmRange(va, size) || !IsAmmRange(old_va, size) || (prot & ~0x3f7) != 0 || prot_mask != 0x3f3) {
		return false;
	}
	record[0] = 0x8327u | static_cast<uint32_t>(prot) << 12;
	record[1] = static_cast<uint32_t>(va >> 14);
	record[2] = static_cast<uint32_t>(old_va >> 14);
	record[3] = static_cast<uint32_t>(size >> 14 << 5 | (old_va >> 46 & 3) << 2 | (va >> 46 & 3));
	return true;
}
bool UnmapToPrtRecord(uint32_t* record, uint64_t va, uint64_t size) {
	if (!IsAmmRange(va, size)) {
		return false;
	}
	record[0] = 0x228u;
	record[1] = static_cast<uint32_t>(va >> 14);
	record[2] = static_cast<uint32_t>(size >> 14 << 5 | (va >> 46 & 3));
	return true;
}
HLE(AmmCommandBufferRemapIntoPrt) { // (cb, va, old_va, size, prot, prot_mask)
	uint32_t   record[4];
	const auto prot = static_cast<int32_t>(a[4]);
	if (a[0] == 0 || (prot & 4) != 0 || !RemapIntoPrtRecord(record, a[1], a[2], a[3], prot, static_cast<int32_t>(a[5]))) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind   = AmmKind::RemapIntoPrt;
	m.va     = a[1];
	m.old_va = a[2];
	m.size   = a[3];
	m.prot   = prot;
	return Ret(r, AppendAmm(a[0], m, sizeof(record), record));
}
HLE(AmmCommandBufferUnmapToPrt) { // (cb, va, size): the range ends as MapAsPrt leaves it
	uint32_t record[3];
	if (a[0] == 0 || !UnmapToPrtRecord(record, a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind = AmmKind::MapAsPrt;
	m.va   = a[1];
	m.size = a[2];
	return Ret(r, AppendAmm(a[0], m, sizeof(record), record));
}
HLE(AmmCommandBufferUnmap) { // (cb, va, size)
	if (a[0] == 0 || !ValidAmmArgs(a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	AmmCmd m;
	m.kind = AmmKind::Unmap;
	m.va   = a[1];
	m.size = a[2];
	return Ret(r, AppendAmm(a[0], m, kAmmUnmapSize));
}
HLE(KernelWriteRemapIntoPrtCommand) { // (u32* record, va, old_va, size, prot, prot_mask, u64* record_size)
	uint32_t record[4];
	if (!RemapIntoPrtRecord(record, a[1], a[2], a[3], static_cast<int>(a[4]), static_cast<int>(a[5]))) {
		return Ret(r, kErrInval);
	}
	if (a[0] != 0) {
		WriteBytes(a[0], record, sizeof(record));
	}
	if (const uint64_t size_out = Read64(kyty_cpu_get_sp() + 8); size_out != 0) {
		Write64(size_out, sizeof(record));
	}
	return Ret(r, kOk);
}
HLE(KernelWriteUnmapToPrtCommand) { // (u32* record, va, size, u64* record_size)
	uint32_t record[3];
	if (!UnmapToPrtRecord(record, a[1], a[2])) {
		return Ret(r, kErrInval);
	}
	if (a[0] != 0) {
		WriteBytes(a[0], record, sizeof(record));
	}
	if (a[3] != 0) {
		Write64(a[3], sizeof(record));
	}
	return Ret(r, kOk);
}
// (search_start, search_end, size, align, usage, i64* dmem_offset): memory for the AMM to use
HLE(AmmGiveDirectMemory) {
	constexpr uint64_t kBlock = 0x200000;
	const auto         usage  = static_cast<int32_t>(a[4]);
	if (a[5] == 0 || a[2] == 0 || (a[2] & (kBlock - 1)) != 0 || (a[3] & (kBlock - 1)) != 0 || (usage != 0 && usage != 1)) {
		return Ret(r, kErrInval);
	}
	return Ret(r, AllocateDirect(a[0], a[1], a[2], a[3] != 0 ? a[3] : kBlock, 0, a[5]));
}
HLE(AmmGetVirtualAddressRanges) { // (u64* start, u64* end, u64* multimap_start, u64* multimap_end)
	const uint64_t end = kAmmBase + kAmmSize;
	if (a[0] != 0) Write64(a[0], kAmmBase);
	if (a[1] != 0) Write64(a[1], end);
	if (a[2] != 0) Write64(a[2], end);
	if (a[3] != 0) Write64(a[3], end);
	return Ret(r, kOk);
}
HLE(AmmGetUsageStatsData) { // ({u64 size_in_bytes, u16 pool entries, ..., u32 ring_idle_flags}*)
	if (a[0] == 0) {
		return Ret(r, kErrInval);
	}
	const uint64_t size = Read64(a[0]);
	if (size > 0x18) {
		return Ret(r, kErrInval);
	}
	uint8_t        out[0x18] = {};
	const uint16_t entries   = 512;
	const uint32_t idle      = 0x7;
	std::memcpy(out, &size, 8);
	std::memcpy(out + 8, &entries, 2);
	std::memcpy(out + 16, &idle, 4);
	return Ret(r, WriteBytes(a[0], out, size) ? kOk : kErrFault);
}
HLE(AmmSubmitCommandBuffer) { // (buffer, bytes, priority)
	return Ret(r, Queue(true, a[0], static_cast<uint32_t>(a[1]), static_cast<uint32_t>(a[2]), 0, 0));
}
HLE(AmmSubmitCommandBufferAndGetId) { // (buffer, bytes, priority, u32* id)
	if (a[3] == 0) {
		return Ret(r, kErrInval);
	}
	return Ret(r, Queue(true, a[0], static_cast<uint32_t>(a[1]), static_cast<uint32_t>(a[2]), 0, a[3]));
}
HLE(AmmSubmitCommandBufferAndGetResult) { // (buffer, bytes, priority, result*, u32* id)
	return Ret(r, Queue(true, a[0], static_cast<uint32_t>(a[1]), static_cast<uint32_t>(a[2]), a[3], a[4]));
}
HLE(AmmWaitCommandBufferCompletion) { // (id)
	return WaitSubmission(static_cast<uint32_t>(a[0]), false, r);
}
HLE(ReturnOk) {
	return Ret(r, kOk);
}

} // namespace

// The NIDs, as KytyPS5 registers them (src/libs/libAmpr.cpp, src/libs/libKernel.cpp).
const HandlerTable& AmprTable() {
	static const HandlerTable table = {
	    // libkernel Apr
	    {"WT-5NKy42fw", AprResolveFilepathsToIds},
	    {"ApkYaHb8Sek", AprGetFileStat},
	    {"WvEu7yl3Ivg", AprGetFileSize},
	    {"gEpBkcwxUjw", AprResolveFilepathsToIdsAndFileSizes},
	    {"i3HWvW35jao", AprResolveFilepathsWithPrefixToIds},
	    {"w5fcCG+t31g", AprResolveFilepathsWithPrefixToIdsAndFileSizes},
	    {"eYAh2vlCY-U", AprResolveFilepathsToIdsForEach},
	    {"QzB4O+bJQyA", AprResolveFilepathsToIdsAndFileSizesForEach},
	    {"VB-BtuIW8Xc", AprResolveFilepathsWithPrefixToIdsForEach},
	    {"C+Khtbbx2g8", AprResolveFilepathsWithPrefixToIdsAndFileSizesForEach},
	    {"ASoW5WE-UPo", AprSubmitCommandBufferAndGetResult},
	    {"rqwFKI4PAiM", AprWaitCommandBuffer},
	    {"eE4Szl8sil8", AprSubmitCommandBuffer},
	    {"qvMUCyyaCSI", AprSubmitCommandBufferAndGetId},
	    {"RPAHEYSOt1s", KernelWriteRemapIntoPrtCommand},
	    {"vnKYv2NuO5U", KernelWriteUnmapToPrtCommand},
	    // Ampr
	    {"8aI7R7WaOlc", CommandBufferConstructor},
	    {"a8uLzYY--tM", AprCommandBufferConstructor},
	    {"Qs1xtplKo0U", ReturnOk}, // AprCommandBufferDestructor
	    {"GuchCTefuZw", CommandBufferDestructor},
	    {"N-FSPA4S3nI", CommandBufferSetBuffer},
	    {"baQO9ez2gL4", CommandBufferReset},
	    {"ULvXMDz56po", CommandBufferClearBuffer},
	    {"VEDMaQmJZng", CommandBufferGetType},
	    {"RPCAhx-aabE", CommandBufferGetBufferBaseAddress},
	    {"gzndltBEzWc", CommandBufferGetNumCommands},
	    {"GmOguNIsuKk", CommandBufferConstructNop},
	    {"tNn5WBkta60", CommandBufferNop},
	    {"pFQ9UHpO52s", CommandBufferNopWithData},
	    {"4UkZbYKVF7c", CommandBufferConstructMarker},
	    {"sWbST0oQKsc", CommandBufferSetMarkerWithColor},
	    {"4quckD2y7Pg", CommandBufferSetMarker},
	    {"f12ObAMEi9A", CommandBufferSetMarkerWithColor}, // PushMarkerWithColor
	    {"dXPaz65HNmk", CommandBufferSetMarker},          // PushMarker
	    {"mv0O8Zg0woU", CommandBufferPopMarker},
	    {"DLfoNxTFNVk", CommandBufferWaitOnAddress},
	    {"V7GQTEeUfhw", CommandBufferWaitOnAddress},
	    {"cQb8Zr8Q0Y0", CommandBufferWaitOnCounter},
	    {"j0+3uJMxYJY", CommandBufferWriteAddress},
	    {"sJXyWHjP-F8", CommandBufferWriteAddress}, // OnCompletion
	    {"jK+yuYCI7MA", CommandBufferWriteCounter},
	    {"3wn42MWTzTs", CommandBufferWriteCounterOnCompletion},
	    {"bt3LHR9xjK4", CommandBufferWriteAddressFrom}, // FromTimeCounter
	    {"FI2JD0jAHCs", CommandBufferWriteAddressFrom}, // FromTimeCounterOnCompletion
	    {"t4ExS+SwLjs", CommandBufferWriteAddressFrom}, // FromCounter
	    {"gSF5OsXdfIg", CommandBufferWriteAddressFrom}, // FromCounterOnCompletion
	    {"enZm-6GjWqw", CommandBufferWriteAddressFrom}, // FromCounterPair
	    {"ZLWtNUP6R5E", CommandBufferWriteAddressFrom}, // FromCounterPairOnCompletion
	    {"vWU-odnS+fU", MeasureReadFile},
	    {"sSAUCCU1dv4", MeasureKernelEvent},
	    {"Zi3dBUjgyXI", MeasureKernelEvent},
	    {"C+IEj+BsAFM", MeasureWriteAddress},
	    {"x7SQEXfeovg", MeasureFixed32}, // WriteAddressFromTimeCounterOnCompletion
	    {"32AcaTaBPSY", MeasureFixed32}, // WriteAddressFromCounterOnCompletion
	    {"vxC58+DRk-U", MeasureFixed32}, // WriteAddressFromCounterPairOnCompletion
	    {"4muPEJ-x5N8", MeasureWriteCounterOnCompletion},
	    {"0BMj1hgG+kE", MeasureWaitOnAddress},
	    {"jIlc4p5dSD0", MeasureWaitOnAddress},
	    {"ClnsFLLLcss", MeasureWaitOnCounter},
	    {"4fgtGfXDrFc", MeasureWriteAddress},
	    {"gAtc79UTt5E", MeasureFixed32},
	    {"JYd9g9L+TmE", MeasureFixed32},
	    {"2Hw8gjMdwSY", MeasureFixed32},
	    {"I-Qm+MEso5c", MeasureWriteCounter},
	    {"6hbai6KIXkk", MeasureAmmMap},
	    {"m+fYyX8oFqw", MeasureAmmMap}, // WithGpuMaskId
	    {"ZFDZoN9IbVU", MeasureAmmMapDirect},
	    {"KUjtdPZJo5I", MeasureAmmMapDirect}, // WithGpuMaskId
	    {"Ayg6PIon2wA", MeasureAmmUnmap},
	    {"NNIZ-FMyz3M", MeasureNop},
	    {"Xp85BP3+BBI", MeasureNopWithData},
	    {"qesF88X4DRg", MeasureReadFileGather},
	    {"7nXGDGMXSqo", MeasureReadFileScatter},
	    {"DXmgc5op8Yw", MeasureReadFileGatherScatter},
	    {"rddQYXM0CjM", MeasurePopMarker},
	    {"kdFImtTD0hc", MeasureAprMapBegin},
	    {"qvbdJc7bG+s", MeasureAprMapDirectBegin},
	    {"iwTNhyaemnw", MeasurePopMarker},
	    {"tmfr97+ED5I", MeasureMarkerWithColor},
	    {"VGkEj4d6-Kg", MeasureMarker},
	    {"3OfeY4pzDV0", MeasureMarkerWithColor},
	    {"0RdLmAh7WVo", MeasureMarker},
	    {"pbnNnahE8vk", MeasurePopMarker},
	    {"tZDDEo2tE5k", CommandBufferGetSize},
	    {"GnxKOHEawhk", CommandBufferGetCurrentOffset},
	    {"H896Pt-yB4I", CommandBufferWriteKernelEventQueue},
	    {"o67gODLFpls", CommandBufferWriteKernelEventQueue},
	    {"mQ16-QdKv7k", AprCommandBufferReadFile},
	    {"mZSbNJVJpV8", AprCommandBufferReadFileGather},
	    {"Jg-AgkdJHkk", AprCommandBufferReadFileScatter},
	    {"BVmR1H8l+XI", AprCommandBufferReadFileGatherScatter},
	    {"YPxkUDhgoNI", AprCommandBufferResetGatherScatterState},
	    {"Eul7AGEpjLo", AprCommandBufferMapBegin},
	    {"bFEs0Gs6D2A", AprCommandBufferMapDirectBegin},
	    {"X169CE6G3Y4", AprCommandBufferMapEnd},
	    {"Q07J7XpvhrU", AmmGiveDirectMemory},
	    {"wkQR9+xTFKY", AmmGetVirtualAddressRanges},
	    {"KqiWXLgCVe0", AmmGetUsageStatsData},
	    {"touqMEt6qXQ", ReturnOk}, // AmmSetPageTablePoolOccupancyNotificationThreshold
	    {"EDq5bqCqYpA", ReturnOk}, // AmmCommandBufferConstructor
	    {"pvUFDOHilnE", ReturnOk}, // AmmCommandBufferDestructor
	    {"JEVYGhDc97M", AmmCommandBufferMap},
	    {"ojBkmG7+CgE", AmmCommandBufferMap}, // WithGpuMaskId
	    {"8TBE+9XCZbI", AmmCommandBufferMapDirect},
	    {"kOfZlhbVAkc", AmmCommandBufferMapDirect}, // WithGpuMaskId
	    {"ZJCgt+aPHAU", AmmCommandBufferMapAsPrt},
	    {"d3lKWPM6odc", AmmCommandBufferAllocatePaForPrt},
	    {"0Xo9g4goDXU", AmmCommandBufferRemapIntoPrt},
	    {"3A2X6OCHtnA", AmmCommandBufferUnmapToPrt},
	    {"M-VFI2DJWQA", AmmCommandBufferUnmap},
	    {"lwS-7y3jcBI", AmmSubmitCommandBuffer},
	    {"NnKhlMJtIsI", AmmSubmitCommandBufferAndGetId},
	    {"OJf3vCckPAM", AmmSubmitCommandBufferAndGetResult},
	    {"HXymib4T8gc", AmmWaitCommandBufferCompletion},
	};
	return table;
}

void ResetAmpr() {
	g_files.clear();
	g_file_ids.clear();
	g_missing_logged = 0;
	g_buffers.clear();
	g_aliases.clear();
	g_counters = {};
	for (Engine* e: {&g_apr, &g_amm}) {
		for (auto& q: e->queues) {
			q.clear();
		}
		e->reading = nullptr;
	}
	g_submissions.clear();
	g_next_submission = 1;
	g_queued          = 0;
	g_reads.clear();
}

void PumpBackground() {
	PumpAll();
}

bool TakeBackgroundRead(uint32_t* id, std::string* path, uint64_t* offset, uint64_t* length) {
	for (auto& rd: g_reads) {
		if (!rd.taken) {
			rd.taken = true;
			*id      = rd.id;
			*path    = rd.path;
			*offset  = rd.offset;
			*length  = rd.length;
			return true;
		}
	}
	return false;
}

bool CompleteBackgroundRead(uint32_t id, const uint8_t* data, uint64_t size, bool ok) {
	auto it = std::find_if(g_reads.begin(), g_reads.end(), [&](const BackgroundRead& rd) { return rd.id == id; });
	if (it == g_reads.end()) {
		return false;
	}
	const BackgroundRead rd = *it;
	g_reads.erase(it);
	const uint64_t n = ok ? std::min(size, rd.length) : 0;
	if (Submission* s = rd.engine->reading; s != nullptr) {
		if (!ok) {
			s->error = kErrIo;
		} else if (n != 0 && !WriteBytes(rd.dest, data, n)) {
			s->error = kErrFault;
		}
		s->done += n;
		s->eof = s->eof || n < rd.length;
	}
	rd.engine->reading = nullptr;
	PumpAll();
	return true;
}

} // namespace WebHle
