// Json2 (src/libs/libJson2.cpp): sce::Json, the JSON library of the PSN web APIs, which many games
// also use for their own data.
//
// The library is C++: a game constructs sce::Json::Value, String, Array and Object in its own
// memory and calls their members. The layouts are KytyPS5's: a Value is 32 bytes (parent, root
// parameter, an 8-byte payload, and its type at 28), and a String, Array or Object is one pointer to
// its contents. KytyPS5 keeps those contents in host objects. Here the pointers a game is handed (a
// value inside an object or array, the characters of a string, an array iterator) have to be guest
// pointers, so the contents live in guest memory:
//  - a string is a block {length, capacity, characters, NUL}, and c_str() points into it;
//  - an array is a block {size, capacity, Value* elements[capacity]}, and iterators point into it;
//  - an object is a guest word whose address names its sorted key -> Value* map, kept here (no
//    function hands a game a pointer into an object's map).
// Values inside arrays and objects are 32-byte guest blocks, as KytyPS5's are heap objects. The
// parser classifies numbers as nlohmann::json does for KytyPS5: integers without a sign are
// unsigned, negative ones signed, and the rest real.
//
// Where KytyPS5 resets a value's parent and root parameter on assignment (Value::operator=, set*),
// this keeps them, as the value keeps its place in its tree. Serializing escapes strings and writes
// reals so that they read back the same.

#include "hle_internal.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace WebHle {
namespace {

constexpr uint64_t kOk = 0;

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

// A double argument: the low half of xmm`reg`, as its bits.
uint64_t XmmBits(int reg) {
	KytyCpuContext ctx {};
	kyty_cpu_save(&ctx);
	uint64_t v = 0;
	std::memcpy(&v, ctx.xmm[reg], sizeof(v));
	return v;
}
bool ZeroGuest(uint64_t addr, uint64_t size) {
	const std::vector<uint8_t> zeros(size);
	return WriteBytes(addr, zeros.data(), size);
}
// A NUL-terminated guest string, read a chunk at a time, at most `max` bytes.
std::string CString(uint64_t addr, size_t max = 64u << 20) {
	std::string s;
	char        chunk[256];
	while (addr != 0 && s.size() < max) {
		// A chunk stops at a page boundary, so that one ending in unmapped memory still reads.
		const size_t n = std::min<size_t>(sizeof(chunk), 0x1000 - (addr & 0xfff));
		if (kyty_cpu_read(addr, chunk, n) != 0) {
			break;
		}
		const void* nul = std::memchr(chunk, 0, n);
		s.append(chunk, nul != nullptr ? static_cast<const char*>(nul) - chunk : n);
		if (nul != nullptr) {
			break;
		}
		addr += n;
	}
	if (s.size() > max) {
		s.resize(max);
	}
	return s;
}

constexpr uint32_t kErrParse           = 0x80848101; // JSON_ERROR_PARSE_INVALID_CHAR
constexpr uint32_t kErrInvalidArgument = 0x80848120;

// How deep values nest before copying, freeing and writing them stop descending (the parser
// rejects deeper documents), so that the browser's stack holds.
constexpr int kMaxDepth = 96;

// --- Guest memory for the contents: power-of-two blocks from the object heap, reused when freed ---

constexpr int kMinClass = 6;  // 64 bytes
constexpr int kMaxClass = 29; // 512 MiB

std::unordered_map<uint64_t, int>             g_block_class; // every block handed out, by address
std::unordered_set<uint64_t>                  g_free_set;
std::array<std::vector<uint64_t>, kMaxClass + 1> g_free_blocks;

bool Owned(uint64_t b) {
	return b != 0 && g_block_class.count(b) != 0 && g_free_set.count(b) == 0;
}
// A zeroed block of at least `size` bytes, or 0 when the object heap is full.
uint64_t Alloc(uint64_t size) {
	int cls = kMinClass;
	while (cls < kMaxClass && (1ull << cls) < size) {
		cls++;
	}
	if ((1ull << cls) < size) {
		return 0;
	}
	auto& free = g_free_blocks[cls];
	if (!free.empty()) {
		const uint64_t b = free.back();
		free.pop_back();
		g_free_set.erase(b);
		ZeroGuest(b, size);
		return b;
	}
	const uint64_t b = AllocObject(1ull << cls);
	if (b != 0) {
		g_block_class[b] = cls;
	}
	return b;
}
void Free(uint64_t b) {
	const auto it = g_block_class.find(b);
	if (it != g_block_class.end() && g_free_set.insert(b).second) {
		g_free_blocks[it->second].push_back(b);
	}
}

// --- Values: {parent, root parameter, payload, padding, type} ---

enum : uint32_t {
	kNull = 0,
	kBoolean,
	kInteger,
	kUInteger,
	kReal,
	kString,
	kArray,
	kObject,
};
constexpr uint64_t kValueSize   = 32;
constexpr uint64_t kPayloadOffs = 16;
constexpr uint64_t kTypeOffs    = 28;

uint32_t TypeOf(uint64_t v) {
	return v != 0 ? Read32(v + kTypeOffs) : kNull;
}
uint64_t PayloadOf(uint64_t v) {
	return v != 0 ? Read64(v + kPayloadOffs) : 0;
}
void Store(uint64_t v, uint32_t type, uint64_t payload) {
	Write64(v + kPayloadOffs, payload);
	Write32(v + kTypeOffs, type);
}
// A new null value inside an array or object.
uint64_t NewNode(uint64_t parent) {
	const uint64_t v = Alloc(kValueSize);
	if (v != 0) {
		Write64(v, parent);
	}
	return v;
}

// --- Strings: a String is {block}; the block is {length, capacity, characters, NUL} ---

uint64_t NewStringBlock(const std::string& s) {
	const uint64_t cap = std::max<uint64_t>(s.size(), 15);
	const uint64_t b   = Alloc(16 + cap + 1);
	if (b != 0) {
		Write64(b, s.size());
		Write64(b + 8, cap);
		WriteBytes(b + 16, s.data(), s.size());
	}
	return b;
}
std::string BlockText(uint64_t b) {
	if (b == 0) {
		return {};
	}
	const uint64_t len = std::min(Read64(b), Read64(b + 8));
	std::string    s(std::min<uint64_t>(len, 512u << 20), '\0');
	if (!s.empty() && kyty_cpu_read(b + 16, s.data(), s.size()) != 0) {
		s.clear();
	}
	return s;
}
// The text of a String.
std::string Text(uint64_t str) {
	return str != 0 ? BlockText(Read64(str)) : std::string();
}
uint64_t TextLength(uint64_t str) {
	const uint64_t b = str != 0 ? Read64(str) : 0;
	return Owned(b) ? std::min(Read64(b), Read64(b + 8)) : 0;
}
void SetText(uint64_t str, const std::string& s) {
	if (str == 0) {
		return;
	}
	const uint64_t b = Read64(str);
	if (Owned(b) && Read64(b + 8) >= s.size()) {
		const char nul = 0;
		Write64(b, s.size());
		WriteBytes(b + 16, s.data(), s.size());
		WriteBytes(b + 16 + s.size(), &nul, 1);
		return;
	}
	Free(b);
	Write64(str, NewStringBlock(s));
}
// A String of our own (a value's payload) holding `s`.
uint64_t NewString(const std::string& s) {
	const uint64_t str = Alloc(8);
	if (str != 0) {
		Write64(str, NewStringBlock(s));
	}
	return str;
}
void DeleteString(uint64_t str) {
	if (Owned(str)) {
		Free(Read64(str));
		Free(str);
	}
}

// --- Arrays: an Array is {block}; the block is {size, capacity, Value* elements[capacity]} ---

uint64_t NewArrayBlock(uint64_t cap) {
	const uint64_t b = Alloc(16 + 8 * cap);
	if (b != 0) {
		Write64(b + 8, cap);
	}
	return b;
}
uint64_t ArrayCount(uint64_t arr) {
	const uint64_t b = arr != 0 ? Read64(arr) : 0;
	return Owned(b) ? std::min(Read64(b), Read64(b + 8)) : 0;
}
std::vector<uint64_t> Elements(uint64_t arr) {
	const uint64_t        n = ArrayCount(arr);
	std::vector<uint64_t> v(n);
	if (n != 0 && kyty_cpu_read(Read64(arr) + 16, v.data(), 8 * n) != 0) {
		v.clear();
	}
	return v;
}
void DeleteNode(uint64_t node, int depth);
void Append(uint64_t arr, uint64_t node) {
	if (arr == 0 || node == 0) {
		DeleteNode(node, 0);
		return;
	}
	uint64_t       b    = Read64(arr);
	const bool     ours = Owned(b);
	const uint64_t size = ours ? Read64(b) : 0;
	const uint64_t cap  = ours ? Read64(b + 8) : 0;
	if (!ours || size >= cap) {
		const uint64_t nb = NewArrayBlock(std::max<uint64_t>(4, cap * 2));
		if (nb == 0) {
			DeleteNode(node, 0);
			return;
		}
		if (size != 0) {
			std::vector<uint64_t> old(size);
			kyty_cpu_read(b + 16, old.data(), 8 * size);
			WriteBytes(nb + 16, old.data(), 8 * size);
		}
		if (ours) {
			Free(b);
		}
		b = nb;
		Write64(arr, b);
	}
	Write64(b + 16 + 8 * size, node);
	Write64(b, size + 1);
}
// Frees an array's elements and block; the Array is left empty.
void DestroyArray(uint64_t arr, int depth) {
	if (arr == 0) {
		return;
	}
	for (const uint64_t e: Elements(arr)) {
		DeleteNode(e, depth);
	}
	Free(Read64(arr));
	Write64(arr, 0);
}

// --- Objects: an Object is {word}; the word's address names its map here ---

using Members = std::map<std::string, uint64_t>;
std::unordered_map<uint64_t, Members> g_objects;

Members* MembersOf(uint64_t obj, bool create) {
	if (obj == 0) {
		return nullptr;
	}
	const auto it = g_objects.find(Read64(obj));
	if (it != g_objects.end()) {
		return &it->second;
	}
	if (!create) {
		return nullptr;
	}
	const uint64_t w = Alloc(8);
	if (w == 0) {
		return nullptr;
	}
	Write64(obj, w);
	return &g_objects[w];
}
// Frees an object's members and map; the Object is left empty.
void DestroyObject(uint64_t obj, int depth) {
	if (obj == 0) {
		return;
	}
	const uint64_t w  = Read64(obj);
	const auto     it = g_objects.find(w);
	if (it != g_objects.end()) {
		const Members members = std::move(it->second);
		g_objects.erase(it);
		for (const auto& [key, node]: members) {
			DeleteNode(node, depth);
		}
		Free(w);
	}
	Write64(obj, 0);
}

// --- Values, deep ---

void ReleasePayload(uint32_t type, uint64_t payload, int depth) {
	if (depth >= kMaxDepth || !Owned(payload)) {
		return;
	}
	switch (type) {
		case kString: DeleteString(payload); break;
		case kArray:
			DestroyArray(payload, depth + 1);
			Free(payload);
			break;
		case kObject:
			DestroyObject(payload, depth + 1);
			Free(payload);
			break;
		default: break;
	}
}
// Frees what a value holds and makes it null, parent and root parameter included.
void ClearValue(uint64_t v, int depth = 0) {
	if (v != 0) {
		ReleasePayload(TypeOf(v), PayloadOf(v), depth);
		ZeroGuest(v, kValueSize);
	}
}
void DeleteNode(uint64_t node, int depth) {
	if (Owned(node)) {
		ClearValue(node, depth);
		Free(node);
	}
}
// Gives the value at `v` a new type and payload, keeping its parent and root parameter.
void Replace(uint64_t v, uint32_t type, uint64_t payload) {
	if (v == 0) {
		ReleasePayload(type, payload, 0);
		return;
	}
	const uint64_t parent = Read64(v), root = Read64(v + 8);
	ClearValue(v);
	Write64(v, parent);
	Write64(v + 8, root);
	Store(v, type, payload);
}

uint64_t CopyArray(uint64_t arr, uint64_t owner, int depth);
uint64_t CopyObject(uint64_t obj, uint64_t owner, int depth);

// A deep copy of the payload of `src` (of type `type`) for a value at `owner`, which becomes the
// parent of the copied children.
uint64_t CopyPayload(uint64_t src, uint32_t type, uint64_t owner, int depth) {
	const uint64_t p = PayloadOf(src);
	switch (type) {
		case kBoolean: return (p & 0xff) != 0 ? 1 : 0;
		case kInteger:
		case kUInteger:
		case kReal: return p;
		case kString: return NewString(Text(p));
		case kArray: return CopyArray(p, owner, depth);
		case kObject: return CopyObject(p, owner, depth);
		default: return 0;
	}
}
// A new value inside an array or object, holding a copy of `src`.
uint64_t CloneNode(uint64_t src, uint64_t parent, int depth) {
	const uint64_t node = NewNode(parent);
	if (node != 0) {
		const uint32_t type = depth < kMaxDepth ? TypeOf(src) : kNull;
		Store(node, type, CopyPayload(src, type, node, depth + 1));
	}
	return node;
}
// A new Array of our own holding copies of the elements of `arr`.
uint64_t CopyArray(uint64_t arr, uint64_t owner, int depth) {
	const std::vector<uint64_t> elems = Elements(arr);
	const uint64_t              na    = Alloc(8);
	const uint64_t              b     = na != 0 ? NewArrayBlock(std::max<uint64_t>(elems.size(), 4)) : 0;
	if (b == 0) {
		Free(na);
		return 0;
	}
	Write64(na, b);
	uint64_t n = 0;
	for (const uint64_t e: elems) {
		if (const uint64_t c = CloneNode(e, owner, depth); c != 0) {
			Write64(b + 16 + 8 * n++, c);
		}
	}
	Write64(b, n);
	return na;
}
// A new Object of our own holding copies of the members of `obj`.
uint64_t CopyObject(uint64_t obj, uint64_t owner, int depth) {
	std::vector<std::pair<std::string, uint64_t>> src;
	if (const Members* m = MembersOf(obj, false); m != nullptr) {
		src.assign(m->begin(), m->end());
	}
	const uint64_t no  = Alloc(8);
	Members*       dst = MembersOf(no, true); // stays valid: g_objects keeps its elements in place
	if (dst == nullptr) {
		Free(no);
		return 0;
	}
	for (const auto& [key, e]: src) {
		if (const uint64_t c = CloneNode(e, owner, depth); c != 0) {
			(*dst)[key] = c;
		}
	}
	return no;
}
// dst = src, with dst keeping its place in its tree. Safe when src is inside dst.
void AssignValue(uint64_t dst, uint64_t src) {
	if (dst == 0 || src == 0 || dst == src) {
		return;
	}
	const uint32_t type = TypeOf(src);
	Replace(dst, type, CopyPayload(src, type, dst, 0));
}
// The payload of a new value of `type` with nothing in it.
uint64_t EmptyPayload(uint32_t type) {
	switch (type) {
		case kString: return NewString("");
		case kArray:
		case kObject: return Alloc(8); // the block or map comes with the first element
		default: return 0;
	}
}

// --- What a getter returns for a value of another type, reset each time one is handed out:
// a null Value, an empty String (with its block), Array and Object, and a zero ---

constexpr uint64_t kStaticNull   = 0;
constexpr uint64_t kStaticString = 32;
constexpr uint64_t kStaticArray  = 40;
constexpr uint64_t kStaticObject = 48;
constexpr uint64_t kStaticZero   = 56;
constexpr uint64_t kStaticBlock  = 64; // {0, 0, NUL}
uint64_t           g_statics     = 0;

uint64_t Static(uint64_t offset) {
	if (g_statics == 0) {
		g_statics = AllocObject(128);
	} else {
		// A game may have changed them through a pointer it was handed.
		ReleasePayload(TypeOf(g_statics), PayloadOf(g_statics), 0);
		if (const uint64_t b = Read64(g_statics + kStaticString); b != g_statics + kStaticBlock) {
			Free(b);
		}
		DestroyArray(g_statics + kStaticArray, 0);
		DestroyObject(g_statics + kStaticObject, 0);
		ZeroGuest(g_statics, 128);
	}
	if (g_statics == 0) {
		return 0;
	}
	Write64(g_statics + kStaticString, g_statics + kStaticBlock);
	return g_statics + offset;
}
uint64_t NullValue() {
	return Static(kStaticNull);
}

uint64_t Lookup(uint64_t obj, const std::string& key, bool create) {
	Members* m = MembersOf(obj, create);
	if (m == nullptr) {
		return NullValue();
	}
	if (const auto it = m->find(key); it != m->end()) {
		return it->second;
	}
	if (!create) {
		return NullValue();
	}
	const uint64_t node = NewNode(0);
	if (node == 0) {
		return NullValue();
	}
	(*m)[key] = node;
	return node;
}

// --- Parsing: a document becomes a tree here first, so that a bad one changes nothing ---

struct Node {
	uint32_t                                  type = kNull;
	uint64_t                                  bits = 0; // a boolean, an integer or a double's bits
	std::string                               text;
	std::vector<Node>                         items;
	std::vector<std::pair<std::string, Node>> members;
};

class Parser {
public:
	Parser(const char* p, const char* end): m_p(p), m_end(end) {}

	bool Document(Node* out) {
		SkipSpace();
		if (!Value(out, 0)) {
			return false;
		}
		SkipSpace();
		return m_p == m_end;
	}

private:
	void SkipSpace() {
		while (m_p < m_end && (*m_p == ' ' || *m_p == '\t' || *m_p == '\n' || *m_p == '\r')) {
			m_p++;
		}
	}
	bool Literal(const char* word) {
		const size_t n = std::strlen(word);
		if (static_cast<size_t>(m_end - m_p) < n || std::memcmp(m_p, word, n) != 0) {
			return false;
		}
		m_p += n;
		return true;
	}
	bool Hex4(uint32_t* out) {
		if (m_end - m_p < 4) {
			return false;
		}
		uint32_t v = 0;
		for (int i = 0; i < 4; i++) {
			const char c = *m_p++;
			v <<= 4;
			if (c >= '0' && c <= '9') {
				v |= static_cast<uint32_t>(c - '0');
			} else if (c >= 'a' && c <= 'f') {
				v |= static_cast<uint32_t>(c - 'a' + 10);
			} else if (c >= 'A' && c <= 'F') {
				v |= static_cast<uint32_t>(c - 'A' + 10);
			} else {
				return false;
			}
		}
		*out = v;
		return true;
	}
	static void Utf8(uint32_t cp, std::string* out) {
		if (cp < 0x80) {
			out->push_back(static_cast<char>(cp));
		} else if (cp < 0x800) {
			out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
			out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
		} else if (cp < 0x10000) {
			out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
			out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
			out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
		} else {
			out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
			out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
			out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
			out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
		}
	}
	bool String(std::string* out) {
		m_p++; // the opening quote
		while (m_p < m_end) {
			const auto c = static_cast<unsigned char>(*m_p++);
			if (c == '"') {
				return true;
			}
			if (c < 0x20) {
				return false;
			}
			if (c != '\\') {
				out->push_back(static_cast<char>(c));
				continue;
			}
			if (m_p >= m_end) {
				return false;
			}
			switch (*m_p++) {
				case '"': out->push_back('"'); break;
				case '\\': out->push_back('\\'); break;
				case '/': out->push_back('/'); break;
				case 'b': out->push_back('\b'); break;
				case 'f': out->push_back('\f'); break;
				case 'n': out->push_back('\n'); break;
				case 'r': out->push_back('\r'); break;
				case 't': out->push_back('\t'); break;
				case 'u': {
					uint32_t cp = 0;
					if (!Hex4(&cp) || (cp >= 0xdc00 && cp <= 0xdfff)) {
						return false;
					}
					if (cp >= 0xd800 && cp <= 0xdbff) {
						uint32_t low = 0;
						if (!Literal("\\u") || !Hex4(&low) || low < 0xdc00 || low > 0xdfff) {
							return false;
						}
						cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
					}
					Utf8(cp, out);
					break;
				}
				default: return false;
			}
		}
		return false;
	}
	bool Number(Node* out) {
		const char* start    = m_p;
		bool        negative = false, integral = true;
		auto        digits   = [&]() {
			const char* d = m_p;
			while (m_p < m_end && *m_p >= '0' && *m_p <= '9') {
				m_p++;
			}
			return m_p > d;
		};
		if (m_p < m_end && *m_p == '-') {
			negative = true;
			m_p++;
		}
		if (m_p < m_end && *m_p == '0') {
			m_p++;
		} else if (!digits()) {
			return false;
		}
		if (m_p < m_end && *m_p == '.') {
			integral = false;
			m_p++;
			if (!digits()) {
				return false;
			}
		}
		if (m_p < m_end && (*m_p == 'e' || *m_p == 'E')) {
			integral = false;
			m_p++;
			if (m_p < m_end && (*m_p == '+' || *m_p == '-')) {
				m_p++;
			}
			if (!digits()) {
				return false;
			}
		}
		const std::string text(start, m_p);
		if (integral) {
			errno = 0;
			char* end = nullptr;
			if (negative) {
				const long long v = std::strtoll(text.c_str(), &end, 10);
				if (errno == 0) {
					out->type = kInteger;
					out->bits = static_cast<uint64_t>(v);
					return true;
				}
			} else {
				const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
				if (errno == 0) {
					out->type = kUInteger;
					out->bits = v;
					return true;
				}
			}
		}
		const double d = std::strtod(text.c_str(), nullptr); // out of range for its integer type, as nlohmann does
		out->type      = kReal;
		std::memcpy(&out->bits, &d, sizeof(d));
		return true;
	}
	bool Value(Node* out, int depth) {
		if (depth > kMaxDepth - 2 || m_p >= m_end) {
			return false;
		}
		switch (*m_p) {
			case '{': {
				m_p++;
				out->type = kObject;
				SkipSpace();
				if (m_p < m_end && *m_p == '}') {
					m_p++;
					return true;
				}
				while (true) {
					SkipSpace();
					std::string key;
					if (m_p >= m_end || *m_p != '"' || !String(&key)) {
						return false;
					}
					SkipSpace();
					if (m_p >= m_end || *m_p++ != ':') {
						return false;
					}
					SkipSpace();
					Node value;
					if (!Value(&value, depth + 1)) {
						return false;
					}
					out->members.emplace_back(std::move(key), std::move(value));
					SkipSpace();
					if (m_p >= m_end) {
						return false;
					}
					const char c = *m_p++;
					if (c == '}') {
						return true;
					}
					if (c != ',') {
						return false;
					}
				}
			}
			case '[': {
				m_p++;
				out->type = kArray;
				SkipSpace();
				if (m_p < m_end && *m_p == ']') {
					m_p++;
					return true;
				}
				while (true) {
					SkipSpace();
					out->items.emplace_back();
					if (!Value(&out->items.back(), depth + 1)) {
						return false;
					}
					SkipSpace();
					if (m_p >= m_end) {
						return false;
					}
					const char c = *m_p++;
					if (c == ']') {
						return true;
					}
					if (c != ',') {
						return false;
					}
				}
			}
			case '"': out->type = kString; return String(&out->text);
			case 't': out->type = kBoolean, out->bits = 1; return Literal("true");
			case 'f': out->type = kBoolean, out->bits = 0; return Literal("false");
			case 'n': out->type = kNull; return Literal("null");
			default: return Number(out);
		}
	}

	const char* m_p;
	const char* m_end;
};

// The payload of a parsed node for a value at `owner`.
uint64_t Build(const Node& n, uint64_t owner) {
	switch (n.type) {
		case kBoolean:
		case kInteger:
		case kUInteger:
		case kReal: return n.bits;
		case kString: return NewString(n.text);
		case kArray: {
			const uint64_t na = Alloc(8);
			const uint64_t b  = na != 0 ? NewArrayBlock(std::max<uint64_t>(n.items.size(), 4)) : 0;
			if (b == 0) {
				Free(na);
				return 0;
			}
			Write64(na, b);
			uint64_t count = 0;
			for (const Node& item: n.items) {
				if (const uint64_t node = NewNode(owner); node != 0) {
					Store(node, item.type, Build(item, node));
					Write64(b + 16 + 8 * count++, node);
				}
			}
			Write64(b, count);
			return na;
		}
		case kObject: {
			const uint64_t no = Alloc(8);
			Members*       m  = MembersOf(no, true);
			if (m == nullptr) {
				Free(no);
				return 0;
			}
			for (const auto& [key, item]: n.members) {
				const uint64_t node = NewNode(owner);
				if (node == 0) {
					continue;
				}
				Store(node, item.type, Build(item, node));
				// A later member with the same name replaces the earlier one, as in nlohmann::json.
				if (const auto it = m->find(key); it != m->end()) {
					DeleteNode(it->second, 0);
				}
				(*m)[key] = node;
			}
			return no;
		}
		default: return 0;
	}
}

// --- Serializing ---

void Quote(const std::string& s, std::string* out) {
	out->push_back('"');
	for (const char ch: s) {
		const auto c = static_cast<unsigned char>(ch);
		switch (c) {
			case '"': out->append("\\\""); break;
			case '\\': out->append("\\\\"); break;
			case '\b': out->append("\\b"); break;
			case '\f': out->append("\\f"); break;
			case '\n': out->append("\\n"); break;
			case '\r': out->append("\\r"); break;
			case '\t': out->append("\\t"); break;
			default:
				if (c < 0x20) {
					char esc[8];
					std::snprintf(esc, sizeof(esc), "\\u%04x", c);
					out->append(esc);
				} else {
					out->push_back(ch);
				}
				break;
		}
	}
	out->push_back('"');
}
std::string RealText(double d) {
	if (!std::isfinite(d)) {
		return "null";
	}
	char buf[40];
	for (int precision = 15; precision <= 17; precision++) {
		std::snprintf(buf, sizeof(buf), "%.*g", precision, d);
		if (std::strtod(buf, nullptr) == d) {
			break;
		}
	}
	std::string s = buf;
	if (s.find_first_of(".eE") == std::string::npos) {
		s += ".0"; // so that it reads back as a real
	}
	return s;
}
void Serialize(uint64_t v, std::string* out, int depth = 0) {
	const uint32_t type = depth < kMaxDepth ? TypeOf(v) : kNull;
	const uint64_t p    = PayloadOf(v);
	switch (type) {
		case kBoolean: out->append((p & 0xff) != 0 ? "true" : "false"); break;
		case kInteger: out->append(std::to_string(static_cast<int64_t>(p))); break;
		case kUInteger: out->append(std::to_string(p)); break;
		case kReal: {
			double d = 0;
			std::memcpy(&d, &p, sizeof(d));
			out->append(RealText(d));
			break;
		}
		case kString: Quote(Text(p), out); break;
		case kArray: {
			out->push_back('[');
			bool first = true;
			for (const uint64_t e: Elements(p)) {
				if (!first) {
					out->push_back(',');
				}
				first = false;
				Serialize(e, out, depth + 1);
			}
			out->push_back(']');
			break;
		}
		case kObject: {
			std::vector<std::pair<std::string, uint64_t>> members;
			if (const Members* m = MembersOf(p, false); m != nullptr) {
				members.assign(m->begin(), m->end());
			}
			out->push_back('{');
			bool first = true;
			for (const auto& [key, e]: members) {
				if (!first) {
					out->push_back(',');
				}
				first = false;
				Quote(key, out);
				out->push_back(':');
				Serialize(e, out, depth + 1);
			}
			out->push_back('}');
			break;
		}
		default: out->append("null"); break;
	}
}

// --- The functions ---

// MemAllocator, Initializer and InitParameter2: the allocator a game hands in isn't used, as in
// KytyPS5 (the contents come from the object heap).
HLE(ReturnSelf) {
	return Ret64(r, a[0]);
}
HLE(Nothing) {
	return Ret64(r, 0);
}
HLE(Ok) {
	return Ret(r, kOk);
}
HLE(InitParameter2Ctor) {
	ZeroGuest(a[0], 40);
	return Ret64(r, a[0]);
}
HLE(InitParameter2SetAllocator) {
	if (a[0] != 0) {
		Write64(a[0], a[1]);
		Write64(a[0] + 8, a[2]);
	}
	return Ret64(r, 0);
}
HLE(InitParameter2SetFileBufferSize) {
	if (a[0] != 0) {
		Write64(a[0] + 16, a[1]);
	}
	return Ret64(r, 0);
}
HLE(InitParameter2SetSpecialFloatFormatType) {
	if (a[0] != 0) {
		Write32(a[0] + 24, static_cast<uint32_t>(a[1]));
	}
	return Ret64(r, 0);
}

// Value constructors (this, ...) -> this.
HLE(ValueCtor) {
	ZeroGuest(a[0], kValueSize);
	return Ret64(r, a[0]);
}
HLE(ValueCopyCtor) {
	ZeroGuest(a[0], kValueSize);
	AssignValue(a[0], a[1]);
	return Ret64(r, a[0]);
}
HLE(ValueTypeCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], static_cast<uint32_t>(a[1]), EmptyPayload(static_cast<uint32_t>(a[1])));
	return Ret64(r, a[0]);
}
HLE(ValueBoolCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], kBoolean, (a[1] & 0xff) != 0 ? 1 : 0);
	return Ret64(r, a[0]);
}
HLE(ValueIntCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], kInteger, a[1]);
	return Ret64(r, a[0]);
}
HLE(ValueDoubleCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], kReal, XmmBits(0));
	return Ret64(r, a[0]);
}
HLE(ValueCStringCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], kString, NewString(CString(a[1])));
	return Ret64(r, a[0]);
}
HLE(ValueStringCtor) {
	ZeroGuest(a[0], kValueSize);
	Replace(a[0], kString, NewString(Text(a[1])));
	return Ret64(r, a[0]);
}
HLE(ValueArrayCtor) {
	ZeroGuest(a[0], kValueSize);
	if (a[0] != 0) {
		Replace(a[0], kArray, CopyArray(a[1], a[0], 0));
	}
	return Ret64(r, a[0]);
}
HLE(ValueObjectCtor) {
	ZeroGuest(a[0], kValueSize);
	if (a[0] != 0) {
		Replace(a[0], kObject, CopyObject(a[1], a[0], 0));
	}
	return Ret64(r, a[0]);
}
HLE(ValueDtor) {
	ClearValue(a[0]);
	return Ret64(r, 0);
}
// Value::clear: null again, still in its place.
HLE(ValueClearMethod) {
	Replace(a[0], kNull, 0);
	return Ret64(r, 0);
}
HLE(ValueAssign) {
	AssignValue(a[0], a[1]);
	return Ret64(r, a[0]);
}

// Setters (this, value).
HLE(ValueSetBool) {
	Replace(a[0], kBoolean, (a[1] & 0xff) != 0 ? 1 : 0);
	return Ret64(r, 0);
}
HLE(ValueSetInt) {
	Replace(a[0], kInteger, a[1]);
	return Ret64(r, 0);
}
HLE(ValueSetUInt) {
	Replace(a[0], kUInteger, a[1]);
	return Ret64(r, 0);
}
HLE(ValueSetDouble) {
	Replace(a[0], kReal, XmmBits(0));
	return Ret64(r, 0);
}
HLE(ValueSetString) {
	if (a[0] != 0) {
		Replace(a[0], kString, NewString(Text(a[1])));
	}
	return Ret64(r, 0);
}
HLE(ValueSetType) {
	if (a[0] != 0) {
		Replace(a[0], static_cast<uint32_t>(a[1]), EmptyPayload(static_cast<uint32_t>(a[1])));
	}
	return Ret64(r, 0);
}
HLE(ValueSetObject) {
	if (a[0] != 0) {
		Replace(a[0], kObject, CopyObject(a[1], a[0], 0)); // copied first: a[1] may be inside a[0]
	}
	return Ret64(r, 0);
}

// Getters: a pointer into the value, or to an empty static one of the asked type.
HLE(ValueGetType) {
	return Ret(r, TypeOf(a[0]));
}
HLE(ValueGetBoolean) {
	return Ret64(r, TypeOf(a[0]) == kBoolean ? a[0] + kPayloadOffs : Static(kStaticZero));
}
HLE(ValueGetInteger) {
	const uint32_t type = TypeOf(a[0]);
	return Ret64(r, type == kInteger || type == kUInteger ? a[0] + kPayloadOffs : Static(kStaticZero));
}
HLE(ValueGetReal) {
	return Ret64(r, TypeOf(a[0]) == kReal ? a[0] + kPayloadOffs : Static(kStaticZero));
}
HLE(ValueGetString) {
	return Ret64(r, TypeOf(a[0]) == kString ? PayloadOf(a[0]) : Static(kStaticString));
}
HLE(ValueGetArray) {
	return Ret64(r, TypeOf(a[0]) == kArray ? PayloadOf(a[0]) : Static(kStaticArray));
}
HLE(ValueGetObject) {
	return Ret64(r, TypeOf(a[0]) == kObject ? PayloadOf(a[0]) : Static(kStaticObject));
}
// getArray/getObject without const: null for another type.
HLE(ValueReferArray) {
	return Ret64(r, TypeOf(a[0]) == kArray ? PayloadOf(a[0]) : 0);
}
HLE(ValueReferObject) {
	return Ret64(r, TypeOf(a[0]) == kObject ? PayloadOf(a[0]) : 0);
}
HLE(ValueCount) {
	switch (TypeOf(a[0])) {
		case kArray: return Ret(r, ArrayCount(PayloadOf(a[0])));
		case kObject: {
			const Members* m = MembersOf(PayloadOf(a[0]), false);
			return Ret(r, m != nullptr ? m->size() : 0);
		}
		default: return Ret(r, 0);
	}
}
// value[key] and value[index] on a const value: the member, or a null value.
HLE(ValueIndexString) {
	if (TypeOf(a[0]) != kObject) {
		return Ret64(r, NullValue());
	}
	return Ret64(r, Lookup(PayloadOf(a[0]), CString(a[1]), false));
}
HLE(ValueIndexUInt) {
	if (TypeOf(a[0]) != kArray) {
		return Ret64(r, NullValue());
	}
	const uint64_t arr = PayloadOf(a[0]);
	return Ret64(r, a[1] < ArrayCount(arr) ? Read64(Read64(arr) + 16 + 8 * a[1]) : NullValue());
}
// The member named by a String, or null.
HLE(ValueReferValueKey) {
	if (TypeOf(a[0]) != kObject) {
		return Ret64(r, 0);
	}
	const Members* m = MembersOf(PayloadOf(a[0]), false);
	if (m == nullptr) {
		return Ret64(r, 0);
	}
	const auto it = m->find(Text(a[1]));
	return Ret64(r, it != m->end() ? it->second : 0);
}
// toString(String&): a string as it is, anything else as JSON.
HLE(ValueToString) {
	std::string s;
	if (TypeOf(a[0]) == kString) {
		s = Text(PayloadOf(a[0]));
	} else {
		Serialize(a[0], &s);
	}
	SetText(a[1], s);
	return Ret64(r, 0);
}
HLE(ValueSerialize) {
	std::string s;
	Serialize(a[0], &s);
	SetText(a[1], s);
	return Ret(r, kOk);
}

// Parser::parse(Value& dst, const char* text, size_t size). The text ends at `size` or at a NUL.
HLE(ParserParse) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kErrInvalidArgument);
	}
	std::string text(std::min<uint64_t>(a[2], 64u << 20), '\0');
	if (!text.empty() && kyty_cpu_read(a[1], text.data(), text.size()) != 0) {
		text = CString(a[1], text.size()); // ends in unmapped memory: as far as it reads
	}
	if (const size_t nul = text.find('\0'); nul != std::string::npos) {
		text.resize(nul);
	}
	Node   root;
	Parser parser(text.data(), text.data() + text.size());
	if (!parser.Document(&root)) {
		return Ret(r, kErrParse);
	}
	Replace(a[0], root.type, Build(root, a[0]));
	return Ret(r, kOk);
}

// String.
HLE(StringCtor) {
	if (a[0] != 0) {
		Write64(a[0], NewStringBlock(""));
	}
	return Ret64(r, a[0]);
}
HLE(StringCStringCtor) {
	if (a[0] != 0) {
		Write64(a[0], NewStringBlock(CString(a[1])));
	}
	return Ret64(r, a[0]);
}
HLE(StringDtor) {
	if (a[0] != 0) {
		Free(Read64(a[0]));
		Write64(a[0], 0);
	}
	return Ret64(r, 0);
}
HLE(StringAssign) {
	if (a[0] != a[1]) {
		SetText(a[0], Text(a[1]));
	}
	return Ret64(r, a[0]);
}
HLE(StringCStr) {
	const uint64_t b = a[0] != 0 ? Read64(a[0]) : 0;
	return Ret64(r, Owned(b) ? b + 16 : Static(kStaticBlock) + 16);
}
HLE(StringLength) {
	return Ret64(r, TextLength(a[0]));
}

// Array.
HLE(ArrayCtor) {
	if (a[0] != 0) {
		Write64(a[0], 0);
	}
	return Ret64(r, a[0]);
}
HLE(ArrayDtor) {
	DestroyArray(a[0], 0);
	return Ret64(r, 0);
}
HLE(ArrayPushBack) {
	Append(a[0], CloneNode(a[1], 0, 0));
	return Ret64(r, a[0]);
}
HLE(ArrayBack) {
	const uint64_t n = ArrayCount(a[0]);
	return Ret64(r, n != 0 ? Read64(Read64(a[0]) + 16 + 8 * (n - 1)) : NullValue());
}
HLE(ArraySize) {
	return Ret64(r, ArrayCount(a[0]));
}
// begin() and end() return their iterator through a result pointer: (result, this) -> result.
HLE(ArrayBegin) {
	const uint64_t b = a[1] != 0 ? Read64(a[1]) : 0;
	Write64(a[0], Owned(b) ? b + 16 : 0);
	return Ret64(r, a[0]);
}
HLE(ArrayEnd) {
	const uint64_t b = a[1] != 0 ? Read64(a[1]) : 0;
	Write64(a[0], Owned(b) ? b + 16 + 8 * ArrayCount(a[1]) : 0);
	return Ret64(r, a[0]);
}
HLE(ArrayIteratorNotEqual) {
	return Ret(r, Read64(a[0]) != Read64(a[1]) ? 1 : 0);
}
HLE(ArrayIteratorDereference) {
	const uint64_t position = Read64(a[0]);
	return Ret64(r, position != 0 ? Read64(position) : 0);
}
HLE(ArrayIteratorIncrement) {
	if (a[0] != 0) {
		Write64(a[0], Read64(a[0]) + 8);
	}
	return Ret64(r, a[0]);
}

// Object.
HLE(ObjectCtor) {
	if (a[0] != 0) {
		Write64(a[0], 0);
	}
	return Ret64(r, a[0]);
}
HLE(ObjectCopyCtor) {
	if (a[0] != 0) {
		const uint64_t copy = CopyObject(a[1], 0, 0);
		Write64(a[0], copy != 0 ? Read64(copy) : 0);
		Free(copy);
	}
	return Ret64(r, a[0]);
}
HLE(ObjectDtor) {
	DestroyObject(a[0], 0);
	return Ret64(r, 0);
}
HLE(ObjectAssign) {
	if (a[0] != 0 && a[0] != a[1]) {
		const uint64_t copy = CopyObject(a[1], 0, 0);
		DestroyObject(a[0], 0);
		Write64(a[0], copy != 0 ? Read64(copy) : 0);
		Free(copy);
	}
	return Ret64(r, a[0]);
}
// object[key]: the member, made (null) if it isn't there.
HLE(ObjectIndex) {
	return Ret64(r, a[0] != 0 ? Lookup(a[0], Text(a[1]), true) : NullValue());
}
HLE(ObjectClear) {
	if (Members* m = MembersOf(a[0], false); m != nullptr) {
		const Members old = std::move(*m);
		m->clear();
		for (const auto& [key, node]: old) {
			DeleteNode(node, 0);
		}
	}
	return Ret64(r, 0);
}

} // namespace

bool JsonStringMember(const std::string& doc, const std::string& key, std::string* value) {
	Node   root;
	Parser parser(doc.data(), doc.data() + doc.size());
	if (!parser.Document(&root) || root.type != kObject) {
		return false;
	}
	for (auto it = root.members.rbegin(); it != root.members.rend(); ++it) { // the last one counts
		if (it->first == key) {
			if (it->second.type != kString) {
				return false;
			}
			*value = it->second.text;
			return true;
		}
	}
	return false;
}

const HandlerTable& JsonTable() {
	static const HandlerTable table = {
	    {"-hJRce8wn1U", ReturnSelf}, // MemAllocator::MemAllocator
	    {"WSOuge5IsCg", InitParameter2Ctor},
	    {"GvGvswb0v34", InitParameter2Ctor},
	    {"I2QC8PYhJWY", InitParameter2SetAllocator},
	    {"W72B9ylU2JA", InitParameter2SetAllocator},
	    {"Eu95jmqn5Rw", InitParameter2SetFileBufferSize},
	    {"WVZBP4IyM+E", InitParameter2SetSpecialFloatFormatType},
	    {"cK6bYHf-Q5E", ReturnSelf}, // Initializer::Initializer
	    {"IXW-z8pggfg", Ok},         // Initializer::initialize(InitParameter2*)
	    {"Cxwy7wHq4J0", Ok},         // Initializer::initialize(InitParameter*)
	    {"PR5k1penBLM", Nothing},    // Initializer::terminate
	    {"RujUxbr3haM", Nothing},    // Initializer::~Initializer
	    {"OcAgPxcq5Vk", Nothing},    // MemAllocator::~MemAllocator
	    {"+drDFyAS6u4", Ok},         // Initializer::setGlobalNullAccessCallback
	    {"00oCq0RwSAY", Ok},
	    {"qBMjqyBn3OM", ValueCtor},
	    {"-wa17B7TGnw", ValueCtor},
	    {"fSb2oQTNrgA", ValueCopyCtor},
	    {"CbrT3dwDILo", ValueTypeCtor},
	    {"UeuWT+yNdCQ", ValueBoolCtor},
	    {"0lLK8+kDqmE", ValueIntCtor},
	    {"sOmU4vnx3s0", ValueDoubleCtor},
	    {"b9V6fmppLXY", ValueCStringCtor},
	    {"sZIoMRGO+jk", ValueStringCtor},
	    {"iZeYfOxtMRg", ValueArrayCtor},
	    {"3xUXnmUkXfo", ValueObjectCtor},
	    {"WTtYf+cNnXI", ValueDtor},
	    {"0eUrW9JAxM0", ValueDtor},
	    {"FIjXN2TkuTs", ValueClearMethod},
	    {"4zrm6VrgIAw", ValueAssign},
	    {"5yHuiWXo2gg", ValueSetBool},
	    {"QxVVYhP-mvg", ValueSetInt},
	    {"SIe1ZmW7e7s", ValueSetUInt},
	    {"BSmWDIkV4w4", ValueSetDouble},
	    {"6l3Bv2gysNc", ValueSetString},
	    {"IKQimvG9Wqs", ValueSetType},
	    {"dFCphqnd+a4", ValueSetObject},
	    {"SHtAad20YYM", ValueGetType},
	    {"zTwZdI8AZ5Y", ValueGetBoolean},
	    {"DIxvoy7Ngvk", ValueGetInteger},
	    {"3qrge7L-AU4", ValueGetReal},
	    {"epJ6x2LV0kU", ValueGetString},
	    {"ONT8As5R1ug", ValueGetArray},
	    {"IlsmvBtMkak", ValueGetObject},
	    {"nM5XqdeXFPw", ValueReferArray},
	    {"-NxEk7XLkDY", ValueReferObject},
	    {"RBw+4NukeGQ", ValueCount},
	    {"HwDt5lD9Bfo", ValueIndexString},
	    {"XlWbvieLj2M", ValueIndexUInt},
	    {"wLsJlmgEIaI", ValueReferValueKey},
	    {"Ncel8t2Rrpc", ValueToString},
	    {"R7FDWtcN6f8", ValueSerialize},
	    {"S5JxQnoGF3E", ParserParse},
	    {"qSmqLXXCPas", StringCtor},
	    {"9KUZFjI1IxA", StringCStringCtor},
	    {"cG1VE2HMl6c", StringDtor},
	    {"cn9svYGWKDQ", StringAssign},
	    {"L1KAkYWml-M", StringCStr},
	    {"EUH+EmT-v9E", StringLength},
	    {"JP-PtKMiI1E", ArrayCtor},
	    {"HJ8GpRT1aiw", ArrayDtor},
	    {"zQtLRTqceMY", ArrayPushBack},
	    {"bAM9Qwofus0", ArrayBack},
	    {"rQGJeNjOuUk", ArraySize},
	    {"bcH5EnFE2xY", ArrayBegin},
	    {"WXF2ihRF+B8", ArrayEnd},
	    {"5AZPp99ogrc", ArrayIteratorNotEqual},
	    {"wcgr5mte7T8", ArrayIteratorDereference},
	    {"w5+VCznos5E", ArrayIteratorIncrement},
	    {"9yLjn46Ypfs", Nothing}, // Array::iterator::~iterator
	    {"OJPTonqdg0I", ObjectCtor},
	    {"a+W7HHlwpBs", ObjectCopyCtor},
	    {"5JmzZt8twAo", ObjectDtor},
	    {"urOpESTBZmo", ObjectAssign},
	    {"ERuf9y0DY84", ObjectIndex},
	    {"oH8aBmLU+fc", ObjectClear},
	};
	return table;
}

void ResetJson() {
	g_block_class.clear();
	g_free_set.clear();
	for (auto& list: g_free_blocks) {
		list.clear();
	}
	g_objects.clear();
	g_statics = 0;
}

} // namespace WebHle
