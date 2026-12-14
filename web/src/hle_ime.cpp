// Ime, the on-screen keyboard a game opens over its own screen, and its hardware keyboard events
// (src/libs/ime.cpp and imeCommon.cpp), with KytyPS5's checks, error codes and events.
//
// A game opens the IME with a text buffer and an event handler, then calls ImeUpdate every frame;
// ImeUpdate calls the handler once for each queued event (here through a guest call per event,
// ImeUpdate running again after each). Opening queues the event that tells the game where the
// panel is. KytyPS5 draws the panel and takes text typed into it; the browser build draws none, so
// the text stays what the game set until the game closes the IME. Opening the hardware keyboard
// queues its open event, and no keys come in, as in KytyPS5.

#include "hle_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace WebHle {
namespace {

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

constexpr uint64_t kOk = 0;

constexpr uint64_t kErrBusy                = 0x80bc0001u;
constexpr uint64_t kErrNotOpened           = 0x80bc0002u;
constexpr uint64_t kErrConnectionFailed    = 0x80bc0004u;
constexpr uint64_t kErrInvalidText         = 0x80bc0006u;
constexpr uint64_t kErrEventOverflow       = 0x80bc0007u;
constexpr uint64_t kErrInvalidUserId       = 0x80bc0010u;
constexpr uint64_t kErrInvalidType         = 0x80bc0011u;
constexpr uint64_t kErrInvalidLanguages    = 0x80bc0012u;
constexpr uint64_t kErrInvalidEnterLabel   = 0x80bc0013u;
constexpr uint64_t kErrInvalidInputMethod  = 0x80bc0014u;
constexpr uint64_t kErrInvalidOption       = 0x80bc0015u;
constexpr uint64_t kErrInvalidMaxLength    = 0x80bc0016u;
constexpr uint64_t kErrInvalidTextBuffer   = 0x80bc0017u;
constexpr uint64_t kErrInvalidPosX         = 0x80bc0018u;
constexpr uint64_t kErrInvalidPosY         = 0x80bc0019u;
constexpr uint64_t kErrInvalidHAlign       = 0x80bc001au;
constexpr uint64_t kErrInvalidVAlign       = 0x80bc001bu;
constexpr uint64_t kErrInvalidExtended     = 0x80bc001cu;
constexpr uint64_t kErrInvalidWork         = 0x80bc0020u;
constexpr uint64_t kErrInvalidHandler      = 0x80bc0022u;
constexpr uint64_t kErrNoResourceId        = 0x80bc0023u;
constexpr uint64_t kErrInvalidMode         = 0x80bc0024u;
constexpr uint64_t kErrInvalidParam        = 0x80bc0030u;
constexpr uint64_t kErrInvalidAddress      = 0x80bc0031u;
constexpr uint64_t kErrInvalidReserved     = 0x80bc0032u;

constexpr uint32_t kValidOptions          = 0x00007bff;
constexpr uint32_t kValidExtendedOptions  = 0x00004fde;
constexpr uint32_t kValidExtKeyboardMode  = 0x1c000003;
constexpr uint32_t kValidKeyboardOptions  = 0x0000003f;
constexpr uint32_t kValidKeyboardMode     = 0x0000007f;
constexpr uint64_t kValidLanguages        = 0x00000001ff1fffffull;
constexpr uint32_t kOptionMultiline       = 0x00000001;
constexpr uint32_t kOptionPassword        = 0x00000004;
constexpr uint32_t kOptionExpandedPreedit = 0x00001000;
constexpr uint32_t kOptionUseOver2k       = 0x00004000;

constexpr uint32_t kMaxTextLength = 2048;
constexpr uint32_t kWorkSize      = 20 * 1024;
constexpr size_t   kEventCapacity = 128;

constexpr uint32_t kTypeDefault    = 0;
constexpr uint32_t kTypeBasicLatin = 1;
constexpr uint32_t kTypeNumber     = 4;

// The guest's structs (pointers as uint64_t).
struct Param {
	int32_t  user_id;
	uint32_t type;
	uint64_t supported_languages;
	uint32_t enter_label;
	uint32_t input_method;
	uint64_t filter;
	uint32_t option;
	uint32_t max_text_length;
	uint64_t input_text_buffer;
	float    posx;
	float    posy;
	uint32_t horizontal_alignment;
	uint32_t vertical_alignment;
	uint64_t work;
	uint64_t arg;
	uint64_t handler;
	int8_t   reserved[8];
};
static_assert(sizeof(Param) == 0x60 && offsetof(Param, input_text_buffer) == 0x28 &&
              offsetof(Param, work) == 0x40 && offsetof(Param, handler) == 0x50);

struct ExtendedParam {
	uint32_t option;
	uint8_t  colors[9][4];
	uint32_t priority;
	uint64_t additional_dictionary_path;
	uint64_t ext_keyboard_filter;
	uint32_t disable_device;
	uint32_t ext_keyboard_mode;
	int8_t   reserved[60];
};
static_assert(sizeof(ExtendedParam) == 0x88 && offsetof(ExtendedParam, additional_dictionary_path) == 0x30);

struct KeyboardParam {
	uint32_t option;
	int8_t   reserved1[4];
	uint64_t arg;
	uint64_t handler;
	int8_t   reserved2[8];
};
static_assert(sizeof(KeyboardParam) == 0x20);

// An event (id, then 64 bytes of parameters) waiting for ImeUpdate, with the handler argument it
// goes to and, for the IME's own events, the IME it belongs to (0 for the keyboard's).
struct QueuedEvent {
	uint32_t id = 0;
	uint8_t  param[64] {};
	uint64_t arg        = 0;
	uint64_t generation = 0;
};

// ImeCommon's TextEditEngine, for what the browser build needs of it: the text and the cursor.
struct TextEditor {
	uint32_t       type       = 0;
	uint32_t       option     = 0;
	uint32_t       max_length = 0;
	uint32_t       cursor     = 0;
	std::u16string text;

	static bool IsHigh(char16_t c) { return c >= 0xd800 && c <= 0xdbff; }
	static bool IsLow(char16_t c) { return c >= 0xdc00 && c <= 0xdfff; }

	void Clamp(std::u16string* t) const {
		if (t->size() > max_length) {
			t->resize(max_length);
			if (!t->empty() && IsHigh(t->back())) {
				t->pop_back();
			}
		}
	}
	void SetCursor(uint32_t c) {
		c = std::min<uint32_t>(c, static_cast<uint32_t>(text.size()));
		if (c > 0 && c < text.size() && IsHigh(text[c - 1]) && IsLow(text[c])) {
			c++;
		}
		cursor = c;
	}
	void Reset(uint32_t t, uint32_t o, uint32_t max, std::u16string s) {
		type       = t;
		option     = o;
		max_length = max;
		Clamp(&s);
		text   = std::move(s);
		cursor = static_cast<uint32_t>(text.size());
	}
	void ReplaceText(std::u16string s, uint32_t c) {
		Clamp(&s);
		text = std::move(s);
		SetCursor(c);
	}
};

struct ImeState {
	bool                    open           = false;
	bool                    event_overflow = false;
	uint64_t                generation     = 0;
	uint64_t                revision       = 0;
	Param                   param {};
	ExtendedParam           extended {};
	TextEditor              editor;
	std::deque<QueuedEvent> events;
};

struct KeyboardState {
	bool                    open    = false;
	uint64_t                arg     = 0;
	uint64_t                handler = 0;
	std::deque<QueuedEvent> events;
};

ImeState      g_ime;
KeyboardState g_keyboard;
// The events an ImeUpdate is handing to its handler, by the caller's stack pointer (the call runs
// again there after each one), and a guest buffer per caller for the event the handler reads.
std::unordered_map<uint64_t, std::deque<QueuedEvent>> g_dispatch;
std::unordered_map<uint64_t, uint64_t>                g_event_buffers;

Action Ret(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}
bool AllZero(const int8_t* data, size_t size) {
	return std::all_of(data, data + size, [](int8_t v) { return v == 0; });
}
char16_t ReadChar(uint64_t addr) {
	char16_t c = 0;
	kyty_cpu_read(addr, &c, sizeof(c));
	return c;
}
// ValidateText: up to `length` characters of the guest text at `addr`, stopping at a terminator.
// False for a line break in a single-line IME or a broken surrogate pair.
bool ReadValidText(uint64_t addr, uint32_t length, bool multiline, std::u16string* out) {
	out->clear();
	uint32_t actual = 0;
	std::u16string read;
	for (uint32_t i = 0; i < length; i++) {
		const char16_t c = ReadChar(addr + 2ull * i);
		read.push_back(c);
		if (c == u'\0') {
			break;
		}
		if (!multiline && (c == u'\n' || c == u'\r')) {
			return false;
		}
		if (TextEditor::IsHigh(c)) {
			if (++i >= length) {
				return false;
			}
			const char16_t low = ReadChar(addr + 2ull * i);
			read.push_back(low);
			if (!TextEditor::IsLow(low)) {
				return false;
			}
		} else if (TextEditor::IsLow(c)) {
			return false;
		}
		actual = i + 1;
	}
	out->assign(read.begin(), read.begin() + actual);
	return true;
}
// Writes the text (cut to the IME's length) with its terminator to the work and input buffers.
void SyncTextBuffers() {
	const size_t size = std::min<size_t>(g_ime.editor.text.size(), g_ime.editor.max_length);
	std::u16string s  = g_ime.editor.text.substr(0, size);
	s.push_back(u'\0');
	WriteBytes(g_ime.param.work, s.data(), s.size() * 2);
	WriteBytes(g_ime.param.input_text_buffer, s.data(), s.size() * 2);
}
bool QueueImeEvent(QueuedEvent event) {
	if (g_ime.events.size() == kEventCapacity) {
		g_ime.event_overflow = true;
		return false;
	}
	g_ime.events.push_back(event);
	return true;
}
bool RangesOverlap(uint64_t first, uint64_t first_size, uint64_t second, uint64_t second_size) {
	if (first > UINT64_MAX - first_size || second > UINT64_MAX - second_size) {
		return true;
	}
	return first < second + second_size && second < first + first_size;
}
void PanelSize(uint32_t type, uint32_t option, uint32_t* width, uint32_t* height) {
	*width  = type == kTypeNumber ? 370 : 793;
	*height = type == kTypeNumber ? 402 : 408;
	if ((option & kOptionUseOver2k) != 0) {
		*width *= 2;
		*height *= 2;
	}
}
// 0 when (x, y) is on the screen (4K with the over-2K option, else 1080p), 1 for a bad x and 2 for
// a bad y.
int CheckPosition(float x, float y, uint32_t option) {
	const bool  over_2k = (option & kOptionUseOver2k) != 0;
	const float max_x   = over_2k ? 3840.0f : 1920.0f;
	const float max_y   = over_2k ? 2160.0f : 1080.0f;
	if (!std::isfinite(x) || x < 0.0f || x >= max_x) {
		return 1;
	}
	return !std::isfinite(y) || y < 0.0f || y >= max_y ? 2 : 0;
}

uint64_t ValidateExtended(uint64_t addr, ExtendedParam* extended) {
	if (addr == 0) {
		return kOk;
	}
	if (!ReadStruct(addr, extended)) {
		return kErrInvalidExtended;
	}
	const auto& e = *extended;
	if ((e.option & ~kValidExtendedOptions) != 0 || ((e.option & 0x4000) != 0 && (e.option & 0x80) == 0) ||
	    e.priority > 3 || e.disable_device > 7 || (e.ext_keyboard_mode & ~kValidExtKeyboardMode) != 0 ||
	    !AllZero(e.reserved, sizeof(e.reserved))) {
		return kErrInvalidExtended;
	}
	return kOk;
}
uint64_t ValidateOpen(uint64_t param_addr, uint64_t extended_addr, Param* param, ExtendedParam* extended,
                      std::u16string* text) {
	if (param_addr == 0 || !ReadStruct(param_addr, param)) {
		return kErrInvalidAddress;
	}
	const Param& p = *param;
	if (p.user_id < 0 || p.user_id == 0xff) {
		return kErrInvalidUserId;
	}
	if (p.type > kTypeNumber) {
		return kErrInvalidType;
	}
	if ((p.supported_languages & ~kValidLanguages) != 0) {
		return kErrInvalidLanguages;
	}
	if (p.enter_label > 3) {
		return kErrInvalidEnterLabel;
	}
	if (p.input_method != 0) {
		return kErrInvalidInputMethod;
	}
	if ((p.option & ~kValidOptions) != 0) {
		return kErrInvalidOption;
	}
	const bool multiline = (p.option & kOptionMultiline) != 0;
	const bool password  = (p.option & kOptionPassword) != 0;
	if ((multiline && password) || (multiline && p.type != kTypeDefault && p.type != kTypeBasicLatin) ||
	    (password && p.type != kTypeBasicLatin && p.type != kTypeNumber)) {
		return kErrInvalidParam;
	}
	if (p.max_text_length == 0 || p.max_text_length > kMaxTextLength) {
		return kErrInvalidMaxLength;
	}
	if (p.input_text_buffer == 0) {
		return kErrInvalidTextBuffer;
	}
	switch (CheckPosition(p.posx, p.posy, p.option)) {
		case 1: return kErrInvalidPosX;
		case 2: return kErrInvalidPosY;
		default: break;
	}
	if (p.horizontal_alignment > 2) {
		return kErrInvalidHAlign;
	}
	if (p.vertical_alignment > 2) {
		return kErrInvalidVAlign;
	}
	if (const uint64_t e = ValidateExtended(extended_addr, extended); e != kOk) {
		return e;
	}
	if (p.work == 0 || (p.work & 3u) != 0) {
		return kErrInvalidWork;
	}
	if (p.handler == 0) {
		return kErrInvalidHandler;
	}
	if (!AllZero(p.reserved, sizeof(p.reserved))) {
		return kErrInvalidReserved;
	}
	const uint64_t text_size = (uint64_t {p.max_text_length} + ((p.option & kOptionExpandedPreedit) != 0 ? 0x79u : 0x1fu)) * 2;
	if (RangesOverlap(p.input_text_buffer, text_size, p.work, kWorkSize)) {
		return kErrInvalidParam;
	}
	// ReadInitialText: a terminator within max_text_length characters, then valid text.
	uint32_t length = 0;
	while (length <= p.max_text_length && ReadChar(p.input_text_buffer + 2ull * length) != u'\0') {
		length++;
	}
	if (length > p.max_text_length || !ReadValidText(p.input_text_buffer, length, multiline, text)) {
		return kErrInvalidText;
	}
	return kOk;
}

HLE(ImeParamInit) { // (Param*): void
	if (a[0] != 0) {
		Param p {};
		p.user_id = -1;
		WriteStruct(a[0], p);
	}
	return Ret(r, 0);
}
HLE(ImeGetPanelSize) { // (const Param*, uint32_t* width, uint32_t* height)
	Param p {};
	if (a[0] == 0 || a[1] == 0 || a[2] == 0 || !ReadStruct(a[0], &p)) {
		return Ret(r, kErrInvalidAddress);
	}
	if (p.type > kTypeNumber) {
		return Ret(r, kErrInvalidType);
	}
	if ((p.option & ~kValidOptions) != 0) {
		return Ret(r, kErrInvalidOption);
	}
	uint32_t width = 0, height = 0;
	PanelSize(p.type, p.option, &width, &height);
	Write32(a[1], width);
	Write32(a[2], height);
	return Ret(r, kOk);
}
HLE(ImeOpen) { // (const Param*, const ExtendedParam*)
	if (g_ime.open) {
		return Ret(r, kErrBusy);
	}
	Param          param {};
	ExtendedParam  extended {};
	std::u16string text;
	if (const uint64_t e = ValidateOpen(a[0], a[1], &param, &extended, &text); e != kOk) {
		return Ret(r, e);
	}
	const uint64_t generation = g_ime.generation + 1;
	const uint64_t revision   = g_ime.revision + 1;
	g_ime                     = {};
	g_ime.open                = true;
	g_ime.generation          = generation;
	g_ime.revision            = revision;
	g_ime.param               = param;
	g_ime.extended            = extended;
	g_ime.editor.Reset(param.type, param.option, param.max_text_length, std::move(text));
	static const std::vector<uint8_t> kZeroWork(kWorkSize);
	WriteBytes(param.work, kZeroWork.data(), kZeroWork.size());
	SyncTextBuffers();

	// The panel's place and size.
	QueuedEvent open;
	open.id         = 0;
	open.arg        = param.arg;
	open.generation = generation;
	uint32_t size[2] = {};
	PanelSize(param.type, param.option, &size[0], &size[1]);
	std::memcpy(open.param, &param.posx, 4);
	std::memcpy(open.param + 4, &param.posy, 4);
	std::memcpy(open.param + 8, size, 8);
	QueueImeEvent(open);
	std::printf("The game opened the on-screen keyboard; the browser build can't type into it, so the text stays as the game set it\n");
	return Ret(r, kOk);
}
HLE(ImeClose) {
	if (!g_ime.open) {
		return Ret(r, kErrNotOpened);
	}
	const uint64_t generation = g_ime.generation;
	const uint64_t revision   = g_ime.revision + 1;
	g_ime                     = {};
	g_ime.generation          = generation;
	g_ime.revision            = revision;
	return Ret(r, kOk);
}
HLE(ImeSetText) { // (const char16_t* text, uint32_t length)
	if (!g_ime.open) {
		return Ret(r, kErrNotOpened);
	}
	if (a[0] == 0) {
		return Ret(r, kErrInvalidAddress);
	}
	const uint32_t length = std::min(static_cast<uint32_t>(a[1]), g_ime.editor.max_length);
	std::u16string text;
	if (!ReadValidText(a[0], length, (g_ime.editor.option & kOptionMultiline) != 0, &text)) {
		return Ret(r, kErrInvalidText);
	}
	g_ime.editor.ReplaceText(std::move(text), g_ime.editor.cursor);
	SyncTextBuffers();
	g_ime.revision++;
	return Ret(r, kOk);
}
HLE(ImeSetCaret) { // (const Caret*): {float x, y; uint32_t height, index}
	if (!g_ime.open) {
		return Ret(r, kErrNotOpened);
	}
	if (a[0] == 0) {
		return Ret(r, kErrInvalidAddress);
	}
	const uint32_t index = Read32(a[0] + 12);
	if (index > g_ime.editor.text.size()) {
		return Ret(r, kErrInvalidParam);
	}
	g_ime.editor.SetCursor(index);
	g_ime.revision++;
	return Ret(r, kOk);
}
HLE(ImeSetTextGeometry) { // (uint32_t mode, const TextGeometry*): {float x, y; uint32_t width, height}
	if (!g_ime.open) {
		return Ret(r, kErrNotOpened);
	}
	if (a[1] == 0) {
		return Ret(r, kErrInvalidAddress);
	}
	float xy[2] = {};
	ReadStruct(a[1], &xy);
	const auto mode = static_cast<uint32_t>(a[0]);
	if (CheckPosition(xy[0], xy[1], g_ime.editor.option) != 0 || (mode != 2 && mode != 3)) {
		return Ret(r, kErrInvalidParam); // only the Preedit and Select areas
	}
	return Ret(r, kOk);
}

HLE(ImeKeyboardOpen) { // (int32_t user_id, const KeyboardParam*)
	KeyboardParam p {};
	if (a[1] == 0 || !ReadStruct(a[1], &p)) {
		return Ret(r, kErrInvalidAddress);
	}
	const auto user_id = static_cast<int32_t>(a[0]);
	if (user_id == -1) {
		return Ret(r, kErrInvalidUserId);
	}
	if (p.handler == 0) {
		return Ret(r, kErrInvalidHandler);
	}
	if ((p.option & ~kValidKeyboardOptions) != 0) {
		return Ret(r, kErrInvalidOption);
	}
	if (!AllZero(p.reserved1, sizeof(p.reserved1)) || !AllZero(p.reserved2, sizeof(p.reserved2))) {
		return Ret(r, kErrInvalidReserved);
	}
	if (g_keyboard.open) {
		return Ret(r, kErrBusy);
	}
	g_keyboard         = {};
	g_keyboard.open    = true;
	g_keyboard.arg     = p.arg;
	g_keyboard.handler = p.handler;
	QueuedEvent open; // the keyboard's resource ids: only the user
	open.id  = 256;
	open.arg = p.arg;
	std::memcpy(open.param, &user_id, 4);
	g_keyboard.events.push_back(open);
	return Ret(r, kOk);
}
HLE(ImeKeyboardClose) { // (int32_t user_id)
	if (!g_keyboard.open) {
		return Ret(r, kErrNotOpened);
	}
	if (static_cast<int32_t>(a[0]) == -1) {
		return Ret(r, kErrInvalidUserId);
	}
	g_keyboard = {};
	return Ret(r, kOk);
}
HLE(ImeKeyboardGetResourceId) { // (int32_t user_id, {int32_t user_id; uint32_t resource_id[5]}*)
	if (a[1] == 0) {
		return Ret(r, kErrInvalidAddress);
	}
	const auto user_id = static_cast<int32_t>(a[0]);
	if (user_id == -1) {
		return Ret(r, kErrInvalidUserId);
	}
	const int32_t ids[6] = {user_id, 0, 0, 0, 0, 0};
	WriteBytes(a[1], ids, sizeof(ids));
	return Ret(r, g_keyboard.open ? kErrConnectionFailed : kErrNotOpened);
}
HLE(ImeKeyboardGetInfo) { // (uint32_t resource_id, KeyboardInfo*)
	if (a[1] == 0) {
		return Ret(r, kErrInvalidAddress);
	}
	return Ret(r, g_keyboard.open ? kErrNoResourceId : kErrNotOpened);
}
HLE(ImeKeyboardSetMode) { // (int32_t user_id, uint32_t mode)
	if (static_cast<int32_t>(a[0]) == -1) {
		return Ret(r, kErrInvalidUserId);
	}
	if (!g_keyboard.open) {
		return Ret(r, kErrNotOpened);
	}
	return Ret(r, (static_cast<uint32_t>(a[1]) & ~kValidKeyboardMode) == 0 ? kOk : kErrInvalidMode);
}

// Hands the next event of this ImeUpdate to the handler, skipping those of an IME the game has
// closed meanwhile; OK once none are left.
Action DispatchNext(const uint64_t* a, uint64_t* r, uint64_t sp) {
	auto& items = g_dispatch[sp];
	while (!items.empty()) {
		const QueuedEvent& e = items.front();
		if (e.generation != 0 && (!g_ime.open || g_ime.generation != e.generation)) {
			items.pop_front();
			continue;
		}
		uint64_t& buffer = g_event_buffers[sp];
		if (buffer == 0) {
			buffer = AllocObject(0x48);
		}
		uint8_t event[0x48] = {};
		std::memcpy(event, &e.id, 4);
		std::memcpy(event + 8, e.param, sizeof(e.param));
		WriteBytes(buffer, event, sizeof(event));
		CallGuestThenRetry(a, a[0], e.arg, buffer, 0);
		return Action::Jumped;
	}
	g_dispatch.erase(sp);
	return Ret(r, kOk);
}
HLE(ImeUpdate) { // (EventHandler handler)
	const uint64_t sp     = kyty_cpu_get_sp();
	uint64_t       unused = 0;
	if (TakeRetry(&unused)) {
		if (auto it = g_dispatch.find(sp); it != g_dispatch.end() && !it->second.empty()) {
			it->second.pop_front();
		}
		return DispatchNext(a, r, sp);
	}
	g_dispatch.erase(sp);
	const bool update_ime      = g_ime.open && a[0] == g_ime.param.handler;
	const bool update_keyboard = g_keyboard.open && a[0] == g_keyboard.handler;
	if (!update_ime && !update_keyboard) {
		return Ret(r, kErrNotOpened);
	}
	if (update_ime && std::exchange(g_ime.event_overflow, false)) {
		return Ret(r, kErrEventOverflow);
	}
	std::deque<QueuedEvent> items;
	if (update_ime) {
		items.insert(items.end(), g_ime.events.begin(), g_ime.events.end());
		g_ime.events.clear();
	}
	if (update_keyboard) {
		items.insert(items.end(), g_keyboard.events.begin(), g_keyboard.events.end());
		g_keyboard.events.clear();
	}
	if (items.empty()) {
		return Ret(r, kOk);
	}
	g_dispatch[sp] = std::move(items);
	return DispatchNext(a, r, sp);
}

} // namespace

// The NIDs, as KytyPS5 registers them (src/libs/ime.cpp).
const HandlerTable& ImeTable() {
	static const HandlerTable table = {
	    {"WmYDzdC4EHI", ImeParamInit},
	    {"ziPDcIjO0Vk", ImeGetPanelSize},
	    {"RPydv-Jr1bc", ImeOpen},
	    {"-4GCfYdNF1s", ImeUpdate},
	    {"TmVP8LzcFcY", ImeClose},
	    {"ieCNrVrzKd4", ImeSetText},
	    {"WLxUN2WMim8", ImeSetCaret},
	    {"TXYHFRuL8UY", ImeSetTextGeometry},
	    {"eaFXjfJv3xs", ImeKeyboardOpen},
	    {"PMVehSlfZ94", ImeKeyboardClose},
	    {"dKadqZFgKKQ", ImeKeyboardGetResourceId},
	    {"VkqLPArfFdc", ImeKeyboardGetInfo},
	    {"ua+13Hk9kKs", ImeKeyboardSetMode},
	};
	return table;
}

void ResetIme() {
	g_ime      = {};
	g_keyboard = {};
	g_dispatch.clear();
	g_event_buffers.clear();
}

} // namespace WebHle
