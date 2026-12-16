// The PS5 system libraries a game calls at startup, next to libkernel (hle_kernel.cpp): system
// and user services, app content, PlayGo, Sysmodule, Rtc, the network and PSN libraries (offline,
// signed out), save data and the system dialogs. Each handler follows the KytyPS5 function named
// above it (src/libs), reading and writing guest memory through hle_internal.h.

#include "hle_internal.h"

#include <emscripten.h>
#include <emscripten/html5.h>

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace WebHle {
namespace {

constexpr uint64_t kOk = 0;

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

// An int result, as the guest reads it from eax.
Action Ret(uint64_t* r, int64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}
Action Ret64(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}
Action Ok(const uint64_t* /*a*/, uint64_t* r) {
	return Ret(r, 0);
}
bool Zero(uint64_t addr, uint64_t size) {
	std::vector<uint8_t> z(size);
	return WriteBytes(addr, z.data(), size);
}
// Copies `s` with its terminator into a buffer of `size` bytes, cut to fit.
bool WriteCString(uint64_t addr, const std::string& s, uint64_t size) {
	if (addr == 0 || size == 0) {
		return false;
	}
	const uint64_t n = std::min<uint64_t>(s.size(), size - 1);
	std::vector<char> buf(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(n));
	buf.push_back('\0');
	return WriteBytes(addr, buf.data(), buf.size());
}
uint8_t Read8(uint64_t addr) {
	uint8_t v = 0;
	kyty_cpu_read(addr, &v, 1);
	return v;
}
uint16_t Read16(uint64_t addr) {
	uint16_t v = 0;
	kyty_cpu_read(addr, &v, 2);
	return v;
}
bool Write8(uint64_t addr, uint8_t v) {
	return WriteBytes(addr, &v, 1);
}
bool Write16(uint64_t addr, uint16_t v) {
	return WriteBytes(addr, &v, 2);
}
bool WriteFloat(uint64_t addr, float v) {
	return WriteBytes(addr, &v, 4);
}
int32_t Int(uint64_t v) {
	return static_cast<int32_t>(static_cast<uint32_t>(v));
}
// A fixed-size char array read from the guest, cut at its terminator; false if it has none.
bool ReadFixedString(uint64_t addr, size_t size, std::string* out) {
	std::vector<char> buf(size);
	if (addr == 0 || kyty_cpu_read(addr, buf.data(), size) != 0) {
		return false;
	}
	const auto end = std::find(buf.begin(), buf.end(), '\0');
	if (end == buf.end()) {
		return false;
	}
	out->assign(buf.begin(), end);
	return true;
}

// --- The title, from sce_sys/param.json (Loader::SystemContentLoadParamSfo) ---

constexpr int32_t kUserId = 1000; // Config::DEFAULT_USER_ID

struct TitleInfo {
	std::string title_id, content_id;
	int32_t     user_param[4] = {};
};
TitleInfo g_title;

// The value of a top-level "key" in a JSON object: a string or an integer. Enough for the few
// param.json fields KytyPS5 reads; a key that also appears nested earlier may be found there.
bool JsonValue(const std::string& json, const std::string& key, std::string* str, int64_t* num) {
	const std::string quoted = "\"" + key + "\"";
	for (size_t pos = json.find(quoted); pos != std::string::npos; pos = json.find(quoted, pos + 1)) {
		size_t i = pos + quoted.size();
		while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i])) != 0) {
			i++;
		}
		if (i >= json.size() || json[i] != ':') {
			continue;
		}
		i++;
		while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i])) != 0) {
			i++;
		}
		if (i < json.size() && json[i] == '"' && str != nullptr) {
			const size_t end = json.find('"', i + 1);
			if (end == std::string::npos) {
				return false;
			}
			*str = json.substr(i + 1, end - i - 1);
			return true;
		}
		if (i < json.size() && num != nullptr && (std::isdigit(static_cast<unsigned char>(json[i])) != 0 || json[i] == '-')) {
			*num = std::strtoll(json.c_str() + i, nullptr, 10);
			return true;
		}
		return false;
	}
	return false;
}
std::string ReadHostFile(const std::string& path) {
	std::ifstream f(path, std::ios::binary);
	return f ? std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()) : std::string();
}
std::string g_param_json; // the title's sce_sys/param.json, read at reset

void LoadTitleInfo() {
	g_title = {};
	g_param_json = ReadHostFile("/app0/sce_sys/param.json");
	const std::string json = ReadHostFile("/app0/sce_sys/param.json");
	if (json.empty()) {
		return;
	}
	JsonValue(json, "titleId", &g_title.title_id, nullptr);
	JsonValue(json, "contentId", &g_title.content_id, nullptr);
	for (int i = 0; i < 4; i++) {
		int64_t v = 0;
		if (JsonValue(json, "userDefinedParam" + std::to_string(i + 1), nullptr, &v)) {
			g_title.user_param[i] = static_cast<int32_t>(v);
		}
	}
	// AppContent's ResolveTitleId: the CONTENT_ID's title segment when TITLE_ID is missing.
	if (g_title.title_id.empty()) {
		const auto dash = g_title.content_id.find('-');
		const auto us   = dash == std::string::npos ? dash : g_title.content_id.find('_', dash + 1);
		if (us != std::string::npos && us > dash + 1) {
			g_title.title_id = g_title.content_id.substr(dash + 1, us - dash - 1);
		}
	}
}

// --- Sysmodule (src/libs/libSysmodule.cpp) ---

constexpr uint32_t kSysmoduleErrUnloaded = 0x805a1001u;
std::map<uint16_t, uint32_t> g_sysmodules; // id -> references

const char* NativeModulePath(uint16_t id) {
	return id == 0x0115 ? "/app0/sce_module/libSceNpCppWebApi.prx" : nullptr;
}
// Loads a native module the first time (the game's own copy of it), like LoadModule.
Action SysmoduleLoad(uint16_t id, uint64_t* r) {
	if (auto it = g_sysmodules.find(id); it != g_sysmodules.end()) {
		it->second++;
		return Ret(r, 0);
	}
	const char* path = NativeModulePath(id);
	if (path == nullptr) {
		g_sysmodules[id] = 1;
		return Ret(r, 0);
	}
	uint64_t     result = 0;
	const Action act    = LoadModuleThenReturn(path, 0, &result);
	if (act == Action::Wait) {
		return act; // the module is read from the picked folder first, then the call runs again
	}
	if (act == Action::Return && result != 0) {
		return Ret(r, static_cast<int64_t>(result)); // the module couldn't be loaded
	}
	g_sysmodules[id] = 1;
	*r               = 0;
	return act;
}
HLE(SysmoduleLoadModule) {
	return SysmoduleLoad(static_cast<uint16_t>(a[0]), r);
}
HLE(SysmoduleLoadModuleInternalWithArg) { // (id, 0, 0, 0, int* ret)
	if (a[4] != 0) {
		Write32(a[4], 0);
	}
	return SysmoduleLoad(static_cast<uint16_t>(a[0]), r);
}
HLE(SysmoduleUnloadModule) {
	auto it = g_sysmodules.find(static_cast<uint16_t>(a[0]));
	if (it == g_sysmodules.end()) {
		return Ret(r, kSysmoduleErrUnloaded);
	}
	if (--it->second == 0) {
		g_sysmodules.erase(it); // a loaded .prx stays loaded
	}
	return Ret(r, 0);
}
HLE(SysmoduleIsLoaded) {
	return Ret(r, g_sysmodules.contains(static_cast<uint16_t>(a[0])) ? 0 : kSysmoduleErrUnloaded);
}
HLE(SysmoduleGetModuleInfoForUnwind) { // the same as sceKernelGetModuleInfoForUnwind
	static const Handler kernel = Find("RpQJJVKTiFM");
	return kernel != nullptr ? kernel(a, r) : Ret(r, 0x80020016u);
}

// --- SystemService (src/libs/libSystemService.cpp) ---

constexpr uint32_t kSysErrParameter  = 0x80A10003u;
constexpr uint32_t kSysErrNoEvent    = 0x80A10004u;
constexpr uint32_t kSysErrInternal   = 0x80A10001u;
constexpr uint32_t kSysErrRemoteplay = 0x80E30003u;
constexpr int32_t  kEventEntitlementUpdate = 0x10000003;

std::deque<int32_t> g_system_events;

int32_t BrowserTimeZoneMinutes() {
	return EM_ASM_INT({ return -new Date().getTimezoneOffset(); });
}
HLE(SystemServiceParamGetInt) { // (id, int*)
	if (a[1] == 0) {
		return Ret(r, kSysErrParameter);
	}
	int32_t v = 0;
	switch (Int(a[0])) {
		case 1:
		case 400: v = 1; break;    // language: English (US), Config's default
		case 2: v = 1; break;      // date format: DD/MM/YYYY
		case 3: v = 1; break;      // time format: 24 hour
		case 4: v = BrowserTimeZoneMinutes(); break;
		case 5: v = 0; break;      // summer time
		case 7: v = 0; break;      // parental level: off
		case 100: v = 0; break;    // closed captions: off
		case 208: v = 0; break;    // screen reader
		case 1000: v = 1; break;   // enter button: cross
		default: break;
	}
	Write32(a[1], static_cast<uint32_t>(v));
	return Ret(r, 0);
}
HLE(SystemServiceParamGetString) { // (id, buf, size)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kSysErrParameter);
	}
	if (Int(a[0]) != 6) { // only the system name
		return Ret(r, kSysErrParameter);
	}
	const std::string name = "Kyty";
	if (name.size() + 1 > a[2]) {
		return Ret(r, kSysErrParameter);
	}
	WriteCString(a[1], name, a[2]);
	return Ret(r, 0);
}
HLE(SystemServiceReceiveEvent) { // (SystemServiceEvent*): int type, then 8192 bytes of data
	if (a[0] == 0) {
		return Ret(r, kSysErrParameter);
	}
	std::vector<uint8_t> ev(4 + 8192);
	int32_t              type = -1;
	if (!g_system_events.empty()) {
		type = g_system_events.front();
		g_system_events.pop_front();
	}
	std::memcpy(ev.data(), &type, 4);
	WriteBytes(a[0], ev.data(), ev.size());
	return Ret(r, type == -1 ? kSysErrNoEvent : 0);
}
HLE(SystemServiceGetStatus) { // (SystemServiceStatus*), 136 bytes
	if (a[0] == 0) {
		return Ret(r, kSysErrParameter);
	}
	uint8_t       st[136] = {};
	const int32_t n       = static_cast<int32_t>(g_system_events.size());
	std::memcpy(st, &n, 4);
	WriteBytes(a[0], st, sizeof(st));
	return Ret(r, 0);
}
HLE(SystemServiceGetDisplaySafeAreaInfo) {
	if (a[0] == 0) {
		return Ret(r, kSysErrParameter);
	}
	WriteFloat(a[0], 1.0f);
	return Ret(r, 0);
}
HLE(SystemServiceGetHdrToneMapLuminance) { // (max_full_frame, max, min)
	if (a[0] == 0) {
		return Ret(r, kSysErrParameter);
	}
	const float lum[3] = {1000.0f, 1000.0f, 0.0f};
	WriteBytes(a[0], lum, sizeof(lum));
	return Ret(r, 0);
}
HLE(SystemServiceGetNoticeScreenSkipFlag) { // (bool*)
	if (a[0] == 0) {
		return Ret(r, kSysErrParameter);
	}
	Write8(a[0], 0);
	return Ret(r, 0);
}
HLE(SystemServiceGetRemoteplayStatus) { // (bool*)
	if (a[0] == 0) {
		return Ret(r, kSysErrRemoteplay);
	}
	Write8(a[0], 0);
	return Ret(r, 0);
}
HLE(SystemServiceLoadExec) { // (path, argv): starting another executable isn't supported here
	std::printf("sceSystemServiceLoadExec(%s) isn't supported in the browser\n", ReadString(a[0]).c_str());
	return Ret(r, kSysErrInternal);
}

// --- UserService (src/libs/libUserService.cpp): one user, logged in ---

constexpr uint32_t kUserErrInvalidArgument = 0x80960005u;
constexpr uint32_t kUserErrNoEvent         = 0x80960007u;
constexpr uint32_t kUserErrNotLoggedIn     = 0x80960009u;
constexpr uint32_t kUserErrBufferTooShort  = 0x8096000Au;

bool g_user_login_reported = false;

HLE(UserServiceGetUser) { // GetInitialUser, GetForegroundUser: (int*)
	if (a[0] == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	Write32(a[0], kUserId);
	return Ret(r, 0);
}
HLE(UserServiceGetEvent) { // (event*): {type, user_id}; the login is reported once
	if (a[0] == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	if (g_user_login_reported) {
		return Ret(r, kUserErrNoEvent);
	}
	g_user_login_reported = true;
	const int32_t ev[2]   = {0, kUserId}; // UserServiceEventTypeLogin
	WriteBytes(a[0], ev, sizeof(ev));
	return Ret(r, 0);
}
Action WriteUserList(uint64_t addr, int count, uint64_t* r) {
	if (addr == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	std::vector<int32_t> ids(count, -1);
	ids[0] = kUserId;
	WriteBytes(addr, ids.data(), ids.size() * 4);
	return Ret(r, 0);
}
HLE(UserServiceGetLoginUserIdList) {
	return WriteUserList(a[0], 4, r);
}
HLE(UserServiceGetRegisteredUserIdList) {
	return WriteUserList(a[0], 20, r);
}
HLE(UserServiceGetUserName) { // (id, char*, size)
	if (a[1] == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	if (Int(a[0]) != kUserId) {
		return Ret(r, kUserErrNotLoggedIn);
	}
	const std::string name = "Player";
	if (a[2] <= name.size()) {
		return Ret(r, kUserErrBufferTooShort);
	}
	WriteCString(a[1], name, a[2]);
	return Ret(r, 0);
}
// The per-user getters: (id, T*) -> value.
template <uint32_t Value, int Bytes = 4>
Action UserServiceGetValue(const uint64_t* a, uint64_t* r) {
	if (a[1] == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	if (Int(a[0]) != kUserId) {
		return Ret(r, kUserErrNotLoggedIn);
	}
	const uint32_t value = Value;
	WriteBytes(a[1], &value, Bytes);
	return Ret(r, 0);
}
HLE(UserServiceGetGamePresets) { // (id, presets*): zeroed, this_size = 40
	if (a[1] == 0) {
		return Ret(r, kUserErrInvalidArgument);
	}
	if (Int(a[0]) != kUserId) {
		return Ret(r, kUserErrNotLoggedIn);
	}
	uint64_t size = Read64(a[1]);
	if (size == 0 || size > 40) {
		size = 40;
	}
	Zero(a[1], size);
	Write64(a[1], 40);
	return Ret(r, 0);
}

// --- AppContent (src/libs/libAppContent.cpp) ---

constexpr uint32_t kAppErrParameter  = 0x80D90002u;
constexpr uint32_t kAppErrNotMounted = 0x80D90004u;
constexpr uint32_t kAppErrNotFound   = 0x80D90005u;
constexpr uint64_t kAvailableSpaceKb = 1024u * 1024u; // GetAvailableSpaceKb's fallback

HLE(AppContentInitialize) { // (init_param, boot_param*)
	if (a[1] != 0) {
		Zero(a[1], 40);
	}
	g_system_events.push_back(kEventEntitlementUpdate);
	return Ret(r, 0);
}
HLE(AppContentAppParamGetInt) { // (id, int*)
	if (a[1] == 0) {
		return Ret(r, kAppErrParameter);
	}
	const uint32_t id = static_cast<uint32_t>(a[0]);
	if (id > 4) {
		return Ret(r, kAppErrParameter);
	}
	const int32_t v = id == 0 ? 3 : g_title.user_param[id - 1]; // 3: the full game (SKU flag)
	Write32(a[1], static_cast<uint32_t>(v));
	return Ret(r, 0);
}
HLE(AppContentAddcontMount) { // (service_label, entitlement_label*, mount_point*): no add-ons
	if (a[0] != 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kAppErrParameter);
	}
	Zero(a[2], 16);
	return Ret(r, kAppErrNotFound);
}
HLE(AppContentAddcontUnmount) {
	if (a[0] == 0) {
		return Ret(r, kAppErrParameter);
	}
	return Ret(r, kAppErrNotMounted);
}
HLE(AppContentGetAvailableSpaceKb) { // (mount_point*, size_t*)
	if (a[1] == 0) {
		return Ret(r, kAppErrParameter);
	}
	Write64(a[1], kAvailableSpaceKb);
	return Ret(r, 0);
}
HLE(AppContentTemporaryDataMount2) { // (option, mount_point*)
	if (a[1] == 0) {
		return Ret(r, kAppErrParameter);
	}
	char point[16] = "/temp0";
	WriteBytes(a[1], point, sizeof(point));
	return Ret(r, 0);
}
HLE(AppContentTemporaryDataFormat) {
	return Ret(r, a[0] == 0 ? kAppErrParameter : 0);
}

// --- PlayGo (src/libs/libPlayGo.cpp) ---

constexpr uint32_t kPlayGoErrBadHandle     = 0x80B20009u;
constexpr uint32_t kPlayGoErrBadPointer    = 0x80B2000Au;
constexpr uint32_t kPlayGoErrBadSize       = 0x80B2000Bu;
constexpr uint32_t kPlayGoErrBadChunkId    = 0x80B2000Cu;
constexpr uint32_t kPlayGoErrBadSpeed      = 0x80B2000Du;
constexpr uint32_t kPlayGoErrNotStarted    = 0x80B20008u;
constexpr uint32_t kPlayGoErrInvalidArg    = 0x80B20004u;
constexpr uint32_t kPlayGoErrBadLocus      = 0x80B20010u;
constexpr uint32_t kPlayGoErrBadOptional   = 0x80B20024u;
constexpr int8_t   kLocusLocalFast         = 3;

uint32_t g_chunks_num = 0;

// The chunk count, from the files KytyPS5's PlayGo reads (sce_sys/playgo-chunk.dat, then the
// XML chunk definitions or Data/chunkmanifest). 0 when the game has none: PlayGo isn't started.
uint32_t ReadChunkCount() {
	const std::string dat = ReadHostFile("/app0/sce_sys/playgo-chunk.dat");
	if (dat.size() >= 12 && (dat.compare(0, 4, "plgo") == 0 || dat.compare(0, 4, "plgx") == 0)) {
		return static_cast<uint8_t>(dat[10]) | static_cast<uint32_t>(static_cast<uint8_t>(dat[11])) << 8u;
	}
	for (const char* name: {"/app0/playgo-chunks.xml", "/app0/playgo-chunkdefs.xml"}) {
		const std::string xml = ReadHostFile(name);
		if (xml.empty()) {
			continue;
		}
		uint32_t max_id = 0;
		bool     found  = false;
		for (size_t pos = xml.find("<chunk "); pos != std::string::npos; pos = xml.find("<chunk ", pos + 1)) {
			const size_t end = xml.find('>', pos);
			const size_t id  = xml.find("id=\"", pos);
			if (id != std::string::npos && id < end) {
				max_id = std::max<uint32_t>(max_id, static_cast<uint32_t>(std::strtoul(xml.c_str() + id + 4, nullptr, 10)));
				found  = true;
			}
		}
		if (found && max_id < 1000) {
			return max_id + 1;
		}
	}
	const std::string manifest = ReadHostFile("/app0/Data/chunkmanifest");
	uint32_t          max_id   = 0;
	bool              found    = false;
	static const char kIdField[] = {0x08, 'i', 'd', 0x00};
	for (size_t pos = 0; pos + 8 <= manifest.size(); pos++) {
		if (std::memcmp(manifest.data() + pos, kIdField, 4) == 0) {
			uint32_t id = 0;
			std::memcpy(&id, manifest.data() + pos + 4, 4);
			if (id < 1000) {
				max_id = std::max(max_id, id);
				found  = true;
			}
		}
	}
	return found ? max_id + 1 : 0;
}
HLE(PlayGoInitialize) { // (PlayGoInitParams*): {buf_addr, buf_size, reserved}
	if (a[0] == 0 || Read64(a[0]) == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	if (Read32(a[0] + 8) < 2u * 1024u * 1024u) {
		return Ret(r, kPlayGoErrBadSize);
	}
	g_chunks_num = ReadChunkCount();
	return Ret(r, 0);
}
HLE(PlayGoOpen) { // (int* handle, param)
	if (a[0] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	if (a[1] != 0) {
		return Ret(r, kPlayGoErrInvalidArg);
	}
	if (g_chunks_num == 0) {
		return Ret(r, kPlayGoErrNotStarted);
	}
	Write32(a[0], 1);
	return Ret(r, 0);
}
bool BadHandle(uint64_t h) {
	return Int(h) != 1;
}
HLE(PlayGoClose) {
	return Ret(r, BadHandle(a[0]) ? kPlayGoErrBadHandle : 0);
}
// Checks `n` chunk ids at `ids`; 0 or an error.
uint32_t CheckChunks(uint64_t ids, uint32_t n) {
	for (uint32_t i = 0; i < n; i++) {
		if (Read16(ids + i * 2u) >= g_chunks_num) {
			return kPlayGoErrBadChunkId;
		}
	}
	return 0;
}
HLE(PlayGoGetLocus) { // (handle, ids, n, int8_t* loci): everything is installed
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0 || a[3] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	const uint32_t n = static_cast<uint32_t>(a[2]);
	if (n == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	for (uint32_t i = 0; i < n; i++) {
		if (Read16(a[1] + i * 2u) >= g_chunks_num) {
			return Ret(r, kPlayGoErrBadChunkId);
		}
		Write8(a[3] + i, static_cast<uint8_t>(kLocusLocalFast));
	}
	return Ret(r, 0);
}
HLE(PlayGoGetInstallSpeed) {
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	Write32(a[1], 2); // full speed
	return Ret(r, 0);
}
HLE(PlayGoSetInstallSpeed) {
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	return Ret(r, Int(a[1]) < 0 || Int(a[1]) > 2 ? kPlayGoErrBadSpeed : 0);
}
HLE(PlayGoGetChunkId) { // (handle, uint16_t* list, n, uint32_t* out_n)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[3] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	const uint32_t n = static_cast<uint32_t>(a[2]);
	if (a[1] != 0 && n == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	if (a[1] == 0) {
		Write32(a[3], g_chunks_num);
		return Ret(r, 0);
	}
	const uint32_t count = std::min(n, g_chunks_num);
	for (uint32_t i = 0; i < count; i++) {
		Write16(a[1] + i * 2u, static_cast<uint16_t>(i));
	}
	Write32(a[3], count);
	return Ret(r, 0);
}
HLE(PlayGoGetToDoList) { // nothing left to install
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[3] == 0 || (a[2] != 0 && a[1] == 0)) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	Write32(a[3], 0);
	return Ret(r, 0);
}
bool ValidLocus(int8_t l) {
	return l == 0 || l == 2 || l == 3;
}
HLE(PlayGoSetToDoList) { // (handle, PlayGoToDo* {uint16 id, int8 locus, int8}, n)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	const uint32_t n = static_cast<uint32_t>(a[2]);
	if (n == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	for (uint32_t i = 0; i < n; i++) {
		if (Read16(a[1] + i * 4u) >= g_chunks_num) {
			return Ret(r, kPlayGoErrBadChunkId);
		}
		if (!ValidLocus(static_cast<int8_t>(Read8(a[1] + i * 4u + 2)))) {
			return Ret(r, kPlayGoErrBadLocus);
		}
	}
	return Ret(r, 0);
}
HLE(PlayGoPrefetch) { // (handle, ids, n, minimum_locus)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	if (static_cast<uint32_t>(a[2]) == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	if (!ValidLocus(static_cast<int8_t>(a[3]))) {
		return Ret(r, kPlayGoErrBadLocus);
	}
	return Ret(r, CheckChunks(a[1], static_cast<uint32_t>(a[2])));
}
HLE(PlayGoGetEta) { // (handle, ids, n, int64_t* eta)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0 || a[3] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	if (static_cast<uint32_t>(a[2]) == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	if (const uint32_t e = CheckChunks(a[1], static_cast<uint32_t>(a[2])); e != 0) {
		return Ret(r, e);
	}
	Write64(a[3], 0);
	return Ret(r, 0);
}
HLE(PlayGoGetLanguageMask) {
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	Write64(a[1], ~0ull);
	return Ret(r, 0);
}
HLE(PlayGoGetProgress) { // (handle, ids, n, {progress_size, total_size}*)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[1] == 0 || a[3] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	const uint32_t n = static_cast<uint32_t>(a[2]);
	if (n == 0) {
		return Ret(r, kPlayGoErrBadSize);
	}
	if (const uint32_t e = CheckChunks(a[1], n); e != 0) {
		return Ret(r, e);
	}
	Write64(a[3], n);
	Write64(a[3] + 8, n);
	return Ret(r, 0);
}
HLE(PlayGoGetOptionalChunk) { // (handle, type, uint64_t* mask)
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[2] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	if (Int(a[1]) != 0 && Int(a[1]) != 1) {
		return Ret(r, kPlayGoErrBadOptional);
	}
	Write64(a[2], Int(a[1]) == 0 ? ~0ull : 0x1full);
	return Ret(r, 0);
}
HLE(PlayGoPrefetchOptionalChunk) {
	if (BadHandle(a[0])) {
		return Ret(r, kPlayGoErrBadHandle);
	}
	if (a[2] == 0) {
		return Ret(r, kPlayGoErrBadPointer);
	}
	return Ret(r, Int(a[1]) != 0 && Int(a[1]) != 1 ? kPlayGoErrBadOptional : 0);
}

// --- Random (src/libs/libNet.cpp) and Coredump (src/libs/libKernel.cpp) ---

HLE(RandomGetRandomNumber) { // (buf, size <= 64)
	if ((a[0] == 0 && a[1] != 0) || a[1] > 64) {
		return Ret(r, 0x817c0016u);
	}
	std::vector<uint8_t> bytes(a[1]);
	for (auto& b: bytes) {
		b = static_cast<uint8_t>(emscripten_random() * 256.0);
	}
	WriteBytes(a[0], bytes.data(), bytes.size());
	return Ret(r, 0);
}

// --- Rtc (src/libs/libRtc.cpp): ticks are microseconds since 0001-01-01 ---

constexpr uint32_t kRtcErrInvalidPointer = 0x80B50002u;
constexpr uint32_t kRtcErrInvalidValue   = 0x80B50003u;
constexpr uint32_t kRtcErrInvalidYear    = 0x80B50008u;
constexpr uint32_t kRtcErrInvalidMonth   = 0x80B50009u;
constexpr uint32_t kRtcErrInvalidDay     = 0x80B5000Au;
constexpr uint32_t kRtcErrInvalidHour    = 0x80B5000Bu;
constexpr uint32_t kRtcErrInvalidMinute  = 0x80B5000Cu;
constexpr uint32_t kRtcErrInvalidSecond  = 0x80B5000Du;
constexpr uint32_t kRtcErrInvalidUsec    = 0x80B5000Eu;
constexpr uint64_t kRtcUnixEpochTicks    = 0xdcbffeff2bc000ull;
constexpr uint64_t kRtcWin32EpochTicks   = 0xb36168b6a58000ull;

struct RtcDateTime {
	uint16_t year, month, day, hour, minute, second;
	uint32_t microsecond;
};
static_assert(sizeof(RtcDateTime) == 16);

bool IsLeap(int y) {
	return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
}
// Days in the month, or an error (negative as int64) for a bad year or month.
int64_t DaysInMonth(int year, int month) {
	if (year <= 0 || year > 9999) {
		return -static_cast<int64_t>(kRtcErrInvalidYear);
	}
	if (month <= 0 || month > 12) {
		return -static_cast<int64_t>(kRtcErrInvalidMonth);
	}
	static const int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
	return month == 2 && IsLeap(year) ? 29 : kDays[month - 1];
}
uint32_t RtcCheck(const RtcDateTime& t) {
	if (t.year == 0 || t.year > 9999) {
		return kRtcErrInvalidYear;
	}
	if (t.month == 0 || t.month > 12) {
		return kRtcErrInvalidMonth;
	}
	if (t.day == 0 || t.day > DaysInMonth(t.year, t.month)) {
		return kRtcErrInvalidDay;
	}
	if (t.hour >= 24) {
		return kRtcErrInvalidHour;
	}
	if (t.minute >= 60) {
		return kRtcErrInvalidMinute;
	}
	if (t.second >= 60) {
		return kRtcErrInvalidSecond;
	}
	return t.microsecond >= 1000000 ? kRtcErrInvalidUsec : 0;
}
// RtcSetTick: the date of a tick.
uint32_t TickToDate(uint64_t tick, RtcDateTime* t) {
	uint64_t days = tick / 86400000000ull;
	uint64_t usec = tick % 86400000000ull;
	days += 307;
	uint64_t j  = (days << 2) - 1;
	uint64_t ly = j / 146097;
	j -= 146097 * ly;
	uint64_t ld = j >> 2;
	j           = ((ld << 2) + 3) / 1461;
	ld          = (((ld << 2) + 7) - 1461 * j) >> 2;
	uint64_t lm = (5 * ld - 3) / 153;
	ld          = (5 * ld + 2 - 153 * lm) / 5;
	ly          = 100 * ly + j;
	if (lm < 10) {
		lm += 3;
	} else {
		lm -= 9;
		ly++;
	}
	if (ly == 0 || ly > 9999) {
		return kRtcErrInvalidValue;
	}
	t->year        = static_cast<uint16_t>(ly);
	t->month       = static_cast<uint16_t>(lm);
	t->day         = static_cast<uint16_t>(ld);
	t->hour        = static_cast<uint16_t>(usec / 3600000000ull);
	usec %= 3600000000ull;
	t->minute      = static_cast<uint16_t>(usec / 60000000ull);
	usec %= 60000000ull;
	t->second      = static_cast<uint16_t>(usec / 1000000ull);
	t->microsecond = static_cast<uint32_t>(usec % 1000000ull);
	return RtcCheck(*t);
}
// RtcGetTick: the tick of a date.
uint32_t DateToTick(const RtcDateTime& t, uint64_t* tick) {
	if (const uint32_t e = RtcCheck(t); e != 0) {
		return e;
	}
	uint64_t year  = t.year;
	uint64_t month = t.month;
	if (month > 2) {
		month -= 3;
	} else {
		month += 9;
		year -= 1;
	}
	const uint64_t c    = year / 100;
	const uint64_t ya   = year - 100 * c;
	uint64_t       days = ((146097 * c) >> 2) + ((1461 * ya) >> 2) + (153 * month + 2) / 5 + t.day;
	days -= 307;
	*tick = days * 86400000000ull + t.hour * 3600000000ull + t.minute * 60000000ull +
	        t.second * 1000000ull + t.microsecond;
	return 0;
}
uint64_t NowTick() {
	return kRtcUnixEpochTicks + static_cast<uint64_t>(emscripten_date_now() * 1000.0);
}
HLE(RtcCheckValid) {
	RtcDateTime t {};
	return Ret(r, !ReadStruct(a[0], &t) ? kRtcErrInvalidPointer : RtcCheck(t));
}
HLE(RtcIsLeapYear) {
	const int y = Int(a[0]);
	return Ret(r, y <= 0 || y > 9999 ? kRtcErrInvalidYear : (IsLeap(y) ? 1 : 0));
}
HLE(RtcGetDaysInMonth) {
	const int64_t d = DaysInMonth(Int(a[0]), Int(a[1]));
	return Ret(r, d < 0 ? -d : d);
}
HLE(RtcGetDayOfWeek) { // Sunday is 0
	const int     y = Int(a[0]), m = Int(a[1]), d = Int(a[2]);
	const int64_t n = DaysInMonth(y, m);
	if (n < 0) {
		return Ret(r, -n);
	}
	if (d <= 0 || d > n) {
		return Ret(r, kRtcErrInvalidDay);
	}
	RtcDateTime t {static_cast<uint16_t>(y), static_cast<uint16_t>(m), static_cast<uint16_t>(d), 0, 0, 0, 0};
	uint64_t    tick = 0;
	DateToTick(t, &tick);
	return Ret(r, static_cast<int64_t>((tick / 86400000000ull + 1) % 7)); // 0001-01-01 was a Monday
}
HLE(RtcGetTickResolution) {
	return Ret(r, 1000000);
}
HLE(RtcSetTick) { // (RtcDateTime*, const RtcTick*)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	RtcDateTime    t {};
	const uint32_t e = TickToDate(Read64(a[1]), &t);
	if (e != kRtcErrInvalidValue) {
		WriteStruct(a[0], t);
	}
	return Ret(r, e);
}
HLE(RtcGetTick) { // (const RtcDateTime*, RtcTick*)
	RtcDateTime t {};
	if (!ReadStruct(a[0], &t) || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	uint64_t       tick = 0;
	const uint32_t e    = DateToTick(t, &tick);
	if (e == 0) {
		Write64(a[1], tick);
	}
	return Ret(r, e);
}
HLE(RtcGetCurrentTick) {
	if (a[0] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	Write64(a[0], NowTick());
	return Ret(r, 0);
}
Action CurrentClock(uint64_t out, int32_t zone_minutes, uint64_t* r) {
	if (out == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	RtcDateTime    t {};
	const uint32_t e = TickToDate(NowTick() + static_cast<int64_t>(zone_minutes) * 60000000ll, &t);
	WriteStruct(out, t);
	return Ret(r, e);
}
HLE(RtcGetCurrentClock) { // (RtcDateTime*, time_zone_minutes)
	return CurrentClock(a[0], Int(a[1]), r);
}
HLE(RtcGetCurrentClockLocalTime) {
	return CurrentClock(a[0], BrowserTimeZoneMinutes(), r);
}
HLE(RtcCopyTick) { // ConvertUtcToLocalTime, ConvertLocalTimeToUtc: KytyPS5 keeps ticks in UTC
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	Write64(a[1], Read64(a[0]));
	return Ret(r, 0);
}
HLE(RtcFormatRFC3339) { // (char* out, const RtcTick* utc, time_zone_minutes)
	if (a[0] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	uint64_t      tick   = a[1] == 0 ? NowTick() : Read64(a[1]);
	const int32_t zone   = Int(a[2]);
	const int64_t offset = static_cast<int64_t>(zone) * 60000000ll;
	if (offset < 0 && tick < static_cast<uint64_t>(-offset)) {
		return Ret(r, kRtcErrInvalidValue);
	}
	tick = static_cast<uint64_t>(static_cast<int64_t>(tick) + offset);
	RtcDateTime t {};
	if (const uint32_t e = TickToDate(tick, &t); e != 0) {
		return Ret(r, e);
	}
	char z[8] = "Z";
	if (zone != 0) {
		const int m = zone < 0 ? -zone : zone;
		std::snprintf(z, sizeof(z), "%c%02d:%02d", zone < 0 ? '-' : '+', m / 60, m % 60);
	}
	char out[32] = {};
	std::snprintf(out, sizeof(out), "%04u-%02u-%02uT%02u:%02u:%02u.%02u%s", t.year, t.month, t.day,
	              t.hour, t.minute, t.second, t.microsecond / 10000, z);
	WriteCString(a[0], out, 32);
	return Ret(r, 0);
}
HLE(RtcParseRFC3339) { // (RtcTick* utc, const char*)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	const std::string s = ReadString(a[1], 64);
	RtcDateTime       t {};
	int               parsed = 0;
	if (std::sscanf(s.c_str(), "%hu-%hu-%huT%hu:%hu:%hu%n", &t.year, &t.month, &t.day, &t.hour,
	                &t.minute, &t.second, &parsed) != 6) {
		return Ret(r, kRtcErrInvalidValue);
	}
	const char* pos = s.c_str() + parsed;
	if (*pos == '.') {
		pos++;
		uint32_t us = 0;
		int      digits = 0;
		for (; *pos >= '0' && *pos <= '9'; pos++, digits++) {
			if (digits < 6) {
				us = us * 10 + static_cast<uint32_t>(*pos - '0');
			}
		}
		for (; digits > 0 && digits < 6; digits++) {
			us *= 10;
		}
		t.microsecond = us;
	}
	uint64_t tick = 0;
	if (const uint32_t e = DateToTick(t, &tick); e != 0) {
		return Ret(r, e);
	}
	if (*pos != 'Z' && *pos != '\0') {
		int h = 0, m = 0;
		if ((*pos != '+' && *pos != '-') || std::sscanf(pos + 1, "%02d:%02d", &h, &m) != 2) {
			return Ret(r, kRtcErrInvalidValue);
		}
		const int64_t offset = static_cast<int64_t>(*pos == '-' ? -(h * 60 + m) : h * 60 + m) * 60000000ll;
		if (offset > 0 && tick < static_cast<uint64_t>(offset)) {
			return Ret(r, kRtcErrInvalidValue);
		}
		tick = static_cast<uint64_t>(static_cast<int64_t>(tick) - offset);
	}
	Write64(a[0], tick);
	return Ret(r, 0);
}
HLE(RtcGetTime_t) { // (const RtcDateTime*, int64_t* seconds)
	RtcDateTime t {};
	if (!ReadStruct(a[0], &t) || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	uint64_t tick = 0;
	if (const uint32_t e = DateToTick(t, &tick); e != 0) {
		return Ret(r, e);
	}
	Write64(a[1], tick < kRtcUnixEpochTicks ? 0 : (tick - kRtcUnixEpochTicks) / 1000000ull);
	return Ret(r, 0);
}
HLE(RtcGetWin32FileTime) { // (const RtcDateTime*, uint64_t*)
	RtcDateTime t {};
	if (!ReadStruct(a[0], &t) || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	uint64_t tick = 0;
	if (const uint32_t e = DateToTick(t, &tick); e != 0) {
		return Ret(r, e);
	}
	Write64(a[1], tick < kRtcWin32EpochTicks ? 0 : (tick - kRtcWin32EpochTicks) * 10ull);
	return Ret(r, 0);
}
Action SetDateFromTick(uint64_t out, uint64_t tick, uint64_t* r) {
	RtcDateTime    t {};
	const uint32_t e = TickToDate(tick, &t);
	if (e != kRtcErrInvalidValue) {
		WriteStruct(out, t);
	}
	return Ret(r, e);
}
HLE(RtcSetWin32FileTime) { // (RtcDateTime*, uint64_t)
	if (a[0] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	if (a[1] / 10ull > ~0ull - kRtcWin32EpochTicks) {
		return Ret(r, kRtcErrInvalidValue);
	}
	return SetDateFromTick(a[0], a[1] / 10ull + kRtcWin32EpochTicks, r);
}
HLE(RtcSetTime_t) { // (RtcDateTime*, int64_t)
	if (a[0] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	const auto sec = static_cast<int64_t>(a[1]);
	if (sec < 0 || static_cast<uint64_t>(sec) > (~0ull - kRtcUnixEpochTicks) / 1000000ull) {
		return Ret(r, kRtcErrInvalidValue);
	}
	return SetDateFromTick(a[0], static_cast<uint64_t>(sec) * 1000000ull + kRtcUnixEpochTicks, r);
}
// RtcTickAdd*: (RtcTick* dst, const RtcTick* src, amount) with the amount in units of `Scale`
// ticks; hours, days and weeks take an int32.
template <int64_t Scale, bool Int32>
Action RtcTickAdd(const uint64_t* a, uint64_t* r) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kRtcErrInvalidPointer);
	}
	const int64_t n = Int32 ? Int(a[2]) : static_cast<int64_t>(a[2]);
	Write64(a[0], Read64(a[1]) + static_cast<uint64_t>(n * Scale));
	return Ret(r, 0);
}

// --- NetCtl (src/libs/network.cpp): the browser has no network, so the PS5 is disconnected,
// the way KytyPS5 reports it with network_connected off ---

constexpr uint32_t kNetCtlErrCallbackMax  = 0x80412103u;
constexpr uint32_t kNetCtlErrIdNotFound   = 0x80412104u;
constexpr uint32_t kNetCtlErrInvalidId    = 0x80412105u;
constexpr uint32_t kNetCtlErrInvalidCode  = 0x80412106u;
constexpr uint32_t kNetCtlErrInvalidAddr  = 0x80412107u;
constexpr uint32_t kNetCtlErrNotConnected = 0x80412108u;
constexpr uint32_t kNetCtlErrInvalidType  = 0x8041210fu;
constexpr int      kNetCtlEventDisconnected = 1;

struct NetCtlCallback {
	uint64_t func = 0, arg = 0;
	int      last_event = 0;
};
NetCtlCallback g_netctl_callbacks[8];

HLE(NetCtlGetNatInfo) { // {size, stun_status, nat_type, mapped_addr}
	if (a[0] == 0) {
		return Ret(r, kNetCtlErrInvalidAddr);
	}
	Zero(a[0] + 4, 12);
	return Ret(r, 0);
}
// Tells each callback once that the network is disconnected: one call per CheckCallback, which
// games make every frame.
HLE(NetCtlCheckCallback) {
	for (auto& cb: g_netctl_callbacks) {
		if (cb.func != 0 && cb.last_event != kNetCtlEventDisconnected) {
			cb.last_event = kNetCtlEventDisconnected;
			CallGuestThenReturn(cb.func, kNetCtlEventDisconnected, cb.arg, 0, 0, 0);
			return Action::Jumped;
		}
	}
	return Ret(r, 0);
}
HLE(NetCtlGetState) { // GetState, GetStateV6: (int*)
	if (a[0] == 0) {
		return Ret(r, kNetCtlErrInvalidAddr);
	}
	Write32(a[0], 0); // disconnected
	return Ret(r, 0);
}
HLE(NetCtlRegisterCallback) { // (func, arg, int* cid)
	if (a[0] == 0 || a[2] == 0) {
		return Ret(r, kNetCtlErrInvalidAddr);
	}
	for (int i = 0; i < 8; i++) {
		if (g_netctl_callbacks[i].func == 0) {
			g_netctl_callbacks[i] = {a[0], a[1], 0};
			Write32(a[2], static_cast<uint32_t>(i));
			return Ret(r, 0);
		}
	}
	return Ret(r, kNetCtlErrCallbackMax);
}
HLE(NetCtlUnregisterCallback) {
	const int cid = Int(a[0]);
	if (cid < 0 || cid >= 8) {
		return Ret(r, kNetCtlErrInvalidId);
	}
	if (g_netctl_callbacks[cid].func == 0) {
		return Ret(r, kNetCtlErrIdNotFound);
	}
	g_netctl_callbacks[cid] = {};
	return Ret(r, 0);
}
HLE(NetCtlGetResult) { // (event_type, int* error_code)
	if (a[1] == 0) {
		return Ret(r, kNetCtlErrInvalidAddr);
	}
	const int ev = Int(a[0]);
	if (ev < 1 || ev > 3) {
		return Ret(r, kNetCtlErrInvalidType);
	}
	Write32(a[1], 0);
	return Ret(r, 0);
}
HLE(NetCtlGetInfo) { // (code, info*)
	if (a[1] == 0) {
		return Ret(r, kNetCtlErrInvalidAddr);
	}
	if (Int(a[0]) < 1 || Int(a[0]) > 21) {
		return Ret(r, kNetCtlErrInvalidCode);
	}
	return Ret(r, kNetCtlErrNotConnected);
}

// --- NpManager (src/libs/network.cpp): the user isn't signed in to PSN, as in KytyPS5 with
// PSN emulation off ---

constexpr uint32_t kNpErrInvalidArgument     = 0x80550003u;
constexpr uint32_t kNpErrSignedOut           = 0x80550006u;
constexpr uint32_t kNpErrCallbackRegistered  = 0x80550008u;
constexpr uint32_t kNpErrInvalidSize         = 0x80550011u;
constexpr uint32_t kNpErrAborted             = 0x80550012u;
constexpr uint32_t kNpErrRequestMax          = 0x80550013u;
constexpr uint32_t kNpErrRequestNotFound     = 0x80550014u;
constexpr uint32_t kNpErrInvalidId           = 0x80550015u;
constexpr uint32_t kNpStateSignedOut         = 1;

enum class NpRequestState { Free, Ready, Aborted, Complete };
struct NpRequest {
	NpRequestState state  = NpRequestState::Free;
	bool           async  = false;
	uint32_t       result = 0;
};
std::vector<NpRequest> g_np_requests;
struct NpStateCallback {
	uint64_t callback = 0, userdata = 0;
	bool     pending  = false;
};
std::vector<NpStateCallback> g_np_callbacks;

uint32_t NpCreateRequestId(bool async) {
	for (size_t i = 0; i < g_np_requests.size(); i++) {
		if (g_np_requests[i].state == NpRequestState::Free) {
			g_np_requests[i] = {NpRequestState::Ready, async, 0};
			return static_cast<uint32_t>(i + 1);
		}
	}
	if (g_np_requests.size() >= 128) {
		return kNpErrRequestMax;
	}
	g_np_requests.push_back({NpRequestState::Ready, async, 0});
	return static_cast<uint32_t>(g_np_requests.size());
}
NpRequest* NpRequestAt(int id) {
	if (id <= 0 || static_cast<size_t>(id) > g_np_requests.size() ||
	    g_np_requests[id - 1].state == NpRequestState::Free) {
		return nullptr;
	}
	return &g_np_requests[id - 1];
}
// np_complete_locked: finishes a request with `result`; an async one reports it through PollAsync.
uint32_t NpComplete(NpRequest* q, uint32_t result) {
	if (q->state == NpRequestState::Complete) {
		q->result = kNpErrInvalidArgument;
		return kNpErrInvalidArgument;
	}
	if (q->state == NpRequestState::Aborted) {
		q->result = kNpErrAborted;
		return kNpErrAborted;
	}
	q->state  = NpRequestState::Complete;
	q->result = result;
	return q->async ? 0 : result;
}
HLE(NpCheckCallback) { // state callbacks hear once that the user is signed out
	for (auto& cb: g_np_callbacks) {
		if (cb.pending) {
			cb.pending = false;
			CallGuestThenReturn(cb.callback, kUserId, kNpStateSignedOut, cb.userdata, 0, 0);
			return Action::Jumped;
		}
	}
	return Ret(r, 0);
}
HLE(NpRegisterStateCallbackA) { // (callback, userdata) -> handle
	if (a[0] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	for (const auto& cb: g_np_callbacks) {
		if (cb.callback == a[0]) {
			return Ret(r, kNpErrCallbackRegistered);
		}
	}
	g_np_callbacks.push_back({a[0], a[1], true});
	return Ret(r, static_cast<int64_t>(g_np_callbacks.size()));
}
// The signed-in-only getters: (user_id, out*) clear `Bytes` of the output and fail.
template <int Bytes>
Action NpSignedOutGetter(const uint64_t* a, uint64_t* r) {
	if (a[1] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	Zero(a[1], Bytes);
	return Ret(r, kNpErrSignedOut);
}
HLE(NpGetUserIdByAccountId) {
	return Ret(r, a[0] == 0 || a[1] == 0 ? kNpErrInvalidArgument : kNpErrSignedOut);
}
// Request-based getters: (req_id, user_id, out*) clear `Bytes` and complete the request.
template <int Bytes>
Action NpRequestGetter(const uint64_t* a, uint64_t* r) {
	if (Int(a[0]) <= 0 || a[2] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	NpRequest* q = NpRequestAt(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kNpErrRequestNotFound);
	}
	Zero(a[2], Bytes);
	return Ret(r, NpComplete(q, kNpErrSignedOut));
}
HLE(NpCreateRequest) {
	return Ret(r, NpCreateRequestId(false));
}
HLE(NpCreateAsyncRequest) { // (param*): size >= 24
	if (a[0] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	if (Read64(a[0]) < 24) {
		return Ret(r, kNpErrInvalidSize);
	}
	return Ret(r, NpCreateRequestId(true));
}
HLE(NpDeleteRequest) {
	NpRequest* q = NpRequestAt(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kNpErrRequestNotFound);
	}
	*q = {};
	return Ret(r, 0);
}
HLE(NpAbortRequest) {
	NpRequest* q = NpRequestAt(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kNpErrRequestNotFound);
	}
	q->state  = NpRequestState::Aborted;
	q->result = kNpErrAborted;
	return Ret(r, 0);
}
HLE(NpCheckNpAvailability) { // (req_id, const char* user, int* result)
	if (Int(a[0]) <= 0 || a[1] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	if (a[2] != 0) {
		Write32(a[2], 0);
	}
	NpRequest* q = NpRequestAt(Int(a[0]));
	return Ret(r, q == nullptr ? kNpErrRequestNotFound : NpComplete(q, kNpErrSignedOut));
}
HLE(NpCheckNpReachability) { // (req_id, user_id)
	if (Int(a[0]) <= 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	NpRequest* q = NpRequestAt(Int(a[0]));
	return Ret(r, q == nullptr ? kNpErrRequestNotFound : NpComplete(q, kNpErrSignedOut));
}
HLE(NpPollAsync) { // (req_id, int* result)
	if (a[1] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	NpRequest* q = NpRequestAt(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kNpErrRequestNotFound);
	}
	if (!q->async || q->state == NpRequestState::Ready) {
		return Ret(r, kNpErrInvalidId);
	}
	Write32(a[1], q->result);
	return Ret(r, 0);
}
HLE(NpCheckPremium) { // (req_id, param*, result*)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	if (Read64(a[1]) < 56) {
		return Ret(r, kNpErrInvalidSize);
	}
	NpRequest* q = NpRequestAt(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kNpErrRequestNotFound);
	}
	Zero(a[2], 33);
	return Ret(r, NpComplete(q, kNpErrSignedOut));
}
HLE(NpGetState) { // (user_id, uint32_t*)
	Write32(a[1], kNpStateSignedOut);
	return Ret(r, 0);
}
HLE(NpGetNpReachabilityState) {
	if (a[1] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	Write32(a[1], 0); // unavailable
	return Ret(r, 0);
}
HLE(NpHasSignedUp) { // (user_id, bool*)
	if (a[1] == 0) {
		return Ret(r, kNpErrInvalidArgument);
	}
	Write8(a[1], 0);
	return Ret(r, 0);
}

// --- Net (src/libs/libNet.cpp): sockets that exist but can't reach anything ---

constexpr uint32_t kNetErrBase         = 0x80410100u; // + errno
constexpr int      kNetEinval          = 22;
constexpr int      kNetEbadf           = 9;
constexpr int      kNetEfault          = 14;
constexpr int      kNetEwouldblock     = 35;
constexpr int      kNetEnetunreach     = 51;
constexpr int      kNetEnetdown        = 50;
constexpr int      kNetEafnosupport    = 47;

uint64_t g_net_errno_addr = 0;
int      g_net_next_id    = 1;

Action NetFail(int err, uint64_t* r) {
	Write32(g_net_errno_addr, static_cast<uint32_t>(err));
	return Ret(r, kNetErrBase + static_cast<uint32_t>(err));
}
HLE(NetGetErrorAddr) {
	return Ret64(r, g_net_errno_addr);
}
HLE(NetNewId) { // PoolCreate, ResolverCreate, Socket, EpollCreate: a fresh positive id
	return Ret(r, g_net_next_id++);
}
HLE(NetGetMemoryPoolStats) { // (memid, stats*): {pool_size, max_inuse, current_inuse, reserved}
	if (a[1] == 0) {
		return NetFail(kNetEinval, r);
	}
	Zero(a[1], 32);
	return Ret(r, 0);
}
HLE(NetConnect) {
	return NetFail(kNetEnetunreach, r);
}
HLE(NetSendto) { // Send, Sendto
	return NetFail(kNetEnetunreach, r);
}
HLE(NetRecv) { // Recv, Recvfrom, Accept: nothing ever arrives
	return NetFail(kNetEwouldblock, r);
}
HLE(NetGetsockname) { // (s, sockaddr*, uint32_t* len): an unbound IPv4 address
	if (a[1] == 0 || a[2] == 0) {
		return NetFail(kNetEinval, r);
	}
	uint8_t addr[16] = {16, 2}; // sin_len, sin_family = AF_INET
	WriteBytes(a[1], addr, std::min<uint32_t>(Read32(a[2]), sizeof(addr)));
	Write32(a[2], sizeof(addr));
	return Ret(r, 0);
}
HLE(NetGetsockopt) { // (s, level, name, void* val, uint32_t* len): zeros
	if (a[3] != 0 && a[4] != 0) {
		Zero(a[3], std::min<uint32_t>(Read32(a[4]), 64));
	}
	return Ret(r, 0);
}
// (eid, events*, max, timeout in microseconds): no event ever comes here, so as in KytyPS5's
// EpollWait with nothing to report, the call returns 0 once the timeout has passed, and the thread
// sleeps until then instead of polling again at once. A wait without a timeout (-1) returns after
// a second, which lets a loop around it go on.
HLE(NetEpollWait) {
	const auto timeout = static_cast<int32_t>(a[3]);
	if (a[1] == 0) {
		return NetFail(kNetEfault, r);
	}
	if (static_cast<int32_t>(a[2]) <= 0 || timeout < -1) {
		return NetFail(kNetEinval, r);
	}
	*r = 0;
	if (timeout == 0) {
		return Action::Return;
	}
	SleepUntilUs(ElapsedUs() + (timeout < 0 ? 1000000u : static_cast<uint32_t>(timeout)));
	return Action::Yield;
}
HLE(NetResolverStart) { // StartNtoa(rid, host, addr*, ...), StartNtoaMultipleRecords(rid, host, info*, ...)
	if (a[1] == 0 || a[2] == 0) {
		return NetFail(kNetEinval, r);
	}
	// A numeric IPv4 address resolves without DNS, as in KytyPS5.
	const std::string host = ReadString(a[1], 256);
	unsigned          b[4] = {};
	char              tail = 0;
	if (std::sscanf(host.c_str(), "%u.%u.%u.%u%c", &b[0], &b[1], &b[2], &b[3], &tail) == 4 &&
	    b[0] < 256 && b[1] < 256 && b[2] < 256 && b[3] < 256) {
		const uint8_t ip[4] = {static_cast<uint8_t>(b[0]), static_cast<uint8_t>(b[1]),
		                       static_cast<uint8_t>(b[2]), static_cast<uint8_t>(b[3])};
		WriteBytes(a[2], ip, 4);
		return Ret(r, 0);
	}
	return NetFail(kNetEnetdown, r);
}
HLE(NetInetPton) { // (af, src, dst): IPv4
	if (a[1] == 0 || a[2] == 0) {
		return NetFail(kNetEinval, r);
	}
	if (Int(a[0]) != 2) {
		return NetFail(kNetEafnosupport, r);
	}
	unsigned b[4] = {};
	char     tail = 0;
	const std::string s = ReadString(a[1], 64);
	if (std::sscanf(s.c_str(), "%u.%u.%u.%u%c", &b[0], &b[1], &b[2], &b[3], &tail) != 4 || b[0] > 255 ||
	    b[1] > 255 || b[2] > 255 || b[3] > 255) {
		return Ret(r, 0);
	}
	const uint8_t ip[4] = {static_cast<uint8_t>(b[0]), static_cast<uint8_t>(b[1]),
	                       static_cast<uint8_t>(b[2]), static_cast<uint8_t>(b[3])};
	WriteBytes(a[2], ip, 4);
	return Ret(r, 1);
}
HLE(NetInetNtop) { // (af, src, dst, size) -> dst or 0
	if (Int(a[0]) != 2 || a[1] == 0 || a[2] == 0) {
		Write32(g_net_errno_addr, kNetEafnosupport);
		return Ret64(r, 0);
	}
	uint8_t ip[4] = {};
	kyty_cpu_read(a[1], ip, 4);
	char s[16] = {};
	std::snprintf(s, sizeof(s), "%u.%u.%u.%u", ip[0], ip[1], ip[2], ip[3]);
	if (std::strlen(s) + 1 > static_cast<uint32_t>(a[3])) {
		Write32(g_net_errno_addr, 28); // ENOSPC
		return Ret64(r, 0);
	}
	WriteCString(a[2], s, static_cast<uint32_t>(a[3]));
	return Ret64(r, a[2]);
}
HLE(NetEtherNtostr) { // (const uint8_t[6], char*, len)
	if (a[0] == 0 || a[1] == 0 || a[2] < 18) {
		return NetFail(kNetEinval, r);
	}
	uint8_t m[6] = {};
	kyty_cpu_read(a[0], m, 6);
	char s[18] = {};
	std::snprintf(s, sizeof(s), "%02x:%02x:%02x:%02x:%02x:%02x", m[0], m[1], m[2], m[3], m[4], m[5]);
	WriteCString(a[1], s, 18);
	return Ret(r, 0);
}
HLE(NetGetMacAddress) { // (uint8_t[6]*, flags)
	if (a[0] == 0) {
		return NetFail(kNetEinval, r);
	}
	Zero(a[0], 6);
	return Ret(r, 0);
}
HLE(NetHtonl) {
	const auto v = static_cast<uint32_t>(a[0]);
	return Ret64(r, ((v & 0xffu) << 24u) | ((v & 0xff00u) << 8u) | ((v >> 8u) & 0xff00u) | (v >> 24u));
}
HLE(NetHtons) {
	const auto v = static_cast<uint16_t>(a[0]);
	return Ret64(r, static_cast<uint16_t>((v << 8u) | (v >> 8u)));
}

// --- Ssl and Http (src/libs/network.cpp): contexts and requests exist, sending times out ---

constexpr uint32_t kSslErrInvalidId   = 0x8095F006u;
constexpr uint32_t kSslErrInvalidArg  = 0x8095177Au;
constexpr uint32_t kSslErrNotFound    = 0x8095F004u;
constexpr uint32_t kHttpErrInvalidId    = 0x80431100u;
constexpr uint32_t kHttpErrInvalidValue = 0x804311feu;
constexpr uint32_t kHttpErrOutOfMemory  = 0x80431022u;
constexpr uint32_t kHttpErrBeforeSend   = 0x80431065u;
constexpr uint32_t kHttpErrTimeout      = 0x80431068u;

enum class HttpKind { Ssl, Context, Template, Connection, Request, Epoll };
struct HttpObject {
	HttpKind kind;
	bool     sent = false;
};
std::map<int, HttpObject> g_http;
int                       g_http_next = 1;

int HttpNew(HttpKind kind) {
	g_http[g_http_next] = {kind, false};
	return g_http_next++;
}
bool HttpIs(uint64_t id, std::initializer_list<HttpKind> kinds) {
	auto it = g_http.find(Int(id));
	return it != g_http.end() && std::find(kinds.begin(), kinds.end(), it->second.kind) != kinds.end();
}
bool HttpBase(uint64_t id) { // a template, connection or request: what the Set* functions take
	return HttpIs(id, {HttpKind::Template, HttpKind::Connection, HttpKind::Request});
}
HLE(SslInit) {
	return Ret(r, HttpNew(HttpKind::Ssl));
}
HLE(SslTerm) {
	if (!HttpIs(a[0], {HttpKind::Ssl})) {
		return Ret(r, kSslErrInvalidId);
	}
	g_http.erase(Int(a[0]));
	return Ret(r, 0);
}
HLE(SslGetCaCerts) { // (ctx, SslCaCerts* {data, num, pool}): none
	if (a[1] == 0) {
		return Ret(r, kSslErrInvalidArg);
	}
	if (!HttpIs(a[0], {HttpKind::Ssl})) {
		return Ret(r, kSslErrInvalidId);
	}
	Zero(a[1], 24);
	return Ret(r, kSslErrNotFound);
}
HLE(SslFreeCaCerts) {
	if (a[1] == 0) {
		return Ret(r, kSslErrInvalidArg);
	}
	if (!HttpIs(a[0], {HttpKind::Ssl})) {
		return Ret(r, kSslErrInvalidId);
	}
	Zero(a[1], 24);
	return Ret(r, 0);
}
HLE(SslGetMemoryPoolStats) {
	if (a[1] != 0) {
		Zero(a[1], 32);
	}
	return Ret(r, HttpIs(a[0], {HttpKind::Ssl}) ? 0 : kSslErrInvalidId);
}
HLE(HttpInit) { // (memid, ssl_ctx_id, pool_size)
	return Ret(r, a[2] == 0 ? kHttpErrOutOfMemory : static_cast<uint32_t>(HttpNew(HttpKind::Context)));
}
template <HttpKind Kind>
Action HttpDelete(const uint64_t* a, uint64_t* r) { // Term, DeleteTemplate/Connection/Request
	if (!HttpIs(a[0], {Kind})) {
		return Ret(r, kHttpErrInvalidId);
	}
	g_http.erase(Int(a[0]));
	return Ret(r, 0);
}
HLE(HttpCreateTemplate) { // (ctx, user_agent, http_ver, auto_proxy)
	return Ret(r, HttpIs(a[0], {HttpKind::Context}) ? HttpNew(HttpKind::Template) : kHttpErrInvalidId);
}
HLE(HttpCreateConnection) { // (tmpl, server, scheme, port, keep_alive)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	return Ret(r, HttpIs(a[0], {HttpKind::Template}) ? HttpNew(HttpKind::Connection) : kHttpErrInvalidId);
}
HLE(HttpCreateConnectionWithURL) { // (tmpl, url, keep_alive)
	if (a[1] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	return Ret(r, HttpIs(a[0], {HttpKind::Template}) ? HttpNew(HttpKind::Connection) : kHttpErrInvalidId);
}
HLE(HttpCreateRequest) { // (conn, method, ...)
	return Ret(r, HttpIs(a[0], {HttpKind::Connection}) ? HttpNew(HttpKind::Request) : kHttpErrInvalidId);
}
HLE(HttpSetOption) { // the Set*/Add* calls on a template, connection or request
	return Ret(r, HttpBase(a[0]) ? 0 : kHttpErrInvalidId);
}
HLE(HttpOnContext) { // LoadCert, UnloadCert
	return Ret(r, HttpIs(a[0], {HttpKind::Context}) ? 0 : kHttpErrInvalidId);
}
HLE(HttpOnRequest) { // AbortRequest, UnsetEpoll, SetChunkedTransferEnabled
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? 0 : kHttpErrInvalidId);
}
HLE(HttpSendRequest) { // nothing answers: the request times out, as in KytyPS5
	auto it = g_http.find(Int(a[0]));
	if (it == g_http.end() || it->second.kind != HttpKind::Request) {
		return Ret(r, kHttpErrInvalidId);
	}
	it->second.sent = true;
	return Ret(r, kHttpErrTimeout);
}
uint32_t HttpSendResult(uint64_t id) {
	return g_http.at(Int(id)).sent ? kHttpErrTimeout : kHttpErrBeforeSend;
}
HLE(HttpGetStatusCode) { // (req, int*)
	if (a[1] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write32(a[1], 0);
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? HttpSendResult(a[0]) : kHttpErrInvalidId);
}
HLE(HttpGetAllResponseHeaders) { // (req, char**, size_t*)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write64(a[1], 0);
	Write64(a[2], 0);
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? HttpSendResult(a[0]) : kHttpErrInvalidId);
}
HLE(HttpGetResponseContentLength) { // (req, int* result, uint64_t* length)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write32(a[1], static_cast<uint32_t>(-1));
	Write64(a[2], 0);
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? HttpSendResult(a[0]) : kHttpErrInvalidId);
}
HLE(HttpsGetSslError) { // (req, int32_t* err, uint32_t* detail)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write32(a[1], 0);
	Write32(a[2], 0);
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? 0 : kHttpErrInvalidId);
}
HLE(HttpGetLastErrno) { // (req, int*)
	if (a[1] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write32(a[1], 0);
	return Ret(r, HttpIs(a[0], {HttpKind::Request}) ? 0 : kHttpErrInvalidId);
}
HLE(HttpCreateEpoll) { // (ctx, HttpEpollHandle*)
	if (a[1] == 0 || !HttpIs(a[0], {HttpKind::Context})) {
		return Ret(r, kHttpErrInvalidValue);
	}
	Write64(a[1], static_cast<uint64_t>(HttpNew(HttpKind::Epoll)));
	return Ret(r, 0);
}
HLE(HttpDestroyEpoll) { // (ctx, handle)
	g_http.erase(Int(a[1]));
	return Ret(r, 0);
}
HLE(HttpWaitRequest) { // (handle, events*, max, timeout): nothing completes
	if (a[0] == 0 || Int(a[2]) < 0 || (Int(a[2]) > 0 && a[1] == 0)) {
		return Ret(r, kHttpErrInvalidValue);
	}
	return Ret(r, 0);
}
// sceHttpUriParse, UriEscape and UriBuild (src/libs/libHttp.cpp). SceHttpUriElement, 80 bytes:
// {int32 opaque, char* scheme, username, password, hostname, path, query, fragment, uint16 port,
// reserved[10]}; a parsed URI's strings go to the caller's pool, in that order.

constexpr uint32_t kHttpErrInvalidUrl = 0x80433060u;
constexpr size_t   kUriMax            = 64 * 1024; // the longest URI or part read from the guest

bool UriAlpha(char c) {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool UriDigit(char c) {
	return c >= '0' && c <= '9';
}
bool UriSchemeChar(char c, bool first) {
	return first ? UriAlpha(c) : UriAlpha(c) || UriDigit(c) || c == '+' || c == '-' || c == '.';
}

struct UriElement {
	int32_t                    opaque = 0;
	std::optional<std::string> scheme, username, password, hostname, path, query, fragment;
	uint16_t                   port = 0;
};

// Writes `e` to the guest at `out`, its strings (an empty query if it has none) to `pool`.
void WriteUriElement(uint64_t out, uint64_t pool, const UriElement& e) {
	uint8_t element[80] = {};
	std::memcpy(element, &e.opaque, 4);
	std::memcpy(element + 64, &e.port, 2);
	if (pool != 0) {
		std::string    bytes;
		const std::string empty;
		const std::optional<std::string>* parts[7] = {&e.scheme, &e.username, &e.password, &e.hostname,
		                                              &e.path,   &e.query,    &e.fragment};
		for (int i = 0; i < 7; i++) {
			const std::string* part = parts[i]->has_value() ? &**parts[i] : (i == 5 ? &empty : nullptr);
			if (part != nullptr) {
				const uint64_t at = pool + bytes.size();
				std::memcpy(element + 8 + 8 * i, &at, 8);
				bytes += *part;
				bytes += '\0';
			}
		}
		WriteBytes(pool, bytes.data(), bytes.size());
	}
	WriteBytes(out, element, sizeof(element));
}

// (SceHttpUriElement* out, const char* url, void* pool, size_t* require, size_t prepare)
HLE(HttpUriParse) {
	const uint64_t out = a[0], pool = a[2], require = a[3], prepare = a[4];
	if (a[1] == 0) {
		return Ret(r, kHttpErrInvalidUrl);
	}
	if (out == 0 && pool == 0 && require == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	const std::string url = ReadString(a[1], kUriMax);
	UriElement        e;
	if (url.empty()) { // an opaque URI with empty scheme, hostname, path and query
		constexpr uint64_t kNeeded = 4;
		e.opaque = 1;
		if (require != 0) {
			Write64(require, kNeeded);
		}
		if (out != 0) {
			WriteUriElement(out, 0, e);
		}
		if (out != 0 && pool != 0) {
			if (prepare != 0 && prepare < kNeeded) {
				return Ret(r, kHttpErrOutOfMemory);
			}
			e.scheme = e.hostname = e.path = e.query = std::string();
			WriteUriElement(out, pool, e);
		}
		return Ret(r, 0);
	}
	size_t i = 0;
	if (!UriSchemeChar(url[0], true)) {
		return Ret(r, kHttpErrInvalidUrl);
	}
	while (i < url.size() && url[i] != ':') {
		if (!UriSchemeChar(url[i], false)) {
			return Ret(r, kHttpErrInvalidUrl);
		}
		i++;
	}
	if (i == url.size()) {
		return Ret(r, kHttpErrInvalidUrl);
	}
	e.scheme = url.substr(0, i);
	i++;
	if (url.compare(i, 2, "//") == 0) {
		i += 2;
		const size_t authority     = i;
		size_t       authority_end = authority;
		while (authority_end < url.size() && url[authority_end] != '/' && url[authority_end] != '?' &&
		       url[authority_end] != '#') {
			authority_end++;
		}
		size_t host_begin = authority;
		for (size_t p = authority; p < authority_end; p++) {
			if (url[p] == '@') {
				const size_t colon = url.find(':', authority);
				if (colon < p) {
					e.username = url.substr(authority, colon - authority);
					e.password = url.substr(colon + 1, p - colon - 1);
				} else {
					e.username = url.substr(authority, p - authority);
				}
				host_begin = p + 1;
			}
		}
		size_t host_end   = authority_end;
		size_t port_begin = std::string::npos;
		if (host_begin < authority_end && url[host_begin] == '[') { // an IPv6 address
			const size_t close = url.find(']', host_begin);
			if (close >= authority_end) {
				return Ret(r, kHttpErrInvalidUrl);
			}
			host_end = close + 1;
			if (host_end < authority_end && url[host_end] == ':') {
				port_begin = host_end + 1;
			}
		} else {
			for (size_t p = host_begin; p < authority_end; p++) {
				if (url[p] == ':') {
					host_end   = p;
					port_begin = p + 1;
					break;
				}
			}
		}
		if (host_begin < host_end) {
			e.hostname = url.substr(host_begin, host_end - host_begin);
		}
		if (port_begin != std::string::npos) {
			if (port_begin == authority_end) {
				return Ret(r, kHttpErrInvalidUrl);
			}
			uint32_t port = 0;
			for (size_t p = port_begin; p < authority_end; p++) {
				if (!UriDigit(url[p])) {
					return Ret(r, kHttpErrInvalidUrl);
				}
				port = port * 10u + static_cast<uint32_t>(url[p] - '0');
				if (port > 65535u) {
					return Ret(r, kHttpErrInvalidUrl);
				}
			}
			e.port = static_cast<uint16_t>(port);
		}
		i = authority_end;
	} else {
		e.opaque = 1;
	}
	const size_t path_begin = i;
	while (i < url.size() && url[i] != '?' && url[i] != '#') {
		i++;
	}
	if (i > path_begin) {
		e.path = url.substr(path_begin, i - path_begin);
	}
	if (i < url.size() && url[i] == '?') { // the query and the fragment keep their '?' and '#'
		const size_t query_begin = i++;
		while (i < url.size() && url[i] != '#') {
			i++;
		}
		e.query = url.substr(query_begin, i - query_begin);
	}
	if (i < url.size() && url[i] == '#') {
		e.fragment = url.substr(i);
	}
	uint64_t needed = e.query.has_value() ? 0 : 1;
	for (const auto* part: {&e.scheme, &e.username, &e.password, &e.hostname, &e.path, &e.query, &e.fragment}) {
		needed += part->has_value() ? (*part)->size() + 1 : 0;
	}
	if (require != 0) {
		Write64(require, needed);
	}
	if (out != 0) {
		WriteUriElement(out, 0, e);
	}
	if (out != 0 && pool != 0) {
		if (prepare != 0 && prepare < needed) {
			return Ret(r, kHttpErrOutOfMemory);
		}
		WriteUriElement(out, pool, e);
	}
	return Ret(r, 0);
}

HLE(HttpUriEscape) { // (char* out, size_t* require, size_t prepare, const char* in)
	if (a[3] == 0) {
		return Ret(r, kHttpErrInvalidValue);
	}
	const std::string in = ReadString(a[3], kUriMax);
	std::string       escaped;
	for (const char c: in) {
		if (UriAlpha(c) || UriDigit(c) || c == '-' || c == '_' || c == '.' || c == '~') {
			escaped += c;
		} else {
			const auto u = static_cast<uint8_t>(c);
			escaped += '%';
			escaped += "0123456789ABCDEF"[u >> 4u];
			escaped += "0123456789ABCDEF"[u & 0x0fu];
		}
	}
	const uint64_t needed = escaped.size() + 1;
	if (a[1] != 0) {
		Write64(a[1], needed);
	}
	if (a[0] == 0) {
		return Ret(r, 0);
	}
	if (a[2] < needed) {
		return Ret(r, kHttpErrOutOfMemory);
	}
	WriteBytes(a[0], escaped.c_str(), needed);
	return Ret(r, 0);
}

// (char* out, size_t* require, size_t prepare, const SceHttpUriElement* element, uint32 option):
// option picks the parts (scheme 1, hostname 2, port 4, path 8, username 0x10, password 0x20,
// query 0x40, fragment 0x80); none picks them all.
HLE(HttpUriBuild) {
	if (a[3] == 0 || (a[0] == 0 && a[1] == 0)) {
		return Ret(r, kHttpErrInvalidValue);
	}
	const auto part = [&](int i) -> std::optional<std::string> {
		const uint64_t p = Read64(a[3] + 8 + 8 * static_cast<uint64_t>(i));
		return p != 0 ? std::optional<std::string>(ReadString(p, kUriMax)) : std::nullopt;
	};
	const bool opaque = Read32(a[3]) != 0;
	const auto scheme = part(0), username = part(1), password = part(2), hostname = part(3), path = part(4),
	           query = part(5), fragment = part(6);
	const auto     port  = static_cast<uint16_t>(Read32(a[3] + 64));
	const uint32_t option = static_cast<uint32_t>(a[4]);
	const uint32_t parts  = (option & 0xff) == 0 ? 0xff : option;
	const bool hierarchical  = !opaque && hostname.has_value();
	const bool with_hostname = (parts & 0x02) != 0 && hierarchical;
	const bool with_username = (parts & 0x10) != 0 && username.has_value();
	const bool with_password = (parts & 0x20) != 0 && password.has_value();
	std::string uri;
	if ((parts & 0x01) != 0) {
		if (scheme) {
			uri += *scheme + ":";
		}
		if (hierarchical) { // even without a hostname
			uri += "//";
		}
	}
	if (with_username) {
		uri += *username;
	}
	if (with_password) {
		uri += (with_username ? ":" : "") + *password;
	}
	if (with_hostname) {
		uri += (with_username || with_password ? "@" : "") + *hostname;
	}
	if ((parts & 0x04) != 0 && hierarchical && port != 0) {
		uri += (with_hostname ? ":" : "") + std::to_string(port);
	}
	for (const auto& [bit, value]: {std::pair {0x08u, &path}, {0x40u, &query}, {0x80u, &fragment}}) {
		if ((parts & bit) != 0 && value->has_value()) {
			uri += **value;
		}
	}
	const uint64_t needed = uri.size() + 1;
	if (a[1] != 0) {
		Write64(a[1], needed);
	}
	if (a[0] != 0) {
		if (a[2] != 0 && a[2] < needed) {
			return Ret(r, kHttpErrOutOfMemory);
		}
		WriteBytes(a[0], uri.c_str(), needed);
	}
	return Ret(r, 0);
}

// --- Http2 (src/libs/libHttp2.cpp): contexts, templates and requests, each with its own ids, and
// the options set on templates and requests. As in KytyPS5, nothing is sent: sending a request
// times out, so its status, headers, length and data getters give that error (BEFORE_SEND before
// it is sent). The asynchronous calls finish at once and trigger the caller's user event. ---

constexpr int32_t kHttp2ErrInvalidId    = static_cast<int32_t>(0x817B1100u);
constexpr int32_t kHttp2ErrBeforeSend   = static_cast<int32_t>(0x817B1065u);
constexpr int32_t kHttp2ErrTimeout      = static_cast<int32_t>(0x817B1068u);
constexpr int32_t kHttp2ErrNullPointer  = static_cast<int32_t>(0x817B1225u);
constexpr int32_t kHttp2ErrInvalidValue = static_cast<int32_t>(0x817B11FEu);

struct Http2Options {
	bool     auth_enabled               = false;
	bool     auto_redirect              = false;
	bool     inflate_gzip               = false;
	uint32_t ssl_options                = 0;
	uint32_t resolve_timeout_us         = 0;
	uint32_t connect_timeout_us         = 0;
	uint32_t connection_wait_timeout_us = 0;
	uint32_t send_timeout_us            = 0;
	uint32_t recv_timeout_us            = 0;
	uint32_t timeout_us                 = 0;
	uint64_t ssl_callback               = 0;
	uint64_t ssl_callback_arg           = 0;
	uint64_t redirect_callback          = 0;
	uint64_t redirect_user_arg          = 0;
};
struct Http2Context {
	int32_t  net_mem_id   = 0;
	int32_t  ssl_ctx_id   = 0;
	uint64_t pool_size    = 0;
	int32_t  max_requests = 0;
};
struct Http2Template {
	int32_t      context_id = 0;
	std::string  user_agent;
	int32_t      http_ver        = 0;
	int32_t      auto_proxy_conf = 0;
	Http2Options options;
};
struct Http2Request {
	int32_t                                          tmpl_id = 0;
	std::string                                      method;
	std::string                                      url;
	uint64_t                                         content_length = 0;
	std::vector<std::pair<std::string, std::string>> headers;
	int32_t                                          send_result  = kHttp2ErrBeforeSend;
	int32_t                                          async_result = kHttp2ErrBeforeSend;
	int32_t                                          async_event  = 0;
	Http2Options                                     options;
};

int32_t                         g_http2_next_context  = 1;
int32_t                         g_http2_next_template = 1;
int32_t                         g_http2_next_request  = 1;
std::map<int32_t, Http2Context>  g_http2_contexts;
std::map<int32_t, Http2Template> g_http2_templates;
std::map<int32_t, Http2Request>  g_http2_requests;

// The options of the request `id`, else of the template `id` (their ids can be the same).
Http2Options* Http2FindOptions(uint64_t id) {
	if (auto q = g_http2_requests.find(Int(id)); q != g_http2_requests.end()) {
		return &q->second.options;
	}
	if (auto t = g_http2_templates.find(Int(id)); t != g_http2_templates.end()) {
		return &t->second.options;
	}
	return nullptr;
}
Http2Request* Http2FindRequest(uint64_t id) {
	auto q = g_http2_requests.find(Int(id));
	return q != g_http2_requests.end() ? &q->second : nullptr;
}
void Http2DeleteRequestsOf(int32_t tmpl_id) {
	std::erase_if(g_http2_requests, [tmpl_id](const auto& q) { return q.second.tmpl_id == tmpl_id; });
}
// The completion event of an asynchronous call: {eq, int uniq_id, udata, reserved}, or null.
void Http2TriggerUserEvent(uint64_t kqueue_option) {
	if (kqueue_option != 0) {
		TriggerKernelUserEvent(Read64(kqueue_option), Read32(kqueue_option + 8), Read64(kqueue_option + 16));
	}
}

HLE(Http2Init) { // (int net_mem_id, int ssl_ctx_id, size_t pool_size, int max_concurrent_requests)
	const int32_t id       = g_http2_next_context++;
	g_http2_contexts[id] = {Int(a[0]), Int(a[1]), a[2], Int(a[3])};
	return Ret(r, id);
}
HLE(Http2Term) { // (ctx)
	auto c = g_http2_contexts.find(Int(a[0]));
	if (c == g_http2_contexts.end()) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	for (auto t = g_http2_templates.begin(); t != g_http2_templates.end();) {
		if (t->second.context_id == c->first) {
			Http2DeleteRequestsOf(t->first);
			t = g_http2_templates.erase(t);
		} else {
			++t;
		}
	}
	g_http2_contexts.erase(c);
	return Ret(r, 0);
}
HLE(Http2GetMemoryPoolStats) { // (ctx, {size_t pool, max_inuse, current_inuse; int reserved}*)
	if (a[1] == 0) {
		return Ret(r, kHttp2ErrInvalidValue);
	}
	auto c = g_http2_contexts.find(Int(a[0]));
	if (c == g_http2_contexts.end()) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	const uint64_t stats[4] = {c->second.pool_size, 0, 0, 0}; // requests take nothing from the pool
	WriteBytes(a[1], stats, sizeof(stats));
	return Ret(r, 0);
}
HLE(Http2CreateTemplate) { // (ctx, const char* user_agent, int http_ver, int is_auto_proxy_conf)
	if (g_http2_contexts.count(Int(a[0])) == 0) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	const int32_t id        = g_http2_next_template++;
	g_http2_templates[id] = {Int(a[0]), ReadString(a[1]), Int(a[2]), Int(a[3]), {}};
	return Ret(r, id);
}
HLE(Http2DeleteTemplate) { // (tmpl)
	auto t = g_http2_templates.find(Int(a[0]));
	if (t == g_http2_templates.end()) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	Http2DeleteRequestsOf(t->first);
	g_http2_templates.erase(t);
	return Ret(r, 0);
}
HLE(Http2CreateRequestWithURL) { // (tmpl, const char* method, const char* url, uint64_t content_length)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	if (g_http2_templates.count(Int(a[0])) == 0) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	const int32_t id       = g_http2_next_request++;
	auto&         q        = g_http2_requests[id];
	q.tmpl_id              = Int(a[0]);
	q.method               = ReadString(a[1]);
	q.url                  = ReadString(a[2], 4096);
	q.content_length       = a[3];
	return Ret(r, id);
}
HLE(Http2AddRequestHeader) { // (req, const char* name, const char* value, uint32_t mode)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	q->headers.emplace_back(ReadString(a[1]), ReadString(a[2], 4096));
	return Ret(r, 0);
}
HLE(Http2SetRequestContentLength) { // (req, uint64_t length)
	Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	q->content_length = a[1];
	return Ret(r, 0);
}
// The option setters, (id, value) or (id, callback, argument), on a request or a template.
template <void (*Set)(Http2Options&, const uint64_t*)>
Action Http2SetOption(const uint64_t* a, uint64_t* r) {
	Http2Options* o = Http2FindOptions(a[0]);
	if (o == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	Set(*o, a);
	return Ret(r, 0);
}
void Http2AuthEnabled(Http2Options& o, const uint64_t* a) {
	o.auth_enabled = Int(a[1]) != 0;
}
void Http2AutoRedirect(Http2Options& o, const uint64_t* a) {
	o.auto_redirect = Int(a[1]) != 0;
}
void Http2InflateGzip(Http2Options& o, const uint64_t* a) {
	o.inflate_gzip = Int(a[1]) != 0;
}
void Http2SslEnable(Http2Options& o, const uint64_t* a) {
	o.ssl_options |= static_cast<uint32_t>(a[1]);
}
void Http2SslDisable(Http2Options& o, const uint64_t* a) {
	o.ssl_options &= ~static_cast<uint32_t>(a[1]);
}
void Http2SslCallback(Http2Options& o, const uint64_t* a) {
	o.ssl_callback     = a[1];
	o.ssl_callback_arg = a[2];
}
void Http2RedirectCallback(Http2Options& o, const uint64_t* a) {
	o.redirect_callback = a[1];
	o.redirect_user_arg = a[2];
}
void Http2ConnectTimeout(Http2Options& o, const uint64_t* a) {
	o.connect_timeout_us = static_cast<uint32_t>(a[1]);
}
void Http2ConnectionWaitTimeout(Http2Options& o, const uint64_t* a) {
	o.connection_wait_timeout_us = static_cast<uint32_t>(a[1]);
}
void Http2ResolveTimeout(Http2Options& o, const uint64_t* a) {
	o.resolve_timeout_us = static_cast<uint32_t>(a[1]);
}
void Http2Timeout(Http2Options& o, const uint64_t* a) {
	o.timeout_us = static_cast<uint32_t>(a[1]);
}
void Http2SendTimeout(Http2Options& o, const uint64_t* a) {
	o.send_timeout_us = static_cast<uint32_t>(a[1]);
}
void Http2RecvTimeout(Http2Options& o, const uint64_t* a) {
	o.recv_timeout_us = static_cast<uint32_t>(a[1]);
}
HLE(Http2SendRequest) { // (req, const void* post_data, size_t size)
	if (a[1] == 0 && a[2] != 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	q->send_result = kHttp2ErrTimeout;
	return Ret(r, q->send_result);
}
HLE(Http2SendRequestAsync) { // (req, post_data, size, const TriggerUserEventArgs* kqueue_option, option)
	if (a[1] == 0 && a[2] != 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	q->send_result  = kHttp2ErrTimeout;
	q->async_result = q->send_result;
	q->async_event  = 0;
	Http2TriggerUserEvent(a[3]);
	return Ret(r, 0);
}
HLE(Http2WaitAsync) { // (req, {int event_type, req_id, result; void* reserved}*, timeout*, option)
	if (a[1] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	const Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	const int32_t result[6] = {q->async_event, Int(a[0]), q->async_result, 0, 0, 0};
	WriteBytes(a[1], result, sizeof(result));
	return Ret(r, 0);
}
HLE(Http2GetStatusCode) { // (req, int* status_code)
	if (a[1] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Write32(a[1], 0);
	const Http2Request* q = Http2FindRequest(a[0]);
	return Ret(r, q == nullptr ? kHttp2ErrInvalidId : q->send_result);
}
HLE(Http2GetResponseContentLength) { // (req, int* result, uint64_t* content_length)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Write32(a[1], 0);
	Write64(a[2], 0);
	const Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	Write32(a[1], static_cast<uint32_t>(-1));
	return Ret(r, q->send_result);
}
HLE(Http2GetAllResponseHeaders) { // (req, char** header, size_t* header_size)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Write64(a[1], 0);
	Write64(a[2], 0);
	const Http2Request* q = Http2FindRequest(a[0]);
	return Ret(r, q == nullptr ? kHttp2ErrInvalidId : q->send_result);
}
HLE(Http2ReadData) { // (req, void* data, size_t size)
	if (a[1] == 0 && a[2] != 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	const Http2Request* q = Http2FindRequest(a[0]);
	return Ret(r, q == nullptr ? kHttp2ErrInvalidId : q->send_result);
}
HLE(Http2ReadDataAsync) { // (req, data, size, const TriggerUserEventArgs* kqueue_option, option)
	if (a[1] == 0 && a[2] != 0) {
		return Ret(r, kHttp2ErrNullPointer);
	}
	Http2Request* q = Http2FindRequest(a[0]);
	if (q == nullptr) {
		return Ret(r, kHttp2ErrInvalidId);
	}
	q->async_result = q->send_result;
	q->async_event  = 1;
	Http2TriggerUserEvent(a[3]);
	return Ret(r, 0);
}
HLE(Http2DeleteRequest) { // (req)
	return Ret(r, g_http2_requests.erase(Int(a[0])) != 0 ? 0 : kHttp2ErrInvalidId);
}

// --- Share (src/libs/libShare.cpp, and libNet.cpp's Initialize and Terminate): nothing is
// captured or shared. Screenshots, video clips and the share menu aren't supported; the rest
// checks its arguments and succeeds. ---

constexpr int32_t kShareErrInvalidParam = static_cast<int32_t>(0x81960002u);
constexpr int32_t kShareErrNotSupported = static_cast<int32_t>(0x81960007u);

HLE(ShareCapture) { // CaptureScreenshot, CaptureVideoClip and their Extended: (param, int32_t* req_id)
	Write32(a[1], static_cast<uint32_t>(-1)); // SHARE_REQUEST_ID_INVALID
	return Ret(r, kShareErrNotSupported);
}
HLE(ShareNotSupported) { // OpenMenuForContent
	return Ret(r, kShareErrNotSupported);
}
// FeaturePermit, FeatureProhibit and SetCaptureSource: (uint32_t feature_flags, ...)
HLE(ShareCheckFeatures) {
	return Ret(r, static_cast<uint32_t>(a[0]) != 0 ? 0 : kShareErrInvalidParam);
}
HLE(ShareCheckPointer) { // SetContentParam(const char*), SetContentParamForApplicationTitle(const char*)
	return Ret(r, a[0] != 0 ? 0 : kShareErrInvalidParam);
}
HLE(ShareGetCurrentStatus) { // (uint32_t feature_flag, ShareCurrentStatus* status): 16 bytes
	if (static_cast<uint32_t>(a[0]) == 0 || a[1] == 0) {
		return Ret(r, kShareErrInvalidParam);
	}
	Zero(a[1], 16);
	return Ret(r, 0);
}
HLE(ShareGetRunningStatus) { // (uint32_t* feature_flags)
	if (a[0] == 0) {
		return Ret(r, kShareErrInvalidParam);
	}
	Write32(a[0], 0);
	return Ret(r, 0);
}

// --- ContentExport (src/libs/libs.cpp) ---

HLE(ContentExportInit2) { // (const ContentExportInitParam2*)
	return Ret(r, a[0] != 0 ? 0 : static_cast<int32_t>(0x809D3016u)); // CONTENT_EXPORT_ERROR_INVALID_PARAM
}

// --- ConvertKeycode (src/libs/libConvertKeycode.cpp) ---

HLE(ConvertKeycodeGetImeKeyboardType) { // (int32_t user_id, uint32_t* type)
	if (a[1] == 0) {
		return Ret(r, static_cast<int32_t>(0x80bc0031u)); // INVALID_ADDRESS
	}
	if (Int(a[0]) < 0) {
		return Ret(r, static_cast<int32_t>(0x80bc0010u)); // INVALID_USER_ID
	}
	Write32(a[1], 0);
	return Ret(r, 0);
}


// --- System dialogs (src/libs/dialog.cpp, imeDialog.cpp, libWebBrowserDialog.cpp). Nothing is
// drawn: each dialog ends as if the player pressed OK, and what it would show goes to the log. ---

constexpr int kDialogNone        = 0;
constexpr int kDialogInitialized = 1;
constexpr int kDialogRunning     = 2;
constexpr int kDialogFinished    = 3;

int g_msg_status = kDialogNone;
int g_msg_mode   = 0;

HLE(MsgDialogInitialize) {
	g_msg_status = kDialogInitialized;
	g_msg_mode   = 0;
	return Ret(r, 0);
}
// (param*): {base_param[48], size u64, mode i32 @56, pad, user_msg* @64, prog_bar* @72, sys_msg* @80, user_id}
HLE(MsgDialogOpen) {
	if (a[0] != 0) {
		g_msg_mode = Int(Read32(a[0] + 56));
		std::string text;
		const uint64_t user_msg = Read64(a[0] + 64); // {button_type, pad, const char* msg, ...}
		const uint64_t prog_bar = Read64(a[0] + 72); // {bar_type, pad, const char* msg, ...}
		const uint64_t sys_msg  = Read64(a[0] + 80); // {sys_msg_type, ...}
		if (g_msg_mode == 1 && user_msg != 0) {
			text = "\"" + ReadString(Read64(user_msg + 8), 512) + "\"";
		} else if (g_msg_mode == 2 && prog_bar != 0) {
			text = "progress \"" + ReadString(Read64(prog_bar + 8), 512) + "\"";
		} else if (g_msg_mode == 3 && sys_msg != 0) {
			text = "system message " + std::to_string(Read32(sys_msg));
		} else {
			text = "mode " + std::to_string(g_msg_mode);
		}
		std::printf("Message dialog: %s, answered OK\n", text.c_str());
	}
	g_msg_status = kDialogFinished;
	return Ret(r, 0);
}
HLE(MsgDialogStatus) { // UpdateStatus, GetStatus
	return Ret(r, g_msg_status);
}
HLE(MsgDialogGetResult) { // (result*): {mode, result, button_id, reserved[32]}
	if (a[0] != 0) {
		Write32(a[0], static_cast<uint32_t>(g_msg_mode));
		Write32(a[0] + 4, 0);
		Write32(a[0] + 8, 1); // OK
	}
	return Ret(r, 0);
}
HLE(MsgDialogTerminate) {
	g_msg_status = kDialogNone;
	g_msg_mode   = 0;
	return Ret(r, 0);
}
HLE(MsgDialogClose) {
	g_msg_status = kDialogFinished;
	return Ret(r, 0);
}

int         g_save_dialog_status    = kDialogNone;
bool        g_save_dialog_polled    = false;
int32_t     g_save_dialog_mode      = 0;
uint64_t    g_save_dialog_user_data = 0;
std::string g_save_dialog_dir;

void ResetSaveDialog(int status) {
	g_save_dialog_status    = status;
	g_save_dialog_polled    = false;
	g_save_dialog_mode      = 0;
	g_save_dialog_user_data = 0;
	g_save_dialog_dir.clear();
}
HLE(SaveDialogInitialize) {
	ResetSaveDialog(kDialogInitialized);
	return Ret(r, 0);
}
HLE(SaveDialogGetStatus) {
	return Ret(r, g_save_dialog_status);
}
HLE(SaveDialogUpdateStatus) { // some games need to see RUNNING once before FINISHED
	if (g_save_dialog_status == kDialogRunning) {
		if (g_save_dialog_polled) {
			g_save_dialog_status = kDialogFinished;
		}
		g_save_dialog_polled = true;
	}
	return Ret(r, g_save_dialog_status);
}
// (result*): {mode, result, button_id, pad, dir_name* @16, param* @24, user_data @32, reserved[32]}
HLE(SaveDialogGetResult) {
	if (a[0] != 0) {
		Write32(a[0], static_cast<uint32_t>(g_save_dialog_mode));
		Write32(a[0] + 4, 0);
		Write32(a[0] + 8, 1); // OK
		Write64(a[0] + 32, g_save_dialog_user_data);
		const uint64_t dir_name = Read64(a[0] + 16);
		if (dir_name != 0 && !g_save_dialog_dir.empty()) {
			WriteCString(dir_name, g_save_dialog_dir, 32);
		}
	}
	return Ret(r, 0);
}
// (param*): {base_param[48], size, mode @52, disp_type, pad, anim*, items* @72, ..., user_data @112}.
// Items: {user_id, pad, title_id*, dir_names* @16, dir_names_num @24}.
HLE(SaveDialogOpen) {
	if (a[0] != 0) {
		g_save_dialog_mode      = Int(Read32(a[0] + 52));
		g_save_dialog_user_data = Read64(a[0] + 112);
		g_save_dialog_dir.clear();
		const uint64_t items = Read64(a[0] + 72);
		const uint64_t names = items != 0 ? Read64(items + 16) : 0;
		const uint32_t count = items != 0 ? Read32(items + 24) : 0;
		for (uint32_t i = 0; names != 0 && i < count && i < 1024; i++) {
			std::string name;
			if (ReadFixedString(names + 32ull * i, 32, &name) && !name.empty()) {
				g_save_dialog_dir = name;
				break;
			}
		}
		std::printf("Save data dialog (mode %d%s%s), answered OK\n", g_save_dialog_mode,
		            g_save_dialog_dir.empty() ? "" : ", ", g_save_dialog_dir.c_str());
	}
	g_save_dialog_status = kDialogRunning;
	g_save_dialog_polled = false;
	return Ret(r, 0);
}
HLE(SaveDialogClose) {
	g_save_dialog_status = kDialogFinished;
	g_save_dialog_polled = false;
	return Ret(r, 0);
}
HLE(SaveDialogIsReadyToDisplay) {
	return Ret(r, 1);
}
HLE(SaveDialogTerminate) {
	ResetSaveDialog(kDialogNone);
	return Ret(r, 0);
}

constexpr uint32_t kErrorDialogErrNotInitialized     = 0x80ed0001u;
constexpr uint32_t kErrorDialogErrAlreadyInitialized = 0x80ed0002u;
constexpr uint32_t kErrorDialogErrParamInvalid       = 0x80ed0003u;
constexpr uint32_t kErrorDialogErrInvalidState       = 0x80ed0005u;

int g_error_dialog_status = kDialogNone;

HLE(ErrorDialogInitialize) {
	if (g_error_dialog_status != kDialogNone) {
		return Ret(r, kErrorDialogErrAlreadyInitialized);
	}
	g_error_dialog_status = kDialogInitialized;
	return Ret(r, 0);
}
HLE(ErrorDialogOpen) { // (param*): {size 16, error_code, user_id, reserved}
	if (g_error_dialog_status != kDialogInitialized && g_error_dialog_status != kDialogFinished) {
		return Ret(r, kErrorDialogErrInvalidState);
	}
	if (a[0] == 0 || Read32(a[0]) != 16) {
		return Ret(r, kErrorDialogErrParamInvalid);
	}
	std::printf("Error dialog: the game reports error 0x%08x\n", Read32(a[0] + 4));
	g_error_dialog_status = kDialogRunning;
	return Ret(r, 0);
}
HLE(ErrorDialogClose) {
	if (g_error_dialog_status != kDialogRunning) {
		return Ret(r, kErrorDialogErrInvalidState);
	}
	g_error_dialog_status = kDialogFinished;
	return Ret(r, 0);
}
HLE(ErrorDialogTerminate) {
	if (g_error_dialog_status == kDialogNone) {
		return Ret(r, kErrorDialogErrNotInitialized);
	}
	g_error_dialog_status = kDialogNone;
	return Ret(r, 0);
}
HLE(ErrorDialogUpdateStatus) { // KytyPS5's window closes it; here the player has seen it at once
	if (g_error_dialog_status == kDialogRunning) {
		g_error_dialog_status = kDialogFinished;
	}
	return Ret(r, g_error_dialog_status);
}
HLE(ErrorDialogGetStatus) {
	return Ret(r, g_error_dialog_status);
}

// The text input dialog keeps the text the game put in its buffer, as if the player accepted it.
constexpr uint32_t kImeErrBusy           = 0x80bc0001u;
constexpr uint32_t kImeErrInvalidAddress = 0x80bc0031u;
constexpr uint32_t kImeErrNotRunning     = 0x80bc0105u;
constexpr uint32_t kImeErrNotFinished    = 0x80bc0106u;
constexpr uint32_t kImeErrNotInUse       = 0x80bc0107u;
constexpr int      kImeNone = 0, kImeRunning = 1, kImeFinished = 2;

int     g_ime_status = kImeNone;
int32_t g_ime_end    = 0; // EndStatus: 0 OK, 2 aborted
uint8_t g_ime_param[0x60];

// ComputePanelSize: type @4, option @32 of the param; option @0 of the extended param.
void ImePanelSize(uint64_t param, uint64_t extended, uint32_t* width, uint32_t* height) {
	const uint32_t type          = Read32(param + 4);
	const uint32_t option        = Read32(param + 32);
	const bool     multiline     = (option & 0x1u) != 0;
	const bool     hide_keyboard = extended != 0 && (option & 0x10u) != 0 && (Read32(extended) & 0x400u) != 0;
	if (type == 4) { // number
		*width  = 370;
		*height = hide_keyboard ? 102 : 522;
	} else {
		*width  = 793;
		*height = hide_keyboard ? (type == 1 ? (multiline ? 203 : 103) : (multiline ? 268 : 168))
		                        : (multiline ? 628 : 528);
	}
	if ((option & 0x4000u) != 0) {
		*width *= 2;
		*height *= 2;
	}
}
HLE(ImeDialogGetPanelSize) { // (param*, width*, height*)
	if (a[0] == 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kImeErrInvalidAddress);
	}
	uint32_t w = 0, h = 0;
	ImePanelSize(a[0], 0, &w, &h);
	Write32(a[1], w);
	Write32(a[2], h);
	return Ret(r, 0);
}
HLE(ImeDialogGetPanelSizeExtended) { // (param*, extended*, width*, height*)
	if (a[0] == 0 || a[2] == 0 || a[3] == 0) {
		return Ret(r, kImeErrInvalidAddress);
	}
	uint32_t w = 0, h = 0;
	ImePanelSize(a[0], a[1], &w, &h);
	Write32(a[2], w);
	Write32(a[3], h);
	return Ret(r, 0);
}
HLE(ImeDialogInit) { // (param*, extended*)
	if (g_ime_status != kImeNone) {
		return Ret(r, kImeErrBusy);
	}
	if (a[0] == 0 || !ReadStruct(a[0], &g_ime_param)) {
		return Ret(r, kImeErrInvalidAddress);
	}
	std::printf("Text input dialog: kept the game's text\n");
	g_ime_status = kImeRunning;
	g_ime_end    = 0;
	return Ret(r, 0);
}
HLE(ImeDialogGetStatus) {
	if (g_ime_status == kImeRunning) {
		g_ime_status = kImeFinished;
	}
	return Ret(r, g_ime_status);
}
HLE(ImeDialogAbort) {
	if (g_ime_status == kImeNone) {
		return Ret(r, kImeErrNotInUse);
	}
	if (g_ime_status != kImeRunning) {
		return Ret(r, kImeErrNotRunning);
	}
	g_ime_status = kImeFinished;
	g_ime_end    = 2;
	return Ret(r, 0);
}
HLE(ImeDialogGetResult) { // (result*): {endstatus, reserved[12]}
	if (g_ime_status == kImeNone) {
		return Ret(r, kImeErrNotInUse);
	}
	if (a[0] == 0) {
		return Ret(r, kImeErrInvalidAddress);
	}
	if (g_ime_status != kImeFinished) {
		return Ret(r, kImeErrNotFinished);
	}
	Write32(a[0], static_cast<uint32_t>(g_ime_end));
	return Ret(r, 0);
}
HLE(ImeDialogTerm) {
	if (g_ime_status == kImeNone) {
		return Ret(r, kImeErrNotInUse);
	}
	if (g_ime_status != kImeFinished) {
		return Ret(r, kImeErrNotFinished);
	}
	g_ime_status = kImeNone;
	return Ret(r, 0);
}
// (form*): {type, posx, posy, horizontal_alignment, vertical_alignment, width, height}
HLE(ImeDialogGetPanelPositionAndForm) {
	if (g_ime_status == kImeNone) {
		return Ret(r, kImeErrNotInUse);
	}
	if (a[0] == 0) {
		return Ret(r, kImeErrInvalidAddress);
	}
	uint32_t form[7] = {2};
	std::memcpy(&form[1], g_ime_param + 48, 16); // posx, posy, alignments
	uint32_t type = 0, option = 0;
	std::memcpy(&type, g_ime_param + 4, 4);
	std::memcpy(&option, g_ime_param + 32, 4);
	const bool multiline = (option & 0x1u) != 0;
	form[5] = type == 4 ? 370 : 793;
	form[6] = type == 4 ? 522 : (multiline ? 628 : 528);
	if ((option & 0x4000u) != 0) {
		form[5] *= 2;
		form[6] *= 2;
	}
	WriteBytes(a[0], form, sizeof(form));
	return Ret(r, 0);
}

// --- Save data (src/libs/libSaveData.cpp). Saves live in the browser's file system under
// /ps5/savedata/<title id>/<dir name>, the layout KytyPS5 uses under _SaveData. ---

constexpr uint32_t kSaveErrParameter        = 0x809F0000u;
constexpr uint32_t kSaveErrBusy             = 0x809F0003u;
constexpr uint32_t kSaveErrNotMounted       = 0x809F0004u;
constexpr uint32_t kSaveErrExists           = 0x809F0007u;
constexpr uint32_t kSaveErrNotFound         = 0x809F0008u;
constexpr uint32_t kSaveErrInternal         = 0x809F000Bu;
constexpr uint32_t kSaveErrMountFull        = 0x809F000Cu;
constexpr uint32_t kSaveErrBroken           = 0x809F000Fu;
constexpr uint32_t kSaveErrInvalidLoginUser = 0x809F0011u;
constexpr uint32_t kSaveErrMemoryNotReady   = 0x809F0012u;
constexpr uint32_t kSaveErrLimitationOver   = 0x809F0017u;
constexpr uint32_t kSaveErrNoNeedConvert    = 0x809F001Eu;
constexpr uint32_t kSaveErrBlocksFewer      = 0x809F0020u;

constexpr char     kSaveRoot[]             = "/ps5/savedata";
constexpr uint64_t kSaveBlocksMin          = 48;
constexpr uint64_t kSaveBlocksMax          = 16384;
constexpr size_t   kSaveMountSlots         = 16;
constexpr uint64_t kSaveMemoryMax          = 32u * 1024u * 1024u;
constexpr uint32_t kSaveMemorySetParam     = 1;
constexpr uint32_t kSaveMemoryDoubleBuffer = 2;
constexpr int      kSlotBusy               = -2;
constexpr int      kSlotFull               = -1;

constexpr uint32_t kSaveEventUmountBackupEnd = 1;
constexpr uint32_t kSaveEventBackupEnd       = 2;
constexpr uint32_t kSaveEventMemorySyncEnd   = 3;
constexpr uint32_t kSaveEventCommitBackupEnd = 4;
constexpr uint32_t kSaveEventConvertEnd      = 5;

struct SaveParam {
	char     title[128];
	char     sub_title[128];
	char     detail[1024];
	uint32_t user_param;
	int32_t  pad;
	int64_t  mtime;
	uint8_t  reserved[32];
};
static_assert(sizeof(SaveParam) == 1328);

struct SaveEvent {
	uint32_t type;
	int32_t  error_code;
	int32_t  user_id;
	uint8_t  padding[4];
	char     title_id[16]; // data[10], padding[6]
	char     dir_name[32];
	uint8_t  reserved[40];
};
static_assert(sizeof(SaveEvent) == 104);

struct SaveMemoryData { // SaveDataMemoryData
	uint64_t buf;
	uint64_t buf_size;
	int64_t  offset;
	uint8_t  reserved[40];
};
static_assert(sizeof(SaveMemoryData) == 64);

struct SaveMemory {
	std::vector<uint8_t> data;
	SaveParam            param {};
	uint32_t             option = 0;
};

std::optional<std::string>        g_save_slots[kSaveMountSlots]; // mount slot -> save directory
std::map<std::string, SaveMemory> g_save_memory;                 // memory directory -> contents
std::deque<SaveEvent>             g_save_events;
int32_t                           g_save_next_resource = 1;

namespace fs = std::filesystem;

bool ValidSaveName(const std::string& name) {
	return !name.empty() && name != "." && name != ".." &&
	       name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-.@") ==
	           std::string::npos;
}
// A title id (char[10]) or directory name (char[32]) from the guest: terminated and valid.
bool ReadSaveName(uint64_t addr, size_t size, std::string* out) {
	return ReadFixedString(addr, size, out) && ValidSaveName(*out);
}
std::string SaveTitleId() {
	return ValidSaveName(g_title.title_id) ? g_title.title_id : "UNKNOWN";
}
std::string MemoryDirName(uint32_t slot) {
	return "sce_sdmemory" + (slot == 0 ? std::string() : std::to_string(slot));
}
bool IsMemoryDirName(const std::string& name) {
	for (uint32_t slot = 0; slot < 4; slot++) {
		if (name == MemoryDirName(slot)) {
			return true;
		}
	}
	return false;
}
std::string SaveUserDir(const std::string& title_id, int32_t user_id) {
	std::string dir = kSaveRoot;
	if (user_id != kUserId) { // a guest player
		dir += "/[users]/" + std::to_string(user_id);
	}
	return dir + "/" + title_id;
}
std::string SaveDir(const std::string& title_id, const std::string& dir_name, int32_t user_id) {
	if (IsMemoryDirName(dir_name)) {
		return std::string(kSaveRoot) + "/" + title_id + "/" + dir_name + "/" + std::to_string(user_id);
	}
	return SaveUserDir(title_id, user_id) + "/" + dir_name;
}
std::string MemoryDir(int32_t user_id, uint32_t slot) {
	return SaveDir(SaveTitleId(), MemoryDirName(slot), user_id);
}
std::string MountPointName(size_t slot) {
	return "/savedata" + std::to_string(slot);
}
// A free slot for `dir`, kSlotBusy if it is mounted already, or kSlotFull.
int FindSlotFor(const std::string& dir) {
	int available = kSlotFull;
	for (size_t i = 0; i < kSaveMountSlots; i++) {
		if (g_save_slots[i].has_value() && *g_save_slots[i] == dir) {
			return kSlotBusy;
		}
		if (!g_save_slots[i].has_value() && available == kSlotFull) {
			available = static_cast<int>(i);
		}
	}
	return available;
}
int FindMounted(const std::string& point) {
	for (size_t i = 0; i < kSaveMountSlots; i++) {
		if (g_save_slots[i].has_value() && MountPointName(i) == point) {
			return static_cast<int>(i);
		}
	}
	return kSlotFull;
}
// The mount point argument (char[16]) of the functions that take one.
bool ReadMountPoint(uint64_t addr, std::string* out) {
	return ReadFixedString(addr, 16, out);
}
bool IsDir(const std::string& path) {
	std::error_code e;
	return fs::is_directory(path, e);
}
bool IsFile(const std::string& path) {
	std::error_code e;
	return fs::is_regular_file(path, e);
}
// Writes a temporary file and renames it over the old one, so a failed write keeps the old save.
uint32_t WriteSaveFile(const std::string& path, const void* data, size_t size) {
	const std::string temporary = path + ".tmp";
	std::error_code   e;
	{
		std::ofstream f(temporary, std::ios::binary | std::ios::trunc);
		f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
		f.flush();
		if (!f) {
			fs::remove(temporary, e);
			return kSaveErrInternal;
		}
	}
	fs::rename(temporary, path, e);
	if (e) {
		fs::remove(temporary, e);
		return kSaveErrInternal;
	}
	return 0;
}
uint32_t ReadSaveBlocks(const std::string& dir, uint64_t* blocks) {
	const std::string data = ReadHostFile(dir + "/sce_sys/blocks.bin");
	uint64_t          value = 0;
	if (data.size() != sizeof(value)) {
		return kSaveErrBroken;
	}
	std::memcpy(&value, data.data(), sizeof(value));
	if (value < kSaveBlocksMin || value > kSaveBlocksMax) {
		return kSaveErrBroken;
	}
	*blocks = value;
	return 0;
}
std::string SaveParamPath(const std::string& dir) {
	return dir + "/sce_sys/param.bin";
}
uint32_t ReadSaveParam(const std::string& path, SaveParam* param) {
	if (!IsFile(path)) {
		return kSaveErrNotFound;
	}
	const std::string data = ReadHostFile(path);
	if (data.size() != sizeof(SaveParam)) {
		return kSaveErrBroken;
	}
	std::memcpy(param, data.data(), sizeof(SaveParam));
	return 0;
}
int64_t NewestSaveTime(const std::string& dir) {
	int64_t         newest = 0;
	std::error_code e;
	for (fs::recursive_directory_iterator it(dir, e), end; !e && it != end; it.increment(e)) {
		struct stat st {};
		if (stat(it->path().c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
			newest = std::max<int64_t>(newest, st.st_mtime);
		}
	}
	return newest;
}
uint32_t LoadSaveParam(const std::string& dir, SaveParam* param) {
	*param                = {};
	const uint32_t status = ReadSaveParam(SaveParamPath(dir), param);
	if (status == 0) {
		param->mtime = NewestSaveTime(dir);
	}
	return status;
}
// Save data memory keeps its display data next to the raw bytes (param.bin, memory.dat).
uint32_t StoreSaveMemory(const std::string& dir, const SaveMemory& memory) {
	std::error_code e;
	fs::create_directories(dir, e);
	if (e) {
		return kSaveErrInternal;
	}
	uint32_t status = WriteSaveFile(dir + "/param.bin", &memory.param, sizeof(memory.param));
	if (status == 0) {
		status = WriteSaveFile(dir + "/memory.dat", memory.data.data(), memory.data.size());
	}
	return status;
}
uint32_t LoadSaveMemory(const std::string& dir, SaveMemory* memory, uint64_t* existed_size) {
	if (!IsFile(dir + "/memory.dat")) {
		return 0;
	}
	const std::string data = ReadHostFile(dir + "/memory.dat");
	*existed_size          = data.size();
	if (data.empty() || data.size() > kSaveMemoryMax) {
		return kSaveErrBroken;
	}
	std::memcpy(memory->data.data(), data.data(), std::min<size_t>(data.size(), memory->data.size()));
	return ReadSaveParam(dir + "/param.bin", &memory->param);
}
bool ValidMemoryRange(const SaveMemoryData& d, uint64_t size) {
	return d.buf != 0 && d.offset >= 0 && static_cast<uint64_t>(d.offset) <= size &&
	       d.buf_size <= size - static_cast<uint64_t>(d.offset);
}
void QueueSaveEvent(uint32_t type, int32_t user_id, const std::string& title_id, const std::string& dir_name,
                    uint32_t error = 0) {
	SaveEvent event {};
	event.type       = type;
	event.error_code = static_cast<int32_t>(error);
	event.user_id    = user_id;
	std::snprintf(event.title_id, 10, "%s", title_id.c_str());
	std::snprintf(event.dir_name, sizeof(event.dir_name), "%s", dir_name.c_str());
	g_save_events.push_back(event);
	if (g_save_events.size() > 20) {
		g_save_events.pop_front();
	}
}
// SQL-like: % matches any run of characters, _ any one character.
bool DirNameMatch(const char* str, const char* pattern) {
	while (*str != '\0' && *pattern != '\0') {
		if (*pattern == '%') {
			for (const char* s = str;; s++) {
				if (DirNameMatch(s, pattern + 1)) {
					return true;
				}
				if (*s == '\0') {
					break;
				}
			}
			return false;
		}
		if (*pattern != '_' && *pattern != *str) {
			return false;
		}
		str++;
		pattern++;
	}
	return *str == '\0' && *pattern == '\0';
}
std::string Lower(std::string s) {
	for (auto& c: s) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return s;
}
// Fills SaveDataMountResult: {mount_point[16], required_blocks, unused, mount_status @28, reserved}.
uint32_t MountSaveData(int slot, const std::string& dir, uint32_t mount_status, uint64_t result) {
	const std::string point = MountPointName(static_cast<size_t>(slot));
	MountGuestDir(point, dir);
	g_save_slots[slot] = dir;
	uint8_t out[64]    = {};
	std::snprintf(reinterpret_cast<char*>(out), 16, "%s", point.c_str());
	std::memcpy(out + 28, &mount_status, 4);
	WriteBytes(result, out, sizeof(out));
	return 0;
}

HLE(SaveDataTerminate) {
	for (const auto& slot: g_save_slots) {
		if (slot.has_value()) {
			return Ret(r, kSaveErrBusy);
		}
	}
	g_save_events.clear();
	g_save_memory.clear();
	return Ret(r, 0);
}
HLE(SaveDataCreateTransactionResource) {
	return Ret(r, g_save_next_resource++);
}
HLE(SaveDataDirNameSearch) { // (cond*, result*)
	struct Cond {
		int32_t  user_id;
		int32_t  pad;
		uint64_t title_id;
		uint64_t dir_name;
		uint32_t key; // 0 name, 1 user param, 2 blocks, 3 mtime, 5 free blocks
		uint32_t order;
		uint8_t  reserved[32];
	} cond {};
	struct Result {
		uint32_t hit_num;
		int32_t  pad;
		uint64_t dir_names;
		uint32_t dir_names_num;
		uint32_t set_num;
		uint64_t params;
		uint64_t infos;
		uint8_t  reserved[12];
		int32_t  pad2;
	} res {};
	static_assert(sizeof(Cond) == 64 && sizeof(Result) == 56);
	std::string title_id, pattern;
	if (!ReadStruct(a[0], &cond) || !ReadStruct(a[1], &res) ||
	    (cond.title_id != 0 && !ReadSaveName(cond.title_id, 10, &title_id)) ||
	    (res.dir_names_num != 0 && res.dir_names == 0) ||
	    (cond.dir_name != 0 && !ReadFixedString(cond.dir_name, 32, &pattern)) || cond.key > 5 || cond.order > 1) {
		return Ret(r, kSaveErrParameter);
	}
	if (cond.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const std::string root = SaveUserDir(cond.title_id != 0 ? title_id : SaveTitleId(), cond.user_id);
	std::vector<std::pair<uint64_t, std::string>> found; // sort key, name
	std::error_code e;
	if (IsDir(root)) {
		for (fs::directory_iterator it(root, e), end; !e && it != end; it.increment(e)) {
			const std::string name = it->path().filename().string();
			if (IsDir(it->path().string()) && name.rfind("sce_", 0) != 0 && ValidSaveName(name) &&
			    IsFile(SaveParamPath(root + "/" + name)) &&
			    (pattern.empty() || DirNameMatch(Lower(name).c_str(), Lower(pattern).c_str()))) {
				found.emplace_back(0, name);
			}
		}
	}
	for (auto& [key, name]: found) { // a save whose metadata can't be read sorts as 0
		const std::string dir = root + "/" + name;
		if (cond.key == 1) {
			SaveParam param {};
			ReadSaveParam(SaveParamPath(dir), &param);
			key = param.user_param;
		} else if (cond.key == 2 || cond.key == 5) {
			ReadSaveBlocks(dir, &key);
		} else if (cond.key == 3) {
			key = static_cast<uint64_t>(NewestSaveTime(dir));
		}
	}
	std::sort(found.begin(), found.end()); // names break ties; descending reverses both
	if (cond.order == 1) {
		std::reverse(found.begin(), found.end());
	}
	const size_t count = std::min<size_t>(res.dir_names_num, found.size());
	res.hit_num        = static_cast<uint32_t>(found.size());
	res.set_num        = static_cast<uint32_t>(count);
	res.pad            = 0;
	res.pad2           = 0;
	std::memset(res.reserved, 0, sizeof(res.reserved));
	WriteStruct(a[1], res);
	for (size_t i = 0; i < count; i++) {
		const std::string dir      = root + "/" + found[i].second;
		char              name[32] = {};
		std::snprintf(name, sizeof(name), "%s", found[i].second.c_str());
		WriteBytes(res.dir_names + 32 * i, name, sizeof(name));
		if (res.params != 0) {
			SaveParam      param {};
			const uint32_t status = LoadSaveParam(dir, &param);
			if (status != 0) {
				return Ret(r, status);
			}
			WriteStruct(res.params + sizeof(SaveParam) * i, param);
		}
		if (res.infos != 0) { // SaveDataSearchInfo: {blocks, free_blocks, reserved[32]}
			uint64_t       info[6] = {};
			const uint32_t status  = ReadSaveBlocks(dir, &info[0]);
			if (status != 0) {
				return Ret(r, status);
			}
			info[1] = info[0]; // a save in a host folder reports its whole size as free
			WriteBytes(res.infos + sizeof(info) * i, info, sizeof(info));
		}
	}
	return Ret(r, 0);
}
HLE(SaveDataMount3) { // (mount*, result*)
	struct Mount {
		int32_t  user_id;
		int32_t  pad;
		uint64_t dir_name;
		uint64_t blocks;
		uint64_t system_blocks;
		uint32_t mount_mode;
		int32_t  pad2;
		int32_t  resource;
		uint8_t  reserved[32];
	} m {};
	static_assert(sizeof(Mount) == 80);
	std::string dir_name;
	if (!ReadStruct(a[0], &m) || a[1] == 0 || !ReadSaveName(m.dir_name, 32, &dir_name)) {
		return Ret(r, kSaveErrParameter);
	}
	if (m.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const std::string dir     = SaveDir(SaveTitleId(), dir_name, m.user_id);
	const bool        create  = (m.mount_mode & 4u) != 0;
	const bool        create2 = (m.mount_mode & 32u) != 0;
	const bool        open    = !create && !create2 && (m.mount_mode & 3u) != 0;
	const int         slot    = FindSlotFor(dir);
	if (slot == kSlotBusy) {
		return Ret(r, kSaveErrBusy);
	}
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrMountFull);
	}
	if (!create && !create2 && !open) {
		return Ret(r, kSaveErrParameter);
	}
	const bool exists = IsDir(dir);
	if (open && !exists) {
		return Ret(r, kSaveErrNotFound);
	}
	if (create && exists) {
		return Ret(r, kSaveErrExists);
	}
	bool created = false;
	if ((create || create2) && !exists) {
		if (m.blocks < kSaveBlocksMin || m.blocks > kSaveBlocksMax) {
			return Ret(r, kSaveErrParameter);
		}
		std::error_code e;
		fs::create_directories(dir + "/sce_sys", e);
		if (e) {
			return Ret(r, kSaveErrInternal);
		}
		uint32_t status = WriteSaveFile(dir + "/sce_sys/blocks.bin", &m.blocks, sizeof(m.blocks));
		if (status == 0) {
			const SaveParam initial {};
			status = WriteSaveFile(SaveParamPath(dir), &initial, sizeof(initial));
		}
		if (status != 0) {
			fs::remove_all(dir, e);
			return Ret(r, status);
		}
		created = true;
	}
	std::printf("Save data: %s %s at %s\n", created ? "created" : "opened", dir_name.c_str(),
	            MountPointName(static_cast<size_t>(slot)).c_str());
	return Ret(r, MountSaveData(slot, dir, created ? 1 : 0, a[1]));
}
HLE(SaveDataSetupSaveDataMemory2) { // (setup*, result*)
	struct Setup {
		uint32_t option;
		int32_t  user_id;
		uint64_t memory_size;
		uint64_t icon_memory_size;
		uint64_t init_param;
		uint64_t init_icon;
		uint32_t slot_id;
		uint8_t  reserved[20];
	} s {};
	static_assert(sizeof(Setup) == 64);
	if (!ReadStruct(a[0], &s) || s.slot_id >= 4 || s.memory_size == 0 || s.memory_size > kSaveMemoryMax ||
	    (s.option & ~3u) != 0) {
		return Ret(r, kSaveErrParameter);
	}
	if (s.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const std::string dir = MemoryDir(s.user_id, s.slot_id);
	if (g_save_memory.count(dir) != 0 || FindSlotFor(dir) == kSlotBusy) {
		return Ret(r, kSaveErrBusy);
	}
	uint64_t total = s.memory_size * ((s.option & kSaveMemoryDoubleBuffer) != 0 ? 2 : 1);
	for (const auto& [path, memory]: g_save_memory) {
		total += memory.data.size() * ((memory.option & kSaveMemoryDoubleBuffer) != 0 ? 2 : 1);
	}
	if (g_save_memory.size() >= 4 || total > kSaveMemoryMax) {
		return Ret(r, kSaveErrLimitationOver);
	}
	SaveMemory memory;
	memory.data.resize(s.memory_size);
	memory.option = s.option;
	std::snprintf(memory.param.title, sizeof(memory.param.title), "Saved Data");
	uint64_t       existed = 0;
	const uint32_t status  = LoadSaveMemory(dir, &memory, &existed);
	if (status != 0) {
		return Ret(r, status);
	}
	if (existed == 0 && s.init_param != 0 && (memory.option & kSaveMemorySetParam) != 0) {
		ReadStruct(s.init_param, &memory.param);
		memory.param.mtime = 0;
	}
	g_save_memory.emplace(dir, std::move(memory));
	if (a[1] != 0) { // SaveDataMemorySetupResult: {existed_memory_size, reserved[16]}
		uint64_t out[3] = {existed, 0, 0};
		WriteBytes(a[1], out, sizeof(out));
	}
	return Ret(r, 0);
}
HLE(SaveDataGetSaveDataMemory2) { // (get*): {user_id, pad, data*, param*, icon*, slot_id, reserved}
	struct Get {
		int32_t  user_id;
		uint8_t  padding[4];
		uint64_t data;
		uint64_t param;
		uint64_t icon;
		uint32_t slot_id;
		uint8_t  reserved[28];
	} g {};
	static_assert(sizeof(Get) == 64);
	if (!ReadStruct(a[0], &g) || g.slot_id >= 4) {
		return Ret(r, kSaveErrParameter);
	}
	if (g.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const auto it = g_save_memory.find(MemoryDir(g.user_id, g.slot_id));
	if (it == g_save_memory.end()) {
		return Ret(r, kSaveErrMemoryNotReady);
	}
	const SaveMemory& memory = it->second;
	SaveMemoryData    d {};
	if ((g.param != 0 && (memory.option & kSaveMemorySetParam) == 0) ||
	    (g.data != 0 && (!ReadStruct(g.data, &d) || !ValidMemoryRange(d, memory.data.size())))) {
		return Ret(r, kSaveErrParameter);
	}
	if (g.data != 0) {
		WriteBytes(d.buf, memory.data.data() + d.offset, d.buf_size);
	}
	if (g.param != 0) {
		WriteStruct(g.param, memory.param);
	}
	if (g.icon != 0) {
		Write64(g.icon + 16, 0); // data_size
	}
	return Ret(r, 0);
}
HLE(SaveDataSetSaveDataMemory2) { // (set*): {user_id, pad, data*, param*, icon*, data_num, slot_id}
	struct Set {
		int32_t  user_id;
		uint8_t  padding[4];
		uint64_t data;
		uint64_t param;
		uint64_t icon;
		uint32_t data_num;
		uint32_t slot_id;
		uint8_t  reserved[24];
	} s {};
	static_assert(sizeof(Set) == 64);
	if (!ReadStruct(a[0], &s) || s.slot_id >= 4 || s.data_num > 5 || (s.data == 0 && s.data_num != 0)) {
		return Ret(r, kSaveErrParameter);
	}
	if (s.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const auto it = g_save_memory.find(MemoryDir(s.user_id, s.slot_id));
	if (it == g_save_memory.end()) {
		return Ret(r, kSaveErrMemoryNotReady);
	}
	if (s.param != 0 && (it->second.option & kSaveMemorySetParam) == 0) {
		return Ret(r, kSaveErrParameter);
	}
	// Some games pass one descriptor with a count of zero.
	const uint32_t              count = s.data != 0 && s.data_num == 0 ? 1 : s.data_num;
	std::vector<SaveMemoryData> data(count);
	for (uint32_t i = 0; i < count; i++) {
		if (!ReadStruct(s.data + sizeof(SaveMemoryData) * i, &data[i]) ||
		    !ValidMemoryRange(data[i], it->second.data.size())) {
			return Ret(r, kSaveErrParameter);
		}
	}
	if (count == 0 && s.param == 0) {
		return Ret(r, 0);
	}
	SaveMemory updated = it->second; // stored whole before it replaces the old contents
	for (const auto& d: data) {
		if (d.buf_size != 0 && kyty_cpu_read(d.buf, updated.data.data() + d.offset, d.buf_size) != 0) {
			return Ret(r, kSaveErrParameter);
		}
	}
	if (s.param != 0) {
		ReadStruct(s.param, &updated.param);
	}
	updated.param.mtime   = static_cast<int64_t>(std::time(nullptr));
	const uint32_t status = StoreSaveMemory(it->first, updated);
	if (status == 0) {
		it->second = std::move(updated);
	}
	return Ret(r, status);
}
HLE(SaveDataTransferringMount) { // (mount*, result*): another title's save, read only
	struct Mount {
		int32_t  user_id;
		int32_t  pad;
		uint64_t title_id;
		uint64_t dir_name;
		uint64_t fingerprint;
		uint8_t  reserved[32];
	} m {};
	static_assert(sizeof(Mount) == 64);
	std::string title_id, dir_name;
	if (!ReadStruct(a[0], &m) || a[1] == 0 || !ReadSaveName(m.title_id, 10, &title_id) ||
	    !ReadSaveName(m.dir_name, 32, &dir_name)) {
		return Ret(r, kSaveErrParameter);
	}
	if (m.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	Zero(a[1], 64);
	const std::string dir  = SaveDir(title_id, dir_name, m.user_id);
	const int         slot = FindSlotFor(dir);
	if (slot == kSlotBusy) {
		return Ret(r, kSaveErrBusy);
	}
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrMountFull);
	}
	if (!IsDir(dir)) {
		return Ret(r, kSaveErrNotFound);
	}
	return Ret(r, MountSaveData(slot, dir, 0, a[1]));
}
HLE(SaveDataUmount2) { // (mode, mount_point*)
	std::string point;
	if (!ReadMountPoint(a[1], &point)) {
		return Ret(r, kSaveErrParameter);
	}
	const int slot = FindMounted(point);
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrNotFound);
	}
	if ((a[0] & 0x10000u) != 0) { // backup in the background
		QueueSaveEvent(kSaveEventUmountBackupEnd, 0, {}, {});
	}
	UnmountGuestDir(point);
	g_save_slots[slot].reset();
	return Ret(r, 0);
}
HLE(SaveDataPrepare) { // (mount_point*, param*)
	return Ret(r, a[0] == 0 || a[1] == 0 ? kSaveErrParameter : 0);
}
HLE(SaveDataCommit) { // (param*): {resource, commit_mode, reserved}
	if (a[0] == 0) {
		return Ret(r, kSaveErrParameter);
	}
	if ((Read32(a[0] + 4) & 1u) != 0) {
		QueueSaveEvent(kSaveEventCommitBackupEnd, 0, {}, {});
	}
	return Ret(r, 0);
}
HLE(SaveDataDelete) { // (del*): {user_id, pad, title_id*, dir_name*, unused, reserved}
	struct Delete {
		int32_t  user_id;
		int32_t  pad;
		uint64_t title_id;
		uint64_t dir_name;
		uint32_t unused;
		uint8_t  reserved[32];
		int32_t  pad2;
	} d {};
	static_assert(sizeof(Delete) == 64);
	std::string title_id, dir_name;
	if (!ReadStruct(a[0], &d) || !ReadSaveName(d.dir_name, 32, &dir_name) ||
	    (d.title_id != 0 && !ReadSaveName(d.title_id, 10, &title_id))) {
		return Ret(r, kSaveErrParameter);
	}
	if (d.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const std::string dir = SaveDir(d.title_id != 0 ? title_id : SaveTitleId(), dir_name, d.user_id);
	if (FindSlotFor(dir) == kSlotBusy || g_save_memory.count(dir) != 0) {
		return Ret(r, kSaveErrBusy);
	}
	std::error_code e;
	fs::remove_all(dir, e);
	return Ret(r, e ? kSaveErrInternal : 0);
}
// The text fields of SaveDataParam by param type: 1 title, 2 subtitle, 3 detail.
char* ParamText(SaveParam& p, uint32_t type, size_t* size) {
	*size = type == 3 ? sizeof(p.detail) : sizeof(p.title);
	return type == 1 ? p.title : type == 2 ? p.sub_title : p.detail;
}
HLE(SaveDataGetParam) { // (mount_point*, type, buf*, buf_size, got_size*)
	const auto  type = static_cast<uint32_t>(a[1]);
	std::string point;
	if (a[2] == 0 || type > 5 || !ReadMountPoint(a[0], &point)) {
		return Ret(r, kSaveErrParameter);
	}
	const int slot = FindMounted(point);
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrNotMounted);
	}
	SaveParam      p {};
	const uint32_t status = LoadSaveParam(*g_save_slots[slot], &p);
	if (status != 0) {
		return Ret(r, status);
	}
	uint64_t size = 0;
	if (type == 0) {
		size = sizeof(p);
		if (a[3] < size) {
			return Ret(r, kSaveErrParameter);
		}
		WriteStruct(a[2], p);
	} else if (type == 4 || type == 5) {
		size = type == 4 ? sizeof(p.user_param) : sizeof(p.mtime);
		if (a[3] < size) {
			return Ret(r, kSaveErrParameter);
		}
		WriteBytes(a[2], type == 4 ? static_cast<const void*>(&p.user_param) : static_cast<const void*>(&p.mtime), size);
	} else {
		if (a[3] == 0) {
			return Ret(r, kSaveErrParameter);
		}
		size_t      field_size = 0;
		const char* field      = ParamText(p, type, &field_size);
		size = std::min<uint64_t>(strnlen(field, field_size), a[3] - 1);
		WriteBytes(a[2], field, size);
		Write8(a[2] + size, 0);
		size++;
	}
	if (a[4] != 0) {
		Write64(a[4], size);
	}
	return Ret(r, 0);
}
HLE(SaveDataSetParam) { // (mount_point*, type, buf*, buf_size)
	const auto     type = static_cast<uint32_t>(a[1]);
	const uint64_t size = a[3];
	std::string    point;
	if (a[2] == 0 || type > 4 || !ReadMountPoint(a[0], &point) || (type == 0 && size < sizeof(SaveParam)) ||
	    (type == 4 && size < 4) || (type >= 1 && type <= 3 && size == 0)) {
		return Ret(r, kSaveErrParameter);
	}
	const int slot = FindMounted(point);
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrNotMounted);
	}
	const std::string path = SaveParamPath(*g_save_slots[slot]);
	SaveParam         p {};
	if (type == 0) {
		ReadStruct(a[2], &p);
		return Ret(r, WriteSaveFile(path, &p, sizeof(p)));
	}
	const uint32_t status = ReadSaveParam(path, &p);
	if (status != 0) {
		return Ret(r, status);
	}
	if (type == 4) {
		p.user_param = Read32(a[2]);
	} else {
		size_t            field_size = 0;
		char*             field      = ParamText(p, type, &field_size);
		std::vector<char> text(std::min<uint64_t>(size, field_size - 1));
		kyty_cpu_read(a[2], text.data(), text.size());
		const auto end = std::find(text.begin(), text.end(), '\0');
		std::memset(field, 0, field_size);
		std::copy(text.begin(), end, field);
	}
	return Ret(r, WriteSaveFile(path, &p, sizeof(p)));
}
HLE(SaveDataGetMountInfo) { // (mount_point*, info*): {blocks, free_blocks, reserved[32]}
	std::string point;
	if (a[1] == 0 || !ReadMountPoint(a[0], &point)) {
		return Ret(r, kSaveErrParameter);
	}
	const int slot = FindMounted(point);
	if (slot == kSlotFull) {
		return Ret(r, kSaveErrNotMounted);
	}
	uint64_t       info[6] = {};
	const uint32_t status  = ReadSaveBlocks(*g_save_slots[slot], &info[0]);
	if (status != 0) {
		return Ret(r, status);
	}
	info[1] = info[0];
	WriteBytes(a[1], info, sizeof(info));
	return Ret(r, 0);
}
HLE(SaveDataLoadIcon) { // (mount_point*, icon*): no icon is kept
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kSaveErrParameter);
	}
	Write64(a[1] + 16, 0); // data_size
	return Ret(r, 0);
}
HLE(SaveDataSaveIcon) { // SaveIcon, SaveIconByPath: (mount_point*, icon* or path*)
	return Ret(r, a[0] == 0 || a[1] == 0 ? kSaveErrParameter : 0);
}
HLE(SaveDataSyncSaveDataMemory) { // (sync*): {user_id, slot_id, option, reserved}
	struct Sync {
		int32_t  user_id;
		uint32_t slot_id;
		uint32_t option;
		uint8_t  reserved[28];
	} s {};
	static_assert(sizeof(Sync) == 40);
	if (!ReadStruct(a[0], &s) || s.slot_id >= 4 || s.option > 1) {
		return Ret(r, kSaveErrParameter);
	}
	if (s.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const auto it = g_save_memory.find(MemoryDir(s.user_id, s.slot_id));
	if (it == g_save_memory.end()) {
		return Ret(r, kSaveErrMemoryNotReady);
	}
	if (FindSlotFor(it->first) == kSlotBusy) {
		return Ret(r, kSaveErrBusy);
	}
	const uint32_t status = StoreSaveMemory(it->first, it->second);
	if (s.option == 1) { // synchronous
		return Ret(r, status);
	}
	QueueSaveEvent(kSaveEventMemorySyncEnd, s.user_id, SaveTitleId(), MemoryDirName(s.slot_id), status);
	return Ret(r, 0);
}
HLE(SaveDataGetEventResult) { // (event_param*, event*)
	if (a[1] == 0) {
		return Ret(r, kSaveErrParameter);
	}
	if (g_save_events.empty()) {
		return Ret(r, kSaveErrNotFound);
	}
	WriteStruct(a[1], g_save_events.front());
	g_save_events.pop_front();
	return Ret(r, 0);
}
HLE(SaveDataConvert) { // (convert*): {user_id, pad, src_dir_name*, dst_dir_name*, dst_blocks, reserved}
	struct Convert {
		int32_t  user_id;
		int32_t  pad;
		uint64_t src_dir_name;
		uint64_t dst_dir_name;
		uint64_t dst_blocks;
		uint8_t  reserved[24];
	} c {};
	static_assert(sizeof(Convert) == 56);
	std::string src, dst;
	const auto  valid = [](uint64_t addr, std::string* out) {
        return ReadSaveName(addr, 32, out) && !IsMemoryDirName(*out);
	};
	if (!ReadStruct(a[0], &c) || !valid(c.src_dir_name, &src) || (c.dst_dir_name != 0 && !valid(c.dst_dir_name, &dst)) ||
	    c.dst_blocks < kSaveBlocksMin || c.dst_blocks > kSaveBlocksMax) {
		return Ret(r, kSaveErrParameter);
	}
	if (c.user_id < 0) {
		return Ret(r, kSaveErrInvalidLoginUser);
	}
	const std::string source = SaveDir(SaveTitleId(), src, c.user_id);
	if (!IsDir(source)) {
		return Ret(r, kSaveErrNotFound);
	}
	if (FindSlotFor(source) == kSlotBusy) {
		return Ret(r, kSaveErrBusy);
	}
	const std::string target = c.dst_dir_name != 0 ? SaveDir(SaveTitleId(), dst, c.user_id) : std::string();
	if (!target.empty() && IsDir(target)) {
		return Ret(r, kSaveErrExists);
	}
	uint64_t blocks = 0;
	uint32_t status = ReadSaveBlocks(source, &blocks);
	if (status == 0) {
		if (c.dst_blocks == blocks) {
			return Ret(r, kSaveErrNoNeedConvert);
		}
		if (c.dst_blocks < blocks) {
			return Ret(r, kSaveErrBlocksFewer);
		}
		status = WriteSaveFile(source + "/sce_sys/blocks.bin", &c.dst_blocks, sizeof(c.dst_blocks));
	}
	std::string name = src;
	if (status == 0 && !target.empty()) {
		std::error_code e;
		fs::rename(source, target, e);
		if (e) {
			status = kSaveErrInternal;
		} else {
			name = dst;
		}
	}
	QueueSaveEvent(kSaveEventConvertEnd, c.user_id, SaveTitleId(), name, status);
	return Ret(r, 0);
}
HLE(SaveDataBackup) { // (backup*): {user_id, pad, title_id*, dir_name*, fingerprint*, reserved}
	if (a[0] == 0 || Read64(a[0] + 16) == 0) {
		return Ret(r, kSaveErrParameter);
	}
	std::string    title_id, dir_name;
	const uint64_t title = Read64(a[0] + 8);
	if (title != 0) {
		ReadFixedString(title, 10, &title_id);
	}
	ReadFixedString(Read64(a[0] + 16), 32, &dir_name);
	QueueSaveEvent(kSaveEventBackupEnd, Int(Read32(a[0])), title_id, dir_name);
	return Ret(r, 0);
}

} // namespace

// The NIDs, as KytyPS5 registers them (LIB_FUNC in src/libs).
const HandlerTable& SystemTable() {
	static const HandlerTable table = {
	    // Sysmodule
	    {"g8cM39EUZ6o", SysmoduleLoadModule},
	    {"hHrGoGoNf+s", SysmoduleLoadModuleInternalWithArg},
	    {"eR2bZFAAU0Q", SysmoduleUnloadModule},
	    {"fMP5NHUOaMk", SysmoduleIsLoaded},
	    {"4fU5yvOkVG4", SysmoduleGetModuleInfoForUnwind},
	    // SystemService
	    {"JoBqSQt1yyA", SystemServiceLoadExec},
	    {"Vo5V8KAwCmk", Ok}, // HideSplashScreen
	    {"fZo48un7LK4", SystemServiceParamGetInt},
	    {"SsC-m-S9JTA", SystemServiceParamGetString},
	    {"656LMQSrg6U", SystemServiceReceiveEvent},
	    {"rPo6tV8D9bM", SystemServiceGetStatus},
	    {"1n37q1Bvc5Y", SystemServiceGetDisplaySafeAreaInfo},
	    {"mPpPxv5CZt4", SystemServiceGetHdrToneMapLuminance},
	    {"3RQ5aQfnstU", SystemServiceGetNoticeScreenSkipFlag},
	    {"Getl+RqEhVQ", SystemServiceGetRemoteplayStatus},
	    {"8Lo6Zv94aho", Ok},
	    {"Q3utJvma4Mo", Ok},
	    {"XbbJC3E+L5M", Ok},
	    {"x1UB9bwDSOw", Ok},
	    {"9kPCz7Or+1Y", Ok},
	    {"64nkF7LGk8w", Ok},
	    {"uInYhy7xa+U", Ok},
	    {"tPfQU2pD4-M", Ok},
	    {"w9wlKcHrmm8", Ok},
	    {"sPuK5ic3GD4", Ok},
	    {"gELp9ue2ccQ", Ok},
	    {"EqcPA3ugRP8", Ok},
	    {"3s8cHiCBKBE", Ok},
	    {"m5CYKX20wfg", Ok},
	    {"uaieF+glFPs", Ok},
	    // UserService
	    {"j3YMu1MVNNo", Ok}, // Initialize
	    {"az-0R6eviZ0", Ok}, // Initialize2
	    {"bwFjS+bX9mA", Ok},
	    {"D-CzAxQL0XI", Ok},
	    {"CdWp0oHWGr0", UserServiceGetUser}, // GetInitialUser
	    {"eNb53LQJmIM", UserServiceGetUser}, // GetForegroundUser
	    {"yH17Q6NWtVg", UserServiceGetEvent},
	    {"fPhymKNvK-A", UserServiceGetLoginUserIdList},
	    {"5EiQCnL2G1Y", UserServiceGetRegisteredUserIdList},
	    {"1xxcMiGu2fo", UserServiceGetUserName},
	    {"qbwy0Ub8b3M", UserServiceGetValue<1>}, // GetUserNumber
	    {"-sD02mFDBh4", UserServiceGetGamePresets},
	    {"woNpu+45RLk", UserServiceGetValue<9>},
	    {"rnEhHqG-4xo", UserServiceGetValue<0>},
	    {"ZKJtxdgvzwg", UserServiceGetValue<0>},
	    {"qWYHOFwqCxY", UserServiceGetValue<1>},
	    {"-3Y5GO+-i78", UserServiceGetValue<1>},
	    {"hD-H81EN9Vg", UserServiceGetValue<0>},
	    {"O6IW1-Dwm-w", UserServiceGetValue<0>},
	    // AppContent
	    {"R9lA82OraNs", AppContentInitialize},
	    {"99b82IKXpH4", AppContentAppParamGetInt},
	    {"VANhIWcqYak", AppContentAddcontMount},
	    {"3rHWaV-1KC4", AppContentAddcontUnmount},
	    {"Gl6w5i0JokY", AppContentGetAvailableSpaceKb},
	    {"SaKib2Ug0yI", AppContentGetAvailableSpaceKb},
	    {"buYbeLOGWmA", AppContentTemporaryDataMount2},
	    {"a5N7lAG0y2Q", AppContentTemporaryDataFormat},
	    // PlayGo
	    {"ts6GlZOKRrE", PlayGoInitialize},
	    {"MPe0EeBGM-E", Ok}, // Terminate
	    {"M1Gma1ocrGE", PlayGoOpen},
	    {"Uco1I0dlDi8", PlayGoClose},
	    {"uWIYLFkkwqk", PlayGoGetLocus},
	    {"rvBSfTimejE", PlayGoGetInstallSpeed},
	    {"4AAcTU9R3XM", PlayGoSetInstallSpeed},
	    {"73fF1MFU8hA", PlayGoGetChunkId},
	    {"8-e7E989rCU", PlayGoGetChunkId}, // GetInstallChunkId
	    {"Nn7zKwnA5q0", PlayGoGetToDoList},
	    {"gUPGiOQ1tmQ", PlayGoSetToDoList},
	    {"-Q1-u1a7p0g", PlayGoPrefetch},
	    {"v6EZ-YWRdMs", PlayGoGetEta},
	    {"3OMbYZBaa50", PlayGoGetLanguageMask},
	    {"-RJWNMK3fC8", PlayGoGetProgress},
	    {"g4AZyxpSAlA", PlayGoGetOptionalChunk},
	    {"IfiN+-oeVWI", PlayGoGetOptionalChunk}, // GetSupportedOptionalChunk
	    {"HVAa744ecdw", PlayGoPrefetchOptionalChunk},
	    // Random
	    {"PI7jIZj4pcE", RandomGetRandomNumber},
	    // Rtc
	    {"lPEBYdVX0XQ", RtcCheckValid},
	    {"8Yr143yEnRo", RtcCopyTick},
	    {"M1TvFst-jrM", RtcCopyTick},
	    {"WJ3rqFwymew", RtcFormatRFC3339},
	    {"8lfvnRMqwEM", RtcGetCurrentClock},
	    {"ZPD1YOKI+Kw", RtcGetCurrentClockLocalTime},
	    {"18B2NS1y9UU", RtcGetCurrentTick},
	    {"zO9UL3qIINQ", RtcGetCurrentTick}, // GetCurrentNetworkTick
	    {"CyIK-i4XdgQ", RtcGetDayOfWeek},
	    {"Ug8pCwQvh0c", RtcIsLeapYear},
	    {"3O7Ln8AqJ1o", RtcGetDaysInMonth},
	    {"8w-H19ip48I", RtcGetTick},
	    {"jMNwqYr4R-k", RtcGetTickResolution},
	    {"BtqmpTRXHgk", RtcGetTime_t},
	    {"jfRO0uTjtzA", RtcGetWin32FileTime},
	    {"99bMGglFW3I", RtcParseRFC3339},
	    {"n5JiAJXsbcs", RtcSetWin32FileTime},
	    {"ueega6v3GUw", RtcSetTick},
	    {"bDEVVP4bTjQ", RtcSetTime_t},
	    {"NR1J0N7L2xY", RtcTickAdd<86400000000, true>},   // TickAddDays
	    {"MDc5cd8HfCA", RtcTickAdd<3600000000, true>},    // TickAddHours
	    {"XPIiw58C+GM", RtcTickAdd<1, false>},            // TickAddMicroseconds
	    {"mn-tf4QiFzk", RtcTickAdd<60000000, false>},     // TickAddMinutes
	    {"07O525HgICs", RtcTickAdd<1000000, false>},      // TickAddSeconds
	    {"AqVMssr52Rc", RtcTickAdd<1, false>},            // TickAddTicks
	    {"gI4t194c2W8", RtcTickAdd<604800000000, true>},  // TickAddWeeks
	    // NetCtl
	    {"gky0+oaNM4k", Ok}, // Init
	    {"Z4wwCFiBELQ", Ok}, // Term
	    {"JO4yuTuMoKI", NetCtlGetNatInfo},
	    {"iQw3iQPhvUQ", NetCtlCheckCallback},
	    {"uBPlr0lbuiI", NetCtlGetState},
	    {"+lxqIKeU9UY", NetCtlGetState},
	    {"UJ+Z7Q+4ck0", NetCtlRegisterCallback},
	    {"Rqm2OnZMCz0", NetCtlUnregisterCallback},
	    {"0cBgduPRR+M", NetCtlGetResult},
	    {"obuxdTiwkF8", NetCtlGetInfo},
	    // NpManager
	    {"3Zl8BePTh9Y", NpCheckCallback},
	    {"Ec63y59l9tw", Ok},
	    {"A2CQ3kgSopQ", Ok},
	    {"VfRSmPmj8Q8", Ok},
	    {"M3wFXbYQtAA", Ok},
	    {"uFJpaKNBAj4", Ok},
	    {"GImICnh+boA", Ok},
	    {"+yqjab2fUJA", Ok},
	    {"hw5KNqAAels", Ok},
	    {"qQJfO8HAiaY", NpRegisterStateCallbackA},
	    {"p-o74CnoNzY", NpSignedOutGetter<36>}, // GetNpId
	    {"XDncXQIJUSk", NpSignedOutGetter<20>}, // GetOnlineId
	    {"rbknaUjpqWo", NpSignedOutGetter<8>},  // GetAccountIdA
	    {"JT+t00a3TxA", NpSignedOutGetter<4>},  // GetAccountCountryA
	    {"VgYczPGB5ss", NpGetUserIdByAccountId},
	    {"+4DegjBqV1g", NpRequestGetter<1>},  // GetAccountAge
	    {"3Tcz5bNCfZQ", NpRequestGetter<48>}, // GetAccountLanguage2
	    {"GpLQDNKICac", NpCreateRequest},
	    {"eiqMCt9UshI", NpCreateAsyncRequest},
	    {"S7QTn72PrDw", NpDeleteRequest},
	    {"OzKvTvg3ZYU", NpAbortRequest},
	    {"2rsFmlGWleQ", NpCheckNpAvailability},
	    {"KfGZg2y73oM", NpCheckNpReachability},
	    {"uqcPJLWL08M", NpPollAsync},
	    {"O80NrhUOPGY", NpCheckPremium},
	    {"eQH7nWPcAgc", NpGetState},
	    {"e-ZuhGEoeC4", NpGetNpReachabilityState},
	    {"Oad3rvY-NJQ", NpHasSignedUp},
	    // Net
	    {"Nlev7Lg8k3A", Ok}, // Init
	    {"HQOwnfMGipQ", NetGetErrorAddr},
	    {"PIWqhn9oSxc", NetRecv}, // Accept
	    {"bErx49PgxyY", Ok},      // Bind
	    {"OXXX4mUk3uk", NetConnect},
	    {"dgJBaeJnGpo", NetNewId}, // PoolCreate
	    {"K7RlrTkI-mw", Ok},       // PoolDestroy
	    {"rMyh97BU5pY", NetGetMemoryPoolStats},
	    {"C4UgDHHPvdw", NetNewId}, // ResolverCreate
	    {"kJlYH5uMAWI", Ok},
	    {"AzqoBha7js4", Ok},
	    {"Nd91WaWmG2w", NetResolverStart},
	    {"RCCY01Xd+58", NetResolverStart},
	    {"8Kcp5d-q1Uo", NetInetPton},
	    {"9vA2aW+CHuA", NetInetNtop},
	    {"v6M4txecCuo", NetEtherNtostr},
	    {"6Oc0bLsIYe0", NetGetMacAddress},
	    {"hLuXdjHnhiI", Ok},
	    {"hoOAofhhRvE", NetGetsockname},
	    {"SF47kB2MNTo", NetNewId}, // EpollCreate
	    {"ZVw46bsasAk", Ok},       // EpollControl
	    {"drjIbDbA7UQ", NetEpollWait},
	    {"Inp1lfL+Jdw", Ok}, // EpollDestroy
	    {"kOj1HiAGE54", Ok}, // Listen
	    {"TSM6whtekok", Ok}, // Shutdown
	    {"Q4qBuN-c0ZM", NetNewId}, // Socket
	    {"45ggEzakPJQ", Ok},       // SocketClose
	    {"xphrZusl78E", NetGetsockopt},
	    {"2mKX2Spso7I", Ok}, // Setsockopt
	    {"beRjXBn-z+o", NetSendto},
	    {"gvD1greCu0A", NetSendto},
	    {"9wO9XrMsNhc", NetRecv},
	    {"304ooNZxWDY", NetRecv},
	    {"9T2pDF2Ryqg", NetHtonl},
	    {"pQGpHYopAIY", NetHtonl}, // Ntohl
	    {"iWQWrwiSt8A", NetHtons},
	    {"Rbvt+5Y2iEw", NetHtons}, // Ntohs
	    // Ssl
	    {"hdpVEUDFW3s", SslInit},
	    {"0K1yQ6Lv-Yc", SslTerm},
	    {"TDfQqO-gMbY", SslGetCaCerts},
	    {"qIvLs0gYxi0", SslFreeCaCerts},
	    {"-PoIzr3PEk0", SslGetMemoryPoolStats},
	    // Http
	    {"A9cVMUtEp4Y", HttpInit},
	    {"Ik-KpLTlf7Q", HttpDelete<HttpKind::Context>},
	    {"0gYjPTR-6cY", HttpCreateTemplate},
	    {"4I8vEpuEhZ8", HttpDelete<HttpKind::Template>},
	    {"s2-NPIvz+iA", HttpSetOption},
	    {"htyBOoWeS58", HttpSetOption},
	    {"jUjp+yqMNdQ", HttpSetOption},
	    {"mSQCxzWTwVI", HttpSetOption},
	    {"6381dWF+xsQ", HttpCreateEpoll},
	    {"wYhXVfS2Et4", HttpDestroyEpoll},
	    {"-xm7kZQNpHI", HttpOnRequest}, // SetEpoll
	    {"59tL1AQBb8U", HttpOnRequest}, // UnsetEpoll
	    {"Kiwv9r4IZCc", HttpCreateConnection},
	    {"qgxDBjorUxs", HttpCreateConnectionWithURL},
	    {"P6A3ytpsiYc", HttpDelete<HttpKind::Connection>},
	    {"tsGVru3hCe8", HttpCreateRequest},
	    {"Aeu5wVKkF9w", HttpCreateRequest},
	    {"rGNm+FjIXKk", HttpCreateRequest},
	    {"Cnp77podkCU", HttpCreateRequest},
	    {"qe7oZ+v4PWA", HttpDelete<HttpKind::Request>},
	    {"PTiFIUxCpJc", HttpSetOption},
	    {"EY28T2bkN7k", HttpSetOption},
	    {"1e2BNwI-XzE", HttpSendRequest},
	    {"hvG6GfBMXg8", HttpOnRequest}, // AbortRequest
	    {"qISjDHrxONc", HttpWaitRequest},
	    {"0a2TBNfE3BU", HttpGetStatusCode},
	    {"aCYPMSUIaP8", HttpGetAllResponseHeaders},
	    {"yuO2H2Uvnos", HttpGetResponseContentLength},
	    {"Tc-hAYDKtQc", HttpSetOption},
	    {"K1d1LqZRQHQ", HttpSetOption},
	    {"0S9tTH0uqTU", HttpSetOption},
	    {"xegFfZKBVlw", HttpSetOption},
	    {"yigr4V0-HTM", HttpSetOption},
	    {"T-mGo9f3Pu4", HttpSetOption},
	    {"qFg2SuyTJJY", HttpSetOption},
	    {"h9wmFZX4i-4", HttpSetOption},
	    {"Kh6bS2HQKbo", HttpSetOption},
	    {"vO4B-42ef-k", HttpSetOption},
	    {"i9mhafzkEi8", HttpSetOption},
	    {"PDxS48xGQLs", HttpOnRequest}, // SetChunkedTransferEnabled
	    {"DK+GoXCNT04", HttpOnContext},
	    {"zXqcE0fizz0", HttpOnContext},
	    {"JBN6N-EY+3M", HttpsGetSslError},
	    {"0onIrKx9NIE", HttpGetLastErrno},
	    {"IWalAn-guFs", HttpUriParse},
	    {"YuOW3dDAKYc", HttpUriEscape},
	    {"5LZA+KPISVA", HttpUriBuild},
	    // Http2 (src/libs/libHttp2.cpp)
	    {"3JCe3lCbQ8A", Http2Init},
	    {"YiBUtz-pGkc", Http2Term},
	    {"otUQuZa-mv0", Http2GetMemoryPoolStats},
	    {"+wCt7fCijgk", Http2CreateTemplate},
	    {"pDom5-078DA", Http2DeleteTemplate},
	    {"mmyOCxQMVYQ", Http2CreateRequestWithURL},
	    {"nrPfOE8TQu0", Http2AddRequestHeader},
	    {"FSAFOzi0FpM", Http2SetRequestContentLength},
	    {"jjFahkBPCYs", Http2SetOption<Http2AuthEnabled>},
	    {"b9AvoIaOuHI", Http2SetOption<Http2AutoRedirect>},
	    {"uRosf8GQbHQ", Http2SetOption<Http2InflateGzip>},
	    {"B37SruheQ5Y", Http2SetOption<Http2SslDisable>},
	    {"EWcwMpbr5F8", Http2SetOption<Http2SslEnable>},
	    {"BJgi0CH7al4", Http2SetOption<Http2RedirectCallback>},
	    {"izvHhqgDt44", Http2SetOption<Http2RecvTimeout>},
	    {"XPtW45xiLHk", Http2SetOption<Http2SendTimeout>},
	    {"-HIO4VT87v8", Http2SetOption<Http2ConnectTimeout>},
	    {"n8hMLe31OPA", Http2SetOption<Http2ConnectionWaitTimeout>},
	    {"ACjtE27aErY", Http2SetOption<Http2ResolveTimeout>},
	    {"Gcjh+CisAZM", Ok}, // SetResolveRetry
	    {"VYMxTcBqSE0", Http2SetOption<Http2Timeout>},
	    {"YrWX+DhPHQY", Http2SetOption<Http2SslCallback>},
	    {"rbqZig38AT8", Http2SendRequest},
	    {"A+NVAFu4eCg", Http2SendRequestAsync},
	    {"o0DBQpFE13o", Http2GetResponseContentLength},
	    {"9XYJwCf3lEA", Http2GetStatusCode},
	    {"-rdXUi2XW90", Http2GetAllResponseHeaders},
	    {"QygCNNmbGss", Http2ReadData},
	    {"bGN-6zbo7ms", Http2ReadDataAsync},
	    {"c8D9qIjo8EY", Http2DeleteRequest},
	    {"MOp-AUhdfi8", Http2WaitAsync},
	    // Share (src/libs/libShare.cpp; Initialize and Terminate in libNet.cpp)
	    {"nBDD66kiFW8", Ok}, // Initialize
	    {"0IL1keINExQ", Ok}, // Terminate
	    {"ErH6tKS7fzE", ShareCapture}, // CaptureScreenshot
	    {"GQTObcITIXI", ShareCapture}, // CaptureScreenshotExtended
	    {"4jt8pMDudgk", ShareCapture}, // CaptureVideoClip
	    {"AcDNpEpoT9U", ShareCapture}, // CaptureVideoClipExtended
	    {"8qAJ0Jd58-Q", ShareNotSupported}, // OpenMenuForContent
	    {"Sygnk9dr5WQ", Ok}, // RegisterContentEventCallback
	    {"KnsfHKmZqFA", Ok}, // UnregisterContentEventCallback
	    {"T64o-315wbg", Ok}, // SetScreenshotOverlayImage
	    {"kCurUZVFqcI", ShareCheckFeatures}, // SetCaptureSource
	    {"YBiIdcDPrxs", ShareCheckFeatures}, // FeaturePermit
	    {"5wjxESwX68I", ShareCheckFeatures}, // FeatureProhibit
	    {"7QZtURYnXG4", ShareCheckPointer},  // SetContentParam
	    {"ORspsWDXPps", ShareCheckPointer},  // SetContentParamForApplicationTitle
	    {"QNop2YAtIDE", ShareGetCurrentStatus},
	    {"crFxyW3HdK0", ShareGetRunningStatus},
	    // ContentExport and ConvertKeycode
	    {"0GnN4QCgIfs", ContentExportInit2},
	    {"mUuUOWI-C+0", ConvertKeycodeGetImeKeyboardType},
	    // CommonDialog
	    {"uoUpLGNkygk", Ok}, // Initialize
	    {"BQ3tey0JmQM", Ok}, // IsUsed: false
	    // MsgDialog
	    {"lDqxaY1UbEo", MsgDialogInitialize},
	    {"b06Hh0DPEaE", MsgDialogOpen},
	    {"6fIC3XKt2k0", MsgDialogStatus}, // UpdateStatus
	    {"CWVW78Qc3fI", MsgDialogStatus}, // GetStatus
	    {"Lr8ovHH9l6A", MsgDialogGetResult},
	    {"ePw-kqZmelo", MsgDialogTerminate},
	    {"HTrcDKlFKuM", MsgDialogClose},
	    {"Gc5k1qcK4fs", Ok}, // ProgressBarInc
	    {"6H-71OdrpXM", Ok}, // ProgressBarSetMsg
	    {"wTpfglkmv34", Ok}, // ProgressBarSetValue
	    // SaveDataDialog
	    {"s9e3+YpRnzw", SaveDialogInitialize},
	    {"ERKzksauAJA", SaveDialogGetStatus},
	    {"KK3Bdg1RWK0", SaveDialogUpdateStatus},
	    {"yEiJ-qqr6Cg", SaveDialogGetResult},
	    {"4tPhsP6FpDI", SaveDialogOpen},
	    {"fH46Lag88XY", SaveDialogClose},
	    {"en7gNVnh878", SaveDialogIsReadyToDisplay},
	    {"YuH2FA7azqQ", SaveDialogTerminate},
	    {"V-uEeFKARJU", Ok}, // ProgressBarInc
	    {"hay1CfTmLyA", Ok}, // ProgressBarSetValue
	    // ErrorDialog
	    {"I88KChlynSs", ErrorDialogInitialize},
	    {"M2ZF-ClLhgY", ErrorDialogOpen},
	    {"ekXHb1kDBl0", ErrorDialogClose},
	    {"9XAxK2PMwk8", ErrorDialogTerminate},
	    {"WWiGuh9XfgQ", ErrorDialogUpdateStatus},
	    {"t2FvHRXzgqk", ErrorDialogGetStatus},
	    // ImeDialog
	    {"wqsJvRXwl58", ImeDialogGetPanelSize},
	    {"CRD+jSErEJQ", ImeDialogGetPanelSizeExtended},
	    {"NUeBrN7hzf0", ImeDialogInit},
	    {"IADmD4tScBY", ImeDialogGetStatus},
	    {"oBmw4xrmfKs", ImeDialogAbort},
	    {"x01jxu+vxlc", ImeDialogGetResult},
	    {"gyTyVn+bXMw", ImeDialogTerm},
	    {"8jqzzPioYl8", ImeDialogGetPanelPositionAndForm},
	    // PlayerInvitationDialog, WebBrowserDialog
	    {"kFhuwHrIUqs", Ok}, // PlayerInvitationDialogUpdateStatus
	    {"jqb7HntFQFc", Ok}, // WebBrowserDialogInitialize
	    {"ocHtyBwHfys", Ok}, // WebBrowserDialogTerminate
	    {"CFTG6a8TjOU", Ok}, // WebBrowserDialogGetStatus: none
	    {"h1dR-t5ISgg", Ok},
	    // SaveData
	    {"TywrFKCoLGY", Ok}, // Initialize3
	    {"yKDy8S5yLA0", SaveDataTerminate},
	    {"dyIhnXq-0SM", SaveDataDirNameSearch},
	    {"PHnuI4LhuRk", SaveDataDirNameSearch},
	    {"X4MYzukPc3g", SaveDataDirNameSearch},
	    {"ZP4e7rlzOUk", SaveDataMount3},
	    {"gjRZNnw0JPE", SaveDataCreateTransactionResource},
	    {"lJUQuaKqoKY", Ok}, // DeleteTransactionResource
	    {"sDCBrmc61XU", SaveDataPrepare},
	    {"ie7qhZ4X0Cc", SaveDataCommit},
	    {"oQySEUfgXRA", SaveDataSetupSaveDataMemory2},
	    {"QwOO7vegnV8", SaveDataGetSaveDataMemory2},
	    {"cduy9v4YmT4", SaveDataSetSaveDataMemory2},
	    {"wiT9jeC7xPw", SaveDataSyncSaveDataMemory},
	    {"j8xKtiFj0SY", SaveDataGetEventResult},
	    {"2mfSRGdshtk", SaveDataConvert},
	    {"WAzWTZm1H+I", SaveDataTransferringMount},
	    {"RjMlsR8EXrw", SaveDataTransferringMount},
	    {"z1JA8-iJt3k", SaveDataBackup},
	    {"uW4vfTwMQVo", SaveDataUmount2},
	    {"S1GkePI17zQ", SaveDataDelete},
	    {"85zul--eGXs", SaveDataSetParam},
	    {"XgvSuIdnMlw", SaveDataGetParam},
	    {"65VH0Qaaz6s", SaveDataGetMountInfo},
	    {"c88Yy54Mx0w", SaveDataSaveIcon},
	    {"Z7z6HXWORJY", SaveDataSaveIcon}, // SaveIconByPath
	    {"cGjO3wM3V28", SaveDataLoadIcon},
	    // Coredump
	    {"8zLSfEfW5AU", Ok}, // RegisterCoredumpHandler
	    {"fFkhOgztiCA", Ok}, // UnregisterCoredumpHandler
	};
	return table;
}

int32_t TitleParamInt(const std::string& key, int32_t fallback) {
	int64_t v = 0;
	return JsonValue(g_param_json, key, nullptr, &v) ? static_cast<int32_t>(v) : fallback;
}

void ResetSystem() {
	LoadTitleInfo();
	g_sysmodules.clear();
	g_system_events.clear();
	g_user_login_reported = false;
	g_chunks_num          = ReadChunkCount();
	for (auto& cb: g_netctl_callbacks) {
		cb = {};
	}
	g_np_requests.clear();
	g_np_callbacks.clear();
	g_net_errno_addr = AllocObject(64);
	g_net_next_id    = 1;
	g_http.clear();
	g_http_next          = 1;
	g_http2_contexts.clear();
	g_http2_templates.clear();
	g_http2_requests.clear();
	g_http2_next_context  = 1;
	g_http2_next_template = 1;
	g_http2_next_request  = 1;
	g_msg_status         = kDialogNone;
	g_msg_mode           = 0;
	ResetSaveDialog(kDialogNone);
	g_error_dialog_status = kDialogNone;
	g_ime_status          = kImeNone;
	for (size_t i = 0; i < kSaveMountSlots; i++) {
		if (g_save_slots[i].has_value()) {
			UnmountGuestDir(MountPointName(i));
			g_save_slots[i].reset();
		}
	}
	g_save_memory.clear();
	g_save_events.clear();
	g_save_next_resource = 1;
}

} // namespace WebHle
