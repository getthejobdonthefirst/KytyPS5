// The PSN libraries a game links besides NpManager (src/libs/libNpWebApi2.cpp, libNpAuth.cpp,
// libNpCommerce.cpp, libNpEntitlementAccess.cpp, libNpGameIntent.cpp, libTrophy.cpp).
//
// As in KytyPS5 with PSN emulation off, the user isn't signed in: web API requests are made and
// then fail with NOT_SIGNED_IN, authorization requests finish with SIGNED_OUT, the store dialog is
// cancelled at once, and no server entitlements exist (the full game is owned, with the add-on
// licenses KytyPS5 lists). Universal Data System events, which is how PS5 games report activity and
// unlock trophies, are accepted and checked. Trophy contexts register without the game's trophy
// list (KytyPS5 reads sce_sys/trophy2), so they report no trophies.

#include "hle_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace WebHle {
namespace {

constexpr uint64_t kOk = 0;

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

Action Ret(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}
Action Ret64(uint64_t* r, uint64_t v) {
	*r = v;
	return Action::Return;
}
int32_t Int(uint64_t v) {
	return static_cast<int32_t>(v);
}
// The 7th and later integer arguments (n counts from 0), on the stack above the return address.
uint64_t StackArg(int n) {
	return Read64(kyty_cpu_get_sp() + 8 * static_cast<uint64_t>(n - 5));
}
bool ZeroGuest(uint64_t addr, uint64_t size) {
	const std::vector<uint8_t> zeros(size);
	return WriteBytes(addr, zeros.data(), size);
}
// Copies `s` into a guest buffer of `size` bytes, cut short and NUL-terminated.
void WriteCString(uint64_t addr, uint64_t size, const std::string& s) {
	if (addr == 0 || size == 0) {
		return;
	}
	const uint64_t n   = std::min<uint64_t>(s.size(), size - 1);
	const char     nul = 0;
	WriteBytes(addr, s.data(), n);
	WriteBytes(addr + n, &nul, 1);
}

constexpr int32_t kUserId = 1000; // the one user (UserService)

// --- NpWebApi2 ---

constexpr uint32_t kWebErrInvalidArgument   = 0x80553402;
constexpr uint32_t kWebErrInvalidLibContext = 0x80553403;
constexpr uint32_t kWebErrLibContextMissing = 0x80553404;
constexpr uint32_t kWebErrRequestNotFound   = 0x80553406;
constexpr uint32_t kWebErrNotSignedIn       = 0x80553407;

struct WebRequest {
	std::string api_group, path, method;
};
std::map<int, uint64_t>           g_web_contexts; // id -> pool size
std::map<int64_t, WebRequest>     g_web_requests;
int                               g_web_next_context  = 0;
int                               g_web_next_push     = 0;
int                               g_web_next_user     = 1000;
int64_t                           g_web_next_request  = 1000;
int                               g_web_next_filter   = 1;
int                               g_web_next_callback = 1;
constexpr const char*             kContentType        = "application/json; charset=utf-8";

HLE(WebInitialize) { // (lib_http_ctx_id, pool_size) -> lib context id
	if (a[1] > std::numeric_limits<uint64_t>::max() - 0x3fff) {
		return Ret(r, kWebErrInvalidArgument);
	}
	g_web_contexts[++g_web_next_context] = (a[1] + 0x3fff) & ~0x3fffull;
	return Ret(r, g_web_next_context);
}
HLE(WebTerminate) { // (lib_ctx_id)
	if (Int(a[0]) <= 0) {
		return Ret(r, kWebErrInvalidLibContext);
	}
	return Ret(r, g_web_contexts.erase(Int(a[0])) != 0 ? kOk : kWebErrLibContextMissing);
}
HLE(WebGetMemoryPoolStats) { // (lib_ctx_id, stats*): requests don't use the pool here
	if (a[1] == 0) {
		return Ret(r, kWebErrInvalidArgument);
	}
	if (Int(a[0]) <= 0) {
		return Ret(r, kWebErrInvalidLibContext);
	}
	const auto it = g_web_contexts.find(Int(a[0]));
	if (it == g_web_contexts.end()) {
		return Ret(r, kWebErrLibContextMissing);
	}
	const uint64_t stats[4] = {it->second, 0, 0, 0};
	WriteBytes(a[1], stats, sizeof(stats));
	return Ret(r, kOk);
}
HLE(WebCreateUserContext) { // (lib_ctx_id, user_id) -> user context id
	return Ret(r, ++g_web_next_user);
}
HLE(WebCreateRequest) { // (user_ctx, api_group, path, method, content_param, int64* request_id)
	if (a[5] != 0) {
		const int64_t id = g_web_next_request++;
		Write64(a[5], static_cast<uint64_t>(id));
		g_web_requests[id] = {ReadString(a[1], 4096), ReadString(a[2], 64 << 10), ReadString(a[3], 64)};
	}
	return Ret(r, kOk);
}
HLE(WebAbortRequest) { // (request_id)
	return Ret(r, g_web_requests.count(static_cast<int64_t>(a[0])) != 0 ? kOk : kWebErrRequestNotFound);
}
HLE(WebDeleteRequest) {
	g_web_requests.erase(static_cast<int64_t>(a[0]));
	return Ret(r, kOk);
}
// (request_id, data, size, response_info*): the request goes nowhere, as nobody is signed in.
HLE(WebSendRequest) {
	if (g_web_requests.count(static_cast<int64_t>(a[0])) == 0) {
		return Ret(r, kWebErrRequestNotFound);
	}
	if (const uint64_t info = a[3]; info != 0) {
		// {int32 http_status, char* error_object, size_t error_object_size, size_t response_data_size}
		Write32(info, 0);
		Write64(info + 24, 0);
		const uint64_t error_object = Read64(info + 8), error_size = Read64(info + 16);
		if (error_object != 0 && error_size != 0) {
			const char nul = 0;
			WriteBytes(error_object, &nul, 1);
		}
	}
	return Ret(r, kWebErrNotSignedIn);
}
HLE(WebReadData) { // (request_id, data, size) -> bytes read
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kWebErrInvalidArgument);
	}
	return Ret(r, g_web_requests.count(static_cast<int64_t>(a[0])) != 0 ? 0 : kWebErrRequestNotFound);
}
std::string ResponseHeader(const std::string& name) {
	return name == "Content-Type" || name == "content-type" ? kContentType : "";
}
HLE(WebGetResponseHeaderLength) { // (request_id, name, size_t* length)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kWebErrInvalidArgument);
	}
	if (g_web_requests.count(static_cast<int64_t>(a[0])) == 0) {
		return Ret(r, kWebErrRequestNotFound);
	}
	const std::string value = ResponseHeader(ReadString(a[1], 256));
	Write64(a[2], value.empty() ? 0 : value.size() + 1);
	return Ret(r, kOk);
}
HLE(WebGetResponseHeader) { // (request_id, name, value, size)
	if (a[1] == 0 || a[2] == 0 || a[3] == 0) {
		return Ret(r, kWebErrInvalidArgument);
	}
	if (g_web_requests.count(static_cast<int64_t>(a[0])) == 0) {
		return Ret(r, kWebErrRequestNotFound);
	}
	WriteCString(a[2], a[3], ResponseHeader(ReadString(a[1], 256)));
	return Ret(r, kOk);
}
HLE(WebPushEventCreateHandle) {
	return Ret(r, ++g_web_next_push);
}
HLE(WebPushEventCreateFilter) {
	return Ret(r, g_web_next_filter++);
}
HLE(WebPushEventRegisterCallback) {
	return Ret(r, g_web_next_callback++);
}
HLE(Ok) {
	return Ret(r, kOk);
}
HLE(Nothing) {
	return Ret64(r, 0);
}

// --- NpAuth: requests finish with SIGNED_OUT ---

constexpr uint32_t kAuthErrInvalidArgument = 0x80550301;
constexpr uint32_t kAuthErrInvalidSize     = 0x80550302;
constexpr uint32_t kAuthErrAborted         = 0x80550304;
constexpr uint32_t kAuthErrRequestMax      = 0x80550305;
constexpr uint32_t kAuthErrRequestNotFound = 0x80550306;
constexpr uint32_t kAuthErrInvalidId       = 0x80550307;
constexpr uint32_t kNpErrSignedOut         = 0x80550006;
constexpr int      kAuthMaxRequests        = 16;
constexpr int      kAuthIdOffset           = 0x10000000;

enum class AuthState { None, Ready, Aborted, Complete };
struct AuthRequest {
	AuthState state  = AuthState::None;
	bool      async  = false;
	uint32_t  result = 0;
};
std::vector<AuthRequest> g_auth_requests;
int                      g_auth_active = 0;

AuthRequest* FindAuth(int id) {
	const int i = id - kAuthIdOffset - 1;
	if (i < 0 || g_auth_active == 0 || static_cast<size_t>(i) >= g_auth_requests.size() ||
	    g_auth_requests[i].state == AuthState::None) {
		return nullptr;
	}
	return &g_auth_requests[i];
}
uint32_t CreateAuth(bool async) {
	if (g_auth_active >= kAuthMaxRequests) {
		return kAuthErrRequestMax;
	}
	size_t i = 0;
	while (i < g_auth_requests.size() && g_auth_requests[i].state != AuthState::None) {
		i++;
	}
	if (i == g_auth_requests.size()) {
		g_auth_requests.emplace_back();
	}
	g_auth_requests[i] = {AuthState::Ready, async, 0};
	g_auth_active++;
	return static_cast<uint32_t>(i) + kAuthIdOffset + 1;
}
HLE(AuthCreateRequest) {
	return Ret(r, CreateAuth(false));
}
HLE(AuthCreateAsyncRequest) {
	return Ret(r, CreateAuth(true));
}
HLE(AuthDeleteRequest) {
	AuthRequest* q = FindAuth(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kAuthErrRequestNotFound);
	}
	*q = {};
	g_auth_active--;
	return Ret(r, kOk);
}
HLE(AuthAbortRequest) {
	AuthRequest* q = FindAuth(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kAuthErrRequestNotFound);
	}
	if (q->state != AuthState::Complete) {
		q->state = AuthState::Aborted;
	}
	return Ret(r, kOk);
}
HLE(AuthWaitOrPoll) { // (req_id, int* result)
	if (a[1] == 0) {
		return Ret(r, kAuthErrInvalidArgument);
	}
	AuthRequest* q = FindAuth(Int(a[0]));
	if (q == nullptr) {
		return Ret(r, kAuthErrRequestNotFound);
	}
	if (!q->async || q->state == AuthState::Ready) {
		return Ret(r, kAuthErrInvalidId);
	}
	Write32(a[1], q->result);
	return Ret(r, kOk);
}
uint32_t CompleteAuth(int id) {
	AuthRequest* q = FindAuth(id);
	if (q == nullptr) {
		return kAuthErrRequestNotFound;
	}
	if (q->state == AuthState::Complete) {
		q->result = kAuthErrInvalidArgument;
		return kAuthErrInvalidArgument;
	}
	if (q->state == AuthState::Aborted) {
		q->result = kAuthErrAborted;
		return kAuthErrAborted;
	}
	q->state  = AuthState::Complete;
	q->result = kNpErrSignedOut; // a code or token needs PSN
	return q->async ? kOk : q->result;
}
// (req_id, param {size, user_id, client_id*, scope*}, auth_code[136], int* issuer_id)
HLE(AuthGetAuthorizationCodeV3) {
	if (Int(a[0]) <= 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kAuthErrInvalidArgument);
	}
	if (Read64(a[1]) < 32) {
		return Ret(r, kAuthErrInvalidSize);
	}
	if (Read64(a[1] + 16) == 0 || Read64(a[1] + 24) == 0) {
		return Ret(r, kAuthErrInvalidArgument);
	}
	ZeroGuest(a[2], 136);
	if (a[3] != 0) {
		Write32(a[3], 0);
	}
	return Ret(r, CompleteAuth(Int(a[0])));
}
// (req_id, param {size, user_id, client_id*, client_secret*, scope*}, id_token[4104])
HLE(AuthGetIdTokenV3) {
	if (Int(a[0]) <= 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kAuthErrInvalidArgument);
	}
	if (Read64(a[1]) < 40) {
		return Ret(r, kAuthErrInvalidSize);
	}
	if (Read64(a[1] + 16) == 0 || Read64(a[1] + 24) == 0 || Read64(a[1] + 32) == 0) {
		return Ret(r, kAuthErrInvalidArgument);
	}
	ZeroGuest(a[2], 4104);
	return Ret(r, CompleteAuth(Int(a[0])));
}

// --- NpCommerce: the store dialog closes at once, cancelled ---

constexpr int      kCommerceNone             = 0;
constexpr int      kCommerceInitialized      = 1;
constexpr int      kCommerceFinished         = 3;
constexpr uint32_t kCommerceErrNotInitialized = 0x80B80003;
constexpr uint32_t kCommerceErrInitialized    = 0x80B80004;
constexpr uint32_t kCommerceErrNotFinished    = 0x80B80005;
constexpr uint32_t kCommerceErrParamInvalid   = 0x80B8000A;
constexpr uint32_t kCommerceErrArgNull        = 0x80B8000D;
constexpr int32_t  kCommerceUserCanceled      = 1;

int      g_commerce_status = kCommerceNone;
int32_t  g_commerce_result = 0;
uint64_t g_commerce_user   = 0;

HLE(CommerceInitialize) {
	if (g_commerce_status != kCommerceNone) {
		return Ret(r, kCommerceErrInitialized);
	}
	g_commerce_status = kCommerceInitialized;
	return Ret(r, kOk);
}
HLE(CommerceTerminate) {
	if (g_commerce_status == kCommerceNone) {
		return Ret(r, kCommerceErrNotInitialized);
	}
	g_commerce_status = kCommerceNone;
	g_commerce_result = 0;
	g_commerce_user   = 0;
	return Ret(r, kOk);
}
// (param): 128 bytes; size at 48, mode at 56, user_data at 88, reserved[32] at 96.
HLE(CommerceOpen) {
	if (g_commerce_status == kCommerceNone) {
		return Ret(r, kCommerceErrNotInitialized);
	}
	if (a[0] == 0) {
		return Ret(r, kCommerceErrArgNull);
	}
	uint8_t param[128] = {};
	ReadStruct(a[0], &param);
	int32_t size = 0, mode = 0;
	std::memcpy(&size, param + 48, 4);
	std::memcpy(&mode, param + 56, 4);
	g_commerce_result = 0;
	g_commerce_user   = 0;
	if (size == 128) {
		std::memcpy(&g_commerce_user, param + 88, 8);
	}
	g_commerce_status = kCommerceFinished;
	if (size != 128 || mode < 0 || mode > 5 || std::any_of(param + 96, param + 128, [](uint8_t b) { return b != 0; })) {
		g_commerce_result = static_cast<int32_t>(kCommerceErrParamInvalid);
		return Ret(r, kCommerceErrParamInvalid);
	}
	g_commerce_result = kCommerceUserCanceled;
	return Ret(r, kOk);
}
HLE(CommerceGetResult) { // (result*): {int32 result, bool authorized, void* user_data, reserved[32]}
	if (g_commerce_status == kCommerceNone) {
		return Ret(r, kCommerceErrNotInitialized);
	}
	if (a[0] == 0) {
		return Ret(r, kCommerceErrArgNull);
	}
	if (g_commerce_status != kCommerceFinished) {
		return Ret(r, kCommerceErrNotFinished);
	}
	ZeroGuest(a[0], 48);
	Write32(a[0], static_cast<uint32_t>(g_commerce_result));
	Write64(a[0] + 8, g_commerce_user);
	return Ret(r, static_cast<uint32_t>(g_commerce_result));
}
HLE(CommerceUpdateStatus) {
	return Ret(r, g_commerce_status);
}

// --- NpEntitlementAccess: the full game, KytyPS5's add-on licenses, no server entitlements ---

constexpr uint32_t kEntErrNotInitialized = 0x817D0001;
constexpr uint32_t kEntErrParameter      = 0x817D0002;
constexpr uint32_t kEntErrNoEntitlement  = 0x817D0007;
constexpr uint32_t kEntErrRequestMissing = 0x817D0015;
constexpr uint32_t kEntSkuFull           = 3;
constexpr int32_t  kEntInvalidOffset     = -1;
constexpr int32_t  kEntListMax           = 100;

enum class EntKind { UnifiedInfo, UnifiedList, ServiceList, ConsumeUnified };
struct EntRequest {
	EntKind  kind;
	uint32_t result;
};
bool                          g_ent_initialized      = false;
int64_t                       g_ent_next_request     = 1;
uint64_t                      g_ent_next_transaction = 1;
std::map<int64_t, EntRequest> g_ent_requests;

// {label[17], padding[3], package_type, download_status}: licenses (PSAL), installed.
struct AddcontInfo {
	char     label[20];
	uint32_t package_type;
	uint32_t download_status;
};
static_assert(sizeof(AddcontInfo) == 28);
constexpr AddcontInfo kAddons[] = {
    {"85y-je", 3, 4},
    {"5d5c48", 3, 4},
    {"_mtqu6", 3, 4},
};

uint32_t CreateEnt(EntKind kind, uint32_t result, uint64_t id_out) {
	if (!g_ent_initialized) {
		return kEntErrNotInitialized;
	}
	if (id_out == 0) {
		return kEntErrParameter;
	}
	const int64_t id = g_ent_next_request++;
	g_ent_requests[id] = {kind, result};
	Write64(id_out, static_cast<uint64_t>(id));
	return kOk;
}
uint32_t PollEnt(int64_t id, EntKind kind, uint64_t result_out) {
	if (!g_ent_initialized) {
		return kEntErrNotInitialized;
	}
	if (result_out == 0) {
		return kEntErrParameter;
	}
	const auto it = g_ent_requests.find(id);
	if (it == g_ent_requests.end()) {
		return kEntErrRequestMissing;
	}
	if (it->second.kind != kind) {
		return kEntErrParameter;
	}
	Write32(result_out, it->second.result);
	return kOk;
}
HLE(EntInitialize) { // (init_param*, boot_param*)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kEntErrParameter);
	}
	ZeroGuest(a[1], 32);
	g_ent_initialized = true;
	return Ret(r, kOk);
}
HLE(EntGetSkuFlag) {
	if (a[0] == 0) {
		return Ret(r, kEntErrParameter);
	}
	Write32(a[0], kEntSkuFull);
	return Ret(r, kOk);
}
HLE(EntGetGameTrialsFlag) {
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[0] == 0) {
		return Ret(r, kEntErrParameter);
	}
	Write32(a[0], 0);
	return Ret(r, kOk);
}
HLE(EntGenerateTransactionId) { // (id[72])
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[0] == 0) {
		return Ret(r, kEntErrParameter);
	}
	char id[72] = {};
	std::snprintf(id, 65, "6b797479%024llx", static_cast<unsigned long long>(g_ent_next_transaction++));
	WriteBytes(a[0], id, sizeof(id));
	return Ret(r, kOk);
}
// (user_id, service_label, list, list_num, param {size, type, offset, limit, sort, direction,
// package_type}, int64* request_id)
uint32_t RequestEntList(EntKind kind, const uint64_t* a) {
	if (!g_ent_initialized) {
		return kEntErrNotInitialized;
	}
	if (a[4] == 0 || a[5] == 0 || (a[2] == 0 && static_cast<uint32_t>(a[3]) != 0)) {
		return kEntErrParameter;
	}
	uint8_t p[32] = {};
	ReadStruct(a[4], &p);
	uint64_t size = 0;
	uint32_t type = 0, sort = 0, direction = 0, package_type = 0;
	int32_t  offset = 0, limit = 0;
	std::memcpy(&size, p, 8);
	std::memcpy(&type, p + 8, 4);
	std::memcpy(&offset, p + 12, 4);
	std::memcpy(&limit, p + 16, 4);
	std::memcpy(&sort, p + 20, 4);
	std::memcpy(&direction, p + 24, 4);
	std::memcpy(&package_type, p + 28, 4);
	if (size != 32 || offset < 0 || limit < 1 || limit > kEntListMax || sort > 1 || direction > 2) {
		return kEntErrParameter;
	}
	const bool unified = kind == EntKind::UnifiedList;
	if (type != (unified ? 2u : 1u) ||
	    (unified ? (package_type != 0 && (package_type < 4 || package_type > 6)) : package_type != 0)) {
		return kEntErrParameter;
	}
	return CreateEnt(kind, kOk, a[5]);
}
HLE(EntRequestUnifiedList) {
	return Ret(r, RequestEntList(EntKind::UnifiedList, a));
}
HLE(EntRequestServiceList) {
	return Ret(r, RequestEntList(EntKind::ServiceList, a));
}
HLE(EntRequestUnifiedInfo) { // (user_id, service_label, label*, int64* request_id)
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[2] == 0) {
		return Ret(r, kEntErrParameter);
	}
	return Ret(r, CreateEnt(EntKind::UnifiedInfo, kEntErrNoEntitlement, a[3]));
}
// (user_id, service_label, label*, transaction_id*, use_count, int64* request_id)
HLE(EntRequestConsumeUnified) {
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[2] == 0 || a[3] == 0 || Int(a[4]) <= 0) {
		return Ret(r, kEntErrParameter);
	}
	return Ret(r, CreateEnt(EntKind::ConsumeUnified, kEntErrNoEntitlement, a[5]));
}
// (request_id, int32* result, list, list_num, uint32* hit_num, int32* next_offset,
// int32* previous_offset): nothing found.
uint32_t PollEntList(EntKind kind, const uint64_t* a) {
	const uint64_t previous = StackArg(6);
	if (!g_ent_initialized) {
		return kEntErrNotInitialized;
	}
	if (a[1] == 0 || a[4] == 0 || a[5] == 0 || previous == 0 || (a[2] == 0 && static_cast<uint32_t>(a[3]) != 0)) {
		return kEntErrParameter;
	}
	if (const uint32_t err = PollEnt(static_cast<int64_t>(a[0]), kind, a[1]); err != kOk) {
		return err;
	}
	Write32(a[4], 0);
	Write32(a[5], static_cast<uint32_t>(kEntInvalidOffset));
	Write32(previous, static_cast<uint32_t>(kEntInvalidOffset));
	return kOk;
}
HLE(EntPollUnifiedList) {
	return Ret(r, PollEntList(EntKind::UnifiedList, a));
}
HLE(EntPollServiceList) {
	return Ret(r, PollEntList(EntKind::ServiceList, a));
}
HLE(EntPollUnifiedInfo) { // (request_id, int32* result, info*): no info for NO_ENTITLEMENT
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[2] == 0) {
		return Ret(r, kEntErrParameter);
	}
	return Ret(r, PollEnt(static_cast<int64_t>(a[0]), EntKind::UnifiedInfo, a[1]));
}
HLE(EntPollConsume) { // (request_id, int32* result, int32* use_limit)
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	if (a[2] == 0) {
		return Ret(r, kEntErrParameter);
	}
	if (const uint32_t err = PollEnt(static_cast<int64_t>(a[0]), EntKind::ConsumeUnified, a[1]); err != kOk) {
		return Ret(r, err);
	}
	if (Read32(a[1]) == 0) {
		Write32(a[2], 0);
	}
	return Ret(r, kOk);
}
HLE(EntAbortRequest) {
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	return Ret(r, g_ent_requests.count(static_cast<int64_t>(a[0])) != 0 ? kOk : kEntErrRequestMissing);
}
HLE(EntDeleteRequest) {
	if (!g_ent_initialized) {
		return Ret(r, kEntErrNotInitialized);
	}
	return Ret(r, g_ent_requests.erase(static_cast<int64_t>(a[0])) != 0 ? kOk : kEntErrRequestMissing);
}
HLE(EntGetAddcontList) { // (service_label, list*, list_num, uint32* hit_num)
	if (a[3] == 0) {
		return Ret(r, kEntErrParameter);
	}
	const uint32_t hits = static_cast<uint32_t>(std::size(kAddons));
	Write32(a[3], hits);
	const uint32_t list_num = static_cast<uint32_t>(a[2]);
	if (a[1] != 0 && list_num != 0) {
		ZeroGuest(a[1], uint64_t {sizeof(AddcontInfo)} * std::min<uint32_t>(list_num, 4096));
		for (uint32_t i = 0; i < std::min(list_num, hits); i++) {
			WriteStruct(a[1] + i * sizeof(AddcontInfo), kAddons[i]);
		}
	}
	return Ret(r, kOk);
}
HLE(EntGetAddcontInfo) { // (service_label, label*, info*)
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kEntErrParameter);
	}
	ZeroGuest(a[2], sizeof(AddcontInfo));
	char label[17] = {};
	kyty_cpu_read(a[1], label, sizeof(label));
	for (const AddcontInfo& addon: kAddons) {
		if (std::strncmp(label, addon.label, sizeof(label)) == 0) {
			WriteStruct(a[2], addon);
			return Ret(r, kOk);
		}
	}
	return Ret(r, kEntErrNoEntitlement);
}
HLE(EntGetEntitlementKey) { // (service_label, label*, key*)
	return Ret(r, a[1] == 0 || a[2] == 0 ? kEntErrParameter : kEntErrNoEntitlement);
}
// NpEntitlementAccessPft eDXKe9FndlE(uint32* state): KytyPS5 answers 2.
HLE(EntPftState) {
	if (a[0] == 0) {
		return Ret(r, kEntErrParameter);
	}
	Write32(a[0], 2);
	return Ret(r, kOk);
}

// --- NpGameIntent: the game wasn't started for an activity ---

constexpr uint32_t kIntentErrInvalidArgument = 0x80553804;
constexpr uint32_t kIntentErrBuffer          = 0x80553805;
constexpr uint32_t kIntentErrNotFound        = 0x80553806;
constexpr uint32_t kIntentErrValueNotFound   = 0x80553807;
constexpr uint64_t kIntentInfoSize           = 16704;
constexpr uint64_t kIntentDataSize           = 16 * 1024 + 1;

// (info*): {size, int32 user_id, char type[33], padding[7], reserved[256], data[16385 + 7]}
HLE(IntentReceive) {
	if (a[0] == 0 || Read64(a[0]) != kIntentInfoSize) {
		return Ret(r, kIntentErrInvalidArgument);
	}
	Write32(a[0] + 8, static_cast<uint32_t>(-1));
	ZeroGuest(a[0] + 12, 33);
	ZeroGuest(a[0] + 308, kIntentDataSize + 7);
	return Ret(r, kIntentErrNotFound);
}
HLE(IntentGetPropertyValueString) { // (data*, key, value_buf, buf_size)
	if (a[0] == 0 || a[1] == 0 || a[2] == 0 || a[3] == 0) {
		return Ret(r, kIntentErrInvalidArgument);
	}
	const std::string key = ReadString(a[1], 256);
	if (key.empty()) {
		return Ret(r, kIntentErrInvalidArgument);
	}
	ZeroGuest(a[2], std::min<uint64_t>(a[3], 1 << 20));
	const std::string doc = ReadString(a[0], kIntentDataSize);
	std::string       value;
	if (!JsonStringMember(doc, key, &value) || value.empty()) {
		return Ret(r, kIntentErrValueNotFound);
	}
	if (value.size() >= a[3]) {
		return Ret(r, kIntentErrBuffer);
	}
	WriteBytes(a[2], value.data(), value.size());
	return Ret(r, kOk);
}

// --- Opaque objects of the UDS: zeroed guest blocks the game holds pointers to ---

std::vector<uint64_t> g_free_handles;

uint64_t NewHandle() {
	if (!g_free_handles.empty()) {
		const uint64_t h = g_free_handles.back();
		g_free_handles.pop_back();
		ZeroGuest(h, 64);
		return h;
	}
	return AllocObject(64);
}

// --- NpTrophy2: contexts register without the trophy list (no trophies) ---

constexpr uint32_t kTrophyErrInvalidArgument  = 0x80553904;
constexpr uint32_t kTrophyErrInvalidContext   = 0x80553909;
constexpr uint32_t kTrophyErrInvalidTrophyId  = 0x8055390a;
constexpr uint32_t kTrophyErrInvalidGroupId   = 0x8055390b;
constexpr uint32_t kTrophyErrContextExists    = 0x80553910;
constexpr uint32_t kTrophyErrIconNotFound     = 0x80553911;
constexpr uint32_t kTrophyErrContextsMax      = 0x8055391b;
constexpr uint32_t kTrophyErrNotRegistered    = 0x80553920;
constexpr uint32_t kTrophyErrAlreadyRegistered = 0x80553921;

struct TrophyContext {
	int32_t  user_id;
	uint32_t service_label;
	bool     registered = false;
};
std::map<int, TrophyContext> g_trophy_contexts;
int                          g_trophy_next_context = 1;

HLE(TrophyCreateHandle) {
	if (a[0] == 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	Write32(a[0], 1);
	return Ret(r, kOk);
}
HLE(TrophyCreateContext) { // (int* context, user_id, service_label, options)
	if (a[0] == 0 || a[3] != 0 || Int(a[1]) < 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	for (const auto& [id, c]: g_trophy_contexts) {
		if (c.user_id == Int(a[1]) && c.service_label == static_cast<uint32_t>(a[2])) {
			return Ret(r, kTrophyErrContextExists);
		}
	}
	if (g_trophy_contexts.size() == 8) {
		return Ret(r, kTrophyErrContextsMax);
	}
	const int id = g_trophy_next_context++;
	g_trophy_contexts[id] = {Int(a[1]), static_cast<uint32_t>(a[2])};
	Write32(a[0], static_cast<uint32_t>(id));
	return Ret(r, kOk);
}
HLE(TrophyRegisterContext) { // (context, handle, options)
	const auto it = g_trophy_contexts.find(Int(a[0]));
	if (it == g_trophy_contexts.end()) {
		return Ret(r, kTrophyErrInvalidContext);
	}
	if (a[2] != 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	if (it->second.registered) {
		return Ret(r, kTrophyErrAlreadyRegistered);
	}
	it->second.registered = true;
	return Ret(r, kOk);
}
uint32_t RegisteredTrophyContext(int context) {
	const auto it = g_trophy_contexts.find(context);
	if (it == g_trophy_contexts.end()) {
		return kTrophyErrInvalidContext;
	}
	return it->second.registered ? kOk : kTrophyErrNotRegistered;
}
HLE(TrophyGetGameInfo) { // (context, handle, details[152], data[24]): no trophies
	if (a[2] == 0 && a[3] == 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	if (const uint32_t err = RegisteredTrophyContext(Int(a[0])); err != kOk) {
		return Ret(r, err);
	}
	ZeroGuest(a[2], 152);
	ZeroGuest(a[3], 24);
	return Ret(r, kOk);
}
HLE(TrophyGetGroupInfo) { // (context, handle, group_id, details, data)
	if (a[3] == 0 && a[4] == 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	const uint32_t err = RegisteredTrophyContext(Int(a[0]));
	return Ret(r, err != kOk ? err : kTrophyErrInvalidGroupId);
}
HLE(TrophyGetTrophyInfo) { // (context, handle, trophy_id, details, data)
	if (a[3] == 0 && a[4] == 0) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	const uint32_t err = RegisteredTrophyContext(Int(a[0]));
	return Ret(r, err != kOk ? err : kTrophyErrInvalidTrophyId);
}
// (context, handle, offset, limit, details_array, data_array, uint32* count)
HLE(TrophyGetInfoArray) {
	const uint64_t count = StackArg(6);
	if (count == 0 || (a[4] == 0 && a[5] == 0)) {
		return Ret(r, kTrophyErrInvalidArgument);
	}
	if (const uint32_t err = RegisteredTrophyContext(Int(a[0])); err != kOk) {
		return Ret(r, err);
	}
	Write32(count, 0);
	return Ret(r, kOk);
}
HLE(TrophyGetGameIcon) { // (context, handle, buffer, size_t* size)
	if (a[3] != 0) {
		Write64(a[3], 0);
	}
	return Ret(r, kTrophyErrIconNotFound);
}
HLE(TrophyGetItemIcon) { // (context, handle, id, buffer, size_t* size)
	if (a[4] != 0) {
		Write64(a[4], 0);
	}
	return Ret(r, kTrophyErrIconNotFound);
}
HLE(TrophyDestroyContext) {
	return Ret(r, g_trophy_contexts.erase(Int(a[0])) != 0 ? kOk : kTrophyErrInvalidContext);
}

// --- NpUniversalDataSystem: events with their integer properties, checked when posted ---

constexpr uint32_t kUdsErrInvalidArgument   = 0x80553102;
constexpr uint32_t kUdsErrInvalidContext    = 0x80553104;
constexpr uint32_t kUdsErrContextsMax       = 0x80553105;
constexpr uint32_t kUdsErrInvalidUser       = 0x8055310a;
constexpr uint32_t kUdsErrNotRegistered     = 0x80553120;
constexpr uint32_t kUdsErrAlreadyRegistered = 0x80553121;

// A property object keeps its integer properties, as KytyPS5's (trophy rules only look at those).
struct UdsInteger {
	enum Kind { Int32, UInt32, Int64, UInt64 } kind;
	uint64_t bits;
};
struct UdsObject {
	std::map<std::string, UdsInteger> integers;
	uint64_t                          owner = 0; // the event whose properties these are
};
struct UdsEvent {
	std::string name;
	uint64_t    properties = 0;
};
struct UdsContext {
	bool registered = false;
};
std::unordered_map<uint64_t, UdsObject> g_uds_objects;
std::unordered_map<uint64_t, UdsEvent>  g_uds_events;
std::unordered_map<uint64_t, bool>      g_uds_arrays;
std::map<int, UdsContext>               g_uds_contexts;
int                                     g_uds_next_context = 1;
uint64_t                                g_uds_posted       = 0;

uint64_t NewUdsObject(const UdsObject& from = {}) {
	const uint64_t h = NewHandle();
	if (h != 0) {
		g_uds_objects[h] = {from.integers, 0};
	}
	return h;
}
void FreeUdsHandle(uint64_t h) {
	if (h != 0 && (g_uds_objects.erase(h) != 0 || g_uds_arrays.erase(h) != 0 || g_uds_events.erase(h) != 0)) {
		g_free_handles.push_back(h);
	}
}

HLE(UdsInitialize) { // (param {size, pool_size})
	return Ret(r, a[0] == 0 ? kUdsErrInvalidArgument : kOk);
}
HLE(UdsCreateContext) { // (int* context, user_id, service_label, options)
	if (a[0] == 0 || a[3] != 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	if (Int(a[1]) < 0) {
		return Ret(r, kUdsErrInvalidUser);
	}
	if (g_uds_contexts.size() == 8) {
		return Ret(r, kUdsErrContextsMax);
	}
	const int id = g_uds_next_context++;
	g_uds_contexts[id] = {};
	Write32(a[0], static_cast<uint32_t>(id));
	return Ret(r, kOk);
}
HLE(UdsRegisterContext) { // (context, handle, options)
	const auto it = g_uds_contexts.find(Int(a[0]));
	if (it == g_uds_contexts.end()) {
		return Ret(r, kUdsErrInvalidContext);
	}
	if (a[2] != 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	if (it->second.registered) {
		return Ret(r, kUdsErrAlreadyRegistered);
	}
	it->second.registered = true;
	return Ret(r, kOk);
}
HLE(UdsDestroyContext) {
	return Ret(r, g_uds_contexts.erase(Int(a[0])) != 0 ? kOk : kUdsErrInvalidContext);
}
HLE(UdsCreateHandle) {
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	Write32(a[0], 1);
	return Ret(r, kOk);
}
// (name, const object* properties, event** new_event, object** properties_out)
HLE(UdsCreateEvent) {
	if (a[0] == 0 || a[2] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	const auto     from  = g_uds_objects.find(a[1]);
	const uint64_t event = NewHandle();
	const uint64_t props = NewUdsObject(from != g_uds_objects.end() ? from->second : UdsObject {});
	if (event == 0 || props == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	g_uds_objects[props].owner = event;
	g_uds_events[event]        = {ReadString(a[0], 256), props};
	Write64(a[2], event);
	if (a[3] != 0) {
		Write64(a[3], props);
	}
	return Ret(r, kOk);
}
HLE(UdsDestroyEvent) {
	if (const auto it = g_uds_events.find(a[0]); it != g_uds_events.end()) {
		FreeUdsHandle(it->second.properties);
		FreeUdsHandle(a[0]);
	}
	return Ret(r, kOk);
}
const int32_t* Int32Property(const UdsObject& o, const char* key) {
	const auto it = o.integers.find(key);
	return it != o.integers.end() && it->second.kind == UdsInteger::Int32
	           ? reinterpret_cast<const int32_t*>(&it->second.bits)
	           : nullptr;
}
// (context, handle, event, options). Trophy events need their ids; there are no trophies to
// unlock here, so the rest just counts.
HLE(UdsPostEvent) {
	if (a[2] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	const auto context = g_uds_contexts.find(Int(a[0]));
	if (context == g_uds_contexts.end()) {
		return Ret(r, kUdsErrInvalidContext);
	}
	if (!context->second.registered) {
		return Ret(r, kUdsErrNotRegistered);
	}
	const auto event = g_uds_events.find(a[2]);
	if (event == g_uds_events.end()) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	const UdsObject& props = g_uds_objects[event->second.properties];
	if (event->second.name == "_UnlockTrophy") {
		const int32_t* id = Int32Property(props, "_trophy_id");
		if (id == nullptr || *id < 0) {
			return Ret(r, kUdsErrInvalidArgument);
		}
	} else if (event->second.name == "_UpdateTrophyProgress") {
		const int32_t* id       = Int32Property(props, "_trophy_id");
		const int32_t* progress = Int32Property(props, "_trophy_progress");
		if (id == nullptr || *id < 0 || progress == nullptr || *progress < 0) {
			return Ret(r, kUdsErrInvalidArgument);
		}
	}
	g_uds_posted++;
	return Ret(r, kOk);
}
HLE(UdsEventEstimateSize) { // (event, size_t* size)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	Write64(a[1], 3);
	return Ret(r, kOk);
}
HLE(UdsEventToString) { // (event, buf, buf_size, size_t* string_size): "{}", as KytyPS5 writes
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	if (a[3] != 0) {
		Write64(a[3], 3);
	}
	WriteCString(a[1], a[2], "{}");
	return Ret(r, kOk);
}
HLE(UdsGetMemoryStat) { // (stat*): {pool, max in use, in use}
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	ZeroGuest(a[0], 24);
	return Ret(r, kOk);
}
HLE(UdsGetStorageStat) { // (context, stat*): seven counters
	if (a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	ZeroGuest(a[1], 56);
	return Ret(r, kOk);
}
HLE(UdsCreatePropertyObject) { // (object** new_object)
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	Write64(a[0], NewUdsObject());
	return Ret(r, kOk);
}
HLE(UdsDestroyPropertyObject) {
	if (const auto it = g_uds_objects.find(a[0]); it != g_uds_objects.end() && it->second.owner == 0) {
		FreeUdsHandle(a[0]);
	}
	return Ret(r, kOk);
}
HLE(UdsCreatePropertyArray) { // (array** new_array)
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	const uint64_t h = NewHandle();
	if (h != 0) {
		g_uds_arrays[h] = true;
	}
	Write64(a[0], h);
	return Ret(r, kOk);
}
HLE(UdsDestroyPropertyArray) {
	if (g_uds_arrays.count(a[0]) != 0) {
		FreeUdsHandle(a[0]);
	}
	return Ret(r, kOk);
}
// Object setters: (object, key, value...).
Action SetInteger(const uint64_t* a, uint64_t* r, UdsInteger::Kind kind, uint64_t bits) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	g_uds_objects[a[0]].integers[ReadString(a[1], 256)] = {kind, bits};
	return Ret(r, kOk);
}
Action SetOther(const uint64_t* a, uint64_t* r) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	g_uds_objects[a[0]].integers.erase(ReadString(a[1], 256));
	return Ret(r, kOk);
}
HLE(UdsSetInt32) {
	return SetInteger(a, r, UdsInteger::Int32, static_cast<uint32_t>(a[2]));
}
HLE(UdsSetUInt32) {
	return SetInteger(a, r, UdsInteger::UInt32, static_cast<uint32_t>(a[2]));
}
HLE(UdsSetInt64) {
	return SetInteger(a, r, UdsInteger::Int64, a[2]);
}
HLE(UdsSetUInt64) {
	return SetInteger(a, r, UdsInteger::UInt64, a[2]);
}
HLE(UdsSetString) {
	return a[2] == 0 ? Ret(r, kUdsErrInvalidArgument) : SetOther(a, r);
}
HLE(UdsSetFloatOrBool) {
	return SetOther(a, r);
}
HLE(UdsSetBinary) { // (object, key, value, size)
	return a[2] == 0 && a[3] != 0 ? Ret(r, kUdsErrInvalidArgument) : SetOther(a, r);
}
// (object, key, const object* value, object** value_ptr): the object to fill in.
HLE(UdsSetObject) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	g_uds_objects[a[0]].integers.erase(ReadString(a[1], 256));
	if (a[3] != 0) {
		Write64(a[3], a[2] != 0 ? a[2] : NewUdsObject());
	}
	return Ret(r, kOk);
}
HLE(UdsSetArray) {
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	g_uds_objects[a[0]].integers.erase(ReadString(a[1], 256));
	if (a[3] != 0) {
		uint64_t h = a[2];
		if (h == 0 && (h = NewHandle()) != 0) {
			g_uds_arrays[h] = true;
		}
		Write64(a[3], h);
	}
	return Ret(r, kOk);
}
// Array setters: (array, value...); their values aren't kept.
HLE(UdsArraySetValue) {
	return Ret(r, a[0] != 0 ? kOk : kUdsErrInvalidArgument);
}
HLE(UdsArraySetString) {
	return Ret(r, a[0] != 0 && a[1] != 0 ? kOk : kUdsErrInvalidArgument);
}
HLE(UdsArraySetBinary) { // (array, value, size)
	return Ret(r, a[0] != 0 && (a[1] != 0 || a[2] == 0) ? kOk : kUdsErrInvalidArgument);
}
HLE(UdsArraySetObject) { // (array, const object* value, object** value_ptr)
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	if (a[2] != 0) {
		Write64(a[2], a[1] != 0 ? a[1] : NewUdsObject());
	}
	return Ret(r, kOk);
}
HLE(UdsArraySetArray) {
	if (a[0] == 0) {
		return Ret(r, kUdsErrInvalidArgument);
	}
	if (a[2] != 0) {
		uint64_t h = a[1];
		if (h == 0 && (h = NewHandle()) != 0) {
			g_uds_arrays[h] = true;
		}
		Write64(a[2], h);
	}
	return Ret(r, kOk);
}

} // namespace

const HandlerTable& NpTable() {
	static const HandlerTable table = {
	    // NpWebApi2
	    {"+o9816YQhqQ", WebInitialize},
	    {"bEvXpcEk200", WebTerminate},
	    {"Xweb+naPZ8Y", WebGetMemoryPoolStats},
	    {"sk54bi6FtYM", WebCreateUserContext},
	    {"9X9+cneTGUU", Ok}, // DeleteUserContext
	    {"3EI-OSJ65Xc", WebCreateRequest},
	    {"lQOCF84lvzw", WebSendRequest},
	    {"OOY9+ObfKec", WebReadData},
	    {"zpiPsH7dbFQ", WebAbortRequest},
	    {"vvzWO-DvG1s", WebDeleteRequest},
	    {"egOOvrnF6mI", Ok}, // AddHttpRequestHeader
	    {"HwP3aM+c85c", WebGetResponseHeaderLength},
	    {"hksbskNToEA", WebGetResponseHeader},
	    {"WV1GwM32NgY", WebPushEventCreateHandle},
	    {"fIATVMo4Y1w", Ok}, // PushEventDeleteHandle
	    {"QafxeZM3WK4", Ok}, // PushEventDeletePushContext
	    {"MsaFhR+lPE4", WebPushEventCreateFilter},
	    {"fY3QqeNkF8k", WebPushEventRegisterCallback},
	    {"KJdPcOGmK58", Ok}, // PushEventDeleteFilter
	    {"hOnIlcGrO6g", Ok}, // PushEventUnregisterCallback
	    {"3Tt9zL3tkoc", Nothing}, // CheckTimeout
	    // NpAuth
	    {"6bwFkosYRQg", AuthCreateRequest},
	    {"N+mr7GjTvr8", AuthCreateAsyncRequest},
	    {"H8wG9Bk-nPc", AuthDeleteRequest},
	    {"cE7wIsqXdZ8", AuthAbortRequest},
	    {"SK-S7daqJSE", AuthWaitOrPoll},
	    {"gjSyfzSsDcE", AuthWaitOrPoll},
	    {"KI4dHLlTNl0", AuthGetAuthorizationCodeV3},
	    {"RdsFVsgSpZY", AuthGetIdTokenV3},
	    // NpCommerce
	    {"0aR2aWmQal4", CommerceInitialize},
	    {"m-I92Ab50W8", CommerceTerminate},
	    {"DfSCDRA3EjY", CommerceOpen},
	    {"r42bWcQbtZY", CommerceGetResult},
	    {"LR5cwFMMCVE", CommerceUpdateStatus},
	    // NpEntitlementAccess
	    {"jO8DM8oyego", EntInitialize},
	    {"lPDO62PpJIA", EntGetSkuFlag},
	    {"TFyU+KFBv54", EntGetAddcontList},
	    {"xddD23+8TfQ", EntGetAddcontInfo},
	    {"5LiMEPuW0DQ", EntGetEntitlementKey},
	    {"y7JD1gfwyfA", EntGetGameTrialsFlag},
	    {"IQtb-TaIjSM", EntGenerateTransactionId},
	    {"uCZf2L27th8", EntRequestUnifiedList},
	    {"brbRxzr7qyI", EntRequestServiceList},
	    {"jautSRs4OdQ", EntRequestUnifiedInfo},
	    {"eOxGbG3sPb0", EntRequestConsumeUnified},
	    {"nAEqawEZG5s", EntPollUnifiedList},
	    {"aFv8qms6XTM", EntPollServiceList},
	    {"M4XlLFnzQaQ", EntPollUnifiedInfo},
	    {"69u+XqsoNd0", EntPollConsume},
	    {"HFcQl9TMcFQ", EntAbortRequest},
	    {"Z0eQj8m7XA8", EntDeleteRequest},
	    {"eDXKe9FndlE", EntPftState},
	    // NpGameIntent
	    {"m87BHxt-H60", Ok}, // Initialize
	    {"0HBYxYAjmf0", Ok}, // Terminate
	    {"jEIXUAr9XE8", IntentReceive},
	    {"rPl0INNc-M8", IntentGetPropertyValueString},
	    // NpTrophy2
	    {"Bagshr7OQ6Q", TrophyCreateContext},
	    {"Gz1rmUZpROM", TrophyCreateHandle},
	    {"bIDov3wBu5Q", TrophyRegisterContext},
	    {"4IzqhhUQ3nk", TrophyGetGameInfo},
	    {"DoZWauG8mu0", TrophyGetGroupInfo},
	    {"+PDSI6WgPRc", TrophyGetInfoArray},
	    {"EwNylPdWUTM", TrophyGetTrophyInfo},
	    {"y3zHpdZO6ME", TrophyGetInfoArray},
	    {"2QgUy+xJqS0", TrophyGetGameIcon},
	    {"6IjXJUy6ZnA", TrophyGetItemIcon},
	    {"-9LLVU0uvs8", TrophyGetItemIcon},
	    {"sUXGfNMalIo", Ok}, // RegisterUnlockCallback
	    {"fYapWA9xVmA", Ok}, // AbortHandle
	    {"d8P11CI40KE", Ok}, // DestroyHandle
	    {"sysY2FHYff4", TrophyDestroyContext},
	    // NpUniversalDataSystem
	    {"sjaobBgqeB4", UdsInitialize},
	    {"5zBnau1uIEo", UdsCreateContext},
	    {"hT0IAEvN+M0", UdsCreateHandle},
	    {"p+GcLqwpL9M", UdsCreateEvent},
	    {"CzkKf7ahIyU", UdsPostEvent},
	    {"AUIHb7jUX3I", Ok}, // DestroyHandle
	    {"jZCqWFgMehE", Ok}, // AbortHandle
	    {"wB7IWzGp2v0", UdsDestroyContext},
	    {"su7jW3VDDb4", UdsGetMemoryStat},
	    {"+s14jq-KGYw", UdsEventEstimateSize},
	    {"vj6CQGWtEBg", UdsEventToString},
	    {"wG+84pnNIuo", UdsDestroyEvent},
	    {"tpFJ8LIKvPw", UdsRegisterContext},
	    {"s6W4Zl4Slgk", UdsCreatePropertyObject},
	    {"kKUH0Viib3c", UdsDestroyPropertyObject},
	    {"MfDb+4Nln64", UdsSetString},
	    {"YE4dbtbz6OE", UdsSetInt32},
	    {"AzD4irAcKE4", UdsSetUInt32},
	    {"56QLTqx911s", UdsSetInt64},
	    {"xvsP5Yz6FmY", UdsSetUInt64},
	    {"lbPlT4+QVcE", UdsSetFloatOrBool}, // SetFloat32
	    {"4Fu8tHW+u-k", UdsSetFloatOrBool}, // SetFloat64
	    {"Fidd8vWgyVE", UdsSetFloatOrBool}, // SetBool
	    {"wAcxBDLHj1M", UdsSetBinary},
	    {"74ASEqxSnkM", UdsSetObject},
	    {"Wxbg5x3pTXA", UdsSetArray},
	    {"Hm7qubT3b70", UdsCreatePropertyArray},
	    {"W-0xwY0ZMjw", UdsDestroyPropertyArray},
	    {"4llLk7YJRTE", UdsArraySetString},
	    {"BypQuF113-k", UdsArraySetValue}, // Int32
	    {"yMi0xAOpmXM", UdsArraySetValue}, // UInt32
	    {"viVXAwmmYrY", UdsArraySetValue}, // Int64
	    {"Qo9qR7v5zO4", UdsArraySetValue}, // UInt64
	    {"JmgwKm96Lq4", UdsArraySetValue}, // Float32
	    {"sbSYZLR5AiE", UdsArraySetValue}, // Float64
	    {"0+l4QSWCM4E", UdsArraySetValue}, // Bool
	    {"IEdUCV9j2Cw", UdsArraySetBinary},
	    {"XY14n3jNIpE", UdsArraySetObject},
	    {"rdi9BAfDLq8", UdsArraySetArray},
	    {"KmN62tT4U8A", UdsGetStorageStat},
	    {"47UAEuQl+iI", Ok}, // Terminate
	};
	return table;
}

void ResetNp() {
	g_web_contexts.clear();
	g_web_requests.clear();
	g_web_next_context  = 0;
	g_web_next_push     = 0;
	g_web_next_user     = 1000;
	g_web_next_request  = 1000;
	g_web_next_filter   = 1;
	g_web_next_callback = 1;
	g_auth_requests.clear();
	g_auth_active     = 0;
	g_commerce_status = kCommerceNone;
	g_commerce_result = 0;
	g_commerce_user   = 0;
	g_ent_initialized      = false;
	g_ent_next_request     = 1;
	g_ent_next_transaction = 1;
	g_ent_requests.clear();
	g_free_handles.clear();
	g_trophy_contexts.clear();
	g_trophy_next_context = 1;
	g_uds_objects.clear();
	g_uds_events.clear();
	g_uds_arrays.clear();
	g_uds_contexts.clear();
	g_uds_next_context = 1;
	g_uds_posted       = 0;
}

} // namespace WebHle
