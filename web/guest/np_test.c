// PSN library test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks what
// they do with nobody signed in to PSN: NpWebApi2 contexts and requests (sending fails with
// NOT_SIGNED_IN), NpAuth requests (finishing with SIGNED_OUT, also asynchronously), the NpCommerce
// dialog (cancelled), NpEntitlementAccess (the full game, add-on licenses, server requests with
// nothing found), NpGameIntent (no intent; reading a property from intent data), NpTrophy2
// contexts without a trophy list, and Universal Data System events (trophy events need their ids).
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs np_test.elf). Every check prints
// a line only when it fails; the program ends with "N checks, F failed" and "done".


#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
	void* (*resolve)(const char* nid);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

void* memset(void* d, int c, unsigned long n) {
	u8* p = (u8*)d;
	while (n--) *p++ = (u8)c;
	return d;
}
void* memcpy(void* d, const void* s, unsigned long n) {
	u8*       p = (u8*)d;
	const u8* q = (const u8*)s;
	while (n--) *p++ = *q++;
	return d;
}

// --- Output ---

// --- Output ---

static char g_out[4096];
static int  g_len;
static void Put(const char* s) {
	while (*s && g_len < (int)sizeof(g_out) - 1) g_out[g_len++] = *s++;
	g_out[g_len] = 0;
}
static void PutHex(u64 v) {
	char b[17];
	for (int i = 15; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
	b[16] = 0;
	Put(b);
}
static void PutDec(u64 v) {
	char b[21];
	int  i = 20;
	b[i]   = 0;
	do {
		b[--i] = (char)('0' + v % 10);
		v /= 10;
	} while (v);
	Put(b + i);
}
static void Flush(void) {
	IMPORTS->print(g_out);
	g_len    = 0;
	g_out[0] = 0;
}

static int g_checks, g_failed;
static void Check(int ok, const char* name, u64 got) {
	g_checks++;
	if (!ok) {
		g_failed++;
		Put("FAIL ");
		Put(name);
		Put(": got 0x");
		PutHex(got);
		Put("\n");
		Flush();
	}
}
#define EXPECT(name, cond)          Check((cond) != 0, name, 0)
#define EXPECT_EQ(name, got, want)  do { u64 g_ = (u64)(got); Check(g_ == (u64)(want), name, g_); } while (0)
#define EXPECT_INT(name, got, want) do { int g_ = (int)(got); Check(g_ == (int)(want), name, (u32)g_); } while (0)

// --- Calling functions by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C0(nid)                         K(nid)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(nid, a)                      K(nid)((u64)(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(nid, a, b)                   K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0, 0, 0)
#define C3(nid, a, b, c)                K(nid)((u64)(a), (u64)(b), (u64)(c), 0, 0, 0, 0, 0)
#define C4(nid, a, b, c, d)             K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), 0, 0, 0, 0)
#define C5(nid, a, b, c, d, e)          K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), 0, 0, 0)
#define C6(nid, a, b, c, d, e, f)       K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), 0, 0)
#define C7(nid, a, b, c, d, e, f, g)    K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), 0)
#define C8(nid, a, b, c, d, e, f, g, h) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), (u64)(h))

static u64 StrLen(const char* s) {
	u64 n = 0;
	while (s[n]) n++;
	return n;
}
static int StrEq(const char* a, const char* b) {
	while (*a && *a == *b) a++, b++;
	return *a == *b;
}

// --- NpWebApi2 ---

#define WEB_INITIALIZE          "+o9816YQhqQ"
#define WEB_TERMINATE           "bEvXpcEk200"
#define WEB_POOL_STATS          "Xweb+naPZ8Y"
#define WEB_CREATE_USER_CONTEXT "sk54bi6FtYM"
#define WEB_DELETE_USER_CONTEXT "9X9+cneTGUU"
#define WEB_CREATE_REQUEST      "3EI-OSJ65Xc"
#define WEB_SEND_REQUEST        "lQOCF84lvzw"
#define WEB_READ_DATA           "OOY9+ObfKec"
#define WEB_ABORT_REQUEST       "zpiPsH7dbFQ"
#define WEB_DELETE_REQUEST      "vvzWO-DvG1s"
#define WEB_ADD_HEADER          "egOOvrnF6mI"
#define WEB_HEADER_LENGTH       "HwP3aM+c85c"
#define WEB_HEADER_VALUE        "hksbskNToEA"
#define WEB_PUSH_CREATE_HANDLE  "WV1GwM32NgY"
#define WEB_PUSH_CREATE_FILTER  "MsaFhR+lPE4"
#define WEB_PUSH_REGISTER       "fY3QqeNkF8k"
#define WEB_CHECK_TIMEOUT       "3Tt9zL3tkoc"

static void TestWebApi(void) {
	u64 stats[4];
	int ctx = (int)C2(WEB_INITIALIZE, 1, 0x10000);
	EXPECT("library context", ctx > 0);
	EXPECT_INT("pool stats", C2(WEB_POOL_STATS, ctx, stats), 0);
	EXPECT_EQ("pool size", stats[0], 0x10000);
	EXPECT_EQ("pool in use", stats[2], 0);
	int ctx2 = (int)C2(WEB_INITIALIZE, 1, 1);
	C2(WEB_POOL_STATS, ctx2, stats);
	EXPECT_EQ("pool size rounded up", stats[0], 0x4000);
	EXPECT_INT("stats of context 0", C2(WEB_POOL_STATS, 0, stats), 0x80553403);
	EXPECT_INT("stats of a missing context", C2(WEB_POOL_STATS, 99, stats), 0x80553404);
	EXPECT_INT("stats without a buffer", C2(WEB_POOL_STATS, ctx, 0), 0x80553402);

	int user = (int)C2(WEB_CREATE_USER_CONTEXT, ctx, 1000);
	EXPECT("user context", user > 1000);
	i64 req = -1;
	EXPECT_INT("create request", C6(WEB_CREATE_REQUEST, user, "userProfile", "/v1/users/me/profile", "GET", 0, &req), 0);
	EXPECT("request id", req >= 1000);
	EXPECT_INT("add header", C3(WEB_ADD_HEADER, req, "Accept", "application/json"), 0);
	struct {
		int  http_status;
		int  pad;
		char* error_object;
		u64  error_object_size;
		u64  response_data_size;
	} info;
	char error[16];
	memset(&info, 0xff, sizeof(info));
	memset(error, 'x', sizeof(error));
	info.error_object      = error;
	info.error_object_size = sizeof(error);
	EXPECT_INT("send without PSN", C4(WEB_SEND_REQUEST, req, 0, 0, &info), 0x80553407);
	EXPECT_INT("http status", info.http_status, 0);
	EXPECT_EQ("response size", info.response_data_size, 0);
	EXPECT_EQ("error object emptied", error[0], 0);
	char buf[64];
	EXPECT_INT("read nothing", C3(WEB_READ_DATA, req, buf, sizeof(buf)), 0);
	EXPECT_INT("read without a buffer", C3(WEB_READ_DATA, req, 0, 16), 0x80553402);
	EXPECT_INT("read a missing request", C3(WEB_READ_DATA, 12345, buf, 16), 0x80553406);
	u64 len = 0;
	EXPECT_INT("header length", C3(WEB_HEADER_LENGTH, req, "Content-Type", &len), 0);
	EXPECT_EQ("content type length", len, StrLen("application/json; charset=utf-8") + 1);
	C3(WEB_HEADER_LENGTH, req, "X-Other", &len);
	EXPECT_EQ("other header length", len, 0);
	EXPECT_INT("header value", C4(WEB_HEADER_VALUE, req, "content-type", buf, sizeof(buf)), 0);
	EXPECT("content type", StrEq(buf, "application/json; charset=utf-8"));
	C4(WEB_HEADER_VALUE, req, "Content-Type", buf, 8);
	EXPECT("cut to the buffer", StrEq(buf, "applica"));
	EXPECT_INT("abort", C1(WEB_ABORT_REQUEST, req), 0);
	EXPECT_INT("delete", C1(WEB_DELETE_REQUEST, req), 0);
	EXPECT_INT("abort a deleted request", C1(WEB_ABORT_REQUEST, req), 0x80553406);
	EXPECT_INT("send a deleted request", C4(WEB_SEND_REQUEST, req, 0, 0, 0), 0x80553406);
	EXPECT("push handle", (int)C1(WEB_PUSH_CREATE_HANDLE, ctx) > 0);
	EXPECT("push filter", (int)C6(WEB_PUSH_CREATE_FILTER, ctx, 1, "np", 0, 0, 0) > 0);
	EXPECT("push callback", (int)C4(WEB_PUSH_REGISTER, user, 1, 0, 0) > 0);
	C0(WEB_CHECK_TIMEOUT);
	EXPECT_INT("delete user context", C1(WEB_DELETE_USER_CONTEXT, user), 0);
	EXPECT_INT("terminate", C1(WEB_TERMINATE, ctx), 0);
	EXPECT_INT("terminate again", C1(WEB_TERMINATE, ctx), 0x80553404);
	EXPECT_INT("terminate context 0", C1(WEB_TERMINATE, 0), 0x80553403);
	C1(WEB_TERMINATE, ctx2);
}

// --- NpAuth ---

#define AUTH_CREATE       "6bwFkosYRQg"
#define AUTH_CREATE_ASYNC "N+mr7GjTvr8"
#define AUTH_DELETE       "H8wG9Bk-nPc"
#define AUTH_ABORT        "cE7wIsqXdZ8"
#define AUTH_WAIT         "SK-S7daqJSE"
#define AUTH_POLL         "gjSyfzSsDcE"
#define AUTH_CODE_V3      "KI4dHLlTNl0"
#define AUTH_ID_TOKEN_V3  "RdsFVsgSpZY"

static void TestAuth(void) {
	struct {
		u64         size;
		int         user_id;
		int         pad;
		const void* client_id;
		const char* scope;
	} code_param = {32, 1000, 0, "client", "psn:s2s"};
	struct {
		u64         size;
		int         user_id;
		int         pad;
		const void* client_id;
		const void* secret;
		const char* scope;
	} token_param = {40, 1000, 0, "client", "secret", "openid"};
	static u8 code[136], token[4104];
	int       issuer = -1, result = 0;

	int req = (int)C0(AUTH_CREATE);
	EXPECT_INT("request id", req, 0x10000001);
	memset(code, 0xff, sizeof(code));
	EXPECT_INT("authorization code signed out", C4(AUTH_CODE_V3, req, &code_param, code, &issuer), 0x80550006);
	EXPECT_EQ("code emptied", code[135], 0);
	EXPECT_INT("issuer", issuer, 0);
	EXPECT_INT("again", C4(AUTH_CODE_V3, req, &code_param, code, &issuer), 0x80550301);
	EXPECT_INT("wait on a sync request", C2(AUTH_WAIT, req, &result), 0x80550307);

	int areq = (int)C1(AUTH_CREATE_ASYNC, 0);
	EXPECT_INT("async request id", areq, 0x10000002);
	EXPECT_INT("poll before starting", C2(AUTH_POLL, areq, &result), 0x80550307);
	EXPECT_INT("async start", C4(AUTH_CODE_V3, areq, &code_param, code, 0), 0);
	EXPECT_INT("poll", C2(AUTH_POLL, areq, &result), 0);
	EXPECT_INT("async result", result, 0x80550006);
	EXPECT_INT("poll without result", C2(AUTH_POLL, areq, 0), 0x80550301);

	int treq = (int)C0(AUTH_CREATE);
	code_param.size = 8;
	EXPECT_INT("small parameter", C4(AUTH_CODE_V3, treq, &code_param, code, 0), 0x80550302);
	EXPECT_INT("id token signed out", C3(AUTH_ID_TOKEN_V3, treq, &token_param, token), 0x80550006);
	int abreq = (int)C0(AUTH_CREATE);
	EXPECT_INT("abort", C1(AUTH_ABORT, abreq), 0);
	EXPECT_INT("aborted", C3(AUTH_ID_TOKEN_V3, abreq, &token_param, token), 0x80550304);

	EXPECT_INT("delete", C1(AUTH_DELETE, req), 0);
	EXPECT_INT("delete again", C1(AUTH_DELETE, req), 0x80550306);
	C1(AUTH_DELETE, areq);
	C1(AUTH_DELETE, treq);
	C1(AUTH_DELETE, abreq);
	int ids[17];
	for (int i = 0; i < 17; i++) ids[i] = (int)C0(AUTH_CREATE);
	EXPECT_INT("first free id again", ids[0], 0x10000001);
	EXPECT_INT("sixteen at most", ids[16], 0x80550305);
	for (int i = 0; i < 16; i++) EXPECT_INT("delete each", C1(AUTH_DELETE, ids[i]), 0);
}

// --- NpCommerce ---

#define COMMERCE_INITIALIZE "0aR2aWmQal4"
#define COMMERCE_TERMINATE  "m-I92Ab50W8"
#define COMMERCE_OPEN       "DfSCDRA3EjY"
#define COMMERCE_GET_RESULT "r42bWcQbtZY"
#define COMMERCE_STATUS     "LR5cwFMMCVE"

static void TestCommerce(void) {
	u8 param[128], result[48];
	EXPECT_INT("result before initialize", C1(COMMERCE_GET_RESULT, result), 0x80B80003);
	EXPECT_INT("initialize", C0(COMMERCE_INITIALIZE), 0);
	EXPECT_INT("initialize again", C0(COMMERCE_INITIALIZE), 0x80B80004);
	EXPECT_INT("status initialized", C0(COMMERCE_STATUS), 1);
	EXPECT_INT("result before open", C1(COMMERCE_GET_RESULT, result), 0x80B80005);
	memset(param, 0, sizeof(param));
	*(int*)(param + 48) = 128;
	*(int*)(param + 52) = 1000;
	*(u64*)(param + 88) = 0x1234;
	EXPECT_INT("open", C1(COMMERCE_OPEN, param), 0);
	EXPECT_INT("status finished", C0(COMMERCE_STATUS), 3);
	memset(result, 0xff, sizeof(result));
	EXPECT_INT("result is cancelled", C1(COMMERCE_GET_RESULT, result), 1);
	EXPECT_INT("result field", *(int*)result, 1);
	EXPECT_EQ("not authorized", result[4], 0);
	EXPECT_EQ("user data", *(u64*)(result + 8), 0x1234);
	*(int*)(param + 48) = 64;
	EXPECT_INT("wrong size", C1(COMMERCE_OPEN, param), 0x80B8000A);
	EXPECT_INT("its result", C1(COMMERCE_GET_RESULT, result), 0x80B8000A);
	EXPECT_INT("open without a parameter", C1(COMMERCE_OPEN, 0), 0x80B8000D);
	EXPECT_INT("terminate", C0(COMMERCE_TERMINATE), 0);
	EXPECT_INT("terminate again", C0(COMMERCE_TERMINATE), 0x80B80003);
}

// --- NpEntitlementAccess ---

#define ENT_INITIALIZE        "jO8DM8oyego"
#define ENT_SKU_FLAG          "lPDO62PpJIA"
#define ENT_ADDCONT_LIST      "TFyU+KFBv54"
#define ENT_ADDCONT_INFO      "xddD23+8TfQ"
#define ENT_KEY               "5LiMEPuW0DQ"
#define ENT_TRIALS_FLAG       "y7JD1gfwyfA"
#define ENT_TRANSACTION_ID    "IQtb-TaIjSM"
#define ENT_REQUEST_UNIFIED_L "uCZf2L27th8"
#define ENT_REQUEST_SERVICE_L "brbRxzr7qyI"
#define ENT_REQUEST_UNIFIED   "jautSRs4OdQ"
#define ENT_REQUEST_CONSUME   "eOxGbG3sPb0"
#define ENT_POLL_UNIFIED_L    "nAEqawEZG5s"
#define ENT_POLL_SERVICE_L    "aFv8qms6XTM"
#define ENT_POLL_UNIFIED      "M4XlLFnzQaQ"
#define ENT_POLL_CONSUME      "69u+XqsoNd0"
#define ENT_ABORT             "HFcQl9TMcFQ"
#define ENT_DELETE            "Z0eQj8m7XA8"
#define ENT_PFT_STATE         "eDXKe9FndlE"

typedef struct {
	char label[20];
	u32  package_type;
	u32  download_status;
} AddcontInfo;

static void TestEntitlements(void) {
	u8  init[32], boot[32];
	u32 flag = 99;
	EXPECT_INT("trials flag before initialize", C1(ENT_TRIALS_FLAG, &flag), 0x817D0001);
	memset(init, 0, sizeof(init));
	memset(boot, 0xff, sizeof(boot));
	EXPECT_INT("initialize", C2(ENT_INITIALIZE, init, boot), 0);
	EXPECT_EQ("boot param emptied", boot[31], 0);
	EXPECT_INT("sku flag", C1(ENT_SKU_FLAG, &flag), 0);
	EXPECT_INT("full game", flag, 3);
	EXPECT_INT("trials flag", C1(ENT_TRIALS_FLAG, &flag), 0);
	EXPECT_INT("not a trial", flag, 0);
	char id[72];
	EXPECT_INT("transaction id", C1(ENT_TRANSACTION_ID, id), 0);
	EXPECT("first transaction", StrEq(id, "6b797479000000000000000000000001"));

	AddcontInfo list[4];
	u32         hits = 0;
	memset(list, 0xff, sizeof(list));
	EXPECT_INT("add-on list", C4(ENT_ADDCONT_LIST, 0, list, 4, &hits), 0);
	EXPECT_INT("add-ons", hits, 3);
	EXPECT("first add-on", StrEq(list[0].label, "85y-je"));
	EXPECT_INT("license only", list[0].package_type, 3);
	EXPECT_INT("installed", list[0].download_status, 4);
	EXPECT_EQ("rest emptied", list[3].package_type, 0);
	AddcontInfo one;
	char        label[20] = "5d5c48";
	EXPECT_INT("add-on info", C3(ENT_ADDCONT_INFO, 0, label, &one), 0);
	EXPECT("its label", StrEq(one.label, "5d5c48"));
	char other[20] = "nope";
	EXPECT_INT("unknown add-on", C3(ENT_ADDCONT_INFO, 0, other, &one), 0x817D0007);
	u8 key[16];
	EXPECT_INT("entitlement key", C3(ENT_KEY, 0, label, key), 0x817D0007);

	struct {
		u64 size;
		u32 type;
		int offset, limit;
		u32 sort, direction, package_type;
	} p = {32, 2, 0, 10, 0, 0, 0};
	i64 req = 0, req2 = 0, req3 = 0;
	EXPECT_INT("request unified list", C6(ENT_REQUEST_UNIFIED_L, 1000, 0, 0, 0, &p, &req), 0);
	int result = -1, next = 0, prev = 0;
	u32 found = 99;
	EXPECT_INT("poll unified list", C7(ENT_POLL_UNIFIED_L, req, &result, 0, 0, &found, &next, &prev), 0);
	EXPECT_INT("list result", result, 0);
	EXPECT_INT("nothing found", found, 0);
	EXPECT_INT("no next page", next, -1);
	EXPECT_INT("no previous page", prev, -1);
	EXPECT_INT("poll as another kind", C3(ENT_POLL_UNIFIED, req, &result, &one), 0x817D0002);
	p.limit = 0;
	EXPECT_INT("limit 0", C6(ENT_REQUEST_UNIFIED_L, 1000, 0, 0, 0, &p, &req2), 0x817D0002);
	p.limit = 5;
	p.type  = 1;
	EXPECT_INT("service list", C6(ENT_REQUEST_SERVICE_L, 1000, 0, 0, 0, &p, &req2), 0);
	EXPECT_INT("poll service list", C7(ENT_POLL_SERVICE_L, req2, &result, 0, 0, &found, &next, &prev), 0);
	EXPECT_INT("request unified", C4(ENT_REQUEST_UNIFIED, 1000, 0, label, &req3), 0);
	EXPECT_INT("poll unified", C3(ENT_POLL_UNIFIED, req3, &result, &one), 0);
	EXPECT_INT("no entitlement", result, 0x817D0007);
	i64 creq = 0;
	int limit = 7;
	EXPECT_INT("consume", C6(ENT_REQUEST_CONSUME, 1000, 0, label, id, 1, &creq), 0);
	EXPECT_INT("poll consume", C3(ENT_POLL_CONSUME, creq, &result, &limit), 0);
	EXPECT_INT("consume result", result, 0x817D0007);
	EXPECT_INT("use limit untouched", limit, 7);
	EXPECT_INT("consume nothing", C6(ENT_REQUEST_CONSUME, 1000, 0, label, id, 0, &creq), 0x817D0002);
	EXPECT_INT("abort", C1(ENT_ABORT, req), 0);
	EXPECT_INT("delete", C1(ENT_DELETE, req), 0);
	EXPECT_INT("delete again", C1(ENT_DELETE, req), 0x817D0015);
	u32 state = 0;
	EXPECT_INT("pft state", C1(ENT_PFT_STATE, &state), 0);
	EXPECT_INT("pft state value", state, 2);
}

// --- NpGameIntent ---

#define INTENT_INITIALIZE "m87BHxt-H60"
#define INTENT_TERMINATE  "0HBYxYAjmf0"
#define INTENT_RECEIVE    "jEIXUAr9XE8"
#define INTENT_PROPERTY   "rPl0INNc-M8"

static u8 g_intent[16704];

static void TestIntent(void) {
	EXPECT_INT("initialize", C1(INTENT_INITIALIZE, 0), 0);
	memset(g_intent, 0xff, sizeof(g_intent));
	*(u64*)g_intent = sizeof(g_intent);
	EXPECT_INT("no intent", C1(INTENT_RECEIVE, g_intent), 0x80553806);
	EXPECT_INT("no user", *(int*)(g_intent + 8), -1);
	EXPECT_EQ("type emptied", g_intent[12], 0);
	EXPECT_EQ("data emptied", g_intent[308], 0);
	*(u64*)g_intent = 100;
	EXPECT_INT("wrong size", C1(INTENT_RECEIVE, g_intent), 0x80553804);

	static const char data[] = "{\"activityId\":\"act1\",\"n\":5}";
	char              value[64];
	memcpy(g_intent, data, sizeof(data));
	EXPECT_INT("property", C4(INTENT_PROPERTY, g_intent, "activityId", value, sizeof(value)), 0);
	EXPECT("activity", StrEq(value, "act1"));
	EXPECT_INT("not a string", C4(INTENT_PROPERTY, g_intent, "n", value, sizeof(value)), 0x80553807);
	EXPECT_INT("missing", C4(INTENT_PROPERTY, g_intent, "x", value, sizeof(value)), 0x80553807);
	EXPECT_INT("small buffer", C4(INTENT_PROPERTY, g_intent, "activityId", value, 4), 0x80553805);
	EXPECT_INT("empty key", C4(INTENT_PROPERTY, g_intent, "", value, sizeof(value)), 0x80553804);
	EXPECT_INT("terminate", C0(INTENT_TERMINATE), 0);
}

// --- NpTrophy2 ---

#define TROPHY_CREATE_CONTEXT   "Bagshr7OQ6Q"
#define TROPHY_CREATE_HANDLE    "Gz1rmUZpROM"
#define TROPHY_REGISTER         "bIDov3wBu5Q"
#define TROPHY_GAME_INFO        "4IzqhhUQ3nk"
#define TROPHY_GROUP_INFO       "DoZWauG8mu0"
#define TROPHY_TROPHY_INFO      "EwNylPdWUTM"
#define TROPHY_TROPHY_INFO_LIST "y3zHpdZO6ME"
#define TROPHY_GAME_ICON        "2QgUy+xJqS0"
#define TROPHY_DESTROY_HANDLE   "d8P11CI40KE"
#define TROPHY_DESTROY_CONTEXT  "sysY2FHYff4"

static void TestTrophies(void) {
	int ctx = 0, other = 0, handle = 0;
	u8  details[1312], data[32];
	EXPECT_INT("handle", C1(TROPHY_CREATE_HANDLE, &handle), 0);
	EXPECT_INT("handle id", handle, 1);
	EXPECT_INT("context", C4(TROPHY_CREATE_CONTEXT, &ctx, 1000, 0, 0), 0);
	EXPECT("context id", ctx > 0);
	EXPECT_INT("same user and label", C4(TROPHY_CREATE_CONTEXT, &other, 1000, 0, 0), 0x80553910);
	EXPECT_INT("info before register", C4(TROPHY_GAME_INFO, ctx, handle, details, data), 0x80553920);
	EXPECT_INT("register", C3(TROPHY_REGISTER, ctx, handle, 0), 0);
	EXPECT_INT("register again", C3(TROPHY_REGISTER, ctx, handle, 0), 0x80553921);
	memset(details, 0xff, sizeof(details));
	EXPECT_INT("game info", C4(TROPHY_GAME_INFO, ctx, handle, details, data), 0);
	EXPECT_EQ("no trophies", *(u32*)(details + 4), 0);
	EXPECT_INT("no group", C5(TROPHY_GROUP_INFO, ctx, handle, 0, details, data), 0x8055390b);
	EXPECT_INT("no trophy", C5(TROPHY_TROPHY_INFO, ctx, handle, 0, details, data), 0x8055390a);
	u32 count = 99;
	EXPECT_INT("trophy list", C7(TROPHY_TROPHY_INFO_LIST, ctx, handle, 0, 10, details, data, &count), 0);
	EXPECT_INT("empty list", count, 0);
	u64 size = 99;
	EXPECT_INT("game icon", C4(TROPHY_GAME_ICON, ctx, handle, 0, &size), 0x80553911);
	EXPECT_EQ("icon size", size, 0);
	EXPECT_INT("destroy handle", C1(TROPHY_DESTROY_HANDLE, handle), 0);
	EXPECT_INT("destroy context", C1(TROPHY_DESTROY_CONTEXT, ctx), 0);
	EXPECT_INT("destroy again", C1(TROPHY_DESTROY_CONTEXT, ctx), 0x80553909);
}

// --- NpUniversalDataSystem ---

#define UDS_INITIALIZE       "sjaobBgqeB4"
#define UDS_CREATE_CONTEXT   "5zBnau1uIEo"
#define UDS_CREATE_HANDLE    "hT0IAEvN+M0"
#define UDS_CREATE_EVENT     "p+GcLqwpL9M"
#define UDS_POST_EVENT       "CzkKf7ahIyU"
#define UDS_DESTROY_CONTEXT  "wB7IWzGp2v0"
#define UDS_MEMORY_STAT      "su7jW3VDDb4"
#define UDS_ESTIMATE_SIZE    "+s14jq-KGYw"
#define UDS_TO_STRING        "vj6CQGWtEBg"
#define UDS_DESTROY_EVENT    "wG+84pnNIuo"
#define UDS_REGISTER         "tpFJ8LIKvPw"
#define UDS_CREATE_OBJECT    "s6W4Zl4Slgk"
#define UDS_DESTROY_OBJECT   "kKUH0Viib3c"
#define UDS_SET_STRING       "MfDb+4Nln64"
#define UDS_SET_INT32        "YE4dbtbz6OE"
#define UDS_SET_INT64        "56QLTqx911s"
#define UDS_SET_OBJECT       "74ASEqxSnkM"
#define UDS_SET_ARRAY        "Wxbg5x3pTXA"
#define UDS_CREATE_ARRAY     "Hm7qubT3b70"
#define UDS_DESTROY_ARRAY    "W-0xwY0ZMjw"
#define UDS_ARRAY_SET_INT32  "BypQuF113-k"
#define UDS_ARRAY_SET_OBJECT "XY14n3jNIpE"
#define UDS_STORAGE_STAT     "KmN62tT4U8A"
#define UDS_TERMINATE        "47UAEuQl+iI"

static void TestUds(void) {
	u64 param[2] = {16, 0x10000};
	EXPECT_INT("initialize", C1(UDS_INITIALIZE, param), 0);
	EXPECT_INT("initialize without a parameter", C1(UDS_INITIALIZE, 0), 0x80553102);
	int ctx = 0, handle = 0;
	EXPECT_INT("context", C4(UDS_CREATE_CONTEXT, &ctx, 1000, 0, 0), 0);
	EXPECT_INT("bad user", C4(UDS_CREATE_CONTEXT, &handle, -1, 0, 0), 0x8055310a);
	EXPECT_INT("handle", C1(UDS_CREATE_HANDLE, &handle), 0);

	u64 obj = 0, ev = 0, props = 0;
	EXPECT_INT("property object", C1(UDS_CREATE_OBJECT, &obj), 0);
	EXPECT("object", obj != 0);
	EXPECT_INT("set _trophy_id", C3(UDS_SET_INT32, obj, "_trophy_id", 3), 0);
	EXPECT_INT("event", C4(UDS_CREATE_EVENT, "_UnlockTrophy", obj, &ev, &props), 0);
	EXPECT("event pointer", ev != 0);
	EXPECT("its own properties", props != 0 && props != obj);
	EXPECT_INT("post before register", C4(UDS_POST_EVENT, ctx, handle, ev, 0), 0x80553120);
	EXPECT_INT("register", C3(UDS_REGISTER, ctx, handle, 0), 0);
	EXPECT_INT("register again", C3(UDS_REGISTER, ctx, handle, 0), 0x80553121);
	EXPECT_INT("unlock trophy", C4(UDS_POST_EVENT, ctx, handle, ev, 0), 0);

	u64 ev2 = 0, p2 = 0;
	C4(UDS_CREATE_EVENT, "_UnlockTrophy", 0, &ev2, &p2);
	EXPECT_INT("unlock without an id", C4(UDS_POST_EVENT, ctx, handle, ev2, 0), 0x80553102);
	C3(UDS_SET_INT32, p2, "_trophy_id", 5);
	EXPECT_INT("unlock with an id", C4(UDS_POST_EVENT, ctx, handle, ev2, 0), 0);
	C3(UDS_SET_STRING, p2, "_trophy_id", "5");
	EXPECT_INT("id as a string", C4(UDS_POST_EVENT, ctx, handle, ev2, 0), 0x80553102);
	C3(UDS_SET_INT64, p2, "_trophy_id", 5);
	EXPECT_INT("id as int64", C4(UDS_POST_EVENT, ctx, handle, ev2, 0), 0x80553102);
	C3(UDS_SET_INT32, p2, "_trophy_id", -1);
	EXPECT_INT("negative id", C4(UDS_POST_EVENT, ctx, handle, ev2, 0), 0x80553102);
	C1(UDS_DESTROY_EVENT, ev2);

	u64 ev3 = 0, p3 = 0;
	C4(UDS_CREATE_EVENT, "_UpdateTrophyProgress", 0, &ev3, &p3);
	C3(UDS_SET_INT32, p3, "_trophy_id", 7);
	EXPECT_INT("progress without a value", C4(UDS_POST_EVENT, ctx, handle, ev3, 0), 0x80553102);
	C3(UDS_SET_INT32, p3, "_trophy_progress", 40);
	EXPECT_INT("progress", C4(UDS_POST_EVENT, ctx, handle, ev3, 0), 0);
	C1(UDS_DESTROY_EVENT, ev3);

	u64 ev4 = 0;
	EXPECT_INT("event without a properties pointer", C4(UDS_CREATE_EVENT, "GameStarted", 0, &ev4, 0), 0);
	EXPECT_INT("other event", C4(UDS_POST_EVENT, ctx, handle, ev4, 0), 0);
	char text[16];
	u64  size = 0;
	EXPECT_INT("to string", C4(UDS_TO_STRING, ev4, text, sizeof(text), &size), 0);
	EXPECT("text", StrEq(text, "{}"));
	EXPECT_EQ("text size", size, 3);
	EXPECT_INT("estimate", C2(UDS_ESTIMATE_SIZE, ev4, &size), 0);
	EXPECT_EQ("estimated", size, 3);

	u64 sub = 0, arr = 0, item = 0, arr2 = 0;
	EXPECT_INT("set object", C4(UDS_SET_OBJECT, obj, "o", 0, &sub), 0);
	EXPECT("new object", sub != 0);
	EXPECT_INT("set array", C4(UDS_SET_ARRAY, obj, "a", 0, &arr), 0);
	EXPECT("new array", arr != 0);
	EXPECT_INT("array int", C2(UDS_ARRAY_SET_INT32, arr, 5), 0);
	EXPECT_INT("array int without an array", C2(UDS_ARRAY_SET_INT32, 0, 5), 0x80553102);
	EXPECT_INT("array object", C3(UDS_ARRAY_SET_OBJECT, arr, 0, &item), 0);
	EXPECT("array's object", item != 0);
	EXPECT_INT("create array", C1(UDS_CREATE_ARRAY, &arr2), 0);
	EXPECT_INT("destroy array", C1(UDS_DESTROY_ARRAY, arr2), 0);
	EXPECT_INT("destroy object", C1(UDS_DESTROY_OBJECT, obj), 0);

	EXPECT_INT("destroy event", C1(UDS_DESTROY_EVENT, ev), 0);
	EXPECT_INT("post a destroyed event", C4(UDS_POST_EVENT, ctx, handle, ev, 0), 0x80553102);
	C1(UDS_DESTROY_EVENT, ev4);
	u64 stat[7];
	memset(stat, 0xff, sizeof(stat));
	EXPECT_INT("memory stat", C1(UDS_MEMORY_STAT, stat), 0);
	EXPECT_EQ("memory stat emptied", stat[2], 0);
	EXPECT_INT("storage stat", C2(UDS_STORAGE_STAT, ctx, stat), 0);
	EXPECT_EQ("storage stat emptied", stat[6], 0);
	EXPECT_INT("destroy context", C1(UDS_DESTROY_CONTEXT, ctx), 0);
	EXPECT_INT("destroy again", C1(UDS_DESTROY_CONTEXT, ctx), 0x80553104);
	EXPECT_INT("terminate", C0(UDS_TERMINATE), 0);
}

static void RunAll(void) {
	TestWebApi();
	TestAuth();
	TestCommerce();
	TestEntitlements();
	TestIntent();
	TestTrophies();
	TestUds();
	PutDec((u64)g_checks);
	Put(" checks, ");
	PutDec((u64)g_failed);
	Put(" failed\ndone\n");
	Flush();
}

void _start(void) {
	RunAll();
	IMPORTS->exit(g_failed);
	for (;;) {
	}
}
