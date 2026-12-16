// System library test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks what
// they do: the user and system services, app content, PlayGo, Sysmodule, Rtc, the offline network
// and PSN libraries (including their callbacks), save data (mounts, files, parameters, search and
// save data memory) and the system dialogs.
//
// Every check prints a line only when it fails; the program ends with "N checks, F failed" and
// "done". tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs system_test.elf).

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
static int StrEq(const char* a, const char* b) {
	while (*a && *a == *b) a++, b++;
	return *a == *b;
}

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

// --- Calling the system libraries by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C0(nid)                   K(nid)(0, 0, 0, 0, 0, 0)
#define C1(nid, a)                K(nid)((u64)(a), 0, 0, 0, 0, 0)
#define C2(nid, a, b)             K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0)
#define C3(nid, a, b, c)          K(nid)((u64)(a), (u64)(b), (u64)(c), 0, 0, 0)
#define C4(nid, a, b, c, d)       K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), 0, 0)
#define C5(nid, a, b, c, d, e)    K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), 0)
#define C6(nid, a, b, c, d, e, f) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f))


#define OPEN  "1G3lF1Gg1k8"
#define CLOSE "UK2Tl2DWUns"
#define WRITE "4wSze92BhLI"
#define READ  "Cg4srZ6TKbU"

static int StrPrefix(const char* s, const char* prefix) {
	while (*prefix && *s == *prefix) s++, prefix++;
	return *prefix == 0;
}

// --- User and system services, app content, PlayGo, Sysmodule ---

static void TestServices(void) {
	int user = 0;
	EXPECT_INT("GetInitialUser", C1("CdWp0oHWGr0", &user), 0);
	EXPECT_INT("initial user", user, 1000);
	char name[32];
	EXPECT_INT("GetUserName", C3("1xxcMiGu2fo", 1000, name, sizeof(name)), 0);
	EXPECT("user name", StrEq(name, "Player"));
	EXPECT_INT("GetUserName into 6 bytes", C3("1xxcMiGu2fo", 1000, name, 6), 0x8096000A);
	EXPECT_INT("GetUserName of another user", C3("1xxcMiGu2fo", 1001, name, sizeof(name)), 0x80960009);
	int ev[2] = {-1, -1};
	EXPECT_INT("UserService GetEvent", C1("yH17Q6NWtVg", ev), 0);
	EXPECT("login event", ev[0] == 0 && ev[1] == 1000);
	EXPECT_INT("UserService GetEvent again", C1("yH17Q6NWtVg", ev), 0x80960007);
	int ids[4] = {0, 0, 0, 0};
	EXPECT_INT("GetLoginUserIdList", C1("fPhymKNvK-A", ids), 0);
	EXPECT("login user list", ids[0] == 1000 && ids[1] == -1 && ids[2] == -1 && ids[3] == -1);

	static u8 event[4 + 8192];
	EXPECT_INT("ReceiveEvent with none", C1("656LMQSrg6U", event), 0x80A10004);
	u8 boot[40];
	EXPECT_INT("AppContentInitialize", C2("R9lA82OraNs", 0, boot), 0);
	EXPECT_INT("ReceiveEvent", C1("656LMQSrg6U", event), 0);
	EXPECT_EQ("entitlement update event", *(u32*)event, 0x10000003);
	int v = -1;
	EXPECT_INT("AppParamGetInt SKU", C2("99b82IKXpH4", 0, &v), 0);
	EXPECT_INT("SKU flag", v, 3);
	EXPECT_INT("AppParamGetInt 5", C2("99b82IKXpH4", 5, &v), 0x80D90002);
	EXPECT_INT("ParamGetInt language", C2("fZo48un7LK4", 1, &v), 0);
	EXPECT_INT("language", v, 1);
	EXPECT_INT("ParamGetInt enter button", C2("fZo48un7LK4", 1000, &v), 0);
	EXPECT_INT("enter button", v, 1);
	char label[17] = {0}, point[16];
	EXPECT_INT("AddcontMount", C3("VANhIWcqYak", 0, label, point), 0x80D90005);
	EXPECT_INT("TemporaryDataMount2", C2("buYbeLOGWmA", 0, point), 0);
	EXPECT("temporary data at /temp0", StrEq(point, "/temp0"));

	u64 playgo[2] = {(u64)event, 2 * 1024 * 1024};
	EXPECT_INT("PlayGoInitialize", C1("ts6GlZOKRrE", playgo), 0);
	int handle = 0;
	EXPECT_INT("PlayGoOpen without chunks", C2("M1Gma1ocrGE", &handle, 0), 0x80B20008);

	EXPECT_INT("Sysmodule IsLoaded", C1("fMP5NHUOaMk", 0x00a4), 0x805a1001);
	EXPECT_INT("Sysmodule LoadModule", C1("g8cM39EUZ6o", 0x00a4), 0);
	EXPECT_INT("Sysmodule IsLoaded after load", C1("fMP5NHUOaMk", 0x00a4), 0);
	EXPECT_INT("Sysmodule UnloadModule", C1("eR2bZFAAU0Q", 0x00a4), 0);
	EXPECT_INT("Sysmodule IsLoaded after unload", C1("fMP5NHUOaMk", 0x00a4), 0x805a1001);
	EXPECT_INT("Coredump RegisterCoredumpHandler", C3("8zLSfEfW5AU", 0, 0, 0), 0);

	u8 bytes[64];
	EXPECT_INT("GetRandomNumber", C2("PI7jIZj4pcE", bytes, sizeof(bytes)), 0);
}

// --- Rtc ---

struct DateTime {
	u16 year, month, day, hour, minute, second;
	u32 microsecond;
};

static void TestRtc(void) {
	struct DateTime t = {2024, 2, 29, 12, 34, 56, 789000}, back;
	u64             tick = 0;
	EXPECT_INT("RtcGetTick", C2("8w-H19ip48I", &t, &tick), 0);
	EXPECT_EQ("tick of 2024-02-29 12:34:56.789", tick, 63844806896789000ull);
	memset(&back, 0, sizeof(back));
	EXPECT_INT("RtcSetTick", C2("ueega6v3GUw", &back, &tick), 0);
	EXPECT("SetTick gives the date back", back.year == 2024 && back.month == 2 && back.day == 29 &&
	                                          back.hour == 12 && back.minute == 34 && back.second == 56 &&
	                                          back.microsecond == 789000);
	EXPECT_INT("IsLeapYear 2024", C1("Ug8pCwQvh0c", 2024), 1);
	EXPECT_INT("IsLeapYear 1900", C1("Ug8pCwQvh0c", 1900), 0);
	EXPECT_INT("GetDaysInMonth 2023-02", C2("3O7Ln8AqJ1o", 2023, 2), 28);
	EXPECT_INT("GetDayOfWeek 2024-02-29", C3("CyIK-i4XdgQ", 2024, 2, 29), 4);
	t.day = 30;
	EXPECT_INT("CheckValid 2024-02-30", C1("lPEBYdVX0XQ", &t), 0x80B5000A);
	char text[32];
	EXPECT_INT("FormatRFC3339", C3("WJ3rqFwymew", text, &tick, 0), 0);
	EXPECT("RFC 3339 text", StrEq(text, "2024-02-29T12:34:56.78Z"));
	EXPECT_INT("FormatRFC3339 at +01:30", C3("WJ3rqFwymew", text, &tick, 90), 0);
	EXPECT("RFC 3339 text at +01:30", StrEq(text, "2024-02-29T14:04:56.78+01:30"));
	u64 parsed = 0;
	EXPECT_INT("ParseRFC3339", C2("99bMGglFW3I", &parsed, "2024-02-29T14:04:56.789+01:30"), 0);
	EXPECT_EQ("parsed tick", parsed, tick);
	u64 later = 0;
	EXPECT_INT("TickAddDays", C3("NR1J0N7L2xY", &later, &tick, 1), 0);
	EXPECT_EQ("a day later", later - tick, 86400000000ull);
	EXPECT_INT("TickAddMinutes", C3("mn-tf4QiFzk", &later, &tick, (u64)-2), 0);
	EXPECT_EQ("two minutes earlier", tick - later, 120000000ull);
	u64 now = 0;
	EXPECT_INT("GetCurrentTick", C1("18B2NS1y9UU", &now), 0);
	EXPECT("the current tick is after 2024", now > tick);
	i64 seconds = 0;
	t.day = 1, t.month = 1, t.year = 1970, t.hour = 0, t.minute = 0, t.second = 10, t.microsecond = 0;
	EXPECT_INT("GetTime_t", C2("BtqmpTRXHgk", &t, &seconds), 0);
	EXPECT_EQ("time_t of 1970-01-01 00:00:10", seconds, 10);
}

// --- Network and PSN: offline and signed out ---

static volatile int g_netctl_event = -1;
static volatile u64 g_netctl_arg;
static void OnNetCtl(int event, void* arg) {
	g_netctl_event = event;
	g_netctl_arg   = (u64)arg;
}
static volatile int g_np_user = -1, g_np_state = -1;
static volatile u64 g_np_arg;
static void OnNpState(int user, int state, void* arg) {
	g_np_user  = user;
	g_np_state = state;
	g_np_arg   = (u64)arg;
}

// --- Http URIs (sceHttpUriParse, UriEscape, UriBuild) ---

struct UriElement {
	int   opaque, padding;
	char* scheme;
	char* username;
	char* password;
	char* hostname;
	char* path;
	char* query;
	char* fragment;
	u16   port;
	u8    reserved[10];
};
typedef char UriElementIs80Bytes[sizeof(struct UriElement) == 80 ? 1 : -1];
#define URI_PARSE  "IWalAn-guFs"
#define URI_ESCAPE "YuOW3dDAKYc"
#define URI_BUILD  "5LZA+KPISVA"
#define HTTP_INVALID_VALUE 0x804311fe
#define HTTP_OUT_OF_MEMORY 0x80431022
#define HTTP_INVALID_URL   0x80433060

static int Is(const char* s, const char* want) {
	return s != 0 && StrEq(s, want);
}

static void TestUris(void) {
	static char             pool[128], out[128], opaque_pool[64];
	static struct UriElement e, opaque;
	const char*              url = "https://user:pw@example.com:8443/a/b?x=1&y=2#frag";
	u64                      need = 0;
	EXPECT_INT("UriParse for the size", C5(URI_PARSE, 0, url, 0, &need, 0), 0);
	EXPECT_EQ("size of the parts", need, 46);
	memset(&e, 0xee, sizeof(e));
	EXPECT_INT("UriParse, pool too small", C5(URI_PARSE, &e, url, pool, &need, 45), HTTP_OUT_OF_MEMORY);
	EXPECT("element cleared", e.scheme == 0 && e.port == 8443 && e.opaque == 0);
	EXPECT_INT("UriParse", C5(URI_PARSE, &e, url, pool, &need, 46), 0);
	EXPECT("scheme first in the pool", e.scheme == pool && Is(e.scheme, "https"));
	EXPECT("user and password", Is(e.username, "user") && Is(e.password, "pw"));
	EXPECT("host and port", Is(e.hostname, "example.com") && e.port == 8443 && e.opaque == 0);
	EXPECT("path, query, fragment", Is(e.path, "/a/b") && Is(e.query, "?x=1&y=2") && Is(e.fragment, "#frag"));
	EXPECT_INT("UriParse, no URL", C5(URI_PARSE, &e, 0, pool, &need, 0), HTTP_INVALID_URL);
	EXPECT_INT("UriParse, nowhere to put it", C5(URI_PARSE, 0, url, 0, 0, 0), HTTP_INVALID_VALUE);
	EXPECT_INT("UriParse, digit first", C5(URI_PARSE, 0, "1http://x", 0, &need, 0), HTTP_INVALID_URL);
	EXPECT_INT("UriParse, no colon", C5(URI_PARSE, 0, "http//x", 0, &need, 0), HTTP_INVALID_URL);
	EXPECT_INT("UriParse, empty port", C5(URI_PARSE, 0, "http://host:", 0, &need, 0), HTTP_INVALID_URL);
	EXPECT_INT("UriParse, port 99999", C5(URI_PARSE, 0, "http://host:99999/", 0, &need, 0), HTTP_INVALID_URL);
	EXPECT_INT("UriParse, open bracket", C5(URI_PARSE, 0, "http://[::1", 0, &need, 0), HTTP_INVALID_URL);
	static struct UriElement v6;
	EXPECT_INT("UriParse, IPv6", C5(URI_PARSE, &v6, "http://[::1]:8080/", out, &need, 0), 0);
	EXPECT("IPv6 host", Is(v6.hostname, "[::1]") && v6.port == 8080 && Is(v6.path, "/") && Is(v6.query, ""));
	EXPECT_INT("UriParse, opaque", C5(URI_PARSE, &opaque, "mailto:someone@example.com", opaque_pool, &need, 0), 0);
	EXPECT("opaque URI", opaque.opaque == 1 && Is(opaque.scheme, "mailto") && opaque.hostname == 0 &&
	                         Is(opaque.path, "someone@example.com") && Is(opaque.query, "") && need == 28);
	static struct UriElement empty;
	static char              empty_pool[8];
	EXPECT_INT("UriParse, empty", C5(URI_PARSE, &empty, "", empty_pool, &need, 0), 0);
	EXPECT("empty URI", need == 4 && empty.opaque == 1 && empty.scheme == empty_pool && Is(empty.hostname, "") &&
	                        Is(empty.path, "") && Is(empty.query, "") && empty.username == 0 && empty.fragment == 0);

	EXPECT_INT("UriEscape for the size", C4(URI_ESCAPE, 0, &need, 0, "a b/c~\xc3\xa9"), 0);
	EXPECT_EQ("escaped size", need, 17);
	EXPECT_INT("UriEscape, too small", C4(URI_ESCAPE, out, &need, 16, "a b/c~\xc3\xa9"), HTTP_OUT_OF_MEMORY);
	EXPECT_INT("UriEscape", C4(URI_ESCAPE, out, &need, 17, "a b/c~\xc3\xa9"), 0);
	EXPECT("escaped", StrEq(out, "a%20b%2Fc~%C3%A9"));
	EXPECT_INT("UriEscape, nothing", C4(URI_ESCAPE, out, &need, 17, 0), HTTP_INVALID_VALUE);

	EXPECT_INT("UriBuild", C5(URI_BUILD, out, &need, 0, &e, 0), 0);
	EXPECT("the URI again", StrEq(out, url) && need == 50);
	EXPECT_INT("UriBuild, too small", C5(URI_BUILD, out, &need, 49, &e, 0), HTTP_OUT_OF_MEMORY);
	EXPECT_INT("UriBuild, size only", C5(URI_BUILD, 0, &need, 0, &e, 0x07), 0);
	EXPECT_EQ("scheme, host and port size", need, 25);
	C5(URI_BUILD, out, 0, 0, &e, 0x07);
	EXPECT("scheme, host and port", StrEq(out, "https://example.com:8443"));
	C5(URI_BUILD, out, 0, 0, &e, 0x48);
	EXPECT("path and query", StrEq(out, "/a/b?x=1&y=2"));
	C5(URI_BUILD, out, 0, 0, &e, 0x01);
	EXPECT("scheme with the authority mark", StrEq(out, "https://"));
	C5(URI_BUILD, out, 0, 0, &e, 0x04);
	EXPECT("port alone", StrEq(out, "8443"));
	C5(URI_BUILD, out, 0, 0, &e, 0x22);
	EXPECT("password and host", StrEq(out, "pw@example.com"));
	C5(URI_BUILD, out, 0, 0, &opaque, 0);
	EXPECT("opaque again", StrEq(out, "mailto:someone@example.com"));
	EXPECT_INT("UriBuild, no element", C5(URI_BUILD, out, &need, 0, 0, 0), HTTP_INVALID_VALUE);
	EXPECT_INT("UriBuild, nowhere to put it", C5(URI_BUILD, 0, 0, 0, &e, 0), HTTP_INVALID_VALUE);
}

static void TestNetwork(void) {
	int state = -1, cid = -1;
	EXPECT_INT("NetCtlGetState", C1("uBPlr0lbuiI", &state), 0);
	EXPECT_INT("network state", state, 0);
	EXPECT_INT("NetCtlRegisterCallback", C3("UJ+Z7Q+4ck0", OnNetCtl, 0x1234, &cid), 0);
	EXPECT_INT("NetCtlCheckCallback", C0("iQw3iQPhvUQ"), 0);
	EXPECT("NetCtl callback ran", g_netctl_event == 1 && g_netctl_arg == 0x1234);
	g_netctl_event = -1;
	EXPECT_INT("NetCtlCheckCallback again", C0("iQw3iQPhvUQ"), 0);
	EXPECT_INT("NetCtl callback runs once", g_netctl_event, -1);
	EXPECT_INT("NetCtlUnregisterCallback", C1("Rqm2OnZMCz0", cid), 0);
	u8 info[256];
	EXPECT_INT("NetCtlGetInfo", C2("obuxdTiwkF8", 14, info), 0x80412108);

	EXPECT_INT("NpGetState", C2("eQH7nWPcAgc", 1000, &state), 0);
	EXPECT_INT("signed out", state, 1);
	u8 npid[36];
	EXPECT_INT("NpGetNpId", C2("p-o74CnoNzY", 1000, npid), 0x80550006);
	EXPECT_INT("NpRegisterStateCallbackA", C2("qQJfO8HAiaY", OnNpState, 0x5678), 1);
	EXPECT_INT("NpCheckCallback", C0("3Zl8BePTh9Y"), 0);
	EXPECT("Np state callback ran", g_np_user == 1000 && g_np_state == 1 && g_np_arg == 0x5678);
	int req = (int)C0("GpLQDNKICac");
	EXPECT("NpCreateRequest", req > 0);
	EXPECT_INT("NpCheckNpAvailability", C3("2rsFmlGWleQ", req, "user", 0), 0x80550006);
	EXPECT_INT("NpDeleteRequest", C1("S7QTn72PrDw", req), 0);

	int s = (int)C3("Q4qBuN-c0ZM", "sock", 2, 1);
	EXPECT("NetSocket", s > 0);
	u8 addr[16] = {16, 2};
	EXPECT_INT("NetConnect", C3("OXXX4mUk3uk", s, addr, 16), 0x80410100 + 51);
	u32* err = (u32*)C0("HQOwnfMGipQ");
	EXPECT("Net errno address", err != 0 && *err == 51);
	u32 ip = 0;
	EXPECT_INT("InetPton", C3("8Kcp5d-q1Uo", 2, "192.168.1.20", &ip), 1);
	EXPECT_EQ("InetPton address", ip, 0x1401a8c0);
	char text[16];
	EXPECT_EQ("InetNtop", C4("9vA2aW+CHuA", 2, &ip, text, sizeof(text)), (u64)text);
	EXPECT("InetNtop text", StrEq(text, "192.168.1.20"));
	EXPECT_EQ("Htons", C1("iWQWrwiSt8A", 0x1234), 0x3412);
	EXPECT_EQ("Htonl", C1("9T2pDF2Ryqg", 0x12345678), 0x78563412);
	EXPECT_INT("NetSocketClose", C1("45ggEzakPJQ", s), 0);

	// Nothing ever arrives, so an epoll wait reports no events once its timeout has passed.
	int ep = (int)C2("SF47kB2MNTo", "ep", 0);
	EXPECT("NetEpollCreate", ep > 0);
	u8 events[64];
	EXPECT_INT("NetEpollWait, polling", C4("drjIbDbA7UQ", ep, events, 4, 0), 0);
	u64 before = C0("4J2sUJmuHZQ");
	EXPECT_INT("NetEpollWait with a timeout", C4("drjIbDbA7UQ", ep, events, 4, 20000), 0);
	EXPECT("NetEpollWait slept for its timeout", C0("4J2sUJmuHZQ") - before >= 20000);
	EXPECT_INT("NetEpollWait without an events buffer", C4("drjIbDbA7UQ", ep, 0, 4, 0), 0x80410100 + 14);
	EXPECT_INT("NetEpollWait for no events", C4("drjIbDbA7UQ", ep, events, 0, 0), 0x80410100 + 22);
	EXPECT_INT("NetEpollDestroy", C1("Inp1lfL+Jdw", ep), 0);

	int ctx = (int)C3("A9cVMUtEp4Y", 1, 1, 64 * 1024);
	EXPECT("HttpInit", ctx > 0);
	int tmpl = (int)C4("0gYjPTR-6cY", ctx, "agent", 2, 1);
	EXPECT("HttpCreateTemplate", tmpl > 0);
	int conn = (int)C3("qgxDBjorUxs", tmpl, "http://example.com/", 1);
	EXPECT("HttpCreateConnectionWithURL", conn > 0);
	int hreq = (int)C4("Cnp77podkCU", conn, "GET", "http://example.com/", 0);
	EXPECT("HttpCreateRequestWithURL2", hreq > 0);
	int code = -1;
	EXPECT_INT("HttpGetStatusCode before sending", C2("0a2TBNfE3BU", hreq, &code), 0x80431065);
	EXPECT_INT("HttpSendRequest", C3("1e2BNwI-XzE", hreq, 0, 0), 0x80431068);
	EXPECT_INT("HttpGetStatusCode after sending", C2("0a2TBNfE3BU", hreq, &code), 0x80431068);
	EXPECT_INT("HttpDeleteRequest", C1("qe7oZ+v4PWA", hreq), 0);
	EXPECT_INT("HttpDeleteRequest twice", C1("qe7oZ+v4PWA", hreq), 0x80431100);
	EXPECT_INT("HttpTerm", C1("Ik-KpLTlf7Q", ctx), 0);
	TestUris();
}

// --- Save data ---

struct MountResult {
	char mount_point[16];
	u64  required_blocks;
	u32  unused;
	u32  mount_status;
	u8   reserved[32];
};
struct Mount3 {
	int         user_id, pad;
	const char* dir_name;
	u64         blocks, system_blocks;
	u32         mount_mode;
	int         pad2, resource;
	u8          reserved[36];
};

static u32 MountSave(const char* dir, u32 mode, struct MountResult* result) {
	struct Mount3 m;
	memset(&m, 0, sizeof(m));
	m.user_id    = 1000;
	m.dir_name   = dir;
	m.blocks     = 96;
	m.mount_mode = mode;
	memset(result, 0, sizeof(*result));
	return (u32)C2("ZP4e7rlzOUk", &m, result);
}

static void TestSaveData(void) {
	char dir[32];
	memset(dir, 0, sizeof(dir));
	memcpy(dir, "SAVE0001", 9);
	struct MountResult mr;
	EXPECT_INT("SaveDataInitialize3", C1("TywrFKCoLGY", 0), 0);
	EXPECT_INT("Mount3 of a missing save", MountSave(dir, 1, &mr), 0x809F0008);
	EXPECT_INT("Mount3 create", MountSave(dir, 2 | 4, &mr), 0);
	EXPECT("mount point", StrEq(mr.mount_point, "/savedata0"));
	EXPECT_INT("mount status: created", mr.mount_status, 1);
	EXPECT_INT("Mount3 of a mounted save", MountSave(dir, 1, &mr), 0x809F0003);

	int fd = (int)C3(OPEN, "/savedata0/slot.bin", 0x601, 0666);
	EXPECT("open a file in the save", fd >= 0);
	EXPECT_INT("write it", C3(WRITE, fd, "progress", 8), 8);
	C1(CLOSE, fd);
	const char title[] = "Season 1";
	EXPECT_INT("SetParam title", C4("85zul--eGXs", "/savedata0", 1, title, sizeof(title)), 0);
	u32 user_param = 77;
	EXPECT_INT("SetParam user param", C4("85zul--eGXs", "/savedata0", 4, &user_param, 4), 0);
	u64 info[6];
	EXPECT_INT("GetMountInfo", C2("65VH0Qaaz6s", "/savedata0", info), 0);
	EXPECT_EQ("blocks", info[0], 96);
	EXPECT_INT("Umount2", C2("uW4vfTwMQVo", 0, "/savedata0"), 0);
	EXPECT_INT("Umount2 again", C2("uW4vfTwMQVo", 0, "/savedata0"), 0x809F0008);
	EXPECT_INT("open after unmounting", (int)C3(OPEN, "/savedata0/slot.bin", 0, 0) >= 0, 0);

	EXPECT_INT("Mount3 open", MountSave(dir, 1, &mr), 0);
	EXPECT_INT("mount status: opened", mr.mount_status, 0);
	char buf[16];
	memset(buf, 0, sizeof(buf));
	fd = (int)C3(OPEN, "/savedata0/slot.bin", 0, 0);
	EXPECT("open the file again", fd >= 0);
	EXPECT_INT("read it", C3(READ, fd, buf, sizeof(buf)), 8);
	EXPECT("file contents", StrEq(buf, "progress"));
	C1(CLOSE, fd);
	char got[64];
	u64  size = 0;
	EXPECT_INT("GetParam title", C5("XgvSuIdnMlw", "/savedata0", 1, got, sizeof(got), &size), 0);
	EXPECT("title", StrEq(got, "Season 1"));
	EXPECT_EQ("title size", size, 9);
	user_param = 0;
	EXPECT_INT("GetParam user param", C5("XgvSuIdnMlw", "/savedata0", 4, &user_param, 4, &size), 0);
	EXPECT_INT("user param", user_param, 77);
	EXPECT_INT("Delete without a parameter", C1("S1GkePI17zQ", 0), 0x809F0000);
	EXPECT_INT("Umount2", C2("uW4vfTwMQVo", 0, "/savedata0"), 0);

	struct {
		int         user_id, pad;
		const char* title_id;
		const char* dir_name;
		u32         key, order;
		u8          reserved[32];
	} cond;
	memset(&cond, 0, sizeof(cond));
	cond.user_id = 1000;
	char names[4][32];
	u8   params[4][1328];
	struct {
		u32   hit_num;
		int   pad;
		void* dir_names;
		u32   dir_names_num, set_num;
		void* params;
		void* infos;
		u8    reserved[16];
	} res;
	memset(&res, 0, sizeof(res));
	res.dir_names     = names;
	res.dir_names_num = 4;
	res.params        = params;
	EXPECT_INT("DirNameSearch", C2("dyIhnXq-0SM", &cond, &res), 0);
	EXPECT("one save found", res.hit_num == 1 && res.set_num == 1 && StrEq(names[0], "SAVE0001"));
	EXPECT("its title", StrEq((const char*)params[0], "Season 1"));
	char pattern[32];
	memset(pattern, 0, sizeof(pattern));
	memcpy(pattern, "save%", 6);
	cond.dir_name = pattern;
	EXPECT_INT("DirNameSearch save%", C2("dyIhnXq-0SM", &cond, &res), 0);
	EXPECT_INT("save% matches", res.hit_num, 1);
	memcpy(pattern, "OTHER_", 7);
	EXPECT_INT("DirNameSearch OTHER_", C2("dyIhnXq-0SM", &cond, &res), 0);
	EXPECT_INT("OTHER_ matches nothing", res.hit_num, 0);

	struct {
		int         user_id, pad;
		const char* title_id;
		const char* dir_name;
		u32         unused;
		u8          reserved[36];
	} del;
	memset(&del, 0, sizeof(del));
	del.user_id  = 1000;
	del.dir_name = dir;
	EXPECT_INT("Delete", C1("S1GkePI17zQ", &del), 0);
	EXPECT_INT("Mount3 of the deleted save", MountSave(dir, 1, &mr), 0x809F0008);

	// Save data memory: set up, write, read back, sync.
	struct {
		u32         option;
		int         user_id;
		u64         memory_size, icon_memory_size;
		const void* init_param;
		const void* init_icon;
		u32         slot_id;
		u8          reserved[20];
	} setup;
	memset(&setup, 0, sizeof(setup));
	setup.option      = 1;
	setup.user_id     = 1000;
	setup.memory_size = 1024;
	u64 existed[3]    = {99, 0, 0};
	EXPECT_INT("SetupSaveDataMemory2", C2("oQySEUfgXRA", &setup, existed), 0);
	EXPECT_EQ("no earlier memory", existed[0], 0);
	EXPECT_INT("SetupSaveDataMemory2 twice", C2("oQySEUfgXRA", &setup, existed), 0x809F0003);
	struct {
		const void* buf;
		u64         buf_size;
		i64         offset;
		u8          reserved[40];
	} data;
	memset(&data, 0, sizeof(data));
	data.buf      = "WXYZ";
	data.buf_size = 4;
	data.offset   = 8;
	struct {
		int         user_id;
		u8          padding[4];
		const void* data;
		const void* param;
		const void* icon;
		u32         data_num, slot_id;
		u8          reserved[24];
	} set;
	memset(&set, 0, sizeof(set));
	set.user_id  = 1000;
	set.data     = &data;
	set.data_num = 1;
	EXPECT_INT("SetSaveDataMemory2", C1("cduy9v4YmT4", &set), 0);
	char back[8];
	memset(back, 0, sizeof(back));
	data.buf      = back;
	data.buf_size = 6;
	data.offset   = 7;
	struct {
		int         user_id;
		u8          padding[4];
		void*       data;
		void*       param;
		void*       icon;
		u32         slot_id;
		u8          reserved[28];
	} get;
	memset(&get, 0, sizeof(get));
	get.user_id = 1000;
	get.data    = &data;
	EXPECT_INT("GetSaveDataMemory2", C1("QwOO7vegnV8", &get), 0);
	EXPECT("memory contents", back[0] == 0 && back[1] == 'W' && back[4] == 'Z' && back[5] == 0);
	data.offset = 1020;
	EXPECT_INT("GetSaveDataMemory2 past the end", C1("QwOO7vegnV8", &get), 0x809F0000);
	u32 sync[10] = {1000, 0, 0};
	EXPECT_INT("SyncSaveDataMemory", C1("wiT9jeC7xPw", sync), 0);
	u8 sevent[104];
	EXPECT_INT("GetEventResult", C2("j8xKtiFj0SY", 0, sevent), 0);
	EXPECT("memory sync event", *(u32*)sevent == 3 && *(int*)(sevent + 8) == 1000 &&
	                                StrPrefix((const char*)sevent + 32, "sce_sdmemory"));
	EXPECT_INT("GetEventResult with none", C2("j8xKtiFj0SY", 0, sevent), 0x809F0008);
}

// --- System dialogs ---

static void TestDialogs(void) {
	EXPECT_INT("CommonDialogInitialize", C0("uoUpLGNkygk"), 0);
	EXPECT_INT("MsgDialogInitialize", C0("lDqxaY1UbEo"), 0);
	struct {
		int         button_type, pad;
		const char* msg;
		void*       buttons;
		u8          reserved[24];
	} user_msg = {1, 0, "Saving. Don't turn off the system.", 0, {0}};
	u8 param[136];
	memset(param, 0, sizeof(param));
	*(u64*)(param + 48)   = sizeof(param);
	*(int*)(param + 56)   = 1; // user message
	*(void**)(param + 64) = &user_msg;
	EXPECT_INT("MsgDialogOpen", C1("b06Hh0DPEaE", param), 0);
	EXPECT_INT("MsgDialogUpdateStatus", C0("6fIC3XKt2k0"), 3);
	int result[11];
	memset(result, 0xff, sizeof(result));
	EXPECT_INT("MsgDialogGetResult", C1("Lr8ovHH9l6A", result), 0);
	EXPECT("message dialog result", result[0] == 1 && result[1] == 0 && result[2] == 1);
	EXPECT_INT("MsgDialogTerminate", C0("ePw-kqZmelo"), 0);
	EXPECT_INT("MsgDialogGetStatus", C0("CWVW78Qc3fI"), 0);

	EXPECT_INT("SaveDataDialogInitialize", C0("s9e3+YpRnzw"), 0);
	char  names[2][32] = {"", "SLOT2"};
	struct {
		int   user_id, pad;
		void* title_id;
		void* dir_names;
		u32   dir_names_num;
	} items = {1000, 0, 0, names, 2};
	u8 sparam[152];
	memset(sparam, 0, sizeof(sparam));
	*(int*)(sparam + 52)    = 2; // list
	*(void**)(sparam + 72)  = &items;
	*(u64*)(sparam + 112)   = 0xabcd;
	EXPECT_INT("SaveDataDialogOpen", C1("4tPhsP6FpDI", sparam), 0);
	EXPECT_INT("SaveDataDialogUpdateStatus while running", C0("KK3Bdg1RWK0"), 2);
	EXPECT_INT("SaveDataDialogUpdateStatus finished", C0("KK3Bdg1RWK0"), 3);
	char picked[32];
	memset(picked, 0, sizeof(picked));
	u8 sresult[72];
	memset(sresult, 0, sizeof(sresult));
	*(void**)(sresult + 16) = picked;
	EXPECT_INT("SaveDataDialogGetResult", C1("yEiJ-qqr6Cg", sresult), 0);
	EXPECT("save dialog result", *(int*)sresult == 2 && *(int*)(sresult + 8) == 1 &&
	                                 *(u64*)(sresult + 32) == 0xabcd && StrEq(picked, "SLOT2"));
	EXPECT_INT("SaveDataDialogTerminate", C0("YuH2FA7azqQ"), 0);

	EXPECT_INT("ErrorDialogInitialize", C0("I88KChlynSs"), 0);
	int eparam[4] = {16, (int)0x80020002, 1000, 0};
	EXPECT_INT("ErrorDialogOpen", C1("M2ZF-ClLhgY", eparam), 0);
	EXPECT_INT("ErrorDialogUpdateStatus", C0("WWiGuh9XfgQ"), 3);
	EXPECT_INT("ErrorDialogTerminate", C0("9XAxK2PMwk8"), 0);
	EXPECT_INT("ErrorDialogTerminate twice", C0("9XAxK2PMwk8"), 0x80ed0001);
}

static void RunAll(void) {
	TestServices();
	TestRtc();
	TestNetwork();
	TestSaveData();
	TestDialogs();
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
