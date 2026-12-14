// Test of the last KytyPS5 libraries in a commercial game's import list (NHL's), for the KytyPS5
// web proof of concept. Like media_test.c, it calls the web build's functions by NID and checks
// them against KytyPS5's src/libs:
//
// - Acm (acm.cpp): context and batch ids, and how each job moves its batch on.
// - AudioIn (audio.cpp): port checks, silence from a port without a microphone, and the pacing.
// - Http2 (libHttp2.cpp): contexts, templates and requests with their options, sending that times
//   out, and the asynchronous calls with their user events.
// - Share (libShare.cpp), ContentExport (libs.cpp) and ConvertKeycode (libConvertKeycode.cpp).
// - Ime (ime.cpp): opening checks, the text in the game's buffers, events handed to the game's
//   handler by ImeUpdate, and the hardware keyboard.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs misc_test.elf). Every check prints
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

static int  g_checks, g_failed;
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
#define A(x) ((u64)(x))
#define C0(n)                   K(n)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)                K(n)(A(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)             K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)          K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d)       K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0)
#define C5(n, a, b, c, d, e)    K(n)(A(a), A(b), A(c), A(d), A(e), 0, 0, 0)
#define C6(n, a, b, c, d, e, f) K(n)(A(a), A(b), A(c), A(d), A(e), A(f), 0, 0)

#define PROCESS_TIME  "4J2sUJmuHZQ" // sceKernelGetProcessTime, in microseconds
#define CREATE_EQUEUE "D0OdFMjp46I"
#define WAIT_EQUEUE   "fzyMKs9kim0"
#define ADD_USER      "4R6-OvI2cEA"

// ============================================================================================
// Acm
// ============================================================================================

#define ACM_CONTEXT_CREATE  "ZIXln2K3XMk"
#define ACM_CONTEXT_DESTROY "jBgBjAj02R8"
#define ACM_START_BUFFER    "tW9W+CAG4FE"
#define ACM_START_BUFFERS   "8fe55ktlNVo"
#define ACM_WAIT            "RLN3gRlXJLE"
#define ACM_NOTIFICATION    "r7z5YQFZo+U"
#define ACM_PRIORITY        "GTfJ64qFCPw"
#define ACM_REVERB_INPUT    "u70oWo92SYQ"
#define ACM_REVERB_IR       "9nLbWmRDpa8"
#define ACM_FFT             "KovqaFbmtsM"
#define ACM_IFFT            "DR-ZCmvVR9Q"
#define ACM_PANNER          "LA4RCNKnFjg"
#define EINVAL_KERNEL       0x80020016

struct AcmBatchInfo {
	void* buffer;
	u64   offset;
	u64   buffer_size;
};

static u8 g_batch_buffer[4096];

static void TestAcm(void) {
	u32 context = 0, batch = 0;
	u32 error[8];
	EXPECT_INT("context, no output", C1(ACM_CONTEXT_CREATE, 0), EINVAL_KERNEL);
	EXPECT_INT("context", C1(ACM_CONTEXT_CREATE, &context), 0);
	EXPECT_EQ("first context id", context, 1);
	EXPECT_INT("second context", C1(ACM_CONTEXT_CREATE, &context), 0);
	EXPECT_EQ("second context id", context, 2);
	EXPECT_INT("destroy", C1(ACM_CONTEXT_DESTROY, context), 0);

	memset(error, 0xee, sizeof(error));
	EXPECT_INT("start buffer, no batch", C5(ACM_START_BUFFER, context, g_batch_buffer, 64, error, 0), EINVAL_KERNEL);
	EXPECT_INT("start buffer", C5(ACM_START_BUFFER, context, g_batch_buffer, 64, error, &batch), 0);
	EXPECT("batch error cleared", error[0] == 0 && error[7] == 0);
	EXPECT_EQ("first batch id", batch, 1);
	EXPECT_INT("start buffers, no infos", C5(ACM_START_BUFFERS, context, 1, 0, 0, &batch), EINVAL_KERNEL);
	EXPECT_INT("start buffers, no batch", C5(ACM_START_BUFFERS, context, 0, 0, 0, 0), EINVAL_KERNEL);
	EXPECT_INT("start no buffers", C5(ACM_START_BUFFERS, context, 0, 0, 0, &batch), 0);
	EXPECT_EQ("second batch id", batch, 2);
	EXPECT_INT("wait", C3(ACM_WAIT, context, batch, 100), 0);

	struct AcmBatchInfo info = {g_batch_buffer, 0, 2000};
	EXPECT_INT("job priority", C2(ACM_PRIORITY, &info, 3), 0);
	EXPECT_EQ("priority takes no room", info.offset, 0);
	EXPECT_INT("notification", C1(ACM_NOTIFICATION, &info), 0);
	EXPECT_EQ("a notification takes 32 bytes", info.offset, 32);
	EXPECT_INT("reverb, shared input", C1(ACM_REVERB_INPUT, &info), 0);
	EXPECT_EQ("a reverb takes 1024 bytes", info.offset, 1056);
	EXPECT_INT("reverb, shared response", C1(ACM_REVERB_IR, &info), 0);
	EXPECT_EQ("the offset stops at the end", info.offset, 2000);
	struct AcmBatchInfo next = {g_batch_buffer, 0, 4096};
	EXPECT_INT("FFT", C1(ACM_FFT, &next), 0);
	EXPECT_EQ("an FFT takes 256 bytes", next.offset, 256);
	EXPECT_INT("inverse FFT", C1(ACM_IFFT, &next), 0);
	EXPECT_EQ("an inverse FFT takes 256 bytes", next.offset, 512);
	EXPECT_INT("panner", C1(ACM_PANNER, &next), 0);
	EXPECT_EQ("a panner takes 512 bytes", next.offset, 1024);
	struct AcmBatchInfo empty = {0, 5, 4096};
	EXPECT_INT("FFT without a buffer", C1(ACM_FFT, &empty), 0);
	EXPECT_EQ("without a buffer nothing moves", empty.offset, 5);
	EXPECT_INT("FFT without batch info", C1(ACM_FFT, 0), 0);
}

// ============================================================================================
// AudioIn
// ============================================================================================

#define AUDIO_IN_OPEN    "5NE8Sjc7VC8"
#define AUDIO_IN_HQ_OPEN "nya-R5gDYhM"
#define AUDIO_IN_CLOSE   "Jh6WbHhnI68"
#define AUDIO_IN_INPUT   "LozEOU8+anM"
#define AUDIO_IN_SILENT  "BohEAQ7DlUE"

#define AIN_HANDLE 0x80260101
#define AIN_SIZE   0x80260102
#define AIN_FREQ   0x80260103
#define AIN_TYPE   0x80260104
#define AIN_PARAM  0x80260106
#define AIN_FULL   0x80260107

static u8 g_samples[4096];

static void TestAudioIn(void) {
	EXPECT_INT("open, type 2", C6(AUDIO_IN_OPEN, 1000, 2, 0, 256, 16000, 1), AIN_TYPE);
	EXPECT_INT("open, index 1", C6(AUDIO_IN_OPEN, 1000, 0, 1, 256, 16000, 1), AIN_PARAM);
	EXPECT_INT("open, 200 samples", C6(AUDIO_IN_OPEN, 1000, 0, 0, 200, 16000, 1), AIN_SIZE);
	EXPECT_INT("open, 44.1 kHz", C6(AUDIO_IN_OPEN, 1000, 0, 0, 256, 44100, 1), AIN_FREQ);
	EXPECT_INT("open, format 3", C6(AUDIO_IN_OPEN, 1000, 0, 0, 256, 16000, 3), AIN_PARAM);
	EXPECT_INT("Hq open, 256 samples", C6(AUDIO_IN_HQ_OPEN, 1000, 1, 0, 256, 48000, 0x12), AIN_SIZE);
	EXPECT_INT("Hq open, 16 kHz", C6(AUDIO_IN_HQ_OPEN, 1000, 1, 0, 128, 16000, 0x12), AIN_FREQ);
	const int voice = (int)C6(AUDIO_IN_OPEN, 1000, 0, 0, 256, 16000, 1); // 16-bit mono, 16 ms blocks
	EXPECT_INT("open", voice, 1);
	const int hq = (int)C6(AUDIO_IN_HQ_OPEN, 1000, 1, 0, 128, 48000, 0x12); // float stereo
	EXPECT_INT("Hq open", hq, 2);

	EXPECT_INT("silent state: no device", C1(AUDIO_IN_SILENT, voice), 1);
	EXPECT_INT("silent state, handle 0", C1(AUDIO_IN_SILENT, 0), AIN_HANDLE);
	EXPECT_INT("silent state, handle 9", C1(AUDIO_IN_SILENT, 9), AIN_HANDLE);
	EXPECT_INT("silent state, unused port", C1(AUDIO_IN_SILENT, 3), AIN_HANDLE);

	memset(g_samples, 0x55, sizeof(g_samples));
	const u64 t0 = C0(PROCESS_TIME);
	EXPECT_INT("input", C2(AUDIO_IN_INPUT, voice, g_samples), 256);
	const u64 t1 = C0(PROCESS_TIME);
	EXPECT("silence", g_samples[0] == 0 && g_samples[511] == 0 && g_samples[512] == 0x55);
	EXPECT("the first input doesn't wait", t1 - t0 < 8000);
	EXPECT_INT("second input", C2(AUDIO_IN_INPUT, voice, g_samples), 256);
	const u64 t2 = C0(PROCESS_TIME);
	EXPECT("the second input waits for its block", t2 - t0 >= 15000 && t2 - t0 < 500000);
	EXPECT_INT("input without a buffer", C2(AUDIO_IN_INPUT, voice, 0), 0);
	const u64 t3 = C0(PROCESS_TIME);
	EXPECT("an input without a buffer waits too", t3 - t0 >= 31000 && t3 - t0 < 600000);
	EXPECT_INT("input after one without a buffer", C2(AUDIO_IN_INPUT, voice, g_samples), 256);
	EXPECT("which starts the pacing over", C0(PROCESS_TIME) - t3 < 8000);

	memset(g_samples, 0x55, sizeof(g_samples));
	const u64 h0 = C0(PROCESS_TIME);
	EXPECT_INT("Hq input", C2(AUDIO_IN_INPUT, hq, g_samples), 128);
	const u64 h1 = C0(PROCESS_TIME);
	EXPECT("Hq silence", g_samples[0] == 0 && g_samples[1023] == 0 && g_samples[1024] == 0x55);
	EXPECT("an Hq input waits a block", h1 - h0 >= 2600 && h1 - h0 < 400000);
	EXPECT_INT("Hq input without a buffer", C2(AUDIO_IN_INPUT, hq, 0), 0);
	EXPECT("which doesn't wait", C0(PROCESS_TIME) - h1 < 8000);

	EXPECT_INT("input, handle 0", C2(AUDIO_IN_INPUT, 0, g_samples), AIN_HANDLE);
	EXPECT_INT("close", C1(AUDIO_IN_CLOSE, hq), 0);
	EXPECT_INT("close again", C1(AUDIO_IN_CLOSE, hq), AIN_HANDLE);
	EXPECT_INT("input, closed", C2(AUDIO_IN_INPUT, hq, g_samples), AIN_HANDLE);
	int handles[8], n = 0;
	for (int i = 0; i < 8; i++) {
		const int h = (int)C6(AUDIO_IN_OPEN, 1000, 1, 0, 128, 48000, 0x10);
		if (h > 0) handles[n++] = h;
	}
	EXPECT_INT("seven more ports", n, 7);
	EXPECT_INT("the reused port", handles[0], 2);
	EXPECT_INT("all ports in use", C6(AUDIO_IN_OPEN, 1000, 1, 0, 128, 48000, 0x10), AIN_FULL);
	for (int i = 0; i < n; i++) C1(AUDIO_IN_CLOSE, handles[i]);
	EXPECT_INT("close the first", C1(AUDIO_IN_CLOSE, voice), 0);
}

// ============================================================================================
// Http2
// ============================================================================================

#define H2_INIT              "3JCe3lCbQ8A"
#define H2_TERM              "YiBUtz-pGkc"
#define H2_POOL_STATS        "otUQuZa-mv0"
#define H2_CREATE_TEMPLATE   "+wCt7fCijgk"
#define H2_DELETE_TEMPLATE   "pDom5-078DA"
#define H2_CREATE_REQUEST    "mmyOCxQMVYQ"
#define H2_ADD_HEADER        "nrPfOE8TQu0"
#define H2_CONTENT_LENGTH    "FSAFOzi0FpM"
#define H2_AUTH              "jjFahkBPCYs"
#define H2_AUTO_REDIRECT     "b9AvoIaOuHI"
#define H2_GZIP              "uRosf8GQbHQ"
#define H2_SSL_DISABLE       "B37SruheQ5Y"
#define H2_SSL_ENABLE        "EWcwMpbr5F8"
#define H2_REDIRECT_CALLBACK "BJgi0CH7al4"
#define H2_RECV_TIMEOUT      "izvHhqgDt44"
#define H2_SEND_TIMEOUT      "XPtW45xiLHk"
#define H2_CONNECT_TIMEOUT   "-HIO4VT87v8"
#define H2_WAIT_TIMEOUT      "n8hMLe31OPA"
#define H2_RESOLVE_TIMEOUT   "ACjtE27aErY"
#define H2_RESOLVE_RETRY     "Gcjh+CisAZM"
#define H2_TIMEOUT           "VYMxTcBqSE0"
#define H2_SSL_CALLBACK      "YrWX+DhPHQY"
#define H2_SEND              "rbqZig38AT8"
#define H2_SEND_ASYNC        "A+NVAFu4eCg"
#define H2_CONTENT_LENGTH_OF "o0DBQpFE13o"
#define H2_STATUS            "9XYJwCf3lEA"
#define H2_HEADERS           "-rdXUi2XW90"
#define H2_READ              "QygCNNmbGss"
#define H2_READ_ASYNC        "bGN-6zbo7ms"
#define H2_DELETE_REQUEST    "c8D9qIjo8EY"
#define H2_WAIT_ASYNC        "MOp-AUhdfi8"

#define H2_INVALID_ID  0x817B1100
#define H2_BEFORE_SEND 0x817B1065
#define H2_TIMEOUT_ERR 0x817B1068
#define H2_NULL        0x817B1225
#define H2_VALUE       0x817B11FE

struct TriggerArgs {
	u64   eq;
	int   uniq_id;
	u8    padding[4];
	void* udata;
	void* reserved;
};
struct AsyncResult {
	int   event_type;
	int   req_id;
	int   result;
	u8    padding[4];
	void* reserved;
};

static void TestHttp2(void) {
	const char* url = "https://example.com/news";
	EXPECT_INT("init", C4(H2_INIT, 0, 0, 65536, 4), 1);
	EXPECT_INT("init again", C4(H2_INIT, 0, 0, 1024, 1), 2);
	u64 stats[4];
	memset(stats, 0xee, sizeof(stats));
	EXPECT_INT("pool stats, no output", C2(H2_POOL_STATS, 1, 0), H2_VALUE);
	EXPECT_INT("pool stats, context 99", C2(H2_POOL_STATS, 99, stats), H2_INVALID_ID);
	EXPECT_INT("pool stats", C2(H2_POOL_STATS, 1, stats), 0);
	EXPECT("pool stats values", stats[0] == 65536 && stats[1] == 0 && stats[2] == 0 && stats[3] == 0);

	EXPECT_INT("template, context 99", C4(H2_CREATE_TEMPLATE, 99, "Game/1.0", 2, 0), H2_INVALID_ID);
	EXPECT_INT("template", C4(H2_CREATE_TEMPLATE, 1, "Game/1.0", 2, 0), 1);
	EXPECT_INT("template on the second context", C4(H2_CREATE_TEMPLATE, 2, 0, 2, 1), 2);

	EXPECT_INT("request, no method", C4(H2_CREATE_REQUEST, 1, 0, url, 0), H2_NULL);
	EXPECT_INT("request, no URL", C4(H2_CREATE_REQUEST, 1, "GET", 0, 0), H2_NULL);
	EXPECT_INT("request, template 99", C4(H2_CREATE_REQUEST, 99, "GET", url, 0), H2_INVALID_ID);
	EXPECT_INT("request", C4(H2_CREATE_REQUEST, 1, "GET", url, 0), 1);
	EXPECT_INT("second request", C4(H2_CREATE_REQUEST, 1, "POST", url, 10), 2);
	EXPECT_INT("request on the second template", C4(H2_CREATE_REQUEST, 2, "GET", url, 0), 3);

	EXPECT_INT("header, no name", C4(H2_ADD_HEADER, 1, 0, "v", 0), H2_NULL);
	EXPECT_INT("header, request 99", C4(H2_ADD_HEADER, 99, "Accept", "*/*", 0), H2_INVALID_ID);
	EXPECT_INT("header", C4(H2_ADD_HEADER, 1, "Accept", "*/*", 0), 0);
	EXPECT_INT("content length, request 99", C2(H2_CONTENT_LENGTH, 99, 5), H2_INVALID_ID);
	EXPECT_INT("content length", C2(H2_CONTENT_LENGTH, 1, 5), 0);

	static const char* const kSetters[] = {H2_AUTH, H2_AUTO_REDIRECT, H2_GZIP, H2_SSL_DISABLE, H2_SSL_ENABLE,
	                                       H2_REDIRECT_CALLBACK, H2_RECV_TIMEOUT, H2_SEND_TIMEOUT,
	                                       H2_CONNECT_TIMEOUT, H2_WAIT_TIMEOUT, H2_RESOLVE_TIMEOUT, H2_TIMEOUT,
	                                       H2_SSL_CALLBACK};
	int set_ok = 0, set_bad = 0;
	for (unsigned i = 0; i < sizeof(kSetters) / sizeof(kSetters[0]); i++) {
		set_ok += C3(kSetters[i], 1, 1000, 0) == 0;          // a request
		set_ok += C3(kSetters[i], 2, 1000, 0) == 0;          // a request and a template
		set_bad += (u32)C3(kSetters[i], 50, 1000, 0) == H2_INVALID_ID;
	}
	EXPECT_INT("options set on requests and templates", set_ok, 26);
	EXPECT_INT("options on unknown ids", set_bad, 13);
	EXPECT_INT("resolve retry takes any id", C2(H2_RESOLVE_RETRY, 50, 3), 0);

	int code = 7, result = 7;
	u64 length = 7;
	EXPECT_INT("status, no output", C2(H2_STATUS, 1, 0), H2_NULL);
	EXPECT_INT("status before sending", C2(H2_STATUS, 1, &code), H2_BEFORE_SEND);
	EXPECT_EQ("status code cleared", code, 0);
	code = 7;
	EXPECT_INT("status, request 99", C2(H2_STATUS, 99, &code), H2_INVALID_ID);
	EXPECT_EQ("status code cleared for an unknown request", code, 0);
	EXPECT_INT("content length, no result", C3(H2_CONTENT_LENGTH_OF, 1, 0, &length), H2_NULL);
	EXPECT_INT("content length before sending", C3(H2_CONTENT_LENGTH_OF, 1, &result, &length), H2_BEFORE_SEND);
	EXPECT("content length result", result == -1 && length == 0);
	result = 7;
	EXPECT_INT("content length, request 99", C3(H2_CONTENT_LENGTH_OF, 99, &result, &length), H2_INVALID_ID);
	EXPECT_EQ("content length result for an unknown request", result, 0);
	u64 header = 7, header_size = 7;
	EXPECT_INT("headers before sending", C3(H2_HEADERS, 1, &header, &header_size), H2_BEFORE_SEND);
	EXPECT("headers cleared", header == 0 && header_size == 0);
	EXPECT_INT("headers, no size", C3(H2_HEADERS, 1, &header, 0), H2_NULL);
	u8 data[16];
	EXPECT_INT("read before sending", C3(H2_READ, 1, data, sizeof(data)), H2_BEFORE_SEND);
	EXPECT_INT("read, no buffer", C3(H2_READ, 1, 0, 10), H2_NULL);
	EXPECT_INT("read nothing", C3(H2_READ, 1, 0, 0), H2_BEFORE_SEND);

	EXPECT_INT("send, no data", C3(H2_SEND, 1, 0, 5), H2_NULL);
	EXPECT_INT("send, request 99", C3(H2_SEND, 99, 0, 0), H2_INVALID_ID);
	EXPECT_INT("send: nothing answers", C3(H2_SEND, 1, 0, 0), H2_TIMEOUT_ERR);
	EXPECT_INT("status after sending", C2(H2_STATUS, 1, &code), H2_TIMEOUT_ERR);
	EXPECT_INT("read after sending", C3(H2_READ, 1, data, sizeof(data)), H2_TIMEOUT_ERR);

	// The asynchronous calls finish at once and fire the user event.
	u64 eq = 0;
	u8  ev[32 * 2];
	int n = 0;
	EXPECT_INT("event queue", C2(CREATE_EQUEUE, &eq, "http2"), 0);
	EXPECT_INT("user event", C2(ADD_USER, eq, 7), 0);
	struct TriggerArgs  trigger = {eq, 7, {0}, (void*)0x1234, 0};
	struct AsyncResult  async;
	EXPECT_INT("async send, no data", C5(H2_SEND_ASYNC, 3, 0, 5, &trigger, 0), H2_NULL);
	EXPECT_INT("async send", C5(H2_SEND_ASYNC, 3, 0, 0, &trigger, 0), 0);
	EXPECT_INT("wait for the event", C5(WAIT_EQUEUE, eq, ev, 2, &n, 0), 0);
	EXPECT("the user event", n == 1 && *(u64*)ev == 7 && *(short*)(ev + 8) == -11 && *(u64*)(ev + 24) == 0x1234);
	memset(&async, 0xee, sizeof(async));
	EXPECT_INT("async result, no output", C4(H2_WAIT_ASYNC, 3, 0, 0, 0), H2_NULL);
	EXPECT_INT("async result, request 99", C4(H2_WAIT_ASYNC, 99, &async, 0, 0), H2_INVALID_ID);
	EXPECT_INT("async result", C4(H2_WAIT_ASYNC, 3, &async, 0, 0), 0);
	EXPECT("send result", async.event_type == 0 && async.req_id == 3 && (u32)async.result == H2_TIMEOUT_ERR &&
	                          async.reserved == 0);
	trigger.udata = (void*)0x5678;
	EXPECT_INT("async read", C5(H2_READ_ASYNC, 3, data, sizeof(data), &trigger, 0), 0);
	EXPECT_INT("wait for the read", C5(WAIT_EQUEUE, eq, ev, 2, &n, 0), 0);
	EXPECT("the read's event", n == 1 && *(u64*)(ev + 24) == 0x5678);
	EXPECT_INT("read result", C4(H2_WAIT_ASYNC, 3, &async, 0, 0), 0);
	EXPECT("read result values", async.event_type == 1 && (u32)async.result == H2_TIMEOUT_ERR);
	EXPECT_INT("async read without an event", C5(H2_READ_ASYNC, 2, data, sizeof(data), 0, 0), 0);
	EXPECT_INT("its result", C4(H2_WAIT_ASYNC, 2, &async, 0, 0), 0);
	EXPECT("not sent: before send", async.event_type == 1 && async.req_id == 2 && (u32)async.result == H2_BEFORE_SEND);

	EXPECT_INT("delete request", C1(H2_DELETE_REQUEST, 1), 0);
	EXPECT_INT("delete request again", C1(H2_DELETE_REQUEST, 1), H2_INVALID_ID);
	EXPECT_INT("delete template", C1(H2_DELETE_TEMPLATE, 1), 0);
	EXPECT_INT("its requests are gone", C2(H2_STATUS, 2, &code), H2_INVALID_ID);
	EXPECT_INT("delete template again", C1(H2_DELETE_TEMPLATE, 1), H2_INVALID_ID);
	EXPECT_INT("term, context 99", C1(H2_TERM, 99), H2_INVALID_ID);
	EXPECT_INT("term", C1(H2_TERM, 2), 0);
	EXPECT_INT("its templates are gone", C1(H2_DELETE_TEMPLATE, 2), H2_INVALID_ID);
	EXPECT_INT("and their requests", C2(H2_STATUS, 3, &code), H2_INVALID_ID);
	EXPECT_INT("term the first", C1(H2_TERM, 1), 0);
	EXPECT_INT("term again", C1(H2_TERM, 1), H2_INVALID_ID);
	EXPECT_INT("ids go on", C4(H2_INIT, 0, 0, 1024, 1), 3);
	C1(H2_TERM, 3);
}

// ============================================================================================
// Share, ContentExport and ConvertKeycode
// ============================================================================================

#define SHARE_INVALID       0x81960002
#define SHARE_NOT_SUPPORTED 0x81960007

static void TestShare(void) {
	static const char* const kCaptures[] = {"ErH6tKS7fzE", "GQTObcITIXI", "4jt8pMDudgk", "AcDNpEpoT9U"};
	EXPECT_INT("Share initialize", C3("nBDD66kiFW8", 0x100000, 700, 0), 0);
	for (int i = 0; i < 4; i++) {
		int req = 5;
		EXPECT_INT("capture: not supported", C2(kCaptures[i], 0, &req), SHARE_NOT_SUPPORTED);
		EXPECT_INT("capture: no request", req, -1);
		EXPECT_INT("capture without a request id", C2(kCaptures[i], 0, 0), SHARE_NOT_SUPPORTED);
	}
	EXPECT_INT("share menu", C1("8qAJ0Jd58-Q", "content"), SHARE_NOT_SUPPORTED);
	EXPECT_INT("register callback", C2("Sygnk9dr5WQ", 0x1000, 0), 0);
	EXPECT_INT("unregister callback", C1("KnsfHKmZqFA", 0x1000), 0);
	EXPECT_INT("overlay image", C4("T64o-315wbg", "/app0/overlay.png", 0, 0, 0), 0);
	EXPECT_INT("capture source, no features", C2("kCurUZVFqcI", 0, 0), SHARE_INVALID);
	EXPECT_INT("capture source", C2("kCurUZVFqcI", 1, 0), 0);
	EXPECT_INT("permit, no features", C1("YBiIdcDPrxs", 0), SHARE_INVALID);
	EXPECT_INT("permit", C1("YBiIdcDPrxs", 3), 0);
	EXPECT_INT("prohibit, no features", C1("5wjxESwX68I", 0), SHARE_INVALID);
	EXPECT_INT("prohibit", C1("5wjxESwX68I", 1), 0);
	EXPECT_INT("content param, null", C1("7QZtURYnXG4", 0), SHARE_INVALID);
	EXPECT_INT("content param", C1("7QZtURYnXG4", "{}"), 0);
	EXPECT_INT("title param, null", C1("ORspsWDXPps", 0), SHARE_INVALID);
	EXPECT_INT("title param", C1("ORspsWDXPps", "NHL"), 0);
	u8 status[16];
	memset(status, 0xee, sizeof(status));
	EXPECT_INT("current status, no feature", C2("QNop2YAtIDE", 0, status), SHARE_INVALID);
	EXPECT_INT("current status, no output", C2("QNop2YAtIDE", 1, 0), SHARE_INVALID);
	EXPECT_INT("current status", C2("QNop2YAtIDE", 1, status), 0);
	EXPECT("current status cleared", status[0] == 0 && status[15] == 0);
	u32 running = 5;
	EXPECT_INT("running status, no output", C1("crFxyW3HdK0", 0), SHARE_INVALID);
	EXPECT_INT("running status", C1("crFxyW3HdK0", &running), 0);
	EXPECT_EQ("nothing running", running, 0);
	EXPECT_INT("Share terminate", C0("0IL1keINExQ"), 0);

	u64 export_param[6] = {0x1000, 0x2000, 0, 65536, 0, 0};
	EXPECT_INT("ContentExport init, null", C1("0GnN4QCgIfs", 0), 0x809D3016);
	EXPECT_INT("ContentExport init", C1("0GnN4QCgIfs", export_param), 0);

	u32 type = 9;
	EXPECT_INT("keyboard type, no output", C2("mUuUOWI-C+0", 1000, 0), 0x80bc0031);
	EXPECT_INT("keyboard type, user -1", C2("mUuUOWI-C+0", -1, &type), 0x80bc0010);
	EXPECT_INT("keyboard type", C2("mUuUOWI-C+0", 1000, &type), 0);
	EXPECT_EQ("keyboard type value", type, 0);
}

// ============================================================================================
// Ime
// ============================================================================================

#define IME_PARAM_INIT     "WmYDzdC4EHI"
#define IME_PANEL_SIZE     "ziPDcIjO0Vk"
#define IME_OPEN           "RPydv-Jr1bc"
#define IME_UPDATE         "-4GCfYdNF1s"
#define IME_CLOSE          "TmVP8LzcFcY"
#define IME_SET_TEXT       "ieCNrVrzKd4"
#define IME_SET_CARET      "WLxUN2WMim8"
#define IME_SET_GEOMETRY   "TXYHFRuL8UY"
#define IME_KB_OPEN        "eaFXjfJv3xs"
#define IME_KB_CLOSE       "PMVehSlfZ94"
#define IME_KB_RESOURCE_ID "dKadqZFgKKQ"
#define IME_KB_INFO        "VkqLPArfFdc"
#define IME_KB_SET_MODE    "ua+13Hk9kKs"

#define IME_BUSY          0x80bc0001
#define IME_NOT_OPENED    0x80bc0002
#define IME_CONNECTION    0x80bc0004
#define IME_TEXT          0x80bc0006
#define IME_USER_ID       0x80bc0010
#define IME_TYPE          0x80bc0011
#define IME_LANGUAGES     0x80bc0012
#define IME_ENTER_LABEL   0x80bc0013
#define IME_INPUT_METHOD  0x80bc0014
#define IME_OPTION        0x80bc0015
#define IME_MAX_LENGTH    0x80bc0016
#define IME_TEXT_BUFFER   0x80bc0017
#define IME_POSX          0x80bc0018
#define IME_POSY          0x80bc0019
#define IME_HALIGN        0x80bc001a
#define IME_VALIGN        0x80bc001b
#define IME_EXTENDED      0x80bc001c
#define IME_WORK          0x80bc0020
#define IME_HANDLER       0x80bc0022
#define IME_NO_RESOURCE   0x80bc0023
#define IME_MODE          0x80bc0024
#define IME_PARAM         0x80bc0030
#define IME_ADDRESS       0x80bc0031
#define IME_RESERVED      0x80bc0032

struct ImeParam {
	int   user_id;
	u32   type;
	u64   supported_languages;
	u32   enter_label;
	u32   input_method;
	void* filter;
	u32   option;
	u32   max_text_length;
	u16*  input_text_buffer;
	float posx;
	float posy;
	u32   horizontal_alignment;
	u32   vertical_alignment;
	void* work;
	void* arg;
	void* handler;
	u8    reserved[8];
};
struct ImeExtended {
	u32         option;
	u8          colors[9][4];
	u32         priority;
	const char* dictionary;
	void*       filter;
	u32         disable_device;
	u32         ext_keyboard_mode;
	u8          reserved[60];
};
struct ImeKeyboardParam {
	u32   option;
	u8    reserved1[4];
	void* arg;
	void* handler;
	u8    reserved2[8];
};
struct ImeEvent {
	u32 id;
	u32 pad;
	u8  param[64];
};

// What the handlers were given.
static int  g_event_count;
static u32  g_event_ids[8];
static u64  g_event_args[8];
static u8   g_event_params[8][64];
static void ImeHandler(void* arg, const struct ImeEvent* e) {
	if (g_event_count < 8) {
		g_event_ids[g_event_count]  = e->id;
		g_event_args[g_event_count] = (u64)arg;
		memcpy(g_event_params[g_event_count], e->param, 64);
	}
	g_event_count++;
}
static void OtherHandler(void* arg, const struct ImeEvent* e) {
	(void)arg;
	(void)e;
}

static u16 g_text[64];
static u16 g_work[10240] __attribute__((aligned(16)));

static void SetText16(u16* out, const char* s) {
	while (*s) *out++ = (u16)*s++;
	*out = 0;
}
static int Text16Is(const u16* t, const char* s) {
	while (*s) {
		if (*t++ != (u16)*s++) return 0;
	}
	return *t == 0;
}
static float FloatAt(const u8* p) {
	float f;
	memcpy(&f, p, 4);
	return f;
}
static u32 U32At(const u8* p) {
	u32 v;
	memcpy(&v, p, 4);
	return v;
}

static void GoodParam(struct ImeParam* p) {
	memset(p, 0, sizeof(*p));
	p->user_id           = 1000;
	p->max_text_length   = 16;
	p->input_text_buffer = g_text;
	p->posx              = 100.0f;
	p->posy              = 200.0f;
	p->work              = g_work;
	p->arg               = (void*)0xabc;
	p->handler           = (void*)ImeHandler;
	SetText16(g_text, "Hi");
}

static void TestIme(void) {
	struct ImeParam    p;
	struct ImeExtended ext;
	u32                w = 0, h = 0;
	EXPECT_EQ("parameter size", sizeof(p), 0x60);
	EXPECT_EQ("extended size", sizeof(ext), 0x88);

	memset(&p, 0xcc, sizeof(p));
	EXPECT_INT("param init", C1(IME_PARAM_INIT, &p), 0);
	EXPECT("param init values", p.user_id == -1 && p.type == 0 && p.work == 0 && p.handler == 0 && p.reserved[7] == 0);
	EXPECT_INT("param init, null", C1(IME_PARAM_INIT, 0), 0);

	GoodParam(&p);
	EXPECT_INT("panel size, no param", C3(IME_PANEL_SIZE, 0, &w, &h), IME_ADDRESS);
	EXPECT_INT("panel size, no height", C3(IME_PANEL_SIZE, &p, &w, 0), IME_ADDRESS);
	EXPECT_INT("panel size", C3(IME_PANEL_SIZE, &p, &w, &h), 0);
	EXPECT("panel size values", w == 793 && h == 408);
	p.type = 4;
	C3(IME_PANEL_SIZE, &p, &w, &h);
	EXPECT("number panel size", w == 370 && h == 402);
	p.type   = 0;
	p.option = 0x4000;
	C3(IME_PANEL_SIZE, &p, &w, &h);
	EXPECT("4K panel size", w == 1586 && h == 816);
	p.type = 5;
	EXPECT_INT("panel size, type 5", C3(IME_PANEL_SIZE, &p, &w, &h), IME_TYPE);
	p.type   = 0;
	p.option = 0x8000;
	EXPECT_INT("panel size, option 0x8000", C3(IME_PANEL_SIZE, &p, &w, &h), IME_OPTION);

	// Each check of Open, in KytyPS5's order.
	EXPECT_INT("open, no param", C2(IME_OPEN, 0, 0), IME_ADDRESS);
	GoodParam(&p);
	p.user_id = -1;
	EXPECT_INT("open, user -1", C2(IME_OPEN, &p, 0), IME_USER_ID);
	p.user_id = 0xff;
	EXPECT_INT("open, user 0xff", C2(IME_OPEN, &p, 0), IME_USER_ID);
	GoodParam(&p);
	p.type = 5;
	EXPECT_INT("open, type 5", C2(IME_OPEN, &p, 0), IME_TYPE);
	GoodParam(&p);
	p.supported_languages = 0x200000;
	EXPECT_INT("open, languages", C2(IME_OPEN, &p, 0), IME_LANGUAGES);
	GoodParam(&p);
	p.enter_label = 4;
	EXPECT_INT("open, enter label 4", C2(IME_OPEN, &p, 0), IME_ENTER_LABEL);
	GoodParam(&p);
	p.input_method = 1;
	EXPECT_INT("open, input method 1", C2(IME_OPEN, &p, 0), IME_INPUT_METHOD);
	GoodParam(&p);
	p.option = 0x400;
	EXPECT_INT("open, option 0x400", C2(IME_OPEN, &p, 0), IME_OPTION);
	GoodParam(&p);
	p.option = 5; // multiline password
	EXPECT_INT("open, multiline password", C2(IME_OPEN, &p, 0), IME_PARAM);
	p.option = 4; // a password of any text
	EXPECT_INT("open, password of any text", C2(IME_OPEN, &p, 0), IME_PARAM);
	GoodParam(&p);
	p.max_text_length = 0;
	EXPECT_INT("open, length 0", C2(IME_OPEN, &p, 0), IME_MAX_LENGTH);
	p.max_text_length = 2049;
	EXPECT_INT("open, length 2049", C2(IME_OPEN, &p, 0), IME_MAX_LENGTH);
	GoodParam(&p);
	p.input_text_buffer = 0;
	EXPECT_INT("open, no text buffer", C2(IME_OPEN, &p, 0), IME_TEXT_BUFFER);
	GoodParam(&p);
	p.posx = 1920.0f;
	EXPECT_INT("open, x 1920", C2(IME_OPEN, &p, 0), IME_POSX);
	p.posx = -1.0f;
	EXPECT_INT("open, x -1", C2(IME_OPEN, &p, 0), IME_POSX);
	GoodParam(&p);
	p.posy = 1080.0f;
	EXPECT_INT("open, y 1080", C2(IME_OPEN, &p, 0), IME_POSY);
	GoodParam(&p);
	p.horizontal_alignment = 3;
	EXPECT_INT("open, alignment 3", C2(IME_OPEN, &p, 0), IME_HALIGN);
	GoodParam(&p);
	p.vertical_alignment = 3;
	EXPECT_INT("open, vertical alignment 3", C2(IME_OPEN, &p, 0), IME_VALIGN);
	GoodParam(&p);
	memset(&ext, 0, sizeof(ext));
	ext.option = 1;
	EXPECT_INT("open, extended option 1", C2(IME_OPEN, &p, &ext), IME_EXTENDED);
	ext.option   = 0;
	ext.priority = 4;
	EXPECT_INT("open, extended priority 4", C2(IME_OPEN, &p, &ext), IME_EXTENDED);
	ext.priority    = 0;
	ext.reserved[9] = 1;
	EXPECT_INT("open, extended reserved", C2(IME_OPEN, &p, &ext), IME_EXTENDED);
	ext.reserved[9] = 0;
	p.work          = 0;
	EXPECT_INT("open, no work", C2(IME_OPEN, &p, &ext), IME_WORK);
	p.work = (u8*)g_work + 2;
	EXPECT_INT("open, misaligned work", C2(IME_OPEN, &p, &ext), IME_WORK);
	GoodParam(&p);
	p.handler = 0;
	EXPECT_INT("open, no handler", C2(IME_OPEN, &p, 0), IME_HANDLER);
	GoodParam(&p);
	p.reserved[3] = 1;
	EXPECT_INT("open, reserved", C2(IME_OPEN, &p, 0), IME_RESERVED);
	GoodParam(&p);
	p.input_text_buffer = g_work + 100;
	EXPECT_INT("open, text in the work area", C2(IME_OPEN, &p, 0), IME_PARAM);
	GoodParam(&p);
	SetText16(g_text, "This text is too long");
	EXPECT_INT("open, text longer than the IME", C2(IME_OPEN, &p, 0), IME_TEXT);
	SetText16(g_text, "a\nb");
	EXPECT_INT("open, line break", C2(IME_OPEN, &p, 0), IME_TEXT);
	g_text[0] = 0xdc00;
	g_text[1] = 0;
	EXPECT_INT("open, lone low surrogate", C2(IME_OPEN, &p, 0), IME_TEXT);

	// Opening: the text goes to the work area and back to the game's buffer, and the open event
	// waits for ImeUpdate.
	GoodParam(&p);
	memset(g_work, 0xcc, sizeof(g_work));
	memset(&ext, 0, sizeof(ext));
	EXPECT_INT("update before opening", C1(IME_UPDATE, ImeHandler), IME_NOT_OPENED);
	EXPECT_INT("open", C2(IME_OPEN, &p, &ext), 0);
	EXPECT("work area holds the text", Text16Is(g_work, "Hi") && g_work[100] == 0 && g_work[10239] == 0);
	EXPECT("text buffer kept", Text16Is(g_text, "Hi"));
	EXPECT_INT("open again", C2(IME_OPEN, &p, 0), IME_BUSY);
	EXPECT_INT("update, another handler", C1(IME_UPDATE, OtherHandler), IME_NOT_OPENED);
	EXPECT_EQ("no events before the update", g_event_count, 0);
	EXPECT_INT("update", C1(IME_UPDATE, ImeHandler), 0);
	EXPECT_EQ("one event", g_event_count, 1);
	EXPECT("the open event", g_event_ids[0] == 0 && g_event_args[0] == 0xabc);
	EXPECT("the panel's place", FloatAt(g_event_params[0]) == 100.0f && FloatAt(g_event_params[0] + 4) == 200.0f);
	EXPECT("the panel's size", U32At(g_event_params[0] + 8) == 793 && U32At(g_event_params[0] + 12) == 408);
	EXPECT_INT("update again", C1(IME_UPDATE, ImeHandler), 0);
	EXPECT_EQ("no more events", g_event_count, 1);

	u16 text[40];
	SetText16(text, "Hello");
	EXPECT_INT("set text, null", C2(IME_SET_TEXT, 0, 5), IME_ADDRESS);
	EXPECT_INT("set text", C2(IME_SET_TEXT, text, 5), 0);
	EXPECT("set text shows in both buffers", Text16Is(g_work, "Hello") && Text16Is(g_text, "Hello"));
	SetText16(text, "Hello world, a long text");
	EXPECT_INT("set long text", C2(IME_SET_TEXT, text, 24), 0);
	EXPECT("cut to the IME's length", Text16Is(g_work, "Hello world, a l"));
	SetText16(text, "a\nb");
	EXPECT_INT("set text, line break", C2(IME_SET_TEXT, text, 3), IME_TEXT);
	SetText16(text, "Bye");
	EXPECT_INT("set text, length 2", C2(IME_SET_TEXT, text, 2), 0);
	EXPECT("only two characters", Text16Is(g_work, "By"));

	struct {
		float x, y;
		u32   height, index;
	} caret = {0, 0, 10, 1};
	EXPECT_INT("caret, null", C1(IME_SET_CARET, 0), IME_ADDRESS);
	EXPECT_INT("caret", C1(IME_SET_CARET, &caret), 0);
	caret.index = 3;
	EXPECT_INT("caret past the text", C1(IME_SET_CARET, &caret), IME_PARAM);
	struct {
		float x, y;
		u32   width, height;
	} geometry = {10.0f, 10.0f, 50, 20};
	EXPECT_INT("geometry, null", C2(IME_SET_GEOMETRY, 2, 0), IME_ADDRESS);
	EXPECT_INT("geometry, preedit", C2(IME_SET_GEOMETRY, 2, &geometry), 0);
	EXPECT_INT("geometry, select", C2(IME_SET_GEOMETRY, 3, &geometry), 0);
	EXPECT_INT("geometry, edit", C2(IME_SET_GEOMETRY, 1, &geometry), IME_PARAM);
	geometry.x = 2000.0f;
	EXPECT_INT("geometry, x 2000", C2(IME_SET_GEOMETRY, 2, &geometry), IME_PARAM);

	EXPECT_INT("close", C0(IME_CLOSE), 0);
	EXPECT_INT("close again", C0(IME_CLOSE), IME_NOT_OPENED);
	EXPECT_INT("set text, closed", C2(IME_SET_TEXT, text, 2), IME_NOT_OPENED);
	EXPECT_INT("caret, closed", C1(IME_SET_CARET, &caret), IME_NOT_OPENED);
	EXPECT_INT("geometry, closed", C2(IME_SET_GEOMETRY, 2, &geometry), IME_NOT_OPENED);
	EXPECT_INT("update, closed", C1(IME_UPDATE, ImeHandler), IME_NOT_OPENED);

	// The hardware keyboard.
	struct ImeKeyboardParam kp;
	memset(&kp, 0, sizeof(kp));
	kp.arg     = (void*)0xdef;
	kp.handler = (void*)ImeHandler;
	EXPECT_INT("keyboard, no param", C2(IME_KB_OPEN, 1000, 0), IME_ADDRESS);
	EXPECT_INT("keyboard, user -1", C2(IME_KB_OPEN, -1, &kp), IME_USER_ID);
	kp.handler = 0;
	EXPECT_INT("keyboard, no handler", C2(IME_KB_OPEN, 1000, &kp), IME_HANDLER);
	kp.handler = (void*)ImeHandler;
	kp.option  = 0x40;
	EXPECT_INT("keyboard, option 0x40", C2(IME_KB_OPEN, 1000, &kp), IME_OPTION);
	kp.option       = 0;
	kp.reserved2[0] = 1;
	EXPECT_INT("keyboard, reserved", C2(IME_KB_OPEN, 1000, &kp), IME_RESERVED);
	kp.reserved2[0] = 0;
	EXPECT_INT("keyboard close, not open", C1(IME_KB_CLOSE, 1000), IME_NOT_OPENED);
	EXPECT_INT("keyboard mode, not open", C2(IME_KB_SET_MODE, 1000, 0), IME_NOT_OPENED);
	EXPECT_INT("keyboard", C2(IME_KB_OPEN, 1000, &kp), 0);
	EXPECT_INT("keyboard again", C2(IME_KB_OPEN, 1000, &kp), IME_BUSY);
	int ids[6];
	memset(ids, 0xee, sizeof(ids));
	EXPECT_INT("resource ids, no output", C2(IME_KB_RESOURCE_ID, 1000, 0), IME_ADDRESS);
	EXPECT_INT("resource ids, user -1", C2(IME_KB_RESOURCE_ID, -1, ids), IME_USER_ID);
	EXPECT_INT("resource ids: none connected", C2(IME_KB_RESOURCE_ID, 1000, ids), IME_CONNECTION);
	EXPECT("resource ids", ids[0] == 1000 && ids[1] == 0 && ids[5] == 0);
	u8 info[36];
	EXPECT_INT("keyboard info, no output", C2(IME_KB_INFO, 0, 0), IME_ADDRESS);
	EXPECT_INT("keyboard info: no keyboard", C2(IME_KB_INFO, 0, info), IME_NO_RESOURCE);
	EXPECT_INT("keyboard mode", C2(IME_KB_SET_MODE, 1000, 3), 0);
	EXPECT_INT("keyboard mode 0x80", C2(IME_KB_SET_MODE, 1000, 0x80), IME_MODE);
	EXPECT_INT("keyboard mode, user -1", C2(IME_KB_SET_MODE, -1, 0), IME_USER_ID);

	// The IME and the keyboard on one handler: the IME's events come first.
	GoodParam(&p);
	EXPECT_INT("open with the keyboard", C2(IME_OPEN, &p, 0), 0);
	g_event_count = 0;
	EXPECT_INT("update both", C1(IME_UPDATE, ImeHandler), 0);
	EXPECT_EQ("two events", g_event_count, 2);
	EXPECT("IME first, then the keyboard", g_event_ids[0] == 0 && g_event_ids[1] == 256);
	EXPECT("the keyboard event", g_event_args[1] == 0xdef && U32At(g_event_params[1]) == 1000 &&
	                                 U32At(g_event_params[1] + 4) == 0);
	EXPECT_INT("close the IME", C0(IME_CLOSE), 0);
	EXPECT_INT("update the keyboard alone", C1(IME_UPDATE, ImeHandler), 0);
	EXPECT_INT("keyboard close, user -1", C1(IME_KB_CLOSE, -1), IME_USER_ID);
	EXPECT_INT("keyboard close", C1(IME_KB_CLOSE, 1000), 0);
	EXPECT_INT("keyboard close again", C1(IME_KB_CLOSE, 1000), IME_NOT_OPENED);
	EXPECT_INT("resource ids after closing", C2(IME_KB_RESOURCE_ID, 1000, ids), IME_NOT_OPENED);
	EXPECT_INT("update after closing both", C1(IME_UPDATE, ImeHandler), IME_NOT_OPENED);
}

static void RunAll(void) {
	TestAcm();
	TestAudioIn();
	TestHttp2();
	TestShare();
	TestIme();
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
