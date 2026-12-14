// Media library test for the KytyPS5 web proof of concept. Like pad_test.c, it calls the web
// build's functions by NID (through the test-only resolve() call in hle_abi.h) and checks them
// against KytyPS5's src/libs/libVoice.cpp, the Audiodec part of libAudio.cpp, libVdecsw.cpp,
// libVideoDec2.cpp with videoDec2Decoder.cpp, and libPsml.cpp:
//
// - Voice ports, their bit rates, volumes, connections and attributes.
// - Audiodec decoders for ATRAC9, MP3 and AAC, with their parameter and info structs.
// - The video decoders on real streams from FFmpeg's encoders (media_streams.h, written by
//   make_media_streams.py): H.264 with B-frames, cropping, a sample aspect ratio and BT.709
//   colour; HEVC Main 10 with B-frames; VP9 with hidden frames in superframes. Each picture must
//   come out once, in display order, at the size and with the picture information ffprobe
//   reports, laid out as KytyPS5 lays out FFmpeg's pictures.
// - Psml, which a base PS5 doesn't have.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs media_test.elf). Every check
// prints a line only when it fails; the program ends with "N checks, F failed" and "done".

#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        s8;

#include "media_streams.h"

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

static int         g_checks, g_failed;
static const char* g_where = ""; // the stream and picture a check is about
static u32         g_index;
static void        Check(int ok, const char* name, u64 got) {
	   g_checks++;
	   if (!ok) {
		   g_failed++;
		   Put("FAIL ");
		   Put(g_where);
		   if (*g_where) {
			   Put(" #");
			   PutDec(g_index);
			   Put(" ");
		   }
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
#define C0(n)             K(n)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(n, a)          K(n)(A(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(n, a, b)       K(n)(A(a), A(b), 0, 0, 0, 0, 0, 0)
#define C3(n, a, b, c)    K(n)(A(a), A(b), A(c), 0, 0, 0, 0, 0)
#define C4(n, a, b, c, d) K(n)(A(a), A(b), A(c), A(d), 0, 0, 0, 0)

static u32 Bits(float f) {
	u32 v;
	memcpy(&v, &f, 4);
	return v;
}

// ============================================================================================
// Voice
// ============================================================================================

#define VOICE_INIT        "9TrhuGzberQ"
#define VOICE_INIT2       "IPHvnM5+g04"
#define VOICE_THREADS     "clyKUyi3RYU"
#define VOICE_CREATE      "nXpje5yNpaE"
#define VOICE_CONNECT     "oV9GAdJ23Gw"
#define VOICE_DISCONNECT  "ajVj3QG2um4"
#define VOICE_DELETE      "b7kJI+nx2hg"
#define VOICE_END         "Oo0S5PH7FIQ"
#define VOICE_START       "54phPH2LZls"
#define VOICE_STOP        "Ao2YNSA7-Qo"
#define VOICE_READ        "cQ6DGsQEjV4"
#define VOICE_WRITE       "YeJl6yDlhW0"
#define VOICE_PORT_INFO   "CrLqDwWLoXM"
#define VOICE_PORT_ATTR   "elcxZTEfHZM"
#define VOICE_BITRATE     "cJLufzou6bc"
#define VOICE_SET_VOLUME  "QBFoAIjJoXQ"
#define VOICE_GET_VOLUME  "jjkCjneOYSs"

#define VOICE_NOT_INIT    0x804E0801
#define VOICE_INITIALIZED 0x804E0802
#define VOICE_PORT        0x804E0804
#define VOICE_ARG         0x804E0805
#define VOICE_TOPOLOGY    0x804E0807

struct VoicePortParam {
	int   port_type;
	u16   threshold, mute;
	float volume;
	int   bitrate; // the voice port's; the union's other members are 12 bytes
	u32   rest[2];
};
struct VoicePortInfo {
	int  port_type, state;
	u32* edge;
	u32  byte_count, frame_size;
	u16  edge_count, reserved;
};

typedef u64 (*SetVolumeFn)(u64 port, float volume);

static void TestVoice(void) {
	u8                    init[32] = {0};
	u8                    start[32];
	u32                   port = 0x55, in_port = 0, out_port = 0;
	struct VoicePortParam param;

	memset(&param, 0, sizeof(param));
	EXPECT_INT("create before init", C2(VOICE_CREATE, &port, &param), VOICE_NOT_INIT);
	EXPECT_INT("delete before init", C1(VOICE_DELETE, 0), VOICE_NOT_INIT);
	EXPECT_INT("bit rate before init", C2(VOICE_BITRATE, 0, &port), VOICE_NOT_INIT);
	EXPECT_INT("end before init", C0(VOICE_END), VOICE_NOT_INIT);
	EXPECT_INT("start before init", C1(VOICE_START, start), VOICE_NOT_INIT);
	EXPECT_INT("init, no parameters", C2(VOICE_INIT, 0, 0x30000), VOICE_ARG);
	EXPECT_INT("init", C2(VOICE_INIT, init, 0x30000), 0);
	EXPECT_INT("init again", C2(VOICE_INIT, init, 0x30000), VOICE_INITIALIZED);
	EXPECT_INT("init again, other NID", C2(VOICE_INIT2, init, 0x30000), VOICE_INITIALIZED);
	EXPECT_INT("thread parameters", C1(VOICE_THREADS, 0), 0);

	EXPECT_INT("create, no id", C2(VOICE_CREATE, 0, &param), VOICE_ARG);
	EXPECT_INT("create, no parameters", C2(VOICE_CREATE, &port, 0), VOICE_ARG);
	param.port_type = 2; // a voice port, with its bit rate
	param.volume    = 0.0f;
	param.bitrate   = 16000;
	EXPECT_INT("create voice port", C2(VOICE_CREATE, &in_port, &param), 0);
	EXPECT_EQ("first port id", in_port, 0);
	param.port_type = 1;
	param.volume    = 0.25f;
	param.bitrate   = 9999; // not a voice port: stays 48000
	EXPECT_INT("create PCM port", C2(VOICE_CREATE, &out_port, &param), 0);
	EXPECT_EQ("second port id", out_port, 1);

	u32 rate = 0;
	EXPECT_INT("bit rate", C2(VOICE_BITRATE, in_port, &rate), 0);
	EXPECT_EQ("voice port bit rate", rate, 16000);
	EXPECT_INT("bit rate, PCM port", C2(VOICE_BITRATE, out_port, &rate), 0);
	EXPECT_EQ("PCM port bit rate", rate, 48000);
	EXPECT_INT("bit rate, port 128", C2(VOICE_BITRATE, 128, &rate), VOICE_PORT);
	EXPECT_INT("bit rate, no output", C2(VOICE_BITRATE, in_port, 0), VOICE_ARG);
	EXPECT_INT("bit rate, unused port", C2(VOICE_BITRATE, 7, &rate), VOICE_TOPOLOGY);

	u32 volume = 0;
	EXPECT_INT("volume", C2(VOICE_GET_VOLUME, in_port, &volume), 0);
	EXPECT_EQ("volume 0 makes 1", volume, Bits(1.0f));
	EXPECT_INT("volume, PCM port", C2(VOICE_GET_VOLUME, out_port, &volume), 0);
	EXPECT_EQ("PCM port volume", volume, Bits(0.25f));
	EXPECT_INT("set volume", ((SetVolumeFn)K(VOICE_SET_VOLUME))(in_port, 0.5f), 0);
	EXPECT_INT("volume after setting", C2(VOICE_GET_VOLUME, in_port, &volume), 0);
	EXPECT_EQ("volume set", volume, Bits(0.5f));
	EXPECT_INT("set volume, unused port", ((SetVolumeFn)K(VOICE_SET_VOLUME))(9, 0.5f), 0);
	EXPECT_INT("volume, unused port", C2(VOICE_GET_VOLUME, 9, &volume), 0);
	EXPECT_EQ("unused port volume", volume, Bits(1.0f));
	EXPECT_INT("volume, no output", C2(VOICE_GET_VOLUME, in_port, 0), VOICE_ARG);

	struct VoicePortInfo info;
	u32                  edges[4];
	memset(&info, 0xcc, sizeof(info));
	info.edge = edges;
	EXPECT_INT("port info", C2(VOICE_PORT_INFO, in_port, &info), 0);
	EXPECT_EQ("port info type", info.port_type, 2);
	EXPECT_EQ("port info state, stopped", info.state, 0);
	EXPECT("port info keeps the edge pointer", info.edge == edges);
	EXPECT_EQ("port info byte count", info.byte_count, 0);
	EXPECT_EQ("port info frame size", info.frame_size, 1);
	EXPECT_EQ("port info edges", info.edge_count, 0);
	EXPECT_EQ("port info reserved", info.reserved, 0);
	EXPECT_INT("connect", C2(VOICE_CONNECT, in_port, out_port), 0);
	C2(VOICE_PORT_INFO, out_port, &info);
	EXPECT_EQ("output port edges after connecting", info.edge_count, 1);
	EXPECT_EQ("output port type", info.port_type, 1);
	EXPECT_INT("port info, unused port", C2(VOICE_PORT_INFO, 50, &info), 0);
	EXPECT_EQ("unused port type", (u32)info.port_type, 0xffffffffu);
	EXPECT_INT("port info, no output", C2(VOICE_PORT_INFO, in_port, 0), VOICE_ARG);

	EXPECT_INT("start, no parameters", C1(VOICE_START, 0), VOICE_ARG);
	memset(start, 0, sizeof(start));
	EXPECT_INT("start, no container", C1(VOICE_START, start), VOICE_ARG);
	*(void**)start = init;
	EXPECT_INT("start", C1(VOICE_START, start), 0);
	C2(VOICE_PORT_INFO, in_port, &info);
	EXPECT_EQ("port info state, started", info.state, 1);
	EXPECT_INT("disconnect", C2(VOICE_DISCONNECT, in_port, out_port), 0);
	C2(VOICE_PORT_INFO, in_port, &info);
	EXPECT_EQ("edges after disconnecting", info.edge_count, 0);

	u8  data[16];
	u32 size = sizeof(data);
	memset(data, 0x5a, sizeof(data));
	EXPECT_INT("read", C3(VOICE_READ, out_port, data, &size), 0);
	EXPECT_EQ("read size", size, 0);
	EXPECT_EQ("read clears the buffer", data[15], 0);
	EXPECT_INT("read, no size", C3(VOICE_READ, out_port, data, 0), VOICE_ARG);
	size = 8;
	EXPECT_INT("write", C4(VOICE_WRITE, in_port, data, &size, 0), 0);
	EXPECT_EQ("write leaves the size", size, 8);
	EXPECT_INT("write, no size", C4(VOICE_WRITE, in_port, data, 0, 0), VOICE_ARG);

	u8 attr[4] = {9, 9, 9, 9};
	EXPECT_INT("attribute 1001", C4(VOICE_PORT_ATTR, in_port, 1001, attr, 4), 0);
	EXPECT("attribute 1001 is true", attr[0] == 1 && attr[1] == 0 && attr[3] == 0);
	memset(attr, 9, sizeof(attr));
	EXPECT_INT("attribute 1003", C4(VOICE_PORT_ATTR, in_port, 1003, attr, 2), 0);
	EXPECT("attribute 1003 is 0", attr[0] == 0 && attr[1] == 0 && attr[2] == 9);
	EXPECT_INT("attribute, size 0", C4(VOICE_PORT_ATTR, in_port, 1001, attr, 0), VOICE_ARG);
	EXPECT_INT("attribute, no value", C4(VOICE_PORT_ATTR, in_port, 1001, 0, 4), VOICE_ARG);

	EXPECT_INT("stop", C0(VOICE_STOP), 0);
	C2(VOICE_PORT_INFO, in_port, &info);
	EXPECT_EQ("port info state, stopped again", info.state, 0);
	EXPECT_INT("delete, port 128", C1(VOICE_DELETE, 128), VOICE_PORT);
	EXPECT_INT("delete, unused port", C1(VOICE_DELETE, 5), VOICE_TOPOLOGY);
	EXPECT_INT("delete", C1(VOICE_DELETE, in_port), 0);
	EXPECT_INT("delete again", C1(VOICE_DELETE, in_port), VOICE_TOPOLOGY);
	param.port_type = 3;
	EXPECT_INT("create after delete", C2(VOICE_CREATE, &port, &param), 0);
	EXPECT_EQ("ids go round", port, 2);
	EXPECT_INT("end", C0(VOICE_END), 0);
	EXPECT_INT("create after end", C2(VOICE_CREATE, &port, &param), VOICE_NOT_INIT);
	EXPECT_INT("init after end", C2(VOICE_INIT2, init, 0x30000), 0);
	EXPECT_INT("create after init", C2(VOICE_CREATE, &port, &param), 0);
	EXPECT_EQ("ids start over", port, 0);
	EXPECT_INT("end again", C0(VOICE_END), 0);
}

// ============================================================================================
// Audiodec
// ============================================================================================

#define ADEC_INIT   "VjhsmxpcezI"
#define ADEC_TERM   "h5jSB2QIDV0"
#define ADEC_CREATE "O3f1sLMWRvs"
#define ADEC_DELETE "Tp+ZEy69mLk"
#define ADEC_DECODE "KHXHMDLkILw"
#define ADEC_CLEAR  "6Vf9WTLDoss"

#define ADEC_API_FAIL     0x807F0000
#define ADEC_TYPE         0x807F0001
#define ADEC_ARG          0x807F0002
#define ADEC_PARAM_SIZE   0x807F0004
#define ADEC_BSI_SIZE     0x807F0005
#define ADEC_AU_INFO_SIZE 0x807F0006
#define ADEC_PCM_SIZE_ST  0x807F0007
#define ADEC_CTRL_PTR     0x807F0008
#define ADEC_PARAM_PTR    0x807F0009
#define ADEC_BSI_PTR      0x807F000A
#define ADEC_AU_INFO_PTR  0x807F000B
#define ADEC_PCM_ITEM_PTR 0x807F000C
#define ADEC_AU_PTR       0x807F000D
#define ADEC_PCM_PTR      0x807F000E
#define ADEC_HANDLE       0x807F000F
#define ADEC_WORD         0x807F0010
#define ADEC_AU_SIZE      0x807F0011
#define ADEC_PCM_SIZE     0x807F0012

struct AdecItem { // AudiodecAuInfo, AudiodecPcmItem
	u32   size;
	void* addr;
	u32   bytes;
};
struct AdecCtrl {
	void*            param;
	void*            bsi;
	struct AdecItem* au;
	struct AdecItem* pcm;
};
struct AdecParamAt9 {
	u32 size;
	int word;
	u8  config[4];
};
struct AdecAt9Info {
	u32 size, channels, bitrate, rate, superframe_size, frames_in_superframe, next_frame_size, frame_samples;
	int result;
};
struct AdecParamMp3 {
	u32 size;
	int word;
};
struct AdecMp3Info {
	u32 size, header;
	u8  crc, mode, mode_extension, copyright, original, emphasis, reserved[2];
	int result;
};
struct AdecParamAac {
	u32 size;
	int word;
	u32 config, freq_index, max_channels, heaac, nondelay;
};
struct AdecAacInfo {
	u32 size, rate, channels, heaac;
	int result;
};

static u8 g_au[4096];
static u8 g_pcm[16384];

// An ADTS frame: AAC LC, 48 kHz, 2 channels, 16 bytes in all.
static const u8 kAdts[16] = {0xff, 0xf1, 0x4c, 0x80, 0x02, 0x1f, 0xfc, 1, 2, 3, 4, 5, 6, 7, 8, 9};

static void TestAudiodec(void) {
	struct AdecParamAt9 at9;
	struct AdecAt9Info  at9_info;
	struct AdecItem     au, pcm;
	struct AdecCtrl     ctrl;

	memset(&at9, 0, sizeof(at9));
	memset(&at9_info, 0xee, sizeof(at9_info));
	at9.size      = sizeof(at9);
	at9.word      = 1; // 16-bit
	at9_info.size = sizeof(at9_info);
	ctrl.param    = &at9;
	ctrl.bsi      = &at9_info;
	ctrl.au       = &au;
	ctrl.pcm      = &pcm;
	EXPECT_EQ("AT9 parameter size", sizeof(at9), 12);
	EXPECT_EQ("AT9 info size", sizeof(at9_info), 36);
	EXPECT_EQ("item size", sizeof(au), 24);

	EXPECT_INT("init, type 0", C1(ADEC_INIT, 0), ADEC_TYPE);
	EXPECT_INT("init, type 4", C1(ADEC_INIT, 4), ADEC_TYPE);
	EXPECT_INT("term, type 4", C1(ADEC_TERM, 4), ADEC_TYPE);
	EXPECT_INT("create before init", C2(ADEC_CREATE, &ctrl, 1), ADEC_ARG);
	EXPECT_INT("init AT9", C1(ADEC_INIT, 1), 0);
	EXPECT_INT("init MP3", C1(ADEC_INIT, 2), 0);
	EXPECT_INT("init AAC", C1(ADEC_INIT, 3), 0);

	EXPECT_INT("create, type 5", C2(ADEC_CREATE, &ctrl, 5), ADEC_TYPE);
	EXPECT_INT("create, no ctrl", C2(ADEC_CREATE, 0, 1), ADEC_CTRL_PTR);
	ctrl.param = 0;
	EXPECT_INT("create, no parameters", C2(ADEC_CREATE, &ctrl, 1), ADEC_PARAM_PTR);
	ctrl.param = &at9;
	ctrl.bsi   = 0;
	EXPECT_INT("create, no info", C2(ADEC_CREATE, &ctrl, 1), ADEC_BSI_PTR);
	ctrl.bsi = &at9_info;
	at9.size = 16;
	EXPECT_INT("create, parameter size", C2(ADEC_CREATE, &ctrl, 1), ADEC_PARAM_SIZE);
	at9.size      = sizeof(at9);
	at9_info.size = 40;
	EXPECT_INT("create, info size", C2(ADEC_CREATE, &ctrl, 1), ADEC_BSI_SIZE);
	at9_info.size = sizeof(at9_info);
	at9.word      = 3;
	EXPECT_INT("create, word size 3", C2(ADEC_CREATE, &ctrl, 1), ADEC_WORD);
	at9.word = 1;

	int at9_handle = (int)C2(ADEC_CREATE, &ctrl, 1);
	EXPECT_INT("create AT9", at9_handle, 1);
	EXPECT_EQ("AT9 channels", at9_info.channels, 2);
	EXPECT_EQ("AT9 bit rate", at9_info.bitrate, 0);
	EXPECT_EQ("AT9 rate", at9_info.rate, 48000);
	EXPECT_EQ("AT9 superframe size", at9_info.superframe_size, 2048);
	EXPECT_EQ("AT9 frames in superframe", at9_info.frames_in_superframe, 1);
	EXPECT_EQ("AT9 next frame size", at9_info.next_frame_size, 2048);
	EXPECT_EQ("AT9 frame samples", at9_info.frame_samples, 256);
	EXPECT_INT("AT9 result", at9_info.result, 0);

	// Decoding: a frame of silence.
	au.size   = sizeof(au);
	au.addr   = g_au;
	au.bytes  = 3000;
	pcm.size  = sizeof(pcm);
	pcm.addr  = g_pcm;
	pcm.bytes = sizeof(g_pcm);
	memset(g_pcm, 0x77, sizeof(g_pcm));
	EXPECT_INT("decode AT9", C2(ADEC_DECODE, at9_handle, &ctrl), 0);
	EXPECT_EQ("AT9 bytes taken", au.bytes, 2048);
	EXPECT_EQ("AT9 PCM bytes", pcm.bytes, 256 * 2 * 2);
	EXPECT("AT9 PCM is silent", g_pcm[0] == 0 && g_pcm[1023] == 0 && g_pcm[1024] == 0x77);
	au.bytes  = 100;
	pcm.bytes = 600;
	EXPECT_INT("decode AT9, short", C2(ADEC_DECODE, at9_handle, &ctrl), 0);
	EXPECT_EQ("AT9 bytes taken, short", au.bytes, 100);
	EXPECT_EQ("AT9 PCM bytes, short", pcm.bytes, 600);

	// Decode checks, in KytyPS5's order.
	EXPECT_INT("decode, handle 0", C2(ADEC_DECODE, 0, &ctrl), ADEC_HANDLE);
	EXPECT_INT("decode, handle 65", C2(ADEC_DECODE, 65, &ctrl), ADEC_HANDLE);
	EXPECT_INT("decode, unused handle", C2(ADEC_DECODE, 9, &ctrl), ADEC_HANDLE);
	ctrl.au = 0;
	EXPECT_INT("decode, no AU info", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_AU_INFO_PTR);
	ctrl.au  = &au;
	ctrl.pcm = 0;
	EXPECT_INT("decode, no PCM item", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_PCM_ITEM_PTR);
	ctrl.pcm = &pcm;
	au.size  = 16;
	EXPECT_INT("decode, AU info size", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_AU_INFO_SIZE);
	au.size  = sizeof(au);
	pcm.size = 0;
	EXPECT_INT("decode, PCM item size", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_PCM_SIZE_ST);
	pcm.size = sizeof(pcm);
	au.addr  = 0;
	EXPECT_INT("decode, no AU", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_AU_PTR);
	au.addr  = g_au;
	pcm.addr = 0;
	EXPECT_INT("decode, no PCM", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_PCM_PTR);
	pcm.addr = g_pcm;
	au.bytes = 0;
	EXPECT_INT("decode, AU size 0", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_AU_SIZE);
	au.bytes  = 10;
	pcm.bytes = 0;
	EXPECT_INT("decode, PCM size 0", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_PCM_SIZE);
	pcm.bytes = sizeof(g_pcm);

	// MP3, with float samples.
	struct AdecParamMp3 mp3      = {sizeof(mp3), 2};
	struct AdecMp3Info  mp3_info;
	memset(&mp3_info, 0xee, sizeof(mp3_info));
	mp3_info.size = sizeof(mp3_info);
	EXPECT_EQ("MP3 info size", sizeof(mp3_info), 20);
	ctrl.param     = &mp3;
	ctrl.bsi       = &mp3_info;
	int mp3_handle = (int)C2(ADEC_CREATE, &ctrl, 2);
	EXPECT_INT("create MP3", mp3_handle, 2);
	EXPECT("MP3 info", mp3_info.header == 0 && mp3_info.mode == 0 && mp3_info.emphasis == 0 && mp3_info.result == 0);
	au.bytes  = 4000;
	pcm.bytes = sizeof(g_pcm);
	EXPECT_INT("decode MP3", C2(ADEC_DECODE, mp3_handle, &ctrl), 0);
	EXPECT_EQ("MP3 bytes taken", au.bytes, 1441);
	EXPECT_EQ("MP3 PCM bytes", pcm.bytes, 1152 * 2 * 4);
	EXPECT_INT("decode MP3 with the AT9 handle's type", C2(ADEC_DECODE, at9_handle, &ctrl), ADEC_PARAM_SIZE);

	// AAC through the decoder Ajm uses: two frames of delay, then a frame of silence each.
	struct AdecParamAac aac = {24, 1, 1 /* ADTS */, 0, 2, 0, 0};
	struct AdecAacInfo  aac_info;
	memset(&aac_info, 0xee, sizeof(aac_info));
	aac_info.size  = sizeof(aac_info);
	ctrl.param     = &aac;
	ctrl.bsi       = &aac_info;
	aac.size       = 20;
	EXPECT_INT("create AAC, parameter size 20", C2(ADEC_CREATE, &ctrl, 3), ADEC_PARAM_SIZE);
	aac.size   = 24;
	aac.config = 4;
	EXPECT_INT("create AAC, config 4", C2(ADEC_CREATE, &ctrl, 3), ADEC_API_FAIL);
	aac.config     = 1;
	int aac_handle = (int)C2(ADEC_CREATE, &ctrl, 3);
	EXPECT_INT("create AAC", aac_handle, 3);
	EXPECT_EQ("AAC rate before decoding", aac_info.rate, 48000);
	EXPECT_EQ("AAC channels before decoding", aac_info.channels, 0);
	EXPECT_EQ("AAC HE-AAC", aac_info.heaac, 0);
	EXPECT_INT("AAC result", aac_info.result, 0);
	for (int i = 0; i < 3; i++) {
		memcpy(g_au, kAdts, sizeof(kAdts));
		au.bytes  = sizeof(kAdts);
		pcm.bytes = sizeof(g_pcm);
		memset(g_pcm, 0x77, 8192);
		g_index = (u32)i;
		EXPECT_INT("decode AAC", C2(ADEC_DECODE, aac_handle, &ctrl), 0);
		EXPECT_EQ("AAC bytes taken", au.bytes, sizeof(kAdts));
		EXPECT_EQ("AAC PCM bytes", pcm.bytes, i < 2 ? 0 : 1024 * 2 * 2);
		EXPECT_EQ("AAC channels", aac_info.channels, 2);
		EXPECT_INT("AAC frame result", aac_info.result, 0);
	}
	EXPECT("AAC PCM is silent", g_pcm[0] == 0 && g_pcm[4095] == 0 && g_pcm[4096] == 0x77);
	au.bytes  = sizeof(kAdts);
	pcm.bytes = 100;
	EXPECT_INT("decode AAC, PCM too small", C2(ADEC_DECODE, aac_handle, &ctrl), ADEC_PCM_SIZE);
	memset(g_au, 0, 16);
	au.bytes  = 16;
	pcm.bytes = sizeof(g_pcm);
	EXPECT_INT("decode AAC, no frame", C2(ADEC_DECODE, aac_handle, &ctrl), 0);
	EXPECT_INT("AAC result, no frame", aac_info.result, -5); // insufficient data
	EXPECT_EQ("AAC PCM bytes, no frame", pcm.bytes, 0);
	EXPECT_INT("clear context", C1(ADEC_CLEAR, aac_handle), 0);
	memcpy(g_au, kAdts, sizeof(kAdts));
	au.bytes  = sizeof(kAdts);
	pcm.bytes = sizeof(g_pcm);
	EXPECT_INT("decode AAC after clearing", C2(ADEC_DECODE, aac_handle, &ctrl), 0);
	EXPECT_EQ("AAC delay again after clearing", pcm.bytes, 0);

	// AAC with the non-delay flag (the 28-byte parameters): a frame out from the first.
	struct AdecParamAac aac2 = {28, 1, 1, 0, 2, 0, 1};
	ctrl.param               = &aac2;
	int aac2_handle          = (int)C2(ADEC_CREATE, &ctrl, 3);
	EXPECT_INT("create AAC, non-delay", aac2_handle, 4);
	au.bytes  = sizeof(kAdts);
	pcm.bytes = sizeof(g_pcm);
	EXPECT_INT("decode AAC, non-delay", C2(ADEC_DECODE, aac2_handle, &ctrl), 0);
	EXPECT_EQ("AAC PCM bytes, non-delay", pcm.bytes, 4096);

	EXPECT_INT("clear context, handle 0", C1(ADEC_CLEAR, 0), ADEC_HANDLE);
	EXPECT_INT("clear context, AT9", C1(ADEC_CLEAR, at9_handle), 0);
	EXPECT_INT("delete", C1(ADEC_DELETE, mp3_handle), 0);
	EXPECT_INT("delete again", C1(ADEC_DELETE, mp3_handle), ADEC_HANDLE);
	EXPECT_INT("delete, handle 0", C1(ADEC_DELETE, 0), ADEC_HANDLE);
	ctrl.param = &mp3;
	ctrl.bsi   = &mp3_info;
	EXPECT_INT("a new decoder takes the free handle", C2(ADEC_CREATE, &ctrl, 2), mp3_handle);
	for (int h = 1; h <= 5; h++) C1(ADEC_DELETE, h);
	EXPECT_INT("term MP3", C1(ADEC_TERM, 2), 0);
	EXPECT_INT("term MP3 again", C1(ADEC_TERM, 2), 0);
	EXPECT_INT("create MP3 after term", C2(ADEC_CREATE, &ctrl, 2), ADEC_ARG);
	C1(ADEC_TERM, 1);
	C1(ADEC_TERM, 3);
}

// ============================================================================================
// The video decoders
// ============================================================================================

#define VD_QUERY_COMPUTE  "0moTubWCsTM"
#define VD_ALLOC_QUEUE    "hIgrg5h4V6s"
#define VD_QUERY_MEMORY   "A+2M7EivuOU"
#define VD_CREATE         "+L5ArV1tPGA"
#define VD_DELETE         "ecUtPX+dBYk"
#define VD_RELEASE_QUEUE  "fX-zOOefbbs"
#define VD_SET_INPUT      "aqMiF0AgUYI"
#define VD_RESET          "veb-YBrOqo0"
#define VD_SYNC_OUTPUT    "kMBw37oH8nI"
#define VD_SET_OUTPUT     "rgtMCOpyBSc"
#define VD_AVC_PICTURE    "ihNT-uuEAr4"
#define VD_FINALIZE       "5Y6nZqIZvBg"
#define VD_SYNC_INPUT     "l4sQYy5wPkc"

#define V2_QUERY_COMPUTE  "RnDibcGCPKw"
#define V2_ALLOC_QUEUE    "eD+X2SmxUt4"
#define V2_RELEASE_QUEUE  "UvtA3FAiF4Y"
#define V2_QUERY_MEMORY   "qqMCwlULR+E"
#define V2_CREATE         "CNNRoRYd8XI"
#define V2_DELETE         "jwImxXRGSKA"
#define V2_DECODE         "852F5+q6+iM"
#define V2_FLUSH          "l1hXwscLuCY"
#define V2_RESET          "wJXikG6QFN8"
#define V2_PICTURE        "NtXRa3dRzU0"
#define V2_PICTURE2       "kjrLbcyhEiw"

#define VD(e) (0x81510000u | (e))
#define V2_API_FAIL          0x811d0100
#define V2_STRUCT_SIZE       0x811d0101
#define V2_ARG               0x811d0102
#define V2_INSTANCE          0x811d0103
#define V2_MEMORY_SIZE       0x811d0104
#define V2_MEMORY_POINTER    0x811d0105
#define V2_FB_SIZE           0x811d0106
#define V2_FB_POINTER        0x811d0107
#define V2_AU_SIZE           0x811d010d
#define V2_AU_POINTER        0x811d010e
#define V2_OUTPUT_INFO       0x811d010f
#define V2_COMPUTE_QUEUE     0x811d0110
#define V2_CONFIG_INFO       0x811d0200
#define V2_PIPE_ID           0x811d0201
#define V2_QUEUE_ID          0x811d0202
#define V2_RESOURCE_TYPE     0x811d0203
#define V2_CODEC_TYPE        0x811d0204
#define V2_QUEUE_DEPTH       0x811d0206
#define V2_DPB               0x811d0209
#define V2_WIDTH_HEIGHT      0x811d020a
#define V2_ACCESS_UNIT       0x811d0301
#define V2_OVERSIZE          0x811d0302

#define CODEC_AVC  1u
#define CODEC_HEVC 974921u
#define CODEC_VP9  2382845u
#define MIB16      (16ull << 20)

struct ComputeMemoryInfo {
	u64   this_size, cpu_gpu_memory_size;
	void* cpu_gpu_memory;
};
struct ComputeConfigInfo {
	u64 this_size;
	u16 pipe_id, queue_id;
	u8  check_memory_type, reserved0;
	u16 reserved1;
};
struct MemoryInfo {
	u64   this_size, cpu_memory_size;
	void* cpu_memory;
	u64   gpu_memory_size;
	void* gpu_memory;
	u64   cpu_gpu_memory_size;
	void* cpu_gpu_memory;
	u64   max_frame_buffer_size;
	u32   frame_buffer_alignment, reserved0;
};
struct InputData {
	u64         this_size;
	const void* au;
	u64         au_size, pts, dts, attached;
};
struct AvcPictureInfo {
	u64 this_size;
	u8  is_valid;
	u64 pts, dts, attached;
	u8  idr, profile_idc, level_idc;
	u32 width_mbs_minus1, height_map_units_minus1;
	u8  frame_mbs_only;
	u8  cropping;
	u32 crop_left, crop_right, crop_top, crop_bottom;
	u8  aspect_present, aspect_idc;
	u16 sar_width, sar_height;
	u8  signal_present, video_format, full_range, colour_present, primaries, transfer, matrix;
	u8  timing_present;
	u32 units_in_tick, time_scale;
	u8  fixed_rate;
	u8  restriction, max_dec_frame_buffering;
	u8  pic_struct_present, pic_struct, field_pic, bottom_field;
	u8  flags[8];
	u8  constraints[6];
};
struct Vp9PictureInfo {
	u64 this_size;
	u8  is_valid;
	u64 pts, dts, attached;
	u32 profile, level, key_frame, intra_only;
	u8  bit_depth, color_range;
	u32 color_space, num_frames, width, height, render_width, render_height;
};
struct HevcPictureHead {
	u64 this_size;
	u8  is_valid;
	u64 pts, dts, attached;
	u32 width, height;
	u8  depth_luma_minus8, depth_chroma_minus8;
	u8  rest[14];
};

// Videodec2
struct V2ConfigInfo {
	u64   this_size;
	u32   resource_type, codec_type, profile, max_level;
	int   max_width, max_height, max_dpb;
	u32   queue_depth;
	void* compute_queue;
	u64   affinity;
	int   priority;
	u8    progressive, check_memory, reserved0, reserved1;
	void* extra;
};
struct V2FrameBuffer {
	u64   this_size;
	void* data;
	u64   size;
	u8    accepted;
};
struct V2OutputInfo {
	u64   this_size;
	u8    valid, error, picture_count, discarded;
	u32   codec, width, pitch, height;
	void* frame_buffer;
	u64   frame_buffer_size;
	u32   format, pitch_in_bytes;
};

// Vdecsw
struct VdConfigInfo {
	u64   this_size;
	u32   resource_type, codec_type, profile, max_level;
	int   max_width, max_height, max_dpb;
	u32   queue_depth;
	void* compute_queue;
	u64   affinity;
	int   priority;
	u8    progressive, check_memory, reserved0;
	s8    extra_dpb;
	void* extra;
	u8    disable_sync_input;
	u32   max_pending_sync;
};
struct VdInputResult {
	u64         this_size;
	const void* decoded_au;
	u32         frames, reserved0;
};
struct VdFrameBuffer {
	u64   this_size;
	void* data;
	u64   size;
};
struct VdOutputInfo {
	u64   this_size;
	u8    valid, last_frame, error, picture_count;
	u32   codec, width, pitch, height;
	u8    discarded;
	void* frame_buffer;
	u64   frame_buffer_size;
	u32   format, pitch_in_bytes;
};

#define FRAME_BUFFER_SIZE (96 * 1024)
static u8  g_frames[2][FRAME_BUFFER_SIZE] __attribute__((aligned(256)));
static u8  g_memory[4][256] __attribute__((aligned(256)));
static u32 g_queue_memory[4][2];

static u64 Pts(u32 display) {
	return 90000 + 3003ull * display;
}
static u64 Dts(u32 unit) {
	return 80000 + 3003ull * unit;
}
static u64 Attached(u32 unit) {
	return 0xa0000000ull + unit;
}
// The access unit (in decode order) shown `display`-th.
static u32 UnitOf(const u32* display_of_unit, u32 units, u32 display) {
	for (u32 i = 0; i < units; i++)
		if (display_of_unit[i] == display) return i;
	return 0xffffffffu;
}

// Checks a black picture of `width` by `height` in KytyPS5's layout at `frame`.
static void CheckPicture(const u8* frame, u32 width, u32 height, u32 pitch_bytes, int ten_bit) {
	const u8* chroma = frame + (u64)pitch_bytes * height;
	if (ten_bit) {
		const u16* y = (const u16*)frame;
		const u16* c = (const u16*)chroma;
		EXPECT("black luma, 10 bits", y[0] == 64 && y[width - 1] == 64 && y[(u64)(height - 1) * pitch_bytes / 2] == 64);
		EXPECT("luma padding", y[width] == 0);
		EXPECT("neutral chroma, 10 bits", c[0] == 512 && c[width - 1] == 512 && c[(u64)((height + 1) / 2 - 1) * pitch_bytes / 2] == 512);
	} else {
		EXPECT("black luma", frame[0] == 16 && frame[width - 1] == 16 && frame[(u64)(height - 1) * pitch_bytes] == 16);
		EXPECT("luma padding", frame[width] == 0 && frame[pitch_bytes - 1] == 0);
		EXPECT("neutral chroma", chroma[0] == 128 && chroma[width - 1] == 128 &&
		                             chroma[(u64)((height + 1) / 2 - 1) * pitch_bytes] == 128);
	}
}

static void CheckAvcPicture(const struct AvcPictureInfo* p, u32 display, u32 unit) {
	EXPECT_EQ("AVC picture size field", p->this_size, sizeof(*p));
	EXPECT_EQ("AVC picture valid", p->is_valid, 1);
	EXPECT_EQ("AVC picture pts", p->pts, Pts(display));
	EXPECT_EQ("AVC picture dts", p->dts, Dts(unit));
	EXPECT_EQ("AVC picture attached data", p->attached, Attached(unit));
	EXPECT_EQ("AVC IDR flag", p->idr, kAvcKey[display]);
	EXPECT_EQ("AVC profile", p->profile_idc, AVC_PROFILE);
	EXPECT_EQ("AVC level", p->level_idc, AVC_LEVEL);
	EXPECT_EQ("AVC width in macroblocks", p->width_mbs_minus1, (AVC_WIDTH + 15) / 16 - 1);
	EXPECT_EQ("AVC height in map units", p->height_map_units_minus1, (AVC_HEIGHT + 15) / 16 - 1);
	EXPECT_EQ("AVC frame MBs only", p->frame_mbs_only, 1);
	EXPECT_EQ("AVC cropping (FFmpeg crops)", p->cropping, 0);
	EXPECT_EQ("AVC aspect ratio present", p->aspect_present, 1);
	EXPECT_EQ("AVC aspect ratio idc", p->aspect_idc, 255);
	EXPECT_EQ("AVC SAR width", p->sar_width, AVC_SAR_W);
	EXPECT_EQ("AVC SAR height", p->sar_height, AVC_SAR_H);
	EXPECT_EQ("AVC video signal", p->signal_present, 1);
	EXPECT_EQ("AVC video format", p->video_format, 5);
	EXPECT_EQ("AVC full range", p->full_range, 0);
	EXPECT_EQ("AVC colour description", p->colour_present, 1);
	EXPECT("AVC BT.709", p->primaries == 1 && p->transfer == 1 && p->matrix == 1);
	EXPECT_EQ("AVC timing (not reported)", p->timing_present, 0);
}

// Videodec2: decodes every access unit, then flushes, checking each picture as it comes out.
// The number of pictures out, or -1 after a failure that would make the rest meaningless.
static int V2DecodeStream(u64 decoder, u32 codec, const u8* stream, const u32* offsets, const u32* sizes,
                          const u32* display_of, u32 units, u32 width, u32 height, int ten_bit, u32 reorder) {
	int out = 0;
	for (u32 i = 0; i < units + 8; i++) {
		const int             flush = i >= units;
		struct InputData      input = {sizeof(input), stream + offsets[i < units ? i : 0], sizes[i < units ? i : 0],
		                               0, Dts(i), Attached(i)};
		struct V2FrameBuffer  fb    = {sizeof(fb), g_frames[out & 1], FRAME_BUFFER_SIZE, 0x55};
		struct V2OutputInfo   info;
		input.pts = display_of != 0 ? Pts(display_of[i < units ? i : 0]) : Pts(i);
		memset(&info, 0xcc, sizeof(info));
		info.this_size = sizeof(info);
		memset(g_frames[out & 1], 0xcc, FRAME_BUFFER_SIZE);
		g_index      = i;
		const u32 rc = flush ? (u32)C3(V2_FLUSH, decoder, &fb, &info) : (u32)C4(V2_DECODE, decoder, &input, &fb, &info);
		EXPECT_INT(flush ? "flush" : "decode", rc, 0);
		if (rc != 0) return -1;
		if (!info.valid) {
			EXPECT_EQ("no picture: buffer not taken", fb.accepted, 0);
			EXPECT("no picture: output info", info.picture_count == 0 && info.width == 0 && info.codec == codec &&
			                                      info.frame_buffer == fb.data && info.pitch_in_bytes == 0);
			if (flush) break;
			EXPECT("pictures held back no more than the stream reorders", i < reorder);
			continue;
		}
		const u32 unit = display_of != 0 ? UnitOf(display_of, units, (u32)out) : (u32)out;
		g_index        = (u32)out;
		EXPECT_EQ("buffer taken", fb.accepted, 1);
		EXPECT_EQ("picture count", info.picture_count, 1);
		EXPECT_EQ("codec", info.codec, codec);
		EXPECT_EQ("width", info.width, width);
		EXPECT_EQ("height", info.height, height);
		const u32 pitch_bytes = ((ten_bit ? 2 : 1) * width + 255) & ~255u;
		EXPECT_EQ("pitch in bytes", info.pitch_in_bytes, pitch_bytes);
		EXPECT_EQ("pitch", info.pitch, pitch_bytes / (ten_bit ? 2 : 1));
		EXPECT("frame buffer", info.frame_buffer == fb.data && info.frame_buffer_size == FRAME_BUFFER_SIZE);
		EXPECT_EQ("format", info.format, 0);
		EXPECT("not an error", info.error == 0 && info.discarded == 0);
		CheckPicture(fb.data, width, height, pitch_bytes, ten_bit);

		// The picture information, from either NID.
		if (codec == CODEC_AVC) {
			struct AvcPictureInfo p, second;
			memset(&p, 0xcc, sizeof(p));
			memset(&second, 0xcc, sizeof(second));
			p.this_size      = sizeof(p);
			second.this_size = sizeof(second);
			EXPECT_INT("picture info", C3((out & 1) ? V2_PICTURE2 : V2_PICTURE, &info, &p, &second), 0);
			CheckAvcPicture(&p, (u32)out, unit);
			EXPECT("second picture not valid", second.this_size == sizeof(second) && second.is_valid == 0 &&
			                                        second.pts == 0 && second.constraints[5] == 0);
		} else if (codec == CODEC_HEVC) {
			struct HevcPictureHead p;
			memset(&p, 0xcc, sizeof(p));
			p.this_size = sizeof(p);
			EXPECT_INT("picture info", C3(V2_PICTURE, &info, &p, 0), 0);
			EXPECT("HEVC picture", p.is_valid == 1 && p.pts == Pts((u32)out) && p.dts == Dts(unit) &&
			                           p.attached == Attached(unit));
			EXPECT_EQ("HEVC width", p.width, width);
			EXPECT_EQ("HEVC height", p.height, height);
			EXPECT("HEVC bit depths", p.depth_luma_minus8 == 2 && p.depth_chroma_minus8 == 2);
			EXPECT("HEVC rest cleared", p.rest[0] == 0 && p.rest[13] == 0);
		} else {
			struct Vp9PictureInfo p;
			memset(&p, 0xcc, sizeof(p));
			p.this_size = sizeof(p);
			EXPECT_INT("picture info", C3(V2_PICTURE, &info, &p, 0), 0);
			EXPECT("VP9 picture", p.is_valid == 1 && p.pts == Pts((u32)out) && p.attached == Attached(unit));
			EXPECT("VP9 profile and level", p.profile == 0 && p.level == 0 && p.intra_only == 0);
			EXPECT_EQ("VP9 key frame", p.key_frame, kVp9Key[out]);
			EXPECT("VP9 depth and range", p.bit_depth == 8 && p.color_range == 0);
			EXPECT("VP9 sizes", p.width == width && p.height == height && p.render_width == width &&
			                        p.render_height == height && p.num_frames == 0 && p.color_space == 0);
		}
		out++;
	}
	g_index = 0;
	return out;
}

static void* g_v2_queue;

// A Videodec2 decoder for `codec`, `width` by `height` at most (its config in `config`), or 0.
static u64 V2Create(u32 codec, u32 profile, int width, int height, struct V2ConfigInfo* config) {
	struct MemoryInfo memory;
	u64               decoder = 0;
	memset(config, 0, sizeof(*config));
	config->this_size     = sizeof(*config);
	config->resource_type = 1;
	config->codec_type    = codec;
	config->profile       = profile;
	config->max_width     = width;
	config->max_height    = height;
	config->max_dpb       = -1;
	config->queue_depth   = 1;
	config->compute_queue = g_v2_queue;
	memset(&memory, 0, sizeof(memory));
	memory.this_size = sizeof(memory);
	if (C2(V2_QUERY_MEMORY, config, &memory) != 0) return 0;
	memory.cpu_memory     = g_memory[0];
	memory.gpu_memory     = g_memory[1];
	memory.cpu_gpu_memory = g_memory[2];
	return C3(V2_CREATE, config, &memory, &decoder) == 0 ? decoder : 0;
}

static void TestVideodec2(void) {
	struct ComputeMemoryInfo cm = {sizeof(cm), 0, (void*)1};
	struct ComputeConfigInfo cc = {sizeof(cc), 0, 0, 0, 0, 0};
	void*                    queue = 0;

	EXPECT_INT("query compute memory, null", C1(V2_QUERY_COMPUTE, 0), V2_ARG);
	cm.this_size = 16;
	EXPECT_INT("query compute memory, size", C1(V2_QUERY_COMPUTE, &cm), V2_STRUCT_SIZE);
	cm.this_size = sizeof(cm);
	EXPECT_INT("query compute memory", C1(V2_QUERY_COMPUTE, &cm), 0);
	EXPECT("compute memory", cm.cpu_gpu_memory_size == 0x495300 && cm.cpu_gpu_memory == 0);

	cm.cpu_gpu_memory = g_memory[3];
	EXPECT_INT("allocate queue, no output", C3(V2_ALLOC_QUEUE, &cc, &cm, 0), V2_ARG);
	cc.this_size = 8;
	EXPECT_INT("allocate queue, config size", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_STRUCT_SIZE);
	cc.this_size = sizeof(cc);
	cc.reserved1 = 1;
	EXPECT_INT("allocate queue, reserved", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_CONFIG_INFO);
	cc.reserved1 = 0;
	cc.pipe_id   = 5;
	EXPECT_INT("allocate queue, pipe 5", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_PIPE_ID);
	cc.pipe_id  = 4;
	cc.queue_id = 8;
	EXPECT_INT("allocate queue, queue 8", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_QUEUE_ID);
	cc.queue_id            = 7;
	cm.cpu_gpu_memory_size = 0x495300 - 1;
	EXPECT_INT("allocate queue, memory size", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_MEMORY_SIZE);
	cm.cpu_gpu_memory_size = 0x495300;
	cm.cpu_gpu_memory      = 0;
	EXPECT_INT("allocate queue, no memory", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), V2_MEMORY_POINTER);
	cm.cpu_gpu_memory = g_memory[3];
	EXPECT_INT("allocate queue", C3(V2_ALLOC_QUEUE, &cc, &cm, &queue), 0);
	EXPECT("the queue is its memory", queue == g_memory[3]);
	g_v2_queue = queue;

	// Configuration checks.
	struct V2ConfigInfo config;
	struct MemoryInfo   memory;
	memset(&config, 0, sizeof(config));
	memset(&memory, 0, sizeof(memory));
	config.this_size     = sizeof(config);
	config.resource_type = 1;
	config.codec_type    = CODEC_AVC;
	config.max_width     = AVC_WIDTH;
	config.max_height    = AVC_HEIGHT;
	config.max_dpb       = 4;
	config.queue_depth   = 1;
	memory.this_size     = sizeof(memory);
	EXPECT_EQ("config size", sizeof(config), 72);
	EXPECT_INT("query memory, null", C2(V2_QUERY_MEMORY, 0, &memory), V2_ARG);
	memory.this_size = 64;
	EXPECT_INT("query memory, size", C2(V2_QUERY_MEMORY, &config, &memory), V2_STRUCT_SIZE);
	memory.this_size     = sizeof(memory);
	config.resource_type = 2;
	EXPECT_INT("query memory, resource type", C2(V2_QUERY_MEMORY, &config, &memory), V2_RESOURCE_TYPE);
	config.resource_type = 1;
	config.codec_type    = 2;
	EXPECT_INT("query memory, codec 2", C2(V2_QUERY_MEMORY, &config, &memory), V2_CODEC_TYPE);
	config.codec_type = CODEC_AVC;
	config.reserved1  = 1;
	EXPECT_INT("query memory, reserved", C2(V2_QUERY_MEMORY, &config, &memory), V2_CONFIG_INFO);
	config.reserved1   = 0;
	config.queue_depth = 0;
	EXPECT_INT("query memory, queue depth 0", C2(V2_QUERY_MEMORY, &config, &memory), V2_QUEUE_DEPTH);
	config.queue_depth = 1;
	config.max_dpb     = 0;
	EXPECT_INT("query memory, DPB 0", C2(V2_QUERY_MEMORY, &config, &memory), V2_DPB);
	config.max_dpb = -2;
	EXPECT_INT("query memory, DPB -2", C2(V2_QUERY_MEMORY, &config, &memory), V2_DPB);
	config.max_dpb   = -1;
	config.max_width = 0;
	EXPECT_INT("query memory, width 0", C2(V2_QUERY_MEMORY, &config, &memory), V2_WIDTH_HEIGHT);
	config.max_width = -1;
	EXPECT_INT("query memory, any size", C2(V2_QUERY_MEMORY, &config, &memory), 0);
	EXPECT_EQ("frame buffer, any size", memory.max_frame_buffer_size, MIB16);
	config.max_width = AVC_WIDTH;
	EXPECT_INT("query memory", C2(V2_QUERY_MEMORY, &config, &memory), 0);
	EXPECT("memory sizes", memory.cpu_memory_size == MIB16 && memory.gpu_memory_size == MIB16 &&
	                           memory.cpu_gpu_memory_size == MIB16 && memory.cpu_memory == 0);
	EXPECT_EQ("AVC frame buffer size", memory.max_frame_buffer_size, 256 * 112 * 3 / 2 + 4096);
	EXPECT_EQ("frame buffer alignment", memory.frame_buffer_alignment, 0x100);
	config.codec_type = CODEC_HEVC;
	config.profile    = 2; // Main 10
	config.max_width  = HEVC_WIDTH;
	config.max_height = HEVC_HEIGHT;
	C2(V2_QUERY_MEMORY, &config, &memory);
	EXPECT_EQ("HEVC Main 10 frame buffer size", memory.max_frame_buffer_size, 512 * 96 * 3 / 2 + 4096);
	struct {
		u64 size;
		int tier;
		s8  luma, chroma;
		u16 r0;
		int tid;
		u32 hdr, load;
	} hevc_extra = {32, 0, 8, 8, 0, 0, 0, 0};
	config.extra = &hevc_extra;
	C2(V2_QUERY_MEMORY, &config, &memory);
	EXPECT_EQ("HEVC Main 10 at 8 bits", memory.max_frame_buffer_size, 256 * 96 * 3 / 2 + 4096);
	config.extra      = 0;
	config.codec_type = CODEC_VP9;
	config.profile    = 0;
	config.max_width  = VP9_WIDTH;
	config.max_height = VP9_HEIGHT;
	C2(V2_QUERY_MEMORY, &config, &memory);
	EXPECT_EQ("VP9 frame buffer size", memory.max_frame_buffer_size, 256 * 128 * 3 / 2 + 8192);

	// Creating.
	u64 decoder = 0;
	config.codec_type = CODEC_AVC;
	config.max_width  = AVC_WIDTH;
	config.max_height = AVC_HEIGHT;
	C2(V2_QUERY_MEMORY, &config, &memory);
	memory.cpu_memory     = g_memory[0];
	memory.gpu_memory     = g_memory[1];
	memory.cpu_gpu_memory = g_memory[2];
	EXPECT_INT("create, no queue", C3(V2_CREATE, &config, &memory, &decoder), V2_COMPUTE_QUEUE);
	config.compute_queue = queue;
	memory.gpu_memory_size--;
	EXPECT_INT("create, GPU memory size", C3(V2_CREATE, &config, &memory, &decoder), V2_MEMORY_SIZE);
	memory.gpu_memory_size++;
	memory.max_frame_buffer_size--;
	EXPECT_INT("create, frame buffer size", C3(V2_CREATE, &config, &memory, &decoder), V2_MEMORY_SIZE);
	memory.max_frame_buffer_size++;
	memory.cpu_gpu_memory = 0;
	EXPECT_INT("create, no memory", C3(V2_CREATE, &config, &memory, &decoder), V2_MEMORY_POINTER);
	memory.cpu_gpu_memory = g_memory[2];
	EXPECT_INT("create, no output", C3(V2_CREATE, &config, &memory, 0), V2_ARG);
	EXPECT_INT("create", C3(V2_CREATE, &config, &memory, &decoder), 0);
	EXPECT("a decoder", decoder != 0);

	// Decode checks.
	struct InputData     input = {sizeof(input), kAvcStream, kAvcUnitSize[0], 1, 2, 3};
	struct V2FrameBuffer fb    = {sizeof(fb), g_frames[0], FRAME_BUFFER_SIZE, 0};
	struct V2OutputInfo  info;
	memset(&info, 0, sizeof(info));
	info.this_size = sizeof(info);
	EXPECT_INT("decode, no decoder", C4(V2_DECODE, 0x1234, &input, &fb, &info), V2_INSTANCE);
	EXPECT_INT("decode, no input", C4(V2_DECODE, decoder, 0, &fb, &info), V2_ARG);
	input.this_size = 40;
	EXPECT_INT("decode, input size", C4(V2_DECODE, decoder, &input, &fb, &info), V2_STRUCT_SIZE);
	input.this_size = sizeof(input);
	info.this_size  = 52;
	EXPECT_INT("decode, output info size 52", C4(V2_DECODE, decoder, &input, &fb, &info), V2_STRUCT_SIZE);
	info.this_size = sizeof(info);
	fb.this_size   = 24;
	EXPECT_INT("decode, frame buffer size field", C4(V2_DECODE, decoder, &input, &fb, &info), V2_STRUCT_SIZE);
	fb.this_size  = sizeof(fb);
	input.au_size = 0;
	EXPECT_INT("decode, AU size 0", C4(V2_DECODE, decoder, &input, &fb, &info), V2_AU_SIZE);
	input.au_size = kAvcUnitSize[0];
	input.au      = 0;
	EXPECT_INT("decode, no AU", C4(V2_DECODE, decoder, &input, &fb, &info), V2_AU_POINTER);
	input.au = kAvcStream;
	fb.size  = 0;
	EXPECT_INT("decode, frame buffer size 0", C4(V2_DECODE, decoder, &input, &fb, &info), V2_FB_SIZE);
	fb.size = FRAME_BUFFER_SIZE;
	fb.data = 0;
	EXPECT_INT("decode, no frame buffer", C4(V2_DECODE, decoder, &input, &fb, &info), V2_FB_POINTER);
	fb.data = g_frames[0];

	// A slice before any parameter set: FFmpeg's "no frame!".
	input.au      = kAvcStream + kAvcUnitOffset[1];
	input.au_size = kAvcUnitSize[1];
	EXPECT_INT("decode, no parameter sets yet", C4(V2_DECODE, decoder, &input, &fb, &info), V2_ACCESS_UNIT);
	EXPECT("no picture", info.valid == 0 && fb.accepted == 0);

	// The H.264 stream: every picture once, in display order.
	g_where = "AVC";
	EXPECT_EQ("pictures", V2DecodeStream(decoder, CODEC_AVC, kAvcStream, kAvcUnitOffset, kAvcUnitSize, kAvcUnitDisplay,
	                                     AVC_UNITS, AVC_WIDTH, AVC_HEIGHT, 0, AVC_REORDER),
	          AVC_UNITS);
	g_where = "";

	// Picture information checks, on the last picture out.
	struct V2OutputInfo   last;
	struct AvcPictureInfo p;
	memset(&last, 0, sizeof(last));
	last.this_size     = sizeof(last);
	last.valid         = 1;
	last.picture_count = 1;
	last.codec         = CODEC_AVC;
	last.frame_buffer  = g_frames[(AVC_UNITS - 1) & 1];
	memset(&p, 0, sizeof(p));
	p.this_size = sizeof(p);
	EXPECT_INT("picture info", C3(V2_PICTURE, &last, &p, 0), 0);
	EXPECT_EQ("picture info: last pts", p.pts, Pts(AVC_UNITS - 1));
	EXPECT_INT("picture info, null", C3(V2_PICTURE, 0, &p, 0), V2_ARG);
	last.this_size = 40;
	EXPECT_INT("picture info, output size", C3(V2_PICTURE, &last, &p, 0), V2_STRUCT_SIZE);
	last.this_size = 48; // the older output info
	EXPECT_INT("picture info, 48-byte output info", C3(V2_PICTURE, &last, &p, 0), 0);
	last.this_size = sizeof(last);
	last.valid     = 0;
	EXPECT_INT("picture info, not valid", C3(V2_PICTURE, &last, &p, 0), V2_OUTPUT_INFO);
	last.valid = 1;
	last.codec = CODEC_VP9;
	EXPECT_INT("picture info, other codec", C3(V2_PICTURE, &last, &p, 0), V2_OUTPUT_INFO);
	last.codec        = CODEC_AVC;
	last.frame_buffer = g_memory[0];
	EXPECT_INT("picture info, unknown buffer", C3(V2_PICTURE, &last, &p, 0), V2_OUTPUT_INFO);
	last.frame_buffer = g_frames[(AVC_UNITS - 1) & 1];
	p.this_size       = 100;
	EXPECT_INT("picture info, AVC size 100", C3(V2_PICTURE, &last, &p, 0), V2_STRUCT_SIZE);
	memset(&p, 0xcc, sizeof(p));
	p.this_size = 104; // without the constraint flags
	EXPECT_INT("picture info, AVC size 104", C3(V2_PICTURE, &last, &p, 0), 0);
	EXPECT("104 bytes written", p.this_size == 104 && p.is_valid == 1 && p.flags[7] == 0xcc && p.constraints[0] == 0xcc);
	struct HevcPictureHead second;
	second.this_size = 30;
	p.this_size      = sizeof(p);
	EXPECT_INT("picture info, second size 30", C3(V2_PICTURE, &last, &p, &second), V2_STRUCT_SIZE);

	// A picture whose buffer is too small stays for the next call; one too big for the decoder
	// isn't decoded.
	EXPECT_INT("reset", C1(V2_RESET, decoder), 0);
	EXPECT_INT("picture info after reset", C3(V2_PICTURE, &last, &p, 0), V2_OUTPUT_INFO);
	u64 small = V2Create(CODEC_VP9, 0, VP9_WIDTH, VP9_HEIGHT, &config);
	EXPECT("VP9 decoder", small != 0);
	input.au      = kVp9Stream;
	input.au_size = kVp9UnitSize[0];
	input.pts     = 111;
	fb.size       = 1000;
	EXPECT_INT("decode, frame buffer too small", C4(V2_DECODE, small, &input, &fb, &info), V2_FB_SIZE);
	EXPECT("too small: no picture", info.valid == 0 && fb.accepted == 0);
	input.au      = kVp9Stream + kVp9UnitOffset[1];
	input.au_size = kVp9UnitSize[1];
	input.pts     = 222;
	fb.size       = FRAME_BUFFER_SIZE;
	EXPECT_INT("decode after a small buffer", C4(V2_DECODE, small, &input, &fb, &info), 0);
	struct Vp9PictureInfo vp;
	vp.this_size = sizeof(vp);
	EXPECT("the held picture comes out", info.valid == 1 && C3(V2_PICTURE, &info, &vp, 0) == 0 && vp.pts == 111);
	EXPECT_INT("delete VP9", C1(V2_DELETE, small), 0);
	u64 tiny = V2Create(CODEC_AVC, 0, 64, 64, &config);
	EXPECT("a 64x64 decoder", tiny != 0);
	for (u32 i = 0; i < 3; i++) {
		input.au      = kAvcStream + kAvcUnitOffset[i];
		input.au_size = kAvcUnitSize[i];
		const u32 rc  = (u32)C4(V2_DECODE, tiny, &input, &fb, &info);
		if (rc != 0) {
			EXPECT_EQ("oversize picture", rc, V2_OVERSIZE);
			break;
		}
		EXPECT("oversize: comes out at the reorder depth", i < AVC_REORDER + 1);
	}
	EXPECT_INT("delete oversize", C1(V2_DELETE, tiny), 0);

	// Decoding goes on after a flush: the same stream again.
	g_where = "AVC again";
	EXPECT_EQ("pictures", V2DecodeStream(decoder, CODEC_AVC, kAvcStream, kAvcUnitOffset, kAvcUnitSize, kAvcUnitDisplay,
	                                     AVC_UNITS, AVC_WIDTH, AVC_HEIGHT, 0, AVC_REORDER),
	          AVC_UNITS);
	g_where = "";
	EXPECT_INT("delete", C1(V2_DELETE, decoder), 0);
	EXPECT_INT("delete again", C1(V2_DELETE, decoder), V2_INSTANCE);
	EXPECT_INT("reset, deleted", C1(V2_RESET, decoder), V2_INSTANCE);
	EXPECT_INT("flush, deleted", C3(V2_FLUSH, decoder, &fb, &info), V2_INSTANCE);

	// HEVC Main 10.
	decoder = V2Create(CODEC_HEVC, 2, HEVC_WIDTH, HEVC_HEIGHT, &config);
	EXPECT("HEVC decoder", decoder != 0);
	g_where = "HEVC";
	EXPECT_EQ("pictures", V2DecodeStream(decoder, CODEC_HEVC, kHevcStream, kHevcUnitOffset, kHevcUnitSize,
	                                     kHevcUnitDisplay, HEVC_UNITS, HEVC_WIDTH, HEVC_HEIGHT, 1, HEVC_REORDER),
	          HEVC_UNITS);
	g_where = "";
	EXPECT_INT("delete HEVC", C1(V2_DELETE, decoder), 0);

	// VP9, with its superframes and a picture shown again.
	decoder = V2Create(CODEC_VP9, 0, VP9_WIDTH, VP9_HEIGHT, &config);
	EXPECT("VP9 decoder", decoder != 0);
	g_where = "VP9";
	EXPECT_EQ("pictures", V2DecodeStream(decoder, CODEC_VP9, kVp9Stream, kVp9UnitOffset, kVp9UnitSize, 0, VP9_UNITS,
	                                     VP9_WIDTH, VP9_HEIGHT, 0, 0),
	          VP9_UNITS);
	g_where = "";
	// After a flush the references are gone: an inter frame can't be decoded.
	input.au      = kVp9Stream + kVp9UnitOffset[2];
	input.au_size = kVp9UnitSize[2];
	EXPECT_INT("inter frame without references", C4(V2_DECODE, decoder, &input, &fb, &info), V2_ACCESS_UNIT);
	EXPECT_INT("delete VP9", C1(V2_DELETE, decoder), 0);

	EXPECT_INT("release queue, null", C1(V2_RELEASE_QUEUE, 0), V2_QUEUE_ID);
	EXPECT_INT("release queue", C1(V2_RELEASE_QUEUE, queue), 0);
}

static void TestVdecsw(void) {
	struct ComputeMemoryInfo cm = {sizeof(cm), 0, 0};
	struct ComputeConfigInfo cc = {sizeof(cc), 1, 2, 0, 0, 0};
	void*                    queue = 0;

	EXPECT_INT("query compute memory, null", C1(VD_QUERY_COMPUTE, 0), VD(0x102));
	cm.this_size = 8;
	EXPECT_INT("query compute memory, size", C1(VD_QUERY_COMPUTE, &cm), VD(0x101));
	cm.this_size = sizeof(cm);
	EXPECT_INT("query compute memory", C1(VD_QUERY_COMPUTE, &cm), 0);
	EXPECT_EQ("compute queue size", cm.cpu_gpu_memory_size, 8);

	cm.cpu_gpu_memory = (u8*)g_queue_memory[0] + 2;
	EXPECT_INT("allocate queue, misaligned", C3(VD_ALLOC_QUEUE, &cc, &cm, &queue), VD(0x105));
	cm.cpu_gpu_memory      = g_queue_memory[0];
	cm.cpu_gpu_memory_size = 4;
	EXPECT_INT("allocate queue, memory size", C3(VD_ALLOC_QUEUE, &cc, &cm, &queue), VD(0x104));
	cm.cpu_gpu_memory_size = 8;
	cc.queue_id            = 8;
	EXPECT_INT("allocate queue, queue 8", C3(VD_ALLOC_QUEUE, &cc, &cm, &queue), VD(0x202));
	cc.queue_id = 2;
	cc.pipe_id  = 5;
	EXPECT_INT("allocate queue, pipe 5", C3(VD_ALLOC_QUEUE, &cc, &cm, &queue), VD(0x201));
	cc.pipe_id = 1;
	EXPECT_INT("allocate queue", C3(VD_ALLOC_QUEUE, &cc, &cm, &queue), 0);
	EXPECT("the queue is its memory", queue == g_queue_memory[0]);
	EXPECT("the queue's ids", g_queue_memory[0][0] == (1u | 2u << 16) && g_queue_memory[0][1] == 0);
	void* other = 0;
	cm.cpu_gpu_memory = g_queue_memory[1];
	EXPECT_INT("allocate queue, same ids", C3(VD_ALLOC_QUEUE, &cc, &cm, &other), VD(0x110));
	cc.queue_id       = 3;
	cm.cpu_gpu_memory = g_queue_memory[0];
	EXPECT_INT("allocate queue, same memory", C3(VD_ALLOC_QUEUE, &cc, &cm, &other), VD(0x110));

	struct VdConfigInfo config;
	struct MemoryInfo   memory;
	memset(&config, 0, sizeof(config));
	memset(&memory, 0, sizeof(memory));
	EXPECT_EQ("config size", sizeof(config), 80);
	config.this_size     = sizeof(config);
	config.resource_type = 1;
	config.codec_type    = 1;
	config.max_width     = AVC_WIDTH;
	config.max_height    = AVC_HEIGHT;
	config.max_dpb       = 2;
	config.queue_depth   = 2;
	config.compute_queue = queue;
	memory.this_size     = sizeof(memory);
	config.this_size     = 72;
	EXPECT_INT("query memory, config size", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x101));
	config.this_size  = sizeof(config);
	config.codec_type = CODEC_HEVC;
	EXPECT_INT("query memory, HEVC", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x204));
	config.codec_type = 1;
	config.extra      = &config;
	EXPECT_INT("query memory, extra config", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x20b));
	config.extra       = 0;
	config.queue_depth = 9;
	EXPECT_INT("query memory, queue depth 9", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x206));
	config.queue_depth = 2;
	config.extra_dpb   = -1;
	EXPECT_INT("query memory, extra DPB -1", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x209));
	config.extra_dpb  = 1;
	config.max_height = 0;
	EXPECT_INT("query memory, height 0", C2(VD_QUERY_MEMORY, &config, &memory), VD(0x20a));
	config.max_height = AVC_HEIGHT;
	EXPECT_INT("query memory, no output", C2(VD_QUERY_MEMORY, &config, 0), VD(0x102));
	EXPECT_INT("query memory", C2(VD_QUERY_MEMORY, &config, &memory), 0);
	EXPECT("memory sizes", memory.cpu_memory_size == 240 && memory.gpu_memory_size == 0 && memory.cpu_gpu_memory_size == 0);
	EXPECT_EQ("frame size", memory.max_frame_buffer_size, 256 * 112 * 3 / 2 + 4096);
	EXPECT_EQ("frame alignment", memory.frame_buffer_alignment, 256);

	u64 state = 0;
	memory.cpu_memory = g_memory[0] + 4;
	EXPECT_INT("create, misaligned memory", C3(VD_CREATE, &config, &memory, &state), VD(0x105));
	memory.cpu_memory      = g_memory[0];
	memory.cpu_memory_size = 100;
	EXPECT_INT("create, memory size", C3(VD_CREATE, &config, &memory, &state), VD(0x104));
	memory.cpu_memory_size = 240;
	config.compute_queue   = g_queue_memory[3];
	EXPECT_INT("create, unknown queue", C3(VD_CREATE, &config, &memory, &state), VD(0x110));
	config.compute_queue = queue;
	EXPECT_INT("create", C3(VD_CREATE, &config, &memory, &state), 0);
	EXPECT("the decoder is its memory", state == (u64)g_memory[0]);
	EXPECT_EQ("the queue counts it", g_queue_memory[0][1], 1);
	EXPECT_INT("create, same memory", C3(VD_CREATE, &config, &memory, &state), VD(0x105));
	EXPECT_INT("release queue in use", C1(VD_RELEASE_QUEUE, queue), VD(0x110));

	// Checks.
	struct InputData     input  = {sizeof(input), kAvcStream, kAvcUnitSize[0], Pts(0), Dts(0), Attached(0)};
	struct VdInputResult result = {sizeof(result), 0, 0, 0};
	struct VdFrameBuffer fb     = {sizeof(fb), g_frames[0], FRAME_BUFFER_SIZE};
	struct VdOutputInfo  out;
	memset(&out, 0, sizeof(out));
	out.this_size = sizeof(out);
	EXPECT_EQ("output info size", sizeof(out), 56);
	EXPECT_INT("set input, no decoder", C2(VD_SET_INPUT, 0x40, &input), VD(0x103));
	input.au = 0;
	EXPECT_INT("set input, no AU", C2(VD_SET_INPUT, state, &input), VD(0x10e));
	input.au      = kAvcStream;
	input.au_size = 0;
	EXPECT_INT("set input, AU size 0", C2(VD_SET_INPUT, state, &input), VD(0x10d));
	input.au_size = kAvcUnitSize[0];
	EXPECT_INT("sync input, empty", C2(VD_SYNC_INPUT, state, &result), VD(0x116));
	result.this_size = 16;
	EXPECT_INT("sync input, size", C2(VD_SYNC_INPUT, state, &result), VD(0x101));
	result.this_size = sizeof(result);
	EXPECT_INT("sync output, no buffer", C2(VD_SYNC_OUTPUT, state, &out), VD(0x118));
	fb.data = g_frames[0] + 16;
	EXPECT_INT("set output, misaligned", C2(VD_SET_OUTPUT, state, &fb), VD(0x108));
	fb.data = 0;
	EXPECT_INT("set output, no buffer", C2(VD_SET_OUTPUT, state, &fb), VD(0x107));
	fb.data = g_frames[0];
	fb.size = 47103;
	EXPECT_INT("set output, too small", C2(VD_SET_OUTPUT, state, &fb), VD(0x106));
	fb.size = FRAME_BUFFER_SIZE;

	// The H.264 stream: input and output apart. With a reorder depth of 1, a picture is out
	// from the second access unit on; a buffer stays set until a picture goes into it.
	g_where = "Vdecsw";
	u32 outs = 0, held = 0;
	int buffer_set = 0;
	for (u32 i = 0; i < AVC_UNITS; i++) {
		g_index       = i;
		input.au      = kAvcStream + kAvcUnitOffset[i];
		input.au_size = kAvcUnitSize[i];
		input.pts     = Pts(kAvcUnitDisplay[i]);
		input.dts     = Dts(i);
		input.attached = Attached(i);
		EXPECT_INT("set input", C2(VD_SET_INPUT, state, &input), 0);
		EXPECT_INT("sync input", C2(VD_SYNC_INPUT, state, &result), 0);
		EXPECT("input result", result.decoded_au == input.au && result.frames == (i >= AVC_REORDER ? 1u : 0u));
		held += result.frames;
		if (!buffer_set) {
			fb.data = g_frames[outs & 1];
			EXPECT_INT("set output", C2(VD_SET_OUTPUT, state, &fb), 0);
		}
		EXPECT_INT("set output while one is set", C2(VD_SET_OUTPUT, state, &fb), VD(0x114));
		memset(&out, 0xcc, sizeof(out));
		out.this_size = sizeof(out);
		const u32 rc  = (u32)C2(VD_SYNC_OUTPUT, state, &out);
		buffer_set    = rc != 0;
		if (i < AVC_REORDER) {
			EXPECT_INT("sync output, pending", rc, VD(0x117));
			continue;
		}
		EXPECT_INT("sync output", rc, 0);
		g_index = outs;
		EXPECT("output", out.valid == 1 && out.last_frame == 0 && out.picture_count == 1 && out.codec == 1 &&
		                     out.width == AVC_WIDTH && out.height == AVC_HEIGHT && out.pitch == 256 &&
		                     out.pitch_in_bytes == 256 && out.frame_buffer == fb.data && out.format == 0);
		CheckPicture(fb.data, AVC_WIDTH, AVC_HEIGHT, 256, 0);
		struct AvcPictureInfo p, second;
		p.this_size      = sizeof(p);
		second.this_size = sizeof(second);
		EXPECT_INT("AVC picture info", C3(VD_AVC_PICTURE, &out, &p, &second), 0);
		CheckAvcPicture(&p, outs, UnitOf(kAvcUnitDisplay, AVC_UNITS, outs));
		EXPECT("second picture", second.this_size == sizeof(second) && second.is_valid == 0 && second.idr == 0);
		outs++;
	}
	g_index = 0;
	EXPECT_EQ("pictures the inputs made", held, AVC_UNITS - AVC_REORDER);
	EXPECT_EQ("pictures out", outs, AVC_UNITS - AVC_REORDER);
	EXPECT_INT("input queue full", (C2(VD_SET_INPUT, state, &input), C2(VD_SET_INPUT, state, &input),
	                                C2(VD_SET_INPUT, state, &input)),
	           VD(0x113));
	EXPECT_INT("sync input 1", C2(VD_SYNC_INPUT, state, &result), 0);
	EXPECT_INT("sync input 2", C2(VD_SYNC_INPUT, state, &result), 0);
	EXPECT_INT("reset", C1(VD_RESET, state), 0);
	EXPECT_INT("sync input after reset", C2(VD_SYNC_INPUT, state, &result), VD(0x116));

	// The stream again, then the end of it: the last picture says so.
	outs = 0;
	for (u32 i = 0; i < AVC_UNITS; i++) {
		input.au       = kAvcStream + kAvcUnitOffset[i];
		input.au_size  = kAvcUnitSize[i];
		input.pts      = Pts(kAvcUnitDisplay[i]);
		input.dts      = Dts(i);
		input.attached = Attached(i);
		C2(VD_SET_INPUT, state, &input);
		C2(VD_SYNC_INPUT, state, &result);
		fb.data = g_frames[outs & 1];
		C2(VD_SET_OUTPUT, state, &fb);
		out.this_size = sizeof(out);
		if (C2(VD_SYNC_OUTPUT, state, &out) == 0) outs++;
	}
	EXPECT_INT("finalize", C1(VD_FINALIZE, state), 0);
	EXPECT_INT("set input after the end", C2(VD_SET_INPUT, state, &input), VD(0x100));
	fb.data = g_frames[outs & 1];
	C2(VD_SET_OUTPUT, state, &fb);
	EXPECT_INT("sync output after the end", C2(VD_SYNC_OUTPUT, state, &out), 0);
	EXPECT("the last picture", out.valid == 1 && out.last_frame == 1);
	struct AvcPictureInfo p;
	p.this_size = sizeof(p);
	EXPECT_INT("last picture info", C3(VD_AVC_PICTURE, &out, &p, 0), 0);
	EXPECT_EQ("last picture pts", p.pts, Pts(AVC_UNITS - 1));
	EXPECT_EQ("pictures before the end", outs, AVC_UNITS - AVC_REORDER);
	g_where = "";
	C2(VD_SET_OUTPUT, state, &fb);
	EXPECT_INT("sync output, no more", C2(VD_SYNC_OUTPUT, state, &out), VD(0x117));
	EXPECT_INT("finalize again", C1(VD_FINALIZE, state), 0);

	p.this_size = 104;
	EXPECT_INT("AVC picture info, size 104", C3(VD_AVC_PICTURE, &out, &p, 0), VD(0x101));
	p.this_size = sizeof(p);
	out.valid   = 0;
	EXPECT_INT("AVC picture info, not valid", C3(VD_AVC_PICTURE, &out, &p, 0), VD(0x10f));
	EXPECT_INT("AVC picture info, null", C3(VD_AVC_PICTURE, 0, &p, 0), VD(0x102));

	EXPECT_INT("delete", C1(VD_DELETE, state), 0);
	EXPECT_EQ("the queue forgets it", g_queue_memory[0][1], 0);
	EXPECT_INT("delete again", C1(VD_DELETE, state), VD(0x103));
	EXPECT_INT("finalize, deleted", C1(VD_FINALIZE, state), VD(0x103));
	EXPECT_INT("release queue", C1(VD_RELEASE_QUEUE, queue), 0);
	EXPECT_INT("release queue again", C1(VD_RELEASE_QUEUE, queue), VD(0x110));
}

// ============================================================================================
// Psml
// ============================================================================================

static void TestPsml(void) {
	u64 out[3] = {0};
	EXPECT_INT("Psml initialize (not a PS5 Pro)", C0("3WVD91e12ZQ"), 0x8a810012);
	EXPECT_INT("Psml shared requirements", C2("+2KpvixvL6E", out, out), 0x8a810001);
	EXPECT_INT("Psml dispatch", C3("94iBp3KvIuI", out, out, out), 0x8a810001);
	EXPECT_INT("Psml validate context", C1("GJY0MvuTcs8", out), 0x8a810001);
	EXPECT_INT("MFSR2 initialize", C0("o+NM86gEwFE"), 0x8a8a0012);
	EXPECT_INT("MFSR2 dispatch packets", C3("lrJwpLjKXRc", out, out, out), 0x8a8a0001);
	EXPECT("nothing written", out[0] == 0 && out[1] == 0 && out[2] == 0);
}

static void RunAll(void) {
	TestVoice();
	TestAudiodec();
	TestVideodec2();
	TestVdecsw();
	TestPsml();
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
