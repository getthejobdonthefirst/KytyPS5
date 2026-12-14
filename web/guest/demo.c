// Guest test program for the KytyPS5 web proof of concept. It is compiled for x86-64 and executed
// by the CPU interpreter in the browser. It animates a pattern into a framebuffer, draws a square
// you can move with the arrow keys or a gamepad, and presents each frame through an HLE call.

#include "hle_abi.h"

typedef unsigned int       u32;
typedef unsigned long long u64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
};

#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

enum { W = 320, H = 180, BOX = 16 };

static u32 g_fb[W * H];

// Small integer sine table (one quarter wave, 0..255) so the guest needs no libm.
static const unsigned char kQuarterSine[65] = {
	0,   6,   13,  19,  25,  31,  37,  44,  50,  56,  62,  68,  74,  80,  86,  92,  97,
	103, 109, 114, 120, 125, 130, 136, 141, 146, 150, 155, 160, 164, 169, 173, 177, 181,
	185, 189, 193, 196, 200, 203, 206, 209, 212, 215, 217, 220, 222, 224, 226, 228, 230,
	232, 233, 235, 236, 237, 238, 239, 240, 241, 241, 242, 242, 242, 243};

static int Sin8(u32 phase) { // phase 0..255 -> -243..243
	u32 p = phase & 255u;
	u32 q = p & 63u;
	int v;
	switch (p >> 6u) {
		case 0: v = kQuarterSine[q]; break;
		case 1: v = kQuarterSine[64 - q]; break;
		case 2: v = -kQuarterSine[q]; break;
		default: v = -kQuarterSine[64 - q]; break;
	}
	return v;
}

static u32 g_palette[256];
static int g_sin_x[W];
static int g_sin_y[H];

static void Draw(u32 t, int box_x, int box_y, int pressed) {
	// Per-frame tables keep the per-pixel work to two loads, an add and a palette lookup.
	for (u32 i = 0; i < 256; i++) {
		u32 r = (u32)(128 + Sin8(i + t) / 2);
		u32 g = (u32)(128 + Sin8(i + t + 85u) / 2);
		u32 b = (u32)(128 + Sin8(i + t * 2u + 170u) / 2);
		g_palette[i] = 0xff000000u | (b << 16u) | (g << 8u) | r;
	}
	for (int x = 0; x < W; x++) {
		g_sin_x[x] = Sin8((u32)(x * 2) + t * 2u) + Sin8((u32)x + t);
	}
	for (int y = 0; y < H; y++) {
		g_sin_y[y] = Sin8((u32)(y * 3) + t);
	}
	for (int y = 0; y < H; y++) {
		u32*      row = g_fb + y * W;
		const int sy  = g_sin_y[y];
		for (int x = 0; x < W; x++) {
			row[x] = g_palette[(u32)(g_sin_x[x] + sy) / 4u & 255u];
		}
	}
	u32 color = pressed ? 0xff3030ffu : 0xffffffffu;
	for (int y = box_y; y < box_y + BOX; y++) {
		for (int x = box_x; x < box_x + BOX; x++) {
			if (x >= 0 && x < W && y >= 0 && y < H) {
				g_fb[y * W + x] = color;
			}
		}
	}
}

void _start(void) {
	IMPORTS->print("Hello from x86-64 guest code running in WebAssembly!\n");

	int box_x = W / 2 - BOX / 2;
	int box_y = H / 2 - BOX / 2;
	u64 start = IMPORTS->get_time_us();

	for (u32 frame = 0;; frame++) {
		u32 buttons = IMPORTS->get_buttons();
		if ((buttons & KYTY_WEB_BUTTON_LEFT) != 0 && box_x > 0) box_x -= 3;
		if ((buttons & KYTY_WEB_BUTTON_RIGHT) != 0 && box_x < W - BOX) box_x += 3;
		if ((buttons & KYTY_WEB_BUTTON_UP) != 0 && box_y > 0) box_y -= 3;
		if ((buttons & KYTY_WEB_BUTTON_DOWN) != 0 && box_y < H - BOX) box_y += 3;

		u32 t = (u32)((IMPORTS->get_time_us() - start) / 16000u);
		Draw(t, box_x, box_y, (buttons & KYTY_WEB_BUTTON_CROSS) != 0);
		IMPORTS->present(g_fb, W, H);
	}
}
