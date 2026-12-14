// Floating-point guest test program for the KytyPS5 web proof of concept. It renders an animated
// Julia set with SSE scalar math and post-processes the frame with loops the compiler vectorizes
// to packed SSE. Arrow keys / gamepad move the Julia constant.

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

enum { W = 320, H = 180, MAX_ITER = 48 };

static u32   g_fb[W * H];
static float g_value[W * H];
static u32   g_palette[256];

// sin(x) for any x, via range reduction and a polynomial; good enough for animation.
static float Sin(float x) {
	const float two_pi = 6.28318530718f;
	float       k      = (float)(int)(x / two_pi);
	x -= k * two_pi;
	if (x < 0.0f) x += two_pi;
	if (x > 3.14159265359f) x -= two_pi;
	float x2 = x * x;
	return x * (1.0f - x2 / 6.0f * (1.0f - x2 / 20.0f * (1.0f - x2 / 42.0f)));
}

static void BuildPalette(float t) {
	for (int i = 0; i < 256; i++) {
		float f = (float)i / 255.0f;
		float r = 0.5f + 0.5f * Sin(6.28318f * (f + t * 0.10f));
		float g = 0.5f + 0.5f * Sin(6.28318f * (f + t * 0.10f + 0.33f));
		float b = 0.5f + 0.5f * Sin(6.28318f * (f + t * 0.10f + 0.67f));
		g_palette[i] = 0xff000000u | ((u32)(b * 255.0f) << 16u) | ((u32)(g * 255.0f) << 8u) |
		               (u32)(r * 255.0f);
	}
}

static void Julia(float cr, float ci, float zoom) {
	const float sx = 3.2f / (W * zoom), sy = 1.8f / (H * zoom);
	for (int y = 0; y < H; y++) {
		for (int x = 0; x < W; x++) {
			float zr = (x - W / 2) * sx;
			float zi = (y - H / 2) * sy;
			int   n  = 0;
			float m  = 0.0f;
			for (; n < MAX_ITER; n++) {
				float rr = zr * zr, ii = zi * zi;
				m = rr + ii;
				if (m > 4.0f) break;
				zi = 2.0f * zr * zi + ci;
				zr = rr - ii + cr;
			}
			// Smooth-ish escape value in [0, 1].
			g_value[y * W + x] = n == MAX_ITER ? 0.0f : ((float)n + 1.0f - m * 0.0625f) / MAX_ITER;
		}
	}
}

// Packed-friendly post-processing: vignette and gamma-ish curve over the whole frame.
static void Shade(void) {
	for (int y = 0; y < H; y++) {
		float dy = (float)(y - H / 2) / (float)(H / 2);
		float vy = 1.0f - 0.35f * dy * dy;
		float* row = g_value + y * W;
		for (int x = 0; x < W; x++) {
			float v = row[x] * vy;
			row[x] = v * (2.0f - v);
		}
	}
	for (int i = 0; i < W * H; i++) {
		float v = g_value[i];
		v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
		g_fb[i] = g_palette[(int)(v * 255.0f)];
	}
}

void _start(void) {
	IMPORTS->print("SSE test: Julia set with scalar and packed float math\n");
	u64   start = IMPORTS->get_time_us();
	float ox = 0.0f, oy = 0.0f;
	for (;;) {
		float t = (float)(IMPORTS->get_time_us() - start) / 1000000.0f;
		u32   b = IMPORTS->get_buttons();
		if (b & KYTY_WEB_BUTTON_LEFT) ox -= 0.01f;
		if (b & KYTY_WEB_BUTTON_RIGHT) ox += 0.01f;
		if (b & KYTY_WEB_BUTTON_UP) oy -= 0.01f;
		if (b & KYTY_WEB_BUTTON_DOWN) oy += 0.01f;
		float cr = -0.745f + 0.06f * Sin(t * 0.7f) + ox;
		float ci = 0.186f + 0.05f * Sin(t * 0.5f + 1.0f) + oy;
		float zoom = (b & KYTY_WEB_BUTTON_CROSS) ? 2.0f : 1.0f;
		BuildPalette(t);
		Julia(cr, ci, zoom);
		Shade();
		IMPORTS->present(g_fb, W, H);
	}
}
