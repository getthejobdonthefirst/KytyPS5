// PS5 texture reading: T# decode, linear and Standard4KB-tiled 32-bit textures, detiled with
// KytyPS5's tile tables and compared against the swizzle in KytyPS5's gpu_tiler_standard.inc.
import createModule from '../../_Build/web/kyty_web.js';

const kyty = await createModule({ print: () => {}, printErr: () => {} });
const check = (cond, what) => { if (!cond) { console.error('FAIL:', what); process.exit(1); } };

// T# for a 2D k8_8_8_8UNorm texture at base (256-byte aligned).
export function tsharp(base, width, height, tileMode, dstSel = [4, 5, 6, 7], format = 56) {
	const t = new Uint32Array(8);
	t[0] = (base / 256) >>> 0;
	t[1] = (Math.floor(base / 256 / 2 ** 32) & 0xff) | (format << 20) | (((width - 1) & 3) << 30);
	t[2] = ((width - 1) >> 2) | ((height - 1) << 14);
	t[3] = dstSel[0] | (dstSel[1] << 3) | (dstSel[2] << 6) | (dstSel[3] << 9) | (tileMode << 20) | (9 << 28);
	return t;
}
// gpu_tiler_standard.inc, ELEMENT_BYTES = 4: byte offset of (x, y) inside a 4 KiB block of 32x32.
const standard4 = (x, y) => (((y << 4) & 0x070) ^ ((y << 5) & 0x100) ^ ((y << 6) & 0x400) ^
	((x << 2) & 0x00c) ^ ((x << 5) & 0x080) ^ ((x << 6) & 0x200) ^ ((x << 7) & 0x800)) >>> 0;
const texel = (x, y) => (x | (y << 8) | (0x5a << 16) | (0xff << 24)) >>> 0;

const base = 0x500000000, W = 64, H = 64;
// Linear.
{
	const mem = new Uint32Array(W * H);
	for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mem[y * W + x] = texel(x, y);
	kyty.setShaderMemory(base, mem);
	const t = kyty.readTexture(tsharp(base, W, H, 0));
	check(t.ok, 'linear: ' + t.error);
	const px = new Uint32Array(t.data.buffer);
	check(t.width === W && t.height === H && t.format === 'rgba8unorm', 'linear size/format');
	check(px[5 * W + 7] === texel(7, 5), 'linear texel');
	console.log('linear 64x64: OK');
}
// Standard4KB (tile mode 5): 2x2 blocks of 32x32.
{
	const mem = new Uint32Array(W * H);
	for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
		const block = (y >> 5) * (W >> 5) + (x >> 5);
		mem[(block * 4096 + standard4(x & 31, y & 31)) / 4] = texel(x, y);
	}
	kyty.setShaderMemory(base, mem);
	const t = kyty.readTexture(tsharp(base, W, H, 5));
	check(t.ok, 'tiled: ' + t.error);
	const px = new Uint32Array(t.data.buffer);
	let bad = 0;
	for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (px[y * W + x] !== texel(x, y)) bad++;
	check(bad === 0, `tiled: ${bad} texels wrong`);
	console.log('Standard4KB 64x64: OK');
}
// DST_SEL swizzle: BGRA -> RGBA.
{
	kyty.setShaderMemory(base, new Uint32Array([0x11223344]));
	const t = kyty.readTexture(tsharp(base, 1, 1, 0, [6, 5, 4, 7]));
	check(t.ok && new Uint32Array(t.data.buffer)[0] === 0x11443322, 'swizzle ' + (t.data && new Uint32Array(t.data.buffer)[0].toString(16)));
	console.log('swizzle: OK');
}
console.log('texture_test OK');
