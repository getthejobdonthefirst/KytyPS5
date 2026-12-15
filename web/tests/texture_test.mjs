// PS5 texture reading: T# decode, linear and Standard4KB-tiled 32-bit textures, detiled with
// KytyPS5's tile tables and compared against the swizzle in KytyPS5's gpu_tiler_standard.inc;
// mip chains (laid out as a captured PS5 texture array in KytyPS5's shaderCfgTests.cpp), array
// layers, views of one layer or from a later level, and 3D textures.
import createModule from '../../_Build/web/kyty_web.js';

const kyty = await createModule({ print: () => {}, printErr: () => {} });
const check = (cond, what) => { if (!cond) { console.error('FAIL:', what); process.exit(1); } };

// T# for a 2D k8_8_8_8UNorm texture at base (256-byte aligned).
// o: { type (9 2D, 10 3D, 11 cube, 13 2D array), depth (DEPTH + 1: layers or 3D depth),
// baseArray, baseLevel, lastLevel, maxMip }.
export function tsharp(base, width, height, tileMode, dstSel = [4, 5, 6, 7], format = 56, o = {}) {
	const t = new Uint32Array(8);
	t[0] = (base / 256) >>> 0;
	t[1] = (Math.floor(base / 256 / 2 ** 32) & 0xff) | (format << 20) | (((width - 1) & 3) << 30);
	t[2] = ((width - 1) >> 2) | ((height - 1) << 14);
	t[3] = (dstSel[0] | (dstSel[1] << 3) | (dstSel[2] << 6) | (dstSel[3] << 9) | ((o.baseLevel ?? 0) << 12) |
		((o.lastLevel ?? 0) << 16) | (tileMode << 20) | ((o.type ?? 9) << 28)) >>> 0;
	t[4] = (((o.depth ?? 1) - 1) | ((o.baseArray ?? 0) << 16)) >>> 0;
	t[5] = (o.maxMip ?? 0) << 4;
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
// A texel that says where it is: level, layer and position.
const marked = (level, layer, x, y) => ((x & 0xff) | ((y & 0xff) << 8) | (layer << 16) | (level << 24)) >>> 0;
const pixels = (level) => new Uint32Array(level.data.buffer, level.data.byteOffset, level.data.byteLength / 4);
// The captured PS5 256x256 RGBA8 Standard4KB atlas of KytyPS5's shaderCfgTests.cpp: each layer is a
// 0x56000-byte chain of 9 levels, with level 0 at 0x16000, level 1 at 0x6000, level 2 at 0x2000,
// level 3 at 0x1000 and levels 4 to 8 in the tail block at 0. Here with 3 layers.
{
	const layerSize = 0x56000, layers = 3;
	const offsets = [0x16000, 0x6000, 0x2000, 0x1000];
	const mem = new Uint32Array(layerSize * layers / 4);
	for (let layer = 0; layer < layers; layer++) {
		for (let level = 0; level < 4; level++) {
			const size = 256 >> level, pitch = Math.max(32, size);
			for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
				const block = (y >> 5) * (pitch >> 5) + (x >> 5);
				mem[(layer * layerSize + offsets[level] + block * 4096 + standard4(x & 31, y & 31)) / 4] = marked(level, layer, x, y);
			}
		}
	}
	kyty.setShaderMemory(base, mem);
	const all = { type: 13, depth: layers, lastLevel: 8, maxMip: 8 };
	const t = kyty.readTexture(tsharp(base, 256, 256, 5, undefined, 56, all), 5);
	check(t.ok, 'mip chain: ' + t.error);
	check(t.levels.length === 9 && t.slices === layers && t.view === '2d-array' && t.dimension === '2d', 'mip chain shape');
	check(t.sourceSize === layerSize * layers, `mip chain reads ${t.sourceSize} bytes`);
	let bad = 0;
	for (let level = 0; level < 4; level++) {
		const l = t.levels[level], size = 256 >> level, px = pixels(l);
		check(l.width === size && l.height === size && l.slices === layers && l.rows === size, `level ${level} size`);
		for (let layer = 0; layer < layers; layer++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
			if (px[(layer * size + y) * size + x] !== marked(level, layer, x, y)) bad++;
		}
	}
	check(bad === 0, `mip chain: ${bad} texels wrong`);
	check(t.levels[8].width === 1 && t.levels[8].height === 1, 'last level is 1x1');
	console.log('Standard4KB 256x256, 9 levels, 3 layers: OK');

	// A 2D view of layer 2, from level 1 to 3.
	const v = kyty.readTexture(tsharp(base, 256, 256, 5, undefined, 56, { ...all, baseArray: 2, baseLevel: 1, lastLevel: 3 }), 3);
	check(v.ok, 'view: ' + v.error);
	check(v.levels.length === 3 && v.slices === 1 && v.view === '2d' && v.width === 128, 'view shape');
	bad = 0;
	for (let i = 0; i < 3; i++) {
		const size = 128 >> i, px = pixels(v.levels[i]);
		for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (px[y * size + x] !== marked(i + 1, 2, x, y)) bad++;
	}
	check(bad === 0, `view: ${bad} texels wrong`);
	console.log('view of layer 2, levels 1 to 3: OK');

	// A cube: six faces even when DEPTH says one.
	const c = kyty.readTexture(tsharp(base, 256, 256, 5, undefined, 56, { type: 11, depth: 1, lastLevel: 8, maxMip: 8 }), 5);
	check(c.ok && c.slices === 6 && c.view === '2d-array', 'cube has six faces');
	check(pixels(c.levels[1])[(2 * 128 + 3) * 128 + 4] === marked(1, 2, 4, 3), 'cube face 2');
	console.log('cube: OK');
}
// Linear mip chain: 64x64 RGBA8 with 7 levels, rows of 64 texels (256 bytes), smallest level first.
{
	const offsets = [16128, 7936, 3840, 1792, 768, 256, 0];
	const mem = new Uint32Array(32512 / 4);
	for (let level = 0; level < 7; level++) {
		const size = 64 >> level;
		for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) mem[(offsets[level] + y * 256 + x * 4) / 4] = marked(level, 0, x, y);
	}
	kyty.setShaderMemory(base, mem);
	const t = kyty.readTexture(tsharp(base, 64, 64, 0, undefined, 56, { lastLevel: 6, maxMip: 6 }), 3);
	check(t.ok && t.levels.length === 7, 'linear chain: ' + t.error);
	let bad = 0;
	for (let level = 0; level < 7; level++) {
		const size = 64 >> level, px = pixels(t.levels[level]);
		for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (px[y * size + x] !== marked(level, 0, x, y)) bad++;
	}
	check(bad === 0, `linear chain: ${bad} texels wrong`);
	console.log('linear 64x64, 7 levels: OK');
}
// Linear 3D: 64x8x4, slices of 64x8 texels one after another.
{
	const mem = new Uint32Array(64 * 8 * 4);
	for (let z = 0; z < 4; z++) for (let y = 0; y < 8; y++) for (let x = 0; x < 64; x++) mem[(z * 8 + y) * 64 + x] = marked(0, z, x, y);
	kyty.setShaderMemory(base, mem);
	const t = kyty.readTexture(tsharp(base, 64, 8, 0, undefined, 56, { type: 10, depth: 4 }), 4);
	check(t.ok, '3D: ' + t.error);
	check(t.dimension === '3d' && t.view === '3d' && t.slices === 4, '3D shape');
	const px = pixels(t.levels[0]);
	let bad = 0;
	for (let z = 0; z < 4; z++) for (let y = 0; y < 8; y++) for (let x = 0; x < 64; x++) if (px[(z * 8 + y) * 64 + x] !== marked(0, z, x, y)) bad++;
	check(bad === 0, `3D: ${bad} texels wrong`);
	check(!kyty.readTexture(tsharp(base, 64, 8, 0, undefined, 56, { type: 10, depth: 4 }), 3).ok, 'a 3D texture bound as 2D is refused');
	console.log('linear 3D 64x8x4: OK');
}
// Formats beyond 32-bit RGBA: 16-bit UNorm and SNorm become half floats, integers stay as they are.
{
	const half = (h) => { // IEEE half -> number
		const e = (h >> 10) & 0x1f, m = h & 0x3ff, sign = h & 0x8000 ? -1 : 1;
		return sign * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
	};
	const mem = new Uint16Array(64 * 4 * 4); // 64x4 texels of 4 channels
	const unorm = [0, 65535, 32768, 16384], snorm = [0x8000, 0x7fff, 0xc000, 0];
	for (let i = 0; i < 64 * 4; i++) for (let c = 0; c < 4; c++) mem[i * 4 + c] = unorm[c];
	kyty.setShaderMemory(base, new Uint32Array(mem.buffer));
	let t = kyty.readTexture(tsharp(base, 64, 4, 0, undefined, 65), 3); // k16_16_16_16UNorm
	check(t.ok && t.format === 'rgba16float', '16-bit UNorm: ' + (t.error ?? t.format));
	let h = new Uint16Array(t.levels[0].data.buffer, t.levels[0].data.byteOffset, 4);
	const got = [...h].map(half);
	check(Math.abs(got[0]) < 1e-6 && got[1] === 1 && Math.abs(got[2] - 0.5) < 1e-3 && Math.abs(got[3] - 0.25) < 1e-3, `16-bit UNorm values ${got}`);
	for (let i = 0; i < 64 * 4; i++) for (let c = 0; c < 4; c++) mem[i * 4 + c] = snorm[c];
	kyty.setShaderMemory(base, new Uint32Array(mem.buffer));
	t = kyty.readTexture(tsharp(base, 64, 4, 0, undefined, 66), 3); // k16_16_16_16SNorm
	h = new Uint16Array(t.levels[0].data.buffer, t.levels[0].data.byteOffset, 4);
	const sgot = [...h].map(half);
	check(t.ok && sgot[0] === -1 && sgot[1] === 1 && Math.abs(sgot[2] + 0.5) < 1e-3 && sgot[3] === 0, `16-bit SNorm values ${sgot}`);
	const ints = new Uint32Array(64 * 4).map((_, i) => i * 1000003);
	kyty.setShaderMemory(base, ints);
	t = kyty.readTexture(tsharp(base, 64, 4, 0, undefined, 20), 3); // k32UInt
	check(t.ok && t.format === 'r32uint', '32-bit UInt: ' + (t.error ?? t.format));
	const px = new Uint32Array(t.levels[0].data.buffer, t.levels[0].data.byteOffset, 64 * 4);
	check(px.every((v, i) => v === ints[i]), '32-bit UInt values');
	console.log('16-bit UNorm/SNorm as half floats, 32-bit UInt: OK');
}
// BC textures: kept as blocks where the device takes them, decoded to texels (bcdec) where it
// doesn't (setTextureCompression): a linear 256x8 BC1 texture whose block (bx, by) is all colour
// (bx, by, 0) in RGB565, also read through a BGRA DST_SEL; BC4 UNorm and SNorm; a reserved BC6H
// mode (black, alpha 1). DST_SEL that the texels don't already reflect comes back as the view's
// swizzle.
{
	const W = 256, blocksX = W / 4;
	const blocks = (rows, size, fill) => {
		const mem = new Uint8Array(blocksX * rows * size), dv = new DataView(mem.buffer);
		for (let by = 0; by < rows; by++) for (let bx = 0; bx < blocksX; bx++) fill(dv, (by * blocksX + bx) * size, bx, by);
		return new Uint32Array(mem.buffer);
	};
	kyty.setShaderMemory(base, blocks(2, 8, (dv, o, bx, by) => dv.setUint16(o, ((bx & 31) << 11) | ((by & 63) << 5), true)));
	kyty.setTextureCompression(true, true);
	let t = kyty.readTexture(tsharp(base, W, 8, 0, undefined, 169), 3); // kBc1UNorm
	check(t.ok && t.format === 'bc1-rgba-unorm' && !t.decoded && t.levels[0].columns === blocksX && t.levels[0].rows === 2,
		'BC1 kept as blocks: ' + (t.error ?? JSON.stringify([t.format, t.levels[0].columns, t.levels[0].rows])));
	kyty.setTextureCompression(false, false);
	// The decoder scales 5 and 6 bit channels exactly (rounded), not by repeating bits.
	const e5 = (v) => Math.round((v * 255) / 31), e6 = (v) => Math.round((v * 255) / 63);
	for (const [dstSel, order] of [[[4, 5, 6, 7], [0, 1, 2]], [[6, 5, 4, 7], [2, 1, 0]]]) {
		t = kyty.readTexture(tsharp(base, W, 8, 0, dstSel, 169), 3);
		check(t.ok && t.format === 'rgba8unorm' && t.decoded && t.swizzle === 'rgba' && t.levels[0].bytesPerRow === W * 4 &&
			t.levels[0].rows === 8 && t.levels[0].columns === W, 'BC1 decoded: ' + (t.error ?? JSON.stringify([t.format, t.swizzle])));
		const d = t.levels[0].data;
		let bad = 0;
		for (let y = 0; y < 8; y++) {
			for (let x = 0; x < W; x++) {
				const i = (y * W + x) * 4, rgb = [e5((x >> 2) & 31), e6(y >> 2), 0];
				if (d[i + order[0]] !== rgb[0] || d[i + order[1]] !== rgb[1] || d[i + order[2]] !== rgb[2] || d[i + 3] !== 255) bad++;
			}
		}
		check(bad === 0, `BC1 decoded with DST_SEL ${dstSel}: ${bad} texels wrong`);
	}
	kyty.setShaderMemory(base, blocks(1, 8, (dv, o) => { dv.setUint8(o, 200); dv.setUint8(o + 1, 10); }));
	t = kyty.readTexture(tsharp(base, W, 4, 0, [4, 4, 4, 1], 175), 3); // kBc4UNorm, read as (r, r, r, 1)
	check(t.ok && t.format === 'r8unorm' && t.swizzle === 'rrr1' && t.levels[0].data.length === W * 4 && t.levels[0].data.every((v) => v === 200),
		'BC4 UNorm decoded: ' + (t.error ?? JSON.stringify([t.format, t.swizzle, t.levels[0].data[0]])));
	kyty.setShaderMemory(base, blocks(1, 8, (dv, o) => { dv.setUint8(o, 0x81); dv.setUint8(o + 1, 0x7f); }));
	t = kyty.readTexture(tsharp(base, W, 4, 0, undefined, 176), 3); // kBc4SNorm: every texel endpoint 0, -127
	check(t.ok && t.format === 'r8snorm' && t.levels[0].data.every((v) => v === 0x81), 'BC4 SNorm decoded: ' + (t.error ?? t.levels[0].data[0]));
	kyty.setShaderMemory(base, blocks(1, 16, (dv, o) => dv.setUint8(o, 0x13)));
	t = kyty.readTexture(tsharp(base, W, 4, 0, undefined, 179), 3); // kBc6UFloat, reserved mode 10011
	const h = new Uint16Array(t.levels[0].data.buffer, t.levels[0].data.byteOffset, 8);
	check(t.ok && t.format === 'rgba16float' && t.levels[0].bytesPerRow === W * 8 && [...h].join() === '0,0,0,15360,0,0,0,15360',
		'BC6H decoded: ' + (t.error ?? JSON.stringify([t.format, ...h])));
	kyty.setTextureCompression(true, true);
	kyty.setShaderMemory(base, new Uint32Array(64 * 4));
	t = kyty.readTexture(tsharp(base, 64, 4, 0, [4, 0, 0, 1], 1), 3); // k8UNorm read as (r, 0, 0, 1)
	check(t.ok && t.format === 'r8unorm' && t.swizzle === 'r001', 'R8 swizzle: ' + (t.error ?? t.swizzle));
	console.log('BC1/BC4/BC6H as blocks and decoded, DST_SEL reordered or left to the view: OK');
}
console.log('texture_test OK');
