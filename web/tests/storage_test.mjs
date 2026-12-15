// Runs guest/make_storage_test.py's program and checks its three compute dispatches: each
// shader's storage image (T# format, read and written flags; the image dispatch C also reads is
// a second, sampled binding, as KytyPS5's recompiler makes it), the WGSL storage textures naga
// writes for the formats the page binds (or stand-ins, or none given), and how the page plans to
// bind each image for devices with and without the formats.
//
// Usage: python3 web/guest/make_storage_test.py /tmp/storagetest && node web/tests/storage_test.mjs /tmp/storagetest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
import { GpuWeb, bindingKinds, describeTsharp, texelBytes } from '../src/gpu_web.mjs';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/storagetest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
const toWgsl = await loadSpirvToWgsl(fs.readFileSync(here + '../../_Build/web/spirv_to_wgsl.wasm'));
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
assert.ok(JSON.parse(m.loadGuest('/app0/eboot.bin')).ok);
const BASE = 0x800000000, DATA = 0x2000;
// The program submits, flips to image A (PRESENT status 4) and exits (HLE call 4).
assert.strictEqual(m.runGuest(1e6), 4);
assert.strictEqual(m.frameAddress(), BASE + DATA + 0x1000, 'flip shows image A');
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);

const draws = m.takeDraws();
assert.strictEqual(draws.length, 3);
const expected = [
	{ shader: 0x300, image: 0x1000, format: 'rgba8unorm', sampled: false, rows: 16 },
	{ shader: 0x400, image: 0x2000, format: 'rg16float', sampled: false, rows: 16 },
	{ shader: 0x500, image: 0xC00, format: 'r32uint', sampled: true, rows: 4 },
];
const compiled = draws.map((d, i) => {
	assert.strictEqual(d.kind, 1);
	assert.strictEqual(d.csAddr, BASE + DATA + expected[i].shader);
	assert.deepStrictEqual([...d.threads], [16, expected[i].rows, 1]);
	const c = m.compileShader(m.readShaderCode(d.csAddr), 3, false, { userData: d.csUserData, shaderBase: d.csAddr,
		compute: { threads: [...d.threads], rsrc2: d.csRsrc2, waveSize: 64 } });
	assert.ok(c.ok, c.error);
	const e = expected[i];
	assert.strictEqual(c.bindings.images.length, e.sampled ? 2 : 1);
	const image = c.bindings.images.find((x) => x.storage);
	assert.deepStrictEqual([image.format, image.read, image.written, image.atomic, image.uint],
		[e.format, false, true, false, e.format === 'r32uint'], `dispatch ${i} storage image`);
	if (e.sampled) {
		const read = c.bindings.images.find((x) => !x.storage);
		assert.deepStrictEqual([read.format, [...read.tsharp]], [e.format, [...image.tsharp]], 'the image C reads, as a sampled binding');
	}
	const t = describeTsharp(image.tsharp);
	assert.deepStrictEqual([t.address, t.width, t.height, t.type, t.maxMip], [BASE + DATA + e.image, 16, e.rows, 9, 0]);
	return { c, image };
});

// naga: each storage texture in the format given for its (binding, element), with the access
// its uses need.
const wgsl = (i, format) => {
	const { c, image } = compiled[i];
	const out = toWgsl(c.spirv, 0, format ? `${image.binding} ${image.element} ${format}` : '');
	assert.ok(out.ok, out.error);
	return out.wgsl;
};
const storageSlots = (text) => [...bindingKinds(text).values()].filter((s) => s.kind === 'storage')
	.map((s) => `${s.dimension} ${s.format} ${s.access}`);
assert.match(wgsl(0, 'rgba8unorm'), /0\.0625f \* f32/, 'A scales the thread ids by 1/16');
assert.match(wgsl(1, 'rg16float'), /0\.5f/, 'B adds 0.5');
assert.match(wgsl(2, 'r32uint'), /1000u/, 'C adds 1000');
assert.deepStrictEqual(storageSlots(wgsl(0, 'rgba8unorm')), ['2d rgba8unorm write']);
assert.deepStrictEqual(storageSlots(wgsl(1, 'rg16float')), ['2d rg16float write']);
assert.deepStrictEqual(storageSlots(wgsl(1, 'rgba16float')), ['2d rgba16float write'], 'stand-in format');
assert.deepStrictEqual(storageSlots(wgsl(2, 'r32uint')), ['2d r32uint write']);
assert.deepStrictEqual(storageSlots(wgsl(0)), ['2d r32float write'], 'no format given: r32float');
assert.deepStrictEqual(storageSlots(wgsl(2)), ['2d r32uint write'], 'no format given: r32uint');
assert.deepStrictEqual([...bindingKinds(wgsl(2, 'r32uint')).values()].filter((x) => x.kind === 'u32').length, 1, 'C reads a texture_2d<u32>');
const bad = toWgsl(compiled[0].c.spirv, 0, `${compiled[0].image.binding} 0 bc1-rgba-unorm`);
assert.ok(!bad.ok && /not a storage texture format/.test(bad.error), bad.error);

// The page's plan for each image on a device that stores every format, on one without
// texture-formats-tier1 (rg16float through an rgba16float stand-in), and on one that can't
// read-write r32uint.
const caps = (overrides = {}) => new Map(['rgba8unorm', 'rg16float', 'r32uint'].map((f) =>
	[f, { write: true, read: true, readWrite: f === 'r32uint', render: true, ...overrides[f] }]));
const plan = (formatCaps, image) => GpuWeb.prototype.storagePlan.call({ formatCaps }, image);
const [a, b, c] = compiled.map((x) => x.image);
assert.deepStrictEqual(plan(caps(), a), { format: 'rgba8unorm', direct: true });
assert.deepStrictEqual(plan(caps(), b), { format: 'rg16float', direct: true });
assert.deepStrictEqual(plan(caps(), c), { format: 'r32uint', direct: true });
assert.deepStrictEqual(plan(caps({ rg16float: { write: false, read: false } }), b), { format: 'rgba16float', proxy: true });
assert.deepStrictEqual(plan(caps({ r32uint: { write: false } }), c), { format: 'rgba32uint', proxy: true });
assert.deepStrictEqual(plan(caps(), { ...c, read: true }), { format: 'r32uint', direct: true }, 'read_write r32uint');
assert.match(plan(caps({ r32uint: { readWrite: false } }), { ...c, read: true }).error, /reads and writes r32uint/);
assert.match(plan(caps({ rg16float: { write: false, render: false } }), b).error, /neither store nor render/);
assert.deepStrictEqual(plan(caps(), { ...a, format: 'rgba8unorm-srgb' }), { format: 'rgba8unorm', direct: true }, 'sRGB stores through UNorm');
assert.deepStrictEqual(plan(caps(), { ...a, tsharp: [0, 0, 0, 0, 0, 0, 0, 0] }), { format: 'r32float', missing: true });
assert.match(plan(caps(), { ...a, atomic: true }).error, /atomics/);
assert.match(plan(caps(), { ...c, format: 'rgba8unorm' }).error, /integer shader writes rgba8unorm/);
assert.deepStrictEqual([texelBytes('r8unorm'), texelBytes('rg16float'), texelBytes('rgba16float'), texelBytes('rgba32uint'), texelBytes('bc1-rgba-unorm')],
	[1, 4, 8, 16, 0]);
console.log('OK: three storage images, their WGSL storage textures and how each is bound');
