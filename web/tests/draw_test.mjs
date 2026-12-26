// Runs guest/make_draw_test.py's program and checks the draws its command buffer records:
// shader addresses and user data from SET_SH_REG, colour target and viewport from
// SET_CONTEXT_REG, and that both shaders read from guest memory translate to WGSL.
//
// Usage: python3 web/guest/make_draw_test.py /tmp/drawtest && node web/tests/draw_test.mjs /tmp/drawtest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/drawtest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
const toWgsl = await loadSpirvToWgsl(fs.readFileSync(here + '../../_Build/web/spirv_to_wgsl.wasm'));
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
// The program submits, flips to its colour target (PRESENT status 4) and exits (HLE call 4).
assert.strictEqual(m.runGuest(1e6), 4);
assert.strictEqual(m.frameAddress(), 0x800000000 + 0x2000 + 0x21000, 'flip shows the second colour target');
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);

const BASE = 0x800000000, DATA = 0x2000;
const [clear, ...draws] = m.takeDraws();
assert.strictEqual(draws.length, 4);
const d = draws[0];
// The depth clear writes no colour, so its pixel shader doesn't run.
assert.deepStrictEqual([clear.renderControl, clear.targetMask, clear.colorOutputs, clear.pixelActive], [1, 0, 0, 0]);
assert.deepStrictEqual([d.renderControl, d.colorOutputs, d.pixelActive], [0, 1, 1]);
// Output merger state of the others (see make_draw_test.py).
assert.strictEqual(d.targetMask, 0xf);
assert.strictEqual(d.zInfo & 3, 3);
assert.strictEqual(d.zWriteBase, BASE + DATA + 0x11000);
assert.deepStrictEqual([d.depthWidth, d.depthHeight, d.depthClear], [64, 64, 1]);
assert.deepStrictEqual(draws.map((x) => (x.depthControl >>> 4) & 7), [1, 1, 3, 0]);
assert.deepStrictEqual(draws.map((x) => x.targets[0].blend >>> 30), [0, 1, 1, 0]);
assert.strictEqual(draws[3].targets[0].base, BASE + DATA + 0x21000, 'draw 4 renders into the second target');
assert.strictEqual(draws[3].psUserData[0], (BASE + DATA + 0x1000) / 256 % 2 ** 32, "draw 4's T# points at the first target");
assert.strictEqual(d.vsAddr, BASE + DATA + 0x800);
assert.strictEqual(d.psAddr, BASE + DATA + 0x900);
assert.strictEqual(d.vertexCount, 3);
assert.strictEqual(d.primType, 4);
assert.deepStrictEqual([d.targets[0].base, d.targets[0].width, d.targets[0].height], [BASE + DATA + 0x1000, 64, 64]);
assert.deepStrictEqual([...d.viewport.slice(0, 4)], [32, 32, -32, 32]);
assert.strictEqual(d.psUserData[0], (BASE + DATA + 0xa00) % 2 ** 32);
assert.strictEqual(m.takeDraws().length, 0, 'draws are taken once');

for (const [name, addr, stage, options] of [
	['vertex', d.vsAddr, 1, { userData: d.vsUserData, shaderBase: d.vsAddr }],
	['pixel', d.psAddr, 2, { userData: d.psUserData, shaderBase: d.psAddr,
		pixel: { inputNum: d.psInControl & 0x3f, settings: d.psInputCntl, inputAddr: d.psInputAddr } }],
]) {
	const code = m.readShaderCode(addr);
	assert.strictEqual(code[code.length - 1], 0xbf810000, `${name}: code ends at s_endpgm`);
	const c = m.compileShader(code, stage, false, options);
	assert.ok(c.ok, `${name}: ${c.error}`);
	const w = toWgsl(c.spirv, stage === 2 ? 500 : 0);
	assert.ok(w.ok, `${name}: ${w.error}`);
	if (stage === 2) {
		assert.strictEqual(c.bindings.buffers.length, 1);
		const cb = m.readShaderMemory(c.bindings.buffers[0].address, c.bindings.buffers[0].size);
		assert.ok(cb.length >= 4, 'constant buffer readable from guest memory');
		// The same shader with its constant buffer moved: no recompile, only new bindings.
		const moved = Uint32Array.from(d.psUserData);
		moved[0] += 0x100;
		const again = m.compileShader(code, stage, false, { ...options, userData: moved, spirvIfNew: true });
		assert.ok(again.ok, again.error);
		assert.strictEqual(again.variant, c.variant, 'same variant when only constants move');
		assert.strictEqual(again.spirv, undefined, 'no SPIR-V for a known variant');
		assert.strictEqual(again.bindings.buffers[0].address, c.bindings.buffers[0].address + 0x100);
	}
}
console.log('OK: draw recorded and both shaders translated from guest memory');
