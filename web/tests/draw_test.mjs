// Runs guest/make_draw_test.py's program and checks the draw its command buffer records:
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
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);

const BASE = 0x800000000, DATA = 0x2000;
const draws = m.takeDraws();
assert.strictEqual(draws.length, 1);
const d = draws[0];
assert.strictEqual(d.vsAddr, BASE + DATA + 0x800);
assert.strictEqual(d.psAddr, BASE + DATA + 0x900);
assert.strictEqual(d.vertexCount, 3);
assert.strictEqual(d.primType, 4);
assert.strictEqual(d.rtBase, BASE + DATA + 0x1000);
assert.deepStrictEqual([d.rtWidth, d.rtHeight], [64, 64]);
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
	}
}
console.log('OK: draw recorded and both shaders translated from guest memory');
