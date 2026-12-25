// Runs guest/make_compute_test.py's program and checks the compute dispatch its command buffer
// records (shader, user data, thread counts, RSRC2) and that the shader, compiled with KytyPS5's
// compute input setup, translates to WGSL with a written storage buffer.
//
// Usage: python3 web/guest/make_compute_test.py /tmp/computetest && node web/tests/compute_test.mjs /tmp/computetest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/computetest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
const toWgsl = await loadSpirvToWgsl(fs.readFileSync(here + '../../_Build/web/spirv_to_wgsl.wasm'));
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
// Without a page to run the GPU work, fences signal at once and the program exits with 0.
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);
assert.strictEqual(m.hleArg(0), 0);

const BASE = 0x800000000, DATA = 0x2000;
const mark = (k) => new DataView(k.readGuest(BASE + DATA + 0x70, 4).slice().buffer).getUint32(0, true);
assert.strictEqual(mark(m), 0x600d, 'the WAIT_REG_MEM after the label passed');
const draws = m.takeDraws();
assert.strictEqual(draws.length, 1);
const d = draws[0];
assert.strictEqual(d.kind, 1);
assert.strictEqual(d.csAddr, BASE + DATA + 0x100);
assert.deepStrictEqual([...d.groups], [1, 1, 1]);
assert.deepStrictEqual([...d.threads], [64, 1, 1]);
assert.strictEqual((d.csRsrc2 >>> 1) & 0x1f, 4);
assert.strictEqual(d.csUserData[0], (BASE + DATA + 0x400) % 2 ** 32);

const code = m.readShaderCode(d.csAddr);
const c = m.compileShader(code, 3, false, { userData: d.csUserData, shaderBase: d.csAddr,
	compute: { threads: [...d.threads], rsrc2: d.csRsrc2, waveSize: 64 } });
assert.ok(c.ok, c.error);
assert.strictEqual(c.bindings.buffers.length, 1);
assert.ok(c.bindings.buffers[0].written, 'the output buffer is marked written');
const w = toWgsl(c.spirv, 0);
assert.ok(w.ok, w.error);
assert.match(w.wgsl, /@compute @workgroup_size\(64, 1, 1\)/);
// With fence deferral on (as run.html sets it), the label waits for completeDrawBatch, and so does
// the WRITE_DATA behind it.
const m2 = await factory({ print: () => {}, printErr: () => {} });
m2.FS.mkdirTree('/app0');
m2.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
assert.ok(JSON.parse(m2.loadGuest('/app0/eboot.bin')).ok);
m2.setGpuFenceDeferral(true);
assert.strictEqual(m2.runGuest(1e6), 0, 'still spinning on the label');
// The wait for the label doesn't hold the queue: WebGPU runs the batch's work in order.
const held = m2.takeDraws();
assert.deepStrictEqual(held.map((d) => d.kind), [1, 2], 'a wait on a held label passes');
assert.deepStrictEqual([held[1].dst, held[1].size], [BASE + DATA + 0x70, 4]);
assert.strictEqual(mark(m2), 0);
const batch = m2.drawBatch();
assert.strictEqual(m2.runGuest(1e6), 0, 'the label stays unsignalled until the batch completes');
const results = new Uint8Array(256);
for (let i = 0; i < 64; i++) new DataView(results.buffer).setUint32(i * 4, 100 + i, true);
assert.ok(m2.writeGuest(BASE + DATA + 0x400, results));
m2.completeDrawBatch(batch);
assert.strictEqual(mark(m2), 0x600d);
assert.strictEqual(m2.runGuest(1e6), 1);
assert.strictEqual(m2.hleIndex(), 4);
assert.strictEqual(m2.hleArg(0), 105);
console.log('OK: dispatch recorded and the compute shader translated to WGSL');
