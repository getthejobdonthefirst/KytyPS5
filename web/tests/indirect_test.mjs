// Runs guest/make_indirect_test.py's program and checks what its command buffer records:
// DISPATCH_INDIRECT through SET_BASE, a dispatch counted in threads, DRAW_INDIRECT and
// DRAW_INDEX_INDIRECT_MULTI (records, count address, stride, the user-data registers they write),
// DRAW_INDEX_OFFSET_2 and DRAW_INDEX_MULTI_INST, and NUM_INSTANCES taken from the last indirect
// record. Then how the page turns indirect records it can read from guest memory into draws,
// that it leaves GPU-written ones to the GPU, that vertex shaders read their user data from s8 up
// and that a thread-counted dispatch hands the shader its thread extents.
//
// Usage: python3 web/guest/make_indirect_test.py /tmp/indirecttest && node web/tests/indirect_test.mjs /tmp/indirecttest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
import { GpuWeb, indirectPatches, userDataSlot } from '../src/gpu_web.mjs';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/indirecttest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
assert.ok(JSON.parse(m.loadGuest('/app0/eboot.bin')).ok);
const BASE = 0x800000000, DATA = 0x2000, at = (off) => BASE + DATA + off;
const ARGS = at(0xC00), MULTI = at(0xC40), INDEX = at(0xB80), COUNT = at(0xBA0);

// Without the browser GPU the label is written at once: the program flips, then exits with
// OUT[7], which nothing wrote here.
assert.strictEqual(m.runGuest(1e7), 4, 'flip');
assert.strictEqual(m.frameAddress(), at(0x1000));
assert.strictEqual(m.runGuest(1e7), 1);
assert.strictEqual(m.hleIndex(), 4);
assert.strictEqual(m.hleArg(0), 0);

const draws = m.takeDraws();
assert.deepStrictEqual(draws.map((d) => d.kind), [1, 1, 1, 0, 0, 0, 0]);
const [copy, mark, threads, a, b, c, d] = draws;
assert.deepStrictEqual([copy.indirectArgs, [...copy.groups]], [0, [1, 1, 1]], 'direct dispatch');
assert.deepStrictEqual([mark.indirectArgs, mark.initiator, [...mark.threads]], [ARGS + 16, 1, [4, 1, 1]], 'DISPATCH_INDIRECT from SET_BASE + 16');
assert.deepStrictEqual([[...threads.groups], threads.initiator & 0x20, [...threads.threads]], [[10, 1, 1], 0x20, [8, 1, 1]], 'counted in threads');

assert.deepStrictEqual([a.indirectArgs, a.indirectCount, a.indirectCountAddr, a.indirectStride, [...a.indirectRegs], a.indexAddr],
	[ARGS, 1, 0, 16, [0x8C, 0x8D, 0, 0], 0], 'DRAW_INDIRECT');
assert.deepStrictEqual([b.indirectArgs, b.indirectCount, b.indirectCountAddr, b.indirectStride, [...b.indirectRegs]],
	[MULTI, 4, COUNT, 20, [0x8C, 0x8D, 0, 0x8E]], 'DRAW_INDEX_INDIRECT_MULTI');
assert.deepStrictEqual([b.indexAddr, b.vertexCount, b.indexType], [INDEX, 6, 0], 'whole index buffer (INDEX_BUFFER_SIZE)');
assert.deepStrictEqual([c.indirectArgs, c.indexAddr, c.vertexCount, c.instanceCount, c.vsUserData[0]], [0, INDEX + 6, 3, 2, 9],
	'DRAW_INDEX_OFFSET_2, with B\'s last record\'s instance count');
assert.deepStrictEqual([d.indexAddr, d.vertexCount, d.instanceCount, d.vsUserData[0]], [INDEX + 6, 3, 2, 12], 'DRAW_INDEX_MULTI_INST');

// Register destinations: GS user data is the vertex shader's (s8 up), PS user data the pixel
// shader's; SH_NOP and 0 write nothing.
assert.deepStrictEqual([userDataSlot(0x8C), userDataSlot(0x8E), userDataSlot(0xD), userDataSlot(0x280), userDataSlot(0)],
	[{ stage: 'vs', slot: 0 }, { stage: 'vs', slot: 2 }, { stage: 'ps', slot: 1 }, null, null]);
assert.deepStrictEqual(indirectPatches([0x8C, 0x8D, 0x8F, 0x8E], true, (w) => w), [[0x8C, 3], [0x8D, 4], [0x8F, 2], [0x8E, -1]]);
assert.deepStrictEqual(indirectPatches([0x8C, 0x8D, 0x8F, 0], false, (w) => w), [[0x8C, 2], [0x8D, 3]], 'no first index without indices');

// The page reads B's records from guest memory: two draws (the count at COUNT), each starting
// at vertex and instance 0 with its offsets in user data.
const page = { kyty: m, pendingWrites: [], gpuWrites: new Set(), drawErrors: new Map(), stats: {} };
for (const name of ['addWrite', 'onlyOnGpu', 'resultBuffer', 'residentRange', 'readWords', 'indirectRecords']) page[name] = GpuWeb.prototype[name];
const expanded = page.indirectRecords(b);
assert.deepStrictEqual(expanded.map((x) => [x.indexAddr, x.vertexCount, x.instanceCount, [...x.vsUserData.slice(0, 3)], x.indirectArgs]),
	[[INDEX + 6, 3, 1, [4, 0, 0], 0], [INDEX + 6, 3, 2, [5, 1, 1], 0]]);
// A's record in guest memory is still the decoy (one instance from vertex 0).
assert.deepStrictEqual(page.indirectRecords(a).map((x) => [x.vertexCount, x.instanceCount, [...x.vsUserData.slice(0, 2)]]), [[3, 1, [0, 0]]]);
// Once a shader of the batch has written ARGS (here: a stand-in GPU buffer), A is left to the GPU.
const written = (start, size, pass) => ({ buffer: { fake: pass }, address: start - (start % 256), start, end: start + size, written: pass });
page.addWrite(written(ARGS, 32, 1));
assert.strictEqual(page.indirectRecords(a), null, 'GPU-written records stay on the GPU');
assert.deepStrictEqual(page.residentRange(ARGS + 16, 12), { buffer: { fake: 1 }, offset: (ARGS % 256) + 16, size: 16 });
assert.strictEqual(page.residentRange(MULTI, 20), null, 'MULTI lies past the written buffer');
assert.ok(page.indirectRecords(b), 'B\'s records are not in it');
for (const pass of [2, 3]) page.addWrite(written(ARGS, 48, pass));
assert.strictEqual(page.residentRange(ARGS + 16, 12).buffer.fake, 3, 'the buffer written last');
page.addWrite(written(COUNT, 4, 4));
assert.strictEqual(page.indirectRecords(b), null, 'a GPU-written count also leaves the draw to the GPU');

// Vertex shaders take user data from s8 up (KytyPS5's pipelineCache.cpp): this one reads s8,
// s9 and s10, which are the first three GS user-data registers.
const vs = m.compileShader(m.readShaderCode(a.vsAddr), 1, false, { userData: [7, 8, 9], shaderBase: a.vsAddr });
assert.ok(vs.ok, vs.error);
assert.deepStrictEqual([...vs.bindings.userDataRegisters], [0, 1, 2]);
assert.deepStrictEqual([...vs.bindings.shaderData.slice(0, 3)], [7, 8, 9]);

// A dispatch counted in threads: the shader gets the thread extents in its shader_data, right
// after its user data, and masks the threads past them.
const compute = (extra) => m.compileShader(m.readShaderCode(threads.csAddr), 3, false, { userData: threads.csUserData,
	shaderBase: threads.csAddr, compute: { threads: [...threads.threads], rsrc2: threads.csRsrc2, waveSize: 64, ...extra } });
const plain = compute({}), counted = compute({ dispatchThreads: [10, 1, 1] });
assert.ok(plain.ok && counted.ok, plain.error || counted.error);
assert.notStrictEqual(plain.variant, counted.variant, 'a variant of its own');
const user = counted.bindings.userDataRegisters.length;
assert.deepStrictEqual([...counted.bindings.shaderData.slice(user, user + 3)], [10, 1, 1]);
assert.strictEqual(plain.bindings.shaderData.length, counted.bindings.shaderData.length - 3);
console.log('OK: indirect draws and dispatches recorded and read back as KytyPS5 draws them');
