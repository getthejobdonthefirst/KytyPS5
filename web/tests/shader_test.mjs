// KytyPS5's shader recompiler in wasm: hand-written RDNA2 vertex and pixel shaders -> SPIR-V ->
// WGSL (naga). Run from the build directory: node ../../web/tests/shader_test.mjs
import createModule from '../../_Build/web/kyty_web.js';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
import { TestShaders } from '../src/gpu_web.mjs';
import fs from 'fs';

const kyty = await createModule({ print: () => {}, printErr: () => {} });
const toWgsl = await loadSpirvToWgsl(fs.readFileSync(new URL('../../_Build/web/spirv_to_wgsl.wasm', import.meta.url)));
const check = (cond, what) => { if (!cond) { console.error('FAIL:', what); process.exit(1); } };

for (const [name, code, stage, expect] of [
	['vertex', TestShaders.vertex, 1, ['@vertex', '@builtin(vertex_index)', '@builtin(position)']],
	['pixel', TestShaders.pixel, 2, ['@fragment', '1065353216u, 0u, 1065353216u, 1065353216u']],
]) {
	const r = kyty.compileShader(code, stage, true);
	check(r.ok, `${name}: recompiler: ${r.error}`);
	check(r.spirv[0] === 0x07230203, `${name}: SPIR-V magic`);
	const w = toWgsl(r.spirv);
	check(w.ok, `${name}: naga: ${w.error}`);
	for (const s of expect) check(w.wgsl.includes(s), `${name}: WGSL lacks ${s}`);
	console.log(`${name}: ${code.length} RDNA dwords -> ${r.spirv.length} SPIR-V words -> ${w.wgsl.length} bytes WGSL`);
}
const bad = kyty.compileShader(new Uint32Array([0xffffffff]), 2, false);
check(!bad.ok && bad.error, 'garbage shader reports an error');
console.log('shader_test OK');

// Shaders that read a constant buffer: the descriptor (V#) comes from user data directly, or from
// a table in memory that the browser SRT walker has to read.
const cbBase = 0x200000000, tableBase = 0x300000000;
const vsharp = [cbBase >>> 0, Math.floor(cbBase / 2 ** 32) & 0xffff, 16, 0x00027fac]; // 16 records, stride 0
kyty.setShaderMemory(tableBase, new Uint32Array(vsharp));
for (const [name, code, userData] of [
	['constant buffer', TestShaders.pixelConstant, new Uint32Array(vsharp)],
	['descriptor table', TestShaders.pixelTable, new Uint32Array([tableBase >>> 0, Math.floor(tableBase / 2 ** 32)])],
]) {
	const r = kyty.compileShader(code, 2, false, userData);
	check(r.ok, `${name}: recompiler: ${r.error}`);
	check(r.buffers === 1, `${name}: expected one buffer, got ${r.buffers}`);
	check(r.bufferDescriptors[0][0] === vsharp[0] && r.bufferDescriptors[0][2] === vsharp[2], `${name}: buffer descriptor ${r.bufferDescriptors[0]}`);
	const w = toWgsl(r.spirv);
	check(w.ok, `${name}: naga: ${w.error}`);
	console.log(`${name}: 1 buffer [${r.bufferDescriptors[0].map((x) => x.toString(16)).join(' ')}], SRT words [${r.srtWords}] -> ${w.wgsl.length} bytes WGSL`);
}
console.log('resource shaders OK');
