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
