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

// Whole-wave operations: a compute shader that counts EXEC (a ballot) and reads the first lane
// (a ballot and a shuffle), and a pixel shader that reads its quad neighbour with a DPP move (a
// shuffle whose source lane is checked with OpGroupNonUniformBallotBitExtract, which naga can't
// read). On subgroups the WGSL enables them; with one lane per wave none are left.
{
	const sop1 = (op, sdst, ssrc0) => ((0x17d << 23) | (sdst << 16) | (op << 8) | ssrc0) >>> 0;
	const vop1 = (op, d, s) => (0x7e000000 | (d << 17) | (op << 9) | s) >>> 0;
	const vop2 = (op, d, s0, v1) => ((op << 25) | (d << 17) | (v1 << 9) | s0) >>> 0;
	const store = (vdata, vaddr) => [((0x38 << 26) | (0x1c << 18) | (1 << 12)) >>> 0, (vaddr | (vdata << 8) | (0x80 << 24)) >>> 0];
	const exp = (t, a, b, c, d) => [((0x3e << 26) | (t << 4) | 0xf | (1 << 11)) >>> 0, (a | (b << 8) | (c << 16) | (d << 24)) >>> 0];
	const END = 0xbf810000;
	const raw = [cbBase >>> 0, Math.floor(cbBase / 2 ** 32) & 0xffff, 0x100, 0x30027fac];
	const compute = new Uint32Array([vop2(0x1a, 1, 0x82, 0), sop1(0x10, 12, 126), vop1(1, 2, 12), ...store(2, 1),
		vop1(2, 13, 256), vop1(1, 3, 13), ...store(3, 1), END]);
	const pixel = new Uint32Array([vop1(1, 3, 0xfa), (2 | (0xb1 << 8) | (0xf << 24) | (0xf << 28)) >>> 0,
		vop2(4, 3, 256 + 3, 2), ...exp(0, 3, 3, 3, 3), END]);
	for (const [name, r] of [
		['compute', kyty.compileShader(compute, 3, false, { userData: raw, compute: { threads: [64, 1, 1], rsrc2: 4 << 1, waveSize: 64 } })],
		['pixel', kyty.compileShader(pixel, 2, false, { pixel: { inputNum: 1, settings: [0], inputAddr: 0x102, shaderMask: 0xf, colFormat: 9 } })],
	]) {
		check(r.ok, `${name} wave shader: recompiler: ${r.error}`);
		const sub = toWgsl(r.spirv, 0, '', { singleLaneWaves: false });
		check(sub.ok, `${name} wave shader on subgroups: naga: ${sub.error}`);
		check(sub.wgsl.includes('enable subgroups;') && /subgroup(Ballot\(|Shuffle)/.test(sub.wgsl) && !sub.wgsl.includes('subgroupBallot()'),
			`${name} wave shader on subgroups: ${sub.wgsl}`);
		const one = toWgsl(r.spirv, 0, '', { singleLaneWaves: true });
		check(one.ok, `${name} wave shader, one lane: naga: ${one.error}`);
		check(!/subgroup|Barrier/.test(one.wgsl), `${name} wave shader, one lane: ${one.wgsl}`);
	}
	console.log('wave shaders OK: on subgroups, and one lane per wave');
}
