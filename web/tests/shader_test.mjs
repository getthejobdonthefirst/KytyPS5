// KytyPS5's shader recompiler in wasm: hand-written RDNA2 vertex and pixel shaders -> SPIR-V ->
// WGSL (naga). Run from the build directory: node ../../web/tests/shader_test.mjs
import createModule from '../../_Build/web/kyty_web.js';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
import { TestShaders, fragmentInputs, vertexInterface, needsLinking, linkVertexShader, meshVertexShader, interfaceKey,
	rectListVertexShader, RECT_INDICES_SLOT } from '../src/gpu_web.mjs';
import { expandPrimitives } from '../src/draw_state.mjs';
import fs from 'fs';
import { execFileSync } from 'child_process';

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

// NaN-aware float operations: v_max_f32 (NaN gives the other operand) and v_cvt_u32_f32 (NaN gives
// 0) make KytyPS5 test for NaN with OpIsNan, which WGSL has no function for. The converter tests
// the bits instead; naga used to refuse such shaders (UnsupportedRelationalFunction(IsNan)).
{
	const vop1 = (op, d, s) => (0x7e000000 | (d << 17) | (op << 9) | s) >>> 0;
	const vop2 = (op, d, s0, v1) => ((op << 25) | (d << 17) | (v1 << 9) | s0) >>> 0;
	const exp0 = (t, en) => ((0x3e << 26) | ((t & 0x3f) << 4) | (en & 0xf) | (1 << 11)) >>> 0;
	const exp1 = (a, b, c, d) => (a | (b << 8) | (c << 16) | (d << 24)) >>> 0;
	const V = (n) => 256 + n;
	const [ONE, HALF, END] = [0xf2, 0xf0, 0xbf810000];
	const [V_MOV, V_CVT_U32_F32, V_MAX_F32] = [1, 7, 0x10];
	const code = new Uint32Array([
		vop1(V_MOV, 0, ONE), vop1(V_MOV, 1, HALF), vop2(V_MAX_F32, 2, ONE, 1), vop1(V_CVT_U32_F32, 3, V(1)),
		exp0(0, 0xf), exp1(2, 3, 0, 1), END]);
	const r = kyty.compileShader(code, 2, false);
	check(r.ok, `NaN tests: recompiler: ${r.error}`);
	const words = [...r.spirv];
	const isNan = words.filter((w, i) => i >= 5 && (w & 0xffff) === 156 && (w >>> 16) === 4).length;
	check(isNan > 0, 'the SPIR-V tests for NaN with OpIsNan');
	const w = toWgsl(r.spirv);
	check(w.ok, `NaN tests: naga: ${w.error}`);
	check(!/isNan|isnan/.test(w.wgsl) && w.wgsl.includes('2147483647u') && w.wgsl.includes('2139095040u') &&
		/bitcast<u32>/.test(w.wgsl), `NaN tests WGSL: ${w.wgsl}`);
	console.log(`NaN tests OK: ${isNan} OpIsNan -> bit tests in ${w.wgsl.length} bytes of WGSL`);

	// The same on vectors, and OpIsInf, in a module without an unsigned type for the bits: out =
	// isinf(v) ? 1 : isnan(v) ? 1 : 0 for v = 0/0.
	const op = (code, ...operands) => [((operands.length + 1) << 16) | code, ...operands];
	const spirv = new Uint32Array([0x07230203, 0x00010000, 0, 20, 0,
		...op(17, 1), ...op(14, 0, 1), ...op(15, 4, 13, 0x6e69616d, 0, 8), ...op(16, 13, 7), ...op(71, 8, 30, 0),
		...op(19, 1), ...op(33, 2, 1), ...op(22, 3, 32), ...op(23, 4, 3, 4), ...op(20, 5), ...op(23, 6, 5, 4),
		...op(32, 7, 3, 4), ...op(59, 7, 8, 3), ...op(43, 3, 9, 0x3f800000), ...op(43, 3, 10, 0),
		...op(44, 4, 11, 9, 9, 9, 9), ...op(44, 4, 12, 10, 10, 10, 10),
		...op(54, 1, 13, 0, 2), ...op(248, 14), ...op(136, 4, 15, 12, 12), ...op(156, 6, 16, 15), ...op(157, 6, 17, 15),
		...op(169, 4, 18, 16, 11, 12), ...op(169, 4, 19, 17, 11, 18), ...op(62, 8, 19), ...op(253), ...op(56)]);
	const v = toWgsl(spirv);
	check(v.ok, `vector NaN and infinity tests: naga: ${v.error}`);
	check(/bitcast<vec4<u32>>/.test(v.wgsl) && /> vec4<u32>\(2139095040u/.test(v.wgsl) && /== vec4<u32>\(2139095040u/.test(v.wgsl),
		`vector NaN and infinity tests WGSL: ${v.wgsl}`);
	console.log('vector NaN and infinity tests OK');
}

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

// Buffers of 8 and 16-bit elements, which WebGPU lacks: make_narrow_test.py's shader reads and
// writes them through 32-bit words (Profile::narrow_storage). Words that threads share are written
// with compare-exchange loops, so the buffers it writes are atomic and the ones it only reads are
// plain (WebGPU has no read-only atomics). The browser test runs it.
{
	const guest = new URL('../guest/', import.meta.url).pathname;
	const [narrow, userData] = JSON.parse(execFileSync('python3', ['-c',
		`import sys, json; sys.path.insert(0, ${JSON.stringify(guest)}); import make_narrow_test as m; print(json.dumps([m.COMPUTE, ` +
		`m.vsharp(${cbBase}, 256) + m.vsharp(${cbBase}, 256, 1, 5) + m.vsharp(${cbBase} + 0x200, 0x200) + m.vsharp(${cbBase} + 0x3c0, 62, 1, 5)]))`]));
	const r = kyty.compileShader(new Uint32Array(narrow), 3, false, { userData, compute: { threads: [64, 1, 1], rsrc2: 16 << 1, waveSize: 64 } });
	check(r.ok, `narrow buffers: recompiler: ${r.error}`);
	const w = toWgsl(r.spirv, 0, '', { singleLaneWaves: true });
	check(w.ok, `narrow buffers: naga: ${w.error}`);
	const storage = [...w.wgsl.matchAll(/var<storage(, \w+)?> \w+: (\w+)/g)].map(([, access, type]) =>
		`${access ? 'written' : 'read'} ${new RegExp(`struct ${type} \\{[^}]*atomic<`).test(w.wgsl) ? 'atomic' : 'plain'}`);
	check(storage.includes('written atomic') && storage.includes('read plain') && !storage.includes('read atomic'),
		`narrow buffers: ${storage.join(', ')}: ${w.wgsl}`);
	check(!/\b[ui](8|16)\b/.test(w.wgsl) && w.wgsl.includes('atomicCompareExchangeWeak'), `narrow buffers WGSL: ${w.wgsl}`);
	check(!w.wgsl.includes('storageBarrier'), 'no barrier after an atomic: WebGPU only takes them where every thread goes');
	console.log(`narrow buffers OK: ${storage.join(', ')}`);
}

// Signed operations: KytyPS5 keeps integers as u32 and picks the signed SPIR-V instruction, but naga
// goes by the operands' type, so the converter casts them. Signed atomics become loops.
{
	const vop1 = (op, d, s) => (0x7e000000 | (d << 17) | (op << 9) | s) >>> 0;
	const vop2 = (op, d, s0, v1) => ((op << 25) | (d << 17) | (v1 << 9) | s0) >>> 0;
	const vop3 = (op, d, s0, s1, s2) => [((0x35 << 26) | (op << 16) | d) >>> 0, (s0 | (s1 << 9) | (s2 << 18)) >>> 0];
	const mubuf = (op, vdata, offset) => [((0x38 << 26) | (op << 18) | (1 << 12) | offset) >>> 0, (1 | (vdata << 8) | (0x80 << 24)) >>> 0];
	const [V0, MINUS1, END, STORE, SMAX] = [256, 0xc1, 0xbf810000, 0x1c, 0x37];
	const code = new Uint32Array([
		vop2(0x1a, 1, 0x82, 0),                                         // v1 = v0 << 2
		vop2(0x18, 2, 0x81, 0), ...mubuf(STORE, 2, 0),                  // v_ashrrev_i32
		vop2(0x11, 3, MINUS1, 0), ...mubuf(STORE, 3, 0x100),            // v_min_i32
		vop2(0x12, 4, MINUS1, 0), ...mubuf(STORE, 4, 0x200),            // v_max_i32
		...vop3(0x149, 5, V0, 0x84, 0x88), ...mubuf(STORE, 5, 0x300),   // v_bfe_i32
		vop1(5, 6, V0), ...mubuf(STORE, 6, 0x400),                      // v_cvt_f32_i32
		...mubuf(SMAX, 0, 0x500), END]);
	const raw = [cbBase >>> 0, Math.floor(cbBase / 2 ** 32) & 0xffff, 0x600, 0x30027fac];
	const r = kyty.compileShader(code, 3, false, { userData: raw, compute: { threads: [64, 1, 1], rsrc2: 4 << 1, waveSize: 64 } });
	check(r.ok, `signed operations: recompiler: ${r.error}`);
	const ops = new Set();
	for (let i = 5; i < r.spirv.length; i += r.spirv[i] >>> 16) ops.add(r.spirv[i] & 0xffff);
	check(ops.has(195) && ops.has(202) && ops.has(111), 'the SPIR-V has the signed shift, bit field and conversion');
	check(!ops.has(236) && !ops.has(238), 'no signed atomics');
	const w = toWgsl(r.spirv, 0, '', { singleLaneWaves: true });
	check(w.ok, `signed operations: naga: ${w.error}`);
	for (const [what, wgsl] of [
		['v_ashrrev_i32', /\(bitcast<i32>\(\w+\) >> u32\(1u\)\)/], ['v_min_i32', /min\(bitcast<i32>\(4294967295u\), bitcast<i32>\(\w+\)\)/],
		['v_max_i32', /max\(bitcast<i32>\(4294967295u\), bitcast<i32>\(\w+\)\)/], ['v_bfe_i32', /extractBits\(bitcast<i32>\(\w+\), 4u, 8u\)/],
		['v_cvt_f32_i32', /f32\(bitcast<i32>\(\w+\)\)/], ['buffer_atomic_smax', /atomicCompareExchangeWeak\([^;]*max\(bitcast<i32>\(\w+\), bitcast<i32>\(\w+\)\)/],
	]) check(wgsl.test(w.wgsl), `${what} on negative numbers: ${w.wgsl}`);
	console.log('signed operations OK');
}

// Primitive (NGG) shaders: PS5 vertex shaders compiled for the GE's primitive stage, which KytyPS5
// runs as mesh shaders. With Profile::mesh_as_compute they become compute shaders that store
// their vertices and primitives (make_ngg_test.py's shader also takes a high multiply, whose
// OpUMulExtended naga can't read, and reads 16-bit indices in dwords). The page draws what they
// store with a generated vertex shader, and links ordinary vertex shaders to flat pixel inputs.
{
	const guest = new URL('../guest/', import.meta.url).pathname;
	const [ngg, pixel, plain] = JSON.parse(execFileSync('python3', ['-c',
		`import sys, json; sys.path.insert(0, ${JSON.stringify(guest)}); import make_ngg_test as m; print(json.dumps([m.NGG, m.PIXEL, m.PLAIN]))`]));
	const mesh = { stages: 1 << 13, rsrc1: 0, rsrc2: (5 << 1) | (1 << 19), primType: 4, geCntl: 2 | (6 << 9), maxOutput: 6,
		subgroups: 1, outPrimType: 2, maxVertOut: 0, primitiveId: 0, provokingLast: 0, userVgprEn: 0, vsOutCntl: 0, type: 0xff };
	const r = kyty.compileShader(new Uint32Array(ngg), 4, false, { userData: [0, 0, 0, 0, 0], mesh });
	check(r.ok, `primitive shader: recompiler: ${r.error}`);
	const m = r.mesh;
	check(m && m.primitivesPerGroup === 2 && m.maxVertices === 6 && m.maxPrimitives === 2 && m.recordDwords === 52 && m.readsIndices &&
		m.outputs.map((o) => `${o.kind}${o.location}@${o.offset}`).join() === 'position0@0,parameter0@4', `primitive shader layout ${JSON.stringify(m)}`);
	const w = toWgsl(r.spirv, 0, '', { singleLaneWaves: true });
	check(w.ok, `primitive shader: naga: ${w.error}`);
	check(w.wgsl.includes('@compute @workgroup_size(64, 1, 1)'), `primitive shader WGSL: ${w.wgsl}`);
	check(w.bindings.map((b) => b.binding).join() === `56,${m.drawBinding},${m.recordsBinding},${m.indicesBinding}`, `bindings ${JSON.stringify(w.bindings)}`);
	const front = kyty.compileShader(new Uint32Array(ngg), 4, false, { userData: [], mesh: { ...mesh, type: 4 } });
	check(!front.ok && /without its back half/.test(front.error), `a front half alone is refused: ${front.error}`);
	const p = toWgsl(kyty.compileShader(new Uint32Array(pixel), 2, false, { pixel: { inputNum: 1, settings: [1 << 10], inputAddr: 2 } }).spirv, 500);
	const inputs = fragmentInputs(p.wgsl);
	check(interfaceKey(inputs) === '0@interpolate(flat):vec4<f32>', `flat pixel input: ${interfaceKey(inputs)}`);
	const draw = meshVertexShader(m, inputs, { provokingLast: true });
	check(draw.includes('@location(0) @interpolate(flat) l0: vec4<f32>') && draw.includes('let corner = (index + 2u) % 3u;') &&
		draw.includes('* 52u') && draw.includes('bitcast<vec4<f32>>(word4(at + 4u))'), `primitive draw shader: ${draw}`);
	const v = kyty.compileShader(new Uint32Array(plain), 1, false, { userData: [15] });
	check(v.ok, `vertex shader: recompiler: ${v.error}`);
	const vs = toWgsl(v.spirv, 0, '', { singleLaneWaves: true });
	const iface = vertexInterface(vs.wgsl);
	check(iface && iface.struct && needsLinking(iface, inputs), `vertex interface ${JSON.stringify(iface)}`);
	const linked = linkVertexShader(vs.wgsl, iface, inputs);
	check(linked.includes('fn kyty_vertex_main(param: u32, param_1: u32)') && linked.match(/@vertex/g).length === 1 &&
		linked.includes('@location(0) @interpolate(flat) l0: vec4<f32>'), `linked vertex shader: ${linked}`);
	check(!needsLinking(vertexInterface(linked), inputs), 'the linked shader matches');
	console.log(`primitive shaders OK: ${ngg.length} RDNA dwords -> compute shader (${m.recordDwords}-dword records), its draw shader, and a linked vertex shader`);
}

// Primitive types WebGPU lacks: rectangle lists drawn by a vertex shader that runs the game's three
// times per vertex (make_prim_test.py's shader, read smooth), and fans, polygons, quads and line
// loops as lists of indices. tests/browser_draw_test.mjs draws them.
{
	const guest = new URL('../guest/', import.meta.url).pathname;
	const [vertex, pixel] = JSON.parse(execFileSync('python3', ['-c',
		`import sys, json; sys.path.insert(0, ${JSON.stringify(guest)}); import make_prim_test as m; print(json.dumps([m.VERTEX, m.PIXEL]))`]));
	const v = kyty.compileShader(new Uint32Array(vertex), 1, false, { userData: [0, 0, 0, 0, 0] });
	check(v.ok, `rectangle vertex shader: recompiler: ${v.error}`);
	const vs = toWgsl(v.spirv, 0, '', { singleLaneWaves: true });
	const p = toWgsl(kyty.compileShader(new Uint32Array(pixel), 2, false, { pixel: { inputNum: 1, settings: [0], inputAddr: 2 } }).spirv, 500);
	const inputs = fragmentInputs(p.wgsl);
	check(interfaceKey(inputs) === '0:vec4<f32>', `smooth pixel input: ${interfaceKey(inputs)}`);
	const iface = vertexInterface(vs.wgsl);
	for (const indexed of [false, true]) {
		const rect = rectListVertexShader(vs.wgsl, iface, inputs, { indexed });
		const index = indexed ? 'kyty_rect_indices[k_rect * 3u + 2u]' : 'k_rect * 3u + 2u';
		check(rect.match(/@vertex/g).length === 1 && rect.includes('fn kyty_vertex_main(param: u32, param_1: u32)') &&
			rect.includes(`let k_i2 = ${index};`) && rect.includes('let k_o2 = kyty_vertex_main(k_i2, k_instance);') &&
			rect.includes('k_w.x * k_p0 + k_w.y * k_p1 + k_w.z * k_p2, k_fourth)') && /k_out\.l0 = select\(.*k_o0\./.test(rect) &&
			rect.includes(`@binding(${RECT_INDICES_SLOT})`) === indexed, `rectangle list vertex shader (indexed ${indexed}): ${rect}`);
	}
	const flat = rectListVertexShader(vs.wgsl, iface, [{ ...inputs[0], interpolate: '@interpolate(flat)' }]);
	check(/k_out\.l0 = k_o0\.\w+;/.test(flat), `a flat input takes the first vertex: ${flat}`);
	const list = (t, i) => { const e = expandPrimitives(t, i); return e && `${e.topology}:${[...e.indices]}`; };
	check(list(5, [7, 8, 9, 10]) === 'triangle-list:8,9,7,9,10,7' && list(21, [0, 1, 2]) === 'triangle-list:1,2,0' &&
		list(19, [0, 1, 2, 3, 4, 5, 6]) === 'triangle-list:1,2,0,2,3,0' && list(18, [4, 5, 6]) === 'line-strip:4,5,6,4' &&
		list(5, [1, 2]) === 'triangle-list:' && list(9, [0, 1, 2]) === null, 'fans, polygons, quads and line loops as index lists');
	console.log('rectangle lists, fans, polygons, quads and line loops OK');
}
