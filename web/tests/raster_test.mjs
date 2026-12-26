// Runs guest/make_raster_test.py's program and checks the draws it records: both colour
// targets, the scissor KytyPS5's calc_final_scissor gives, the stencil registers, and that the
// two-target pixel shader translates with outputs at locations 0 and 1.
//
// Usage: python3 web/guest/make_raster_test.py /tmp/rastertest && node web/tests/raster_test.mjs /tmp/rastertest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
import { loadSpirvToWgsl } from '../src/spirv_to_wgsl.mjs';
import { bindingKinds, fragmentOutputLocations } from '../src/gpu_web.mjs';
import { stencilState } from '../src/draw_state.mjs';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/rastertest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
const toWgsl = await loadSpirvToWgsl(fs.readFileSync(here + '../../_Build/web/spirv_to_wgsl.wasm'));
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
assert.ok(JSON.parse(m.loadGuest('/app0/eboot.bin')).ok);
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);

const BASE = 0x800000000, DATA = 0x2000;
const draws = m.takeDraws();
assert.strictEqual(draws.length, 3);
const [clear, a, b] = draws;
assert.deepStrictEqual([clear.renderControl, clear.colorOutputs, clear.pixelActive], [3, 0, 0]);
assert.deepStrictEqual(a.targets.slice(0, 2).map((t) => [t.base, t.width, t.height, (t.info >>> 2) & 0x1f]),
	[[BASE + DATA + 0x1000, 64, 64, 0xa], [BASE + DATA + 0x5000, 64, 64, 0xa]]);
assert.strictEqual(a.targets[2].base, 0);
assert.deepStrictEqual([a.targetMask, a.shaderMask, a.colFormat, a.colorOutputs, a.pixelActive], [0xff, 0xff, 0x99, 3, 1]);
assert.deepStrictEqual([...a.scissor], [0, 0, 32, 64], 'generic scissor limits draw 1');
assert.deepStrictEqual([...b.scissor], [0, 0, 16384, 16384]);
assert.deepStrictEqual([a.renderControl, b.renderControl], [0, 0]);
assert.deepStrictEqual([a.stencilInfo & 1, a.stencilWriteBase], [1, BASE + DATA + 0x20000]);

// Stencil state as WebGPU gets it.
const sa = stencilState(a), sb = stencilState(b);
assert.deepStrictEqual([sa.reference, sa.pipeline.stencilFront.compare, sa.pipeline.stencilFront.passOp, sa.pipeline.stencilWriteMask],
	[1, 'always', 'replace', 0xff]);
assert.deepStrictEqual([sb.reference, sb.pipeline.stencilFront.compare, sb.pipeline.stencilFront.passOp, sb.pipeline.stencilWriteMask],
	[1, 'equal', 'keep', 0]);

// The second pixel shader exports to MRT0 and MRT1.
const code = m.readShaderCode(b.psAddr);
const c = m.compileShader(code, 2, false, { userData: b.psUserData, shaderBase: b.psAddr,
	pixel: { inputNum: b.psInControl & 0x3f, settings: b.psInputCntl, inputAddr: b.psInputAddr,
		shaderMask: b.shaderMask, colFormat: b.colFormat } });
assert.ok(c.ok, c.error);
const w = toWgsl(c.spirv, 500);
assert.ok(w.ok, w.error);
assert.deepStrictEqual([...fragmentOutputLocations(w.wgsl)].sort(), [0, 1]);
// With CB_SHADER_MASK enabling only target 1, export 0 lands there.
const only1 = m.compileShader(code, 2, false, { userData: b.psUserData, shaderBase: b.psAddr,
	pixel: { inputNum: 1, settings: b.psInputCntl, inputAddr: b.psInputAddr, shaderMask: 0xf0, colFormat: 0x99 } });
assert.deepStrictEqual([...fragmentOutputLocations(toWgsl(only1.spirv, 500).wgsl)], [1]);

// What WGSL bindings expect, as naga writes them.
const kinds = bindingKinds(`
@group(0) @binding(0) var global: texture_depth_2d;
@group(0) @binding(1) var global_1: sampler_comparison;
@group(0) @binding(2) var global_2: texture_2d_array<f32>;
@group(0) @binding(3) var global_3: sampler;
@group(0) @binding(4) var global_4: texture_2d<u32>;
@group(0) @binding(5) var global_5: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> global_6: type_9;
fn f() { let a = textureSampleCompareLevel(global, global_1, c, 0.5); let b = textureGather(1, global_2, global_3, c, 2);
	let d = textureLoad(global_4, i, 0); let e = textureLoad(global_5, i, 0); }`);
assert.deepStrictEqual([...kinds].map(([slot, k]) => [slot, k.kind, k.sampled]),
	[[0, 'depth', true], [1, 'comparison', false], [2, 'f32', true], [3, 'sampler', false], [4, 'u32', false], [5, 'f32', false]]);
console.log('OK: scissor, stencil and two colour targets recorded; MRT shader outputs at 0 and 1; WGSL binding kinds');
