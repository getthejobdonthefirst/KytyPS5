// WebGPU back end for the KytyPS5 web build. PS5 (RDNA) shader binaries go through KytyPS5's own
// recompiler (compileShader in kyty_web.wasm) to SPIR-V, then through naga (spirv_to_wgsl.wasm)
// to WGSL, which WebGPU compiles for the local GPU.

import { loadSpirvToWgsl } from './spirv_to_wgsl.mjs';

export const ShaderStage = { Vertex: 1, Pixel: 2, Compute: 3 };

export class GpuWeb {
	static async create(kyty, { wasmUrl = 'spirv_to_wgsl.wasm' } = {}) {
		if (!navigator.gpu) throw new Error('This browser has no WebGPU (navigator.gpu is missing).');
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
		if (!adapter) throw new Error('WebGPU found no usable GPU adapter.');
		const wanted = ['clip-distances'].filter((f) => adapter.features.has(f));
		const device = await adapter.requestDevice({ requiredFeatures: wanted });
		const spirvToWgsl = await loadSpirvToWgsl(wasmUrl);
		return new GpuWeb(kyty, adapter, device, spirvToWgsl);
	}

	constructor(kyty, adapter, device, spirvToWgsl) {
		this.kyty = kyty;
		this.adapter = adapter;
		this.device = device;
		this.spirvToWgsl = spirvToWgsl;
		this.clipDistances = device.features.has('clip-distances');
		this.cache = new Map();
		this.stats = { compiled: 0, failed: 0 };
	}

	get adapterName() {
		const i = this.adapter.info || {};
		return [i.vendor, i.architecture, i.description].filter(Boolean).join(' ') || 'unknown adapter';
	}

	// RDNA code (Uint32Array) -> { wgsl, module } or throws with the stage that failed.
	translate(code, stage) {
		const key = stage + ':' + hashWords(code);
		const hit = this.cache.get(key);
		if (hit) return hit;
		const compiled = this.kyty.compileShader(code, stage, false);
		if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
		const out = this.spirvToWgsl(compiled.spirv);
		if (!out.ok) { this.stats.failed++; throw new Error('SPIR-V to WGSL: ' + out.error); }
		let wgsl = out.wgsl;
		if (!this.clipDistances) wgsl = dropClipDistances(wgsl);
		const module = this.device.createShaderModule({ code: wgsl });
		const entry = { wgsl, module, spirvWords: compiled.spirv.length };
		this.cache.set(key, entry);
		this.stats.compiled++;
		return entry;
	}

	pipeline(vsCode, psCode, format) {
		const vs = this.translate(vsCode, ShaderStage.Vertex);
		const ps = this.translate(psCode, ShaderStage.Pixel);
		return this.device.createRenderPipeline({
			layout: 'auto',
			vertex: { module: vs.module, entryPoint: 'main' },
			fragment: { module: ps.module, entryPoint: 'main', targets: [{ format }] },
			primitive: { topology: 'triangle-list' },
		});
	}
}

// Devices without the clip-distances feature: the recompiler's clip distance only culls
// degenerate positions, so it is dropped from the WGSL.
function dropClipDistances(wgsl) {
	if (!wgsl.includes('clip_distances')) return wgsl;
	const fields = [];
	let text = wgsl.replace(/enable clip_distances;\n/, '');
	text = text.replace(/struct (\w+) \{([^}]*)\}/g, (all, name, body) => {
		const lines = body.split('\n');
		const kept = [];
		lines.forEach((l) => { if (l.includes('@builtin(clip_distances)')) fields.push(name); else kept.push(l); });
		return `struct ${name} {${kept.join('\n')}}`;
	});
	// The return expression passes the clip value as its last argument.
	for (const name of fields) {
		text = text.replace(new RegExp(`return ${name}\\(([^;]*), [^,;]+\\);`), `return ${name}($1);`);
	}
	return text;
}

function hashWords(words) {
	let h = 0x811c9dc5 ^ words.length;
	for (let i = 0; i < words.length; i++) h = Math.imul(h ^ words[i], 0x01000193);
	return (h >>> 0).toString(16) + ':' + words.length;
}

// Hand-assembled RDNA2 shaders for self tests (gfx10 encodings).
export const TestShaders = (() => {
	const exp0 = (t, en, done = true) => ((0x3e << 26) | ((t & 0x3f) << 4) | (en & 0xf) | (done ? 1 << 11 : 0)) >>> 0;
	const exp1 = (a, b, c, d) => (a | (b << 8) | (c << 16) | (d << 24)) >>> 0;
	const vop1 = (op, d, s) => (0x7e000000 | (d << 17) | (op << 9) | s) >>> 0;
	const vop2 = (op, d, s0, v1) => ((op << 25) | (d << 17) | (v1 << 9) | s0) >>> 0;
	const V = (n) => 256 + n;
	const ONE = 0xf2, HALF = 0xf0, NEG_HALF = 0xf1, ZERO = 0x80, INT1 = 0x81;
	const END = 0xbf810000;
	const V_MOV = 1, V_CVT_F32_U32 = 6, V_ADD_F32 = 3, V_MUL_F32 = 8, V_AND_B32 = 0x1b;
	// Vertex: v5 is the vertex index. x = id/2 - 1/2, y = (id & 1) - 1/2; colour = (x, y, 0, 1).
	const vertex = new Uint32Array([
		vop1(V_CVT_F32_U32, 1, V(5)), vop2(V_MUL_F32, 1, HALF, 1), vop2(V_ADD_F32, 1, NEG_HALF, 1),
		vop2(V_AND_B32, 2, INT1, 5), vop1(V_CVT_F32_U32, 2, V(2)), vop2(V_ADD_F32, 2, NEG_HALF, 2),
		vop1(V_MOV, 3, ZERO), vop1(V_MOV, 4, ONE),
		exp0(32, 0xf, false), exp1(1, 2, 3, 4), // param0
		exp0(12, 0xf), exp1(1, 2, 3, 4), // pos0
		END]);
	// Pixel: constant magenta to MRT0.
	const pixel = new Uint32Array([
		vop1(V_MOV, 0, ONE), vop1(V_MOV, 1, ZERO), vop1(V_MOV, 2, ONE), vop1(V_MOV, 3, ONE),
		exp0(0, 0xf), exp1(0, 1, 2, 3), END]);
	return { vertex, pixel };
})();
