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
		this.reset(kyty);
	}

	// Points the renderer at another kyty_web module (a new run) and forgets that run's shaders,
	// targets and counters. The WebGPU device is kept, since browsers limit how many a page makes.
	reset(kyty) {
		this.kyty = kyty;
		for (const t of this.targets?.values() ?? []) t.texture.destroy();
		this.cache = new Map();
		this.targets = new Map(); // guest render target address -> { texture, width, height, format }
		this.lastTarget = null;
		this.drawErrors = new Map(); // message -> count
		this.stats = { compiled: 0, failed: 0 };
	}

	get adapterName() {
		const i = this.adapter.info || {};
		return [i.vendor, i.architecture, i.description].filter(Boolean).join(' ') || 'unknown adapter';
	}

	// RDNA code (Uint32Array) -> { wgsl, module, bindings, resources } or throws with the stage
	// that failed. Pixel shaders take WebGPU bindings from 500 up so they don't meet the vertex
	// shader's in the pipeline's bind group 0.
	translate(code, stage, userData) {
		const o = userData && userData.length === undefined ? userData : { userData };
		const px = o.pixel;
		const key = [stage, hashWords(code), o.userData ? hashWords(o.userData) : '', o.shaderBase || '',
			px ? `${px.inputNum}:${px.inputAddr}:${hashWords(px.settings)}` : ''].join(':');
		const hit = this.cache.get(key);
		if (hit) return hit;
		const compiled = this.kyty.compileShader(code, stage, false, userData);
		if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
		const out = this.spirvToWgsl(compiled.spirv, stage === ShaderStage.Pixel ? 500 : 0);
		if (!out.ok) { this.stats.failed++; throw new Error('SPIR-V to WGSL: ' + out.error); }
		let wgsl = out.wgsl;
		if (!this.clipDistances) wgsl = dropClipDistances(wgsl);
		const module = this.device.createShaderModule({ code: wgsl });
		const entry = { wgsl, module, spirvWords: compiled.spirv.length, bindings: out.bindings, resources: compiled.bindings };
		this.cache.set(key, entry);
		this.stats.compiled++;
		return entry;
	}

	// Returns { pipeline, bindGroup } for a vertex and pixel shader pair with their user data.
	draw(vsCode, psCode, format, vsUserData, psUserData) {
		const vs = this.translate(vsCode, ShaderStage.Vertex, vsUserData);
		const ps = this.translate(psCode, ShaderStage.Pixel, psUserData);
		const pipeline = this.device.createRenderPipeline({
			layout: 'auto',
			vertex: { module: vs.module, entryPoint: 'main' },
			fragment: { module: ps.module, entryPoint: 'main', targets: [{ format }] },
			primitive: { topology: 'triangle-list' },
		});
		const entries = [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		const bindGroup = entries.length ? this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) : null;
		return { pipeline, bindGroup };
	}

	// One stage's bind group entries: guest buffers copied from memory, shader_data and the
	// flattened SRT uploaded as storage buffers (bindings as KytyPS5's renderer fills them).
	bindingEntries(stage) {
		const r = stage.resources;
		const entries = [];
		for (const { binding, element, slot } of stage.bindings) {
			let words = null, bytes = null;
			if (binding === r.shaderDataBinding) words = r.shaderData;
			else if (binding === r.flattenedSrtBinding) words = r.flattenedSrt;
			else if (binding === r.buffersBinding) {
				const b = r.buffers.find((x) => x.element === element);
				bytes = b && b.size ? this.kyty.readShaderMemory(b.address, b.size) : new Uint8Array(4);
			} else if (r.images.some((x) => x.binding === binding)) {
				const image = r.images.find((x) => x.binding === binding && x.element === element);
				entries.push({ binding: slot, resource: this.texture(image).createView() });
				continue;
			} else if (r.samplers.some((x) => x.binding === binding)) {
				const sampler = r.samplers.find((x) => x.element === element);
				entries.push({ binding: slot, resource: this.sampler(sampler) });
				continue;
			} else {
				throw new Error(`binding ${binding} is not supported in the browser yet`);
			}
			if (words) bytes = new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
			entries.push({ binding: slot, resource: { buffer: this.upload(bytes) } });
		}
		return entries;
	}

	// --- Game draws (records from kyty.takeDraws(), registers as in KytyPS5's pm4.h) ---

	// The WebGPU texture standing in for a guest color target (CB_COLOR0_*).
	target(d) {
		const colorFormat = (d.rtInfo >>> 2) & 0x1f, numberType = (d.rtInfo >>> 8) & 7, swap = (d.rtInfo >>> 11) & 3;
		if (colorFormat !== 0xa) throw new Error(`color target format ${colorFormat} not supported yet`);
		const format = swap === 1 ? (numberType === 6 ? 'bgra8unorm-srgb' : 'bgra8unorm') : (numberType === 6 ? 'rgba8unorm-srgb' : 'rgba8unorm');
		const key = d.rtBase;
		let t = this.targets.get(key);
		if (!t || t.width !== d.rtWidth || t.height !== d.rtHeight || t.format !== format) {
			const texture = this.device.createTexture({ size: [d.rtWidth, d.rtHeight], format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING });
			t = { texture, width: d.rtWidth, height: d.rtHeight, format, address: key, fresh: true };
			this.targets.set(key, t);
		}
		return t;
	}

	// Renders the draws a game's command buffers recorded. Returns how many were drawn; the
	// reasons for the rest are counted in drawErrors.
	executeDraws(records) {
		let drawn = 0;
		const encoder = this.device.createCommandEncoder();
		for (const d of records) {
			try {
				this.encodeDraw(encoder, d);
				drawn++;
			} catch (e) {
				const key = String(e.message || e);
				this.drawErrors.set(key, (this.drawErrors.get(key) || 0) + 1);
			}
		}
		this.device.queue.submit([encoder.finish()]);
		this.stats.drawn = (this.stats.drawn || 0) + drawn;
		return drawn;
	}

	encodeDraw(encoder, d) {
		if (!d.vsAddr || !d.psAddr) throw new Error('draw without vertex or pixel shader');
		if (!d.rtBase || !d.rtWidth || !d.rtHeight) throw new Error('draw without a color target');
		const topology = { 4: 'triangle-list', 6: 'triangle-strip', 1: 'point-list', 2: 'line-list', 3: 'line-strip' }[d.primType];
		if (!topology) throw new Error(`primitive type ${d.primType} not supported yet`);
		const target = this.target(d);
		const vsCode = this.kyty.readShaderCode(d.vsAddr), psCode = this.kyty.readShaderCode(d.psAddr);
		const vs = this.translate(vsCode, ShaderStage.Vertex, { userData: d.vsUserData, shaderBase: d.vsAddr });
		const ps = this.translate(psCode, ShaderStage.Pixel, { userData: d.psUserData, shaderBase: d.psAddr,
			pixel: { inputNum: d.psInControl & 0x3f, settings: d.psInputCntl, inputAddr: d.psInputAddr } });
		const strip = topology.endsWith('strip') && d.indexAddr ? { stripIndexFormat: d.indexType ? 'uint32' : 'uint16' } : {};
		const pipeline = this.device.createRenderPipeline({
			layout: 'auto',
			vertex: { module: vs.module, entryPoint: 'main' },
			fragment: { module: ps.module, entryPoint: 'main', targets: [{ format: target.format }] },
			primitive: { topology, ...strip },
		});
		const entries = [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.texture.createView(),
			loadOp: target.fresh ? 'clear' : 'load', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] });
		target.fresh = false;
		pass.setPipeline(pipeline);
		if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		const [xs, xo, ys, yo] = d.viewport;
		if (xs !== 0 && ys !== 0) {
			const x = Math.max(0, xo - Math.abs(xs)), y = Math.max(0, yo - Math.abs(ys));
			const w = Math.min(target.width - x, 2 * Math.abs(xs)), h = Math.min(target.height - y, 2 * Math.abs(ys));
			if (w > 0 && h > 0) pass.setViewport(x, y, w, h, 0, 1);
		}
		if (d.indexAddr) {
			const bytes = d.vertexCount * (d.indexType ? 4 : 2);
			const data = this.kyty.readShaderMemory(d.indexAddr, bytes);
			const buffer = this.device.createBuffer({ size: Math.max(4, (bytes + 3) & ~3), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
			new Uint8Array(buffer.getMappedRange()).set(data);
			buffer.unmap();
			pass.setIndexBuffer(buffer, d.indexType ? 'uint32' : 'uint16');
			pass.drawIndexed(d.vertexCount, d.instanceCount);
		} else {
			pass.draw(d.vertexCount, d.instanceCount);
		}
		pass.end();
		this.lastTarget = target;
	}

	// Shows a render target on a WebGPU canvas context.
	present(context, target = this.lastTarget) {
		if (!target) return false;
		if (!this.blit) {
			const module = this.device.createShaderModule({ code: `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
	let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return Out(vec4f(p * vec2f(2, -2) + vec2f(-1, 1), 0, 1), p);
}
@fragment fn fs(o: Out) -> @location(0) vec4f { return textureSample(src, smp, o.uv); }` });
			const format = navigator.gpu.getPreferredCanvasFormat();
			this.blit = { format, sampler: this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' }),
				pipeline: this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
					fragment: { module, entryPoint: 'fs', targets: [{ format }] } }) };
			context.configure({ device: this.device, format, alphaMode: 'opaque' });
		}
		const encoder = this.device.createCommandEncoder();
		const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
		pass.setPipeline(this.blit.pipeline);
		pass.setBindGroup(0, this.device.createBindGroup({ layout: this.blit.pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: target.texture.createView() }, { binding: 1, resource: this.blit.sampler }] }));
		pass.draw(3);
		pass.end();
		this.device.queue.submit([encoder.finish()]);
		return true;
	}

	// Reads a render target back as RGBA bytes (for tests).
	async readTarget(target = this.lastTarget) {
		const { width, height } = target;
		const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
		const buffer = this.device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const encoder = this.device.createCommandEncoder();
		encoder.copyTextureToBuffer({ texture: target.texture }, { buffer, bytesPerRow }, [width, height]);
		this.device.queue.submit([encoder.finish()]);
		await buffer.mapAsync(GPUMapMode.READ);
		const src = new Uint8Array(buffer.getMappedRange());
		const out = new Uint8Array(width * height * 4);
		for (let y = 0; y < height; y++) out.set(src.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
		buffer.unmap();
		return { width, height, format: target.format, data: out };
	}

	// A PS5 texture (T#) read from guest memory and detiled by kyty_web.wasm.
	texture(image) {
		const t = image ? this.kyty.readTexture(image.tsharp) : { ok: false, error: 'no descriptor' };
		if (!t.ok) {
			this.stats.textureErrors = (this.stats.textureErrors || 0) + 1;
			this.lastTextureError = t.error;
			return this.device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
		}
		const texture = this.device.createTexture({ size: [t.width, t.height], format: t.format,
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
		const block = t.format.startsWith('bc') ? 4 : 1;
		this.device.queue.writeTexture({ texture }, t.data, { bytesPerRow: t.bytesPerRow, rowsPerImage: Math.ceil(t.height / block) },
			[Math.ceil(t.width / block) * block, Math.ceil(t.height / block) * block]);
		return texture;
	}

	// A PS5 sampler (S#) as a WebGPU sampler.
	sampler(entry) {
		const f = entry ? entry.ssharp : [0, 0, 0, 0];
		const address = (mode) => (mode === 0 ? 'repeat' : mode === 1 ? 'mirror-repeat' : 'clamp-to-edge');
		const filter = (v) => (v === 1 || v === 3 ? 'linear' : 'nearest');
		const point = entry && entry.pointFiltering;
		const mip = (f[2] >>> 26) & 3;
		return this.device.createSampler({
			addressModeU: address(f[0] & 7), addressModeV: address((f[0] >>> 3) & 7), addressModeW: address((f[0] >>> 6) & 7),
			magFilter: point ? 'nearest' : filter((f[2] >>> 20) & 3),
			minFilter: point ? 'nearest' : filter((f[2] >>> 22) & 3),
			mipmapFilter: mip === 2 ? 'linear' : 'nearest',
		});
	}

	upload(bytes) {
		const size = Math.max(16, (bytes.byteLength + 3) & ~3);
		const buffer = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
		new Uint8Array(buffer.getMappedRange()).set(bytes);
		buffer.unmap();
		return buffer;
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
	// SMEM (gfx10): op, sdst, sbase pair, byte offset; soffset is SGPR_NULL.
	const smem = (op, sdst, sbase, offset) => [((0x3d << 26) | (op << 18) | (sdst << 6) | (sbase >> 1)) >>> 0, ((0x7d << 25) | offset) >>> 0];
	const S_LOAD_DWORDX4 = 2, S_BUFFER_LOAD_DWORD = 8, WAIT_LGKM0 = 0xbf8cc07f;
	// Pixel: red = constant buffer DWORD 0, read through the V# in s[0:3].
	const pixelConstant = new Uint32Array([
		...smem(S_BUFFER_LOAD_DWORD, 4, 0, 0), WAIT_LGKM0,
		vop1(V_MOV, 0, 4), vop1(V_MOV, 1, ZERO), vop1(V_MOV, 2, ZERO), vop1(V_MOV, 3, ONE),
		exp0(0, 0xf), exp1(0, 1, 2, 3), END]);
	// Pixel: the same, but s[0:1] points at a table in memory that holds the V#.
	const pixelTable = new Uint32Array([
		...smem(S_LOAD_DWORDX4, 4, 0, 0), WAIT_LGKM0,
		...smem(S_BUFFER_LOAD_DWORD, 8, 4, 0), WAIT_LGKM0,
		vop1(V_MOV, 0, 8), vop1(V_MOV, 1, ZERO), vop1(V_MOV, 2, ZERO), vop1(V_MOV, 3, ONE),
		exp0(0, 0xf), exp1(0, 1, 2, 3), END]);
	// MIMG (gfx10) image_sample, 2D: vdata, vaddr, T# at SGPR srsrc*4, S# at ssamp*4.
	const mimg = (op, dmask, vdata, vaddr, srsrc, ssamp) => [
		((0x3c << 26) | ((op >> 7) & 1) | (1 << 3) | (dmask << 8) | ((op & 0x7f) << 18)) >>> 0,
		((ssamp << 21) | (srsrc << 16) | (vdata << 8) | vaddr) >>> 0];
	const vintrp = (op, dst, attr, chan, src) => ((0x32 << 26) | (dst << 18) | (op << 16) | (attr << 10) | (chan << 8) | src) >>> 0;
	const IMAGE_SAMPLE = 0x20;
	// Pixel: uv = param0.xy + 0.5 (the vertex shader exports positions -0.5..0.5 there), then
	// image_sample with the T# in s[0:7] and the S# in s[8:11].
	const pixelTexture = new Uint32Array([
		vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 1), vintrp(0, 3, 0, 1, 0), vintrp(1, 3, 0, 1, 1),
		vop2(V_ADD_F32, 2, HALF, 2), vop2(V_ADD_F32, 3, HALF, 3),
		...mimg(IMAGE_SAMPLE, 0xf, 4, 2, 0, 2),
		0xbf8c3f70, // s_waitcnt vmcnt(0)
		exp0(0, 0xf), exp1(4, 5, 6, 7), END]);
	return { vertex, pixel, pixelConstant, pixelTable, pixelTexture };
})();
