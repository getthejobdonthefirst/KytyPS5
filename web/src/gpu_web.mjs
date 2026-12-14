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
		const wanted = ['clip-distances', 'rg11b10ufloat-renderable', 'depth32float-stencil8', 'float32-filterable']
			.filter((f) => adapter.features.has(f));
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
		for (const t of this.depthTargets?.values() ?? []) t.texture.destroy();
		for (const t of this.textures?.values() ?? []) t.texture.destroy();
		this.textures = new Map(); // T# -> { texture, address, size, hash, batch }
		this.gpuBuffers = new Map(); // "address:size" -> GPUBuffer shaders wrote, until written back
		this.pendingWrites = [];
		this.writebacks = Promise.resolve();
		this.batch = 0;
		this.targets = new Map(); // guest render target address -> { texture, width, height, format }
		this.depthTargets = new Map(); // guest depth buffer address -> { texture, width, height, format }
		this.pipelines = new Map();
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
		// kyty_web.wasm keeps each shader's resource plan and compiled variants, so this call is
		// cheap when only constants changed: it returns fresh bindings and the variant id, and
		// SPIR-V only for a variant it has just compiled.
		let compiled = this.kyty.compileShader(code, stage, false, { ...o, spirvIfNew: true });
		if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
		let shader = this.cache.get(compiled.variant);
		if (!shader) {
			if (!compiled.spirv) compiled = this.kyty.compileShader(code, stage, false, o);
			if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
			const out = this.spirvToWgsl(compiled.spirv, stage === ShaderStage.Pixel ? 500 : 0);
			if (!out.ok) { this.stats.failed++; throw new Error('SPIR-V to WGSL: ' + out.error); }
			let wgsl = out.wgsl;
			if (!this.clipDistances) wgsl = dropClipDistances(wgsl);
			const module = this.device.createShaderModule({ code: wgsl });
			shader = { id: compiled.variant, wgsl, module, spirvWords: compiled.spirv.length, bindings: out.bindings,
				slots: bindingKinds(wgsl) };
			this.cache.set(compiled.variant, shader);
			this.stats.compiled++;
		} else {
			this.stats.reused = (this.stats.reused || 0) + 1;
		}
		return { ...shader, resources: compiled.bindings };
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
				const key = b && `${b.address}:${b.size}`;
				const onGpu = key && this.gpuBuffers.get(key);
				if (onGpu) {
					entries.push({ binding: slot, resource: { buffer: onGpu } });
					continue;
				}
				bytes = b && b.size ? this.kyty.readShaderMemory(b.address, b.size) : new Uint8Array(4);
				if (b && b.size && b.written) {
					const buffer = this.upload(bytes, GPUBufferUsage.COPY_SRC);
					this.gpuBuffers.set(key, buffer);
					this.pendingWrites.push({ key, buffer, address: b.address, size: b.size, kyty: this.kyty });
					entries.push({ binding: slot, resource: { buffer } });
					continue;
				}
			} else if (r.images.some((x) => x.binding === binding)) {
				const image = r.images.find((x) => x.binding === binding && x.element === element);
				entries.push({ binding: slot, resource: this.textureView(image, stage.slots?.get(slot)) });
				continue;
			} else if (r.samplers.some((x) => x.binding === binding)) {
				const sampler = r.samplers.find((x) => x.element === element);
				entries.push({ binding: slot, resource: this.sampler(sampler, stage.slots?.get(slot)) });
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
		return this.colorTarget({ base: d.rtBase, width: d.rtWidth, height: d.rtHeight, info: d.rtInfo });
	}

	// The WebGPU texture standing in for a guest colour target { base, width, height, info }
	// (CB_COLORn_*), created on first use and kept by address.
	colorTarget(c) {
		const format = colorTargetFormat(c.info, this.device.features);
		const key = c.base;
		let t = this.targets.get(key);
		if (!t || t.width !== c.width || t.height !== c.height || t.format !== format) {
			t?.texture.destroy();
			const texture = this.device.createTexture({ size: [c.width, c.height], format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING });
			t = { texture, width: c.width, height: c.height, format, address: key, fresh: true };
			this.targets.set(key, t);
		}
		return t;
	}

	// The WebGPU depth/stencil texture for a guest depth buffer (DB_Z_INFO, DB_STENCIL_INFO and
	// their bases), or null when the draw neither tests nor clears depth or stencil.
	depthTarget(d, width, height) {
		const usesDepth = (d.depthControl & 2) || (d.renderControl & 1);
		const usesStencil = (d.depthControl & 1) || (d.renderControl & 2);
		if (!usesDepth && !usesStencil) return null;
		const zFormat = d.zInfo & 3, stencil = (d.stencilInfo & 1) !== 0;
		let format = null;
		if (zFormat === 3) format = stencil ? (this.device.features.has('depth32float-stencil8') ? 'depth32float-stencil8' : 'depth24plus-stencil8') : 'depth32float';
		else if (zFormat === 1) format = stencil ? 'depth24plus-stencil8' : 'depth16unorm';
		else if (stencil) format = 'stencil8';
		const key = zFormat ? d.zWriteBase || d.zReadBase : d.stencilWriteBase;
		if (!format || !key) return null;
		let t = this.depthTargets.get(key);
		if (!t || t.width !== width || t.height !== height || t.format !== format) {
			t?.texture.destroy();
			const texture = this.device.createTexture({ size: [width, height], format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
			t = { texture, width, height, format, address: key, fresh: true, version: 0,
				hasDepth: format !== 'stencil8', hasStencil: format.includes('stencil') };
			this.depthTargets.set(key, t);
		}
		return t;
	}

	// Renders the draws a game's command buffers recorded. Returns how many were drawn; the
	// reasons for the rest are counted in drawErrors.
	executeDraws(records) {
		let drawn = 0;
		this.batch++;
		const encoder = this.device.createCommandEncoder();
		this.encoder = encoder;
		for (const d of records) {
			try {
				if (d.kind === 1) this.encodeDispatch(encoder, d);
				else this.encodeDraw(encoder, d);
				drawn++;
			} catch (e) {
				const key = String(e.message || e);
				this.drawErrors.set(key, (this.drawErrors.get(key) || 0) + 1);
			}
		}
		this.encoder = null;
		this.device.queue.submit([encoder.finish()]);
		this.stats.drawn = (this.stats.drawn || 0) + drawn;
		this.writeBack();
		return drawn;
	}

	// Compute dispatch (DISPATCH_DIRECT) with KytyPS5's compute input setup.
	encodeDispatch(encoder, d) {
		if (!d.csAddr) throw new Error('dispatch without a compute shader');
		const code = this.kyty.readShaderCode(d.csAddr);
		const cs = this.translate(code, ShaderStage.Compute, { userData: d.csUserData, shaderBase: d.csAddr,
			compute: { threads: [...d.threads], rsrc2: d.csRsrc2, waveSize: (d.initiator >>> 15) & 1 ? 32 : 64 } });
		const key = `compute|${cs.id}`;
		let pipeline = this.pipelines.get(key);
		if (!pipeline) {
			pipeline = this.device.createComputePipeline({ layout: 'auto', compute: { module: cs.module, entryPoint: 'main' } });
			this.pipelines.set(key, pipeline);
		}
		const entries = this.bindingEntries(cs);
		const pass = encoder.beginComputePass();
		pass.setPipeline(pipeline);
		if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		pass.dispatchWorkgroups(Math.max(1, d.groups[0]), Math.max(1, d.groups[1]), Math.max(1, d.groups[2]));
		pass.end();
	}

	// Buffers shaders wrote stay on the GPU for later draws in the batch and are copied back to
	// guest memory once the GPU is done (asynchronously, so the game may still read stale
	// data if it looks before then). this.writebacks resolves when the copies have landed.
	writeBack() {
		if (!this.pendingWrites.length) return;
		const writes = this.pendingWrites;
		this.pendingWrites = [];
		const encoder = this.device.createCommandEncoder();
		const staged = writes.map((w) => {
			const staging = this.device.createBuffer({ size: w.buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			encoder.copyBufferToBuffer(w.buffer, 0, staging, 0, w.buffer.size);
			return { ...w, staging };
		});
		this.device.queue.submit([encoder.finish()]);
		const done = staged.map(async (w) => {
			await w.staging.mapAsync(GPUMapMode.READ);
			const bytes = new Uint8Array(w.staging.getMappedRange()).slice(0, w.size);
			w.staging.unmap();
			w.staging.destroy();
			if (this.kyty === w.kyty) this.kyty.writeGuest(w.address, bytes);
			if (this.gpuBuffers.get(w.key) === w.buffer) this.gpuBuffers.delete(w.key);
			this.stats.writebacks = (this.stats.writebacks || 0) + 1;
		});
		this.writebacks = Promise.all([this.writebacks, ...done]).catch((e) => {
			this.drawErrors.set(`write back failed: ${e.message || e}`, 1);
		});
	}

	encodeDraw(encoder, d) {
		if (!d.vsAddr || !d.psAddr) throw new Error('draw without vertex or pixel shader');
		const topology = { 4: 'triangle-list', 6: 'triangle-strip', 1: 'point-list', 2: 'line-list', 3: 'line-strip' }[d.primType];
		if (!topology) throw new Error(`primitive type ${d.primType} not supported yet`);
		const cull = ((d.modeCntl & 1) ? 1 : 0) | ((d.modeCntl & 2) ? 2 : 0);
		if (cull === 3) return; // both faces culled: nothing to draw

		// Colour targets: export e goes to the e-th target CB_SHADER_MASK enables
		// (ShaderPixelExportTarget), is dropped when SPI_SHADER_COL_FORMAT says ZERO, and a target
		// is written only where CB_TARGET_MASK allows.
		const slots = [];
		let uintMask = 0, sintMask = 0;
		for (let e = 0; e < 8; e++) {
			const slot = exportTarget(d.shaderMask >>> 0, e);
			if (slot >= 8) break;
			const mode = (d.colFormat >>> (4 * e)) & 0xf, t = d.targets[slot];
			const mask = (d.targetMaskAll >>> (4 * slot)) & (d.shaderMask >>> (4 * slot)) & 0xf;
			if (!mode || !mask || !t.base || !((t.info >>> 2) & 0x1f)) continue;
			const type = (t.info >>> 8) & 7;
			if (type === 4) uintMask |= 1 << e;
			if (type === 5) sintMask |= 1 << e;
			slots.push({ slot, mask, ...t });
		}
		const vsCode = this.kyty.readShaderCode(d.vsAddr), psCode = this.kyty.readShaderCode(d.psAddr);
		const vs = this.translate(vsCode, ShaderStage.Vertex, { userData: d.vsUserData, shaderBase: d.vsAddr });
		const ps = this.translate(psCode, ShaderStage.Pixel, { userData: d.psUserData, shaderBase: d.psAddr,
			pixel: { inputNum: d.psInControl & 0x3f, settings: d.psInputCntl, inputAddr: d.psInputAddr,
				shaderMask: d.shaderMask >>> 0, colFormat: d.colFormat >>> 0, uintMask, sintMask } });
		ps.outputs ??= fragmentOutputLocations(ps.wgsl);
		const colors = slots.filter((c) => ps.outputs.has(c.slot)).map((c) => ({ ...c, target: this.colorTarget(c) }));
		const size = colors[0]?.target ?? null;
		const width = size ? size.width : d.depthWidth, height = size ? size.height : d.depthHeight;
		if (colors.some((c) => c.target.width !== width || c.target.height !== height))
			throw new Error('colour targets of different sizes not supported yet');
		const depth = this.depthTarget(d, width, height);
		if (!colors.length && !depth) return; // nothing this draw can change
		if (depth) depth.version++; // what was read from it as a texture is out of date
		if (!colors.length && !(width > 1 && height > 1)) throw new Error('depth-only draw without a depth size');
		this.currentTargets = new Set(colors.map((c) => c.target));
		this.currentDepth = depth;

		// Scissor (KytyPS5's calc_final_scissor, worked out when the draw was recorded).
		const [l, t, r, b] = d.scissor ?? [0, 0, 16384, 16384];
		const sx = Math.min(Math.max(l, 0), width), sy = Math.min(Math.max(t, 0), height);
		const sw = Math.min(Math.max(r, 0), width) - sx, sh = Math.min(Math.max(b, 0), height) - sy;
		if (sw <= 0 || sh <= 0) return; // scissored away

		const strip = topology.endsWith('strip') && d.indexAddr ? { stripIndexFormat: d.indexType ? 'uint32' : 'uint16' } : {};
		const primitive = { topology, ...strip, frontFace: (d.modeCntl & 4) ? 'cw' : 'ccw',
			cullMode: cull === 1 ? 'front' : cull === 2 ? 'back' : 'none' };
		const fragmentTargets = [];
		let usesBlendConstant = false;
		for (const c of colors) {
			const blend = /int$|32float/.test(c.target.format) ? null : blendState(c.blend);
			if (blend && usesConstant(c.blend)) usesBlendConstant = true;
			fragmentTargets[c.slot] = { format: c.target.format, writeMask: c.mask, ...(blend ? { blend } : {}) };
		}
		for (let i = 0; i < fragmentTargets.length; i++) fragmentTargets[i] ??= null;
		const stencil = depth?.hasStencil ? stencilState(d) : null;
		const depthStencil = depth && {
			format: depth.format,
			...(depth.hasDepth ? {
				depthWriteEnabled: !!(d.depthControl & 2) && !!(d.depthControl & 4),
				depthCompare: (d.depthControl & 2) ? COMPARE[(d.depthControl >>> 4) & 7] : 'always',
			} : {}),
			...(stencil ? stencil.pipeline : {}),
		};
		const pipeKey = [vs.id, ps.id, topology, strip.stripIndexFormat || '', primitive.frontFace, primitive.cullMode,
			JSON.stringify(fragmentTargets), JSON.stringify(depthStencil)].join('|');
		let pipeline = this.pipelines.get(pipeKey);
		if (!pipeline) {
			pipeline = this.device.createRenderPipeline({
				layout: 'auto',
				vertex: { module: vs.module, entryPoint: 'main' },
				fragment: { module: ps.module, entryPoint: 'main', targets: fragmentTargets },
				primitive,
				...(depthStencil ? { depthStencil } : {}),
			});
			this.pipelines.set(pipeKey, pipeline);
		}
		const entries = [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		const colorAttachments = [];
		for (const c of colors) {
			colorAttachments[c.slot] = { view: c.target.texture.createView(),
				loadOp: c.target.fresh ? 'clear' : 'load', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' };
			c.target.fresh = false;
		}
		for (let i = 0; i < colorAttachments.length; i++) colorAttachments[i] ??= null;
		let depthStencilAttachment;
		if (depth) {
			depthStencilAttachment = { view: depth.texture.createView() };
			if (depth.hasDepth) Object.assign(depthStencilAttachment, {
				depthLoadOp: (d.renderControl & 1) || depth.fresh ? 'clear' : 'load',
				depthClearValue: Math.min(1, Math.max(0, d.depthClear)), depthStoreOp: 'store' });
			if (depth.hasStencil) Object.assign(depthStencilAttachment, {
				stencilLoadOp: (d.renderControl & 2) || depth.fresh ? 'clear' : 'load',
				stencilClearValue: d.stencilClear & 0xff, stencilStoreOp: 'store' });
			depth.fresh = false;
		}
		const pass = encoder.beginRenderPass({ colorAttachments, ...(depth ? { depthStencilAttachment } : {}) });
		if (usesBlendConstant) pass.setBlendConstant([...d.blendConst]);
		if (stencil) pass.setStencilReference(stencil.reference);
		pass.setPipeline(pipeline);
		if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		const [xs, xo, ys, yo] = d.viewport;
		if (xs !== 0 && ys !== 0) {
			const x = Math.max(0, xo - Math.abs(xs)), y = Math.max(0, yo - Math.abs(ys));
			const w = Math.min(width - x, 2 * Math.abs(xs)), h = Math.min(height - y, 2 * Math.abs(ys));
			const z0 = d.viewport[5], z1 = d.viewport[5] + d.viewport[4];
			const clamp = (v) => Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0));
			const minZ = clamp(Math.min(z0, z1)), maxZ = clamp(Math.max(z0, z1));
			if (w > 0 && h > 0) pass.setViewport(x, y, w, h, minZ, maxZ === minZ && maxZ === 0 ? 1 : maxZ);
		}
		pass.setScissorRect(sx, sy, sw, sh);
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
		this.currentTargets = null;
		this.currentDepth = null;
		if (colors.length) this.lastTarget = (colors.find((c) => c.slot === 0) ?? colors[0]).target;
	}

	// Shows a render target on a WebGPU canvas context.
	present(context, target = this.lastTarget) {
		if (!target || /int$/.test(target.format)) return false; // integer targets can't be shown as colour
		if (!this.blit) {
			const module = this.device.createShaderModule({ code: `
@group(0) @binding(0) var src: texture_2d<f32>;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
	let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return Out(vec4f(p * vec2f(2, -2) + vec2f(-1, 1), 0, 1), p);
}
@fragment fn fs(o: Out) -> @location(0) vec4f {
	let size = vec2f(textureDimensions(src));
	return textureLoad(src, vec2i(min(o.uv * size, size - 1)), 0);
}` });
			const format = navigator.gpu.getPreferredCanvasFormat();
			this.blit = { format,
				pipeline: this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
					fragment: { module, entryPoint: 'fs', targets: [{ format }] } }) };
			context.configure({ device: this.device, format, alphaMode: 'opaque' });
		}
		const encoder = this.device.createCommandEncoder();
		const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
		pass.setPipeline(this.blit.pipeline);
		pass.setBindGroup(0, this.device.createBindGroup({ layout: this.blit.pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: target.texture.createView() }] }));
		pass.draw(3);
		pass.end();
		this.device.queue.submit([encoder.finish()]);
		return true;
	}

	// Reads a render target back as RGBA bytes (for tests).
	async readTarget(target = this.lastTarget) {
		const { width, height } = target;
		if (!/^(rgba8|bgra8|rgb10a2unorm)/.test(target.format)) throw new Error(`readTarget reads 4-byte formats only, not ${target.format}`);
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

	// A PS5 texture (T#) read from guest memory and detiled by kyty_web.wasm, with every level and
	// layer it views, as a view of the dimension the shader declares. `slot` is what the WGSL
	// binding expects (bindingKinds): a depth texture, or float, uint or sint texels, and whether
	// a sampler reads it (filtering) or only loads do.
	textureView(image, slot = {}) {
		const dim = image?.dimension; // Decoder::ImageDimension: 1 1D, 3 2D, 4 3D, 5 2D array
		const viewDimension = dim === 1 ? '1d' : dim === 4 ? '3d' : dim === 5 ? '2d-array' : '2d';
		const kind = slot.kind ?? 'f32';
		if (!image) return this.missingTexture('no descriptor', viewDimension, kind);
		const w = image.tsharp;
		const address = (w[0] + (w[1] & 0xff) * 2 ** 32) * 256;
		const flat = viewDimension === '2d' || viewDimension === '2d-array';
		// A depth buffer the GPU rendered (shadow maps, depth read in post-processing): compare
		// samples and loads read it as it is; filtered samples read a float copy of it.
		const depth = this.depthTargets.get(address);
		if (depth?.hasDepth && flat && kind !== 'u32' && kind !== 'i32') {
			if (depth === this.currentDepth) return this.missingTexture('a depth buffer read while it is drawn to', viewDimension, kind);
			if (kind === 'depth' || !slot.sampled) return depth.texture.createView({ dimension: viewDimension, aspect: 'depth-only' });
			return this.depthAsColor(depth).createView({ dimension: viewDimension });
		}
		if (kind === 'depth') return this.missingTexture('a depth texture that the GPU did not render', viewDimension, kind);
		// A texture at a colour target's address is that target's WebGPU texture (post-processing
		// reads what earlier draws rendered), as long as this draw isn't rendering into it.
		const rendered = this.targets.get(address);
		if (rendered && !this.currentTargets?.has(rendered) && flat) {
			return rendered.texture.createView({ dimension: viewDimension });
		}
		// Other textures are cached by T# and re-read only when their guest bytes change, checked
		// at most once per batch of draws.
		const key = `${Array.prototype.join.call(w, ',')}/${dim ?? 0}`;
		const cached = this.textures.get(key);
		if (cached && (cached.batch === this.batch || this.kyty.hashGuestMemory(cached.address, cached.size) === cached.hash)) {
			cached.batch = this.batch;
			return cached.view;
		}
		const t = this.kyty.readTexture(w, dim);
		if (!t.ok) return this.missingTexture(t.error, viewDimension, kind);
		cached?.texture.destroy();
		// Block-compressed textures are a whole number of 4x4 blocks in WebGPU.
		const block = t.format.startsWith('bc') ? 4 : 1;
		const round = (v) => Math.ceil(v / block) * block;
		const size = t.dimension === '1d' ? [t.width, 1, 1] : [round(t.width), round(t.height), t.slices];
		const largest = t.dimension === '3d' ? Math.max(size[0], size[1], size[2]) : Math.max(size[0], size[1]);
		const levels = t.levels.slice(0, Math.floor(Math.log2(largest)) + 1);
		const texture = this.device.createTexture({ size, dimension: t.dimension, format: t.format, mipLevelCount: levels.length,
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
		levels.forEach((level, mipLevel) => {
			this.device.queue.writeTexture({ texture, mipLevel }, level.data, { bytesPerRow: level.bytesPerRow, rowsPerImage: level.rows },
				[level.columns * block, level.rows * block, level.slices]);
		});
		const view = texture.createView({ dimension: t.view });
		this.textures.set(key, { texture, view, address: t.sourceAddress, size: t.sourceSize, hash: t.sourceHash, batch: this.batch });
		this.stats.textureUploads = (this.stats.textureUploads || 0) + 1;
		return view;
	}

	// A float copy of a depth buffer, for shaders that sample it with filtering (WebGPU can't
	// filter depth formats): 32-bit where the device filters r32float, 16-bit otherwise. Made
	// again only after the depth buffer was drawn to.
	depthAsColor(depth) {
		if (depth.copy?.version === depth.version) return depth.copy.texture;
		const format = this.device.features.has('float32-filterable') ? 'r32float' : 'r16float';
		if (!depth.copy || depth.copy.format !== format) {
			depth.copy?.texture.destroy();
			depth.copy = { format, texture: this.device.createTexture({ size: [depth.width, depth.height], format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }) };
		}
		this.depthCopy ??= {};
		if (!this.depthCopy[format]) {
			const module = this.device.createShaderModule({ code: `
@group(0) @binding(0) var depth: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
	let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
	return vec4f(textureLoad(depth, vec2i(at.xy), 0), 0.0, 0.0, 1.0);
}` });
			this.depthCopy[format] = this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
				fragment: { module, entryPoint: 'fs', targets: [{ format }] } });
		}
		const pipeline = this.depthCopy[format];
		// Encoded where the batch has got to (bindings are made before a draw's pass begins), so
		// the copy sees the draws before it.
		const encoder = this.encoder ?? this.device.createCommandEncoder();
		const pass = encoder.beginRenderPass({ colorAttachments: [{ view: depth.copy.texture.createView(), loadOp: 'clear',
			clearValue: { r: 1, g: 0, b: 0, a: 1 }, storeOp: 'store' }] });
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: depth.texture.createView({ aspect: 'depth-only' }) }] }));
		pass.draw(3);
		pass.end();
		if (!this.encoder) this.device.queue.submit([encoder.finish()]);
		depth.copy.version = depth.version;
		this.stats.depthCopies = (this.stats.depthCopies || 0) + 1;
		return depth.copy.texture;
	}

	// A 1x1 stand-in for a texture that can't be read, of the dimension and kind the shader
	// declares: black for colour, 1.0 (farthest) for depth.
	missingTexture(error, viewDimension = '2d', kind = 'f32') {
		this.stats.textureErrors = (this.stats.textureErrors || 0) + 1;
		this.lastTextureError = error;
		this.missing ??= {};
		if (kind === 'depth' && viewDimension !== '2d-array') viewDimension = '2d';
		const key = `${viewDimension}/${kind}`;
		if (!this.missing[key]) {
			const dimension = viewDimension === '3d' ? '3d' : viewDimension === '1d' ? '1d' : '2d';
			const format = { depth: 'depth32float', u32: 'rgba8uint', i32: 'rgba8sint' }[kind] ?? 'rgba8unorm';
			const texture = this.device.createTexture({ size: [1, 1, 1], dimension, format,
				usage: GPUTextureUsage.TEXTURE_BINDING | (kind === 'depth' ? GPUTextureUsage.RENDER_ATTACHMENT : 0) });
			if (kind === 'depth') {
				const encoder = this.device.createCommandEncoder();
				encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: texture.createView(),
					depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' } }).end();
				this.device.queue.submit([encoder.finish()]);
			}
			this.missing[key] = texture.createView({ dimension: viewDimension });
		}
		return this.missing[key];
	}

	// A PS5 sampler (S#) as a WebGPU sampler, as KytyPS5's SamplerCache makes it: clamp modes,
	// filters, the LOD range (none past level 0 without a mip filter), anisotropy and, for a
	// shader that compares depth, DEPTH_COMPARE_FUNC. WebGPU has no border colours, LOD bias or
	// unnormalized coordinates.
	sampler(entry, slot = {}) {
		const f = entry ? entry.ssharp : [0, 0, 0, 0];
		const comparison = slot.kind === 'comparison';
		const key = `${Array.prototype.join.call(f, ',')}/${entry?.pointFiltering ? 1 : 0}/${comparison ? 1 : 0}`;
		this.samplers ??= new Map();
		let sampler = this.samplers.get(key);
		if (sampler) return sampler;
		const address = (mode) => (mode === 0 ? 'repeat' : mode === 1 ? 'mirror-repeat' : 'clamp-to-edge');
		const filter = (v) => (v === 1 || v === 3 ? 'linear' : 'nearest');
		const point = entry && entry.pointFiltering;
		const mip = (f[2] >>> 26) & 3;
		const desc = {
			addressModeU: address(f[0] & 7), addressModeV: address((f[0] >>> 3) & 7), addressModeW: address((f[0] >>> 6) & 7),
			magFilter: point ? 'nearest' : filter((f[2] >>> 20) & 3),
			minFilter: point ? 'nearest' : filter((f[2] >>> 22) & 3),
			mipmapFilter: mip === 2 ? 'linear' : 'nearest',
			lodMinClamp: mip === 0 ? 0 : (f[1] & 0xfff) / 256,
			lodMaxClamp: mip === 0 ? 0 : ((f[1] >>> 12) & 0xfff) / 256,
		};
		desc.lodMaxClamp = Math.max(desc.lodMinClamp, desc.lodMaxClamp);
		const aniso = [(f[2] >>> 20) & 3, (f[2] >>> 22) & 3].some((v) => v >= 2);
		if (aniso && desc.magFilter === 'linear' && desc.minFilter === 'linear' && desc.mipmapFilter === 'linear') {
			desc.maxAnisotropy = [1, 2, 4, 8, 16][Math.min((f[0] >>> 9) & 7, 4)];
		}
		if (comparison) desc.compare = COMPARE[(f[0] >>> 12) & 7];
		sampler = this.device.createSampler(desc);
		this.samplers.set(key, sampler);
		return sampler;
	}

	upload(bytes, extraUsage = 0) {
		const size = Math.max(16, (bytes.byteLength + 3) & ~3);
		const buffer = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage, mappedAtCreation: true });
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

const COMPARE = ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];

// What each WGSL binding of a shader expects, by @binding number: textures as 'depth', 'f32',
// 'u32' or 'i32' with `sampled` when a textureSample/textureGather call reads them (WebGPU's
// automatic layout then wants a filterable format), samplers as 'sampler' or 'comparison'.
export function bindingKinds(wgsl) {
	const slots = new Map();
	for (const m of wgsl.matchAll(/@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+(\w+)\s*:\s*([^;]+);/g)) {
		const [, slot, name, type] = m;
		let kind = null;
		if (/^sampler_comparison\b/.test(type)) kind = 'comparison';
		else if (/^sampler\b/.test(type)) kind = 'sampler';
		else if (/^texture_depth/.test(type)) kind = 'depth';
		else if (/^texture_(1d|2d|3d|cube|multisampled)/.test(type)) kind = /<\s*u32/.test(type) ? 'u32' : /<\s*i32/.test(type) ? 'i32' : 'f32';
		if (!kind) continue;
		const sampled = kind !== 'sampler' && kind !== 'comparison' &&
			new RegExp(`\\btexture(?:Sample|Gather)\\w*\\(\\s*(?:[^,()]+,\\s*)?${name}\\b`).test(wgsl);
		slots.set(Number(slot), { kind, name, sampled });
	}
	return slots;
}

// The colour target export e lands in: the e-th one CB_SHADER_MASK enables (KytyPS5's
// ShaderPixelExportTarget), or 8 when there is none.
export function exportTarget(shaderMask, e) {
	for (let target = 0; target < 8; target++) {
		if (((shaderMask >>> (target * 4)) & 0xf) === 0) continue;
		if (e === 0) return target;
		e--;
	}
	return 8;
}

// The @location(n) outputs of a WGSL fragment entry point (naga writes either a single
// "-> @location(0) vec4<f32>" or a struct of them).
export function fragmentOutputLocations(wgsl) {
	const at = wgsl.search(/@fragment\s+fn\s+main\s*\(/);
	const out = new Set();
	if (at < 0) return out;
	let i = wgsl.indexOf('(', at), depth = 0;
	for (; i < wgsl.length; i++) {
		if (wgsl[i] === '(') depth++;
		else if (wgsl[i] === ')' && --depth === 0) break;
	}
	const ret = wgsl.slice(i + 1, wgsl.indexOf('{', i)).replace(/^\s*->\s*/, '').trim();
	let text = ret;
	if (!ret.includes('@location')) {
		const body = new RegExp(`struct\\s+${ret}\\s*\\{([^}]*)\\}`).exec(wgsl);
		text = body ? body[1] : '';
	}
	for (const m of text.matchAll(/@location\((\d+)\)/g)) out.add(Number(m[1]));
	return out;
}

// DB_DEPTH_CONTROL / DB_STENCIL_CONTROL / DB_STENCILREFMASK(_BF) -> WebGPU stencil state, as
// KytyPS5's ConvertStencilOp / ConvertStencilState (depthRenderTarget.cpp). WebGPU has one
// reference and one pair of masks for both faces, so the back face shares the front's.
const STENCIL_OPS = { 0: 'keep', 1: 'zero', 3: 'replace', 4: 'replace', 5: 'increment-clamp', 6: 'decrement-clamp',
	7: 'invert', 8: 'increment-wrap', 9: 'decrement-wrap' };
export function stencilState(d) {
	if (!(d.depthControl & 1)) return null;
	const ref = d.stencilRefMask, test = ref & 0xff, readMask = (ref >>> 8) & 0xff, writeMask = (ref >>> 16) & 0xff, opValue = (ref >>> 24) & 0xff;
	let reference = test;
	const face = (compareCode, ops) => {
		const compare = COMPARE[compareCode];
		let required = compareCode === 0 || compareCode === 7 ? 0 : readMask;
		const converted = ops.map((op) => {
			if (writeMask === 0) return 'keep';
			if (op === 4 && (opValue & writeMask) === 0) return 'zero';
			if (op === 12) { // XOR with the op value: an invert when it covers the write mask
				if ((writeMask & opValue) === 0) return 'keep';
				if ((writeMask & ~opValue) !== 0) throw new Error('stencil XOR with a partial mask not supported');
				return 'invert';
			}
			const out = STENCIL_OPS[op];
			if (!out) throw new Error(`stencil op ${op} not supported`);
			if (out === 'replace') {
				const replacement = op === 4 ? opValue : test;
				if (((reference ^ replacement) & required & writeMask) !== 0) throw new Error('stencil replace value differs from the test value');
				reference = (reference & ~writeMask) | (replacement & writeMask);
				required |= writeMask;
			}
			return out;
		});
		return { compare, failOp: converted[0], passOp: converted[1], depthFailOp: converted[2] };
	};
	const c = d.stencilControl;
	const front = face((d.depthControl >>> 8) & 7, [c & 0xf, (c >>> 4) & 0xf, (c >>> 8) & 0xf]);
	const back = (d.depthControl & 0x80)
		? face((d.depthControl >>> 20) & 7, [(c >>> 12) & 0xf, (c >>> 16) & 0xf, (c >>> 20) & 0xf])
		: front;
	return { reference: reference & 0xff, pipeline: { stencilFront: front, stencilBack: back, stencilReadMask: readMask, stencilWriteMask: writeMask } };
}

// CB_COLOR0_INFO -> WebGPU texture format. Channel layouts and types are KytyPS5's
// Prospero::ChannelLayout / ChannelType (gpu_defs.h); swap is ChannelOrder.
const TARGET_FORMATS = {
	1: { 0: 'r8unorm', 1: 'r8snorm', 4: 'r8uint', 5: 'r8sint' },
	2: { 4: 'r16uint', 5: 'r16sint', 7: 'r16float' },
	3: { 0: 'rg8unorm', 1: 'rg8snorm', 4: 'rg8uint', 5: 'rg8sint' },
	4: { 4: 'r32uint', 5: 'r32sint', 7: 'r32float' },
	5: { 4: 'rg16uint', 5: 'rg16sint', 7: 'rg16float' },
	6: { 7: 'rg11b10ufloat' },
	8: { 0: 'rgb10a2unorm', 4: 'rgb10a2uint' },
	10: { 0: 'rgba8unorm', 1: 'rgba8snorm', 4: 'rgba8uint', 5: 'rgba8sint', 6: 'rgba8unorm-srgb' },
	11: { 4: 'rg32uint', 5: 'rg32sint', 7: 'rg32float' },
	12: { 4: 'rgba16uint', 5: 'rgba16sint', 7: 'rgba16float' },
	14: { 4: 'rgba32uint', 5: 'rgba32sint', 7: 'rgba32float' },
};
export function colorTargetFormat(info, features = new Set()) {
	const layout = (info >>> 2) & 0x1f, type = (info >>> 8) & 7, swap = (info >>> 11) & 3;
	let format = TARGET_FORMATS[layout]?.[type];
	if (!format) throw new Error(`color target layout ${layout} type ${type} not supported yet`);
	if (format === 'rg11b10ufloat' && !features.has('rg11b10ufloat-renderable')) throw new Error('rg11b10ufloat targets need a GPU feature this device lacks');
	if (swap === 1 && layout === 10 && (type === 0 || type === 6)) format = format.replace('rgba8', 'bgra8');
	else if (swap !== 0 && layout !== 1 && layout !== 2 && layout !== 4) throw new Error(`color target channel order ${swap} not supported yet`);
	return format;
}

// CB_BLEND0_CONTROL -> WebGPU blend state (null when blending is off). Factors and ops are
// KytyPS5's Prospero::BlendFactor / BlendOp (gpu_defs.h).
const BLEND_FACTORS = { 0: 'zero', 1: 'one', 2: 'src', 3: 'one-minus-src', 4: 'src-alpha', 5: 'one-minus-src-alpha',
	6: 'dst-alpha', 7: 'one-minus-dst-alpha', 8: 'dst', 9: 'one-minus-dst', 10: 'src-alpha-saturated',
	13: 'constant', 14: 'one-minus-constant', 19: 'constant', 20: 'one-minus-constant' };
const BLEND_OPS = ['add', 'subtract', 'min', 'max', 'reverse-subtract'];
function blendComponent(src, op, dst) {
	const operation = BLEND_OPS[op];
	if (!operation) throw new Error(`blend op ${op} not supported`);
	if (operation === 'min' || operation === 'max') return { operation, srcFactor: 'one', dstFactor: 'one' };
	const srcFactor = BLEND_FACTORS[src], dstFactor = BLEND_FACTORS[dst];
	if (!srcFactor || !dstFactor) throw new Error(`blend factor ${srcFactor ? dst : src} (dual source) not supported yet`);
	return { operation, srcFactor, dstFactor };
}
export function blendState(control) {
	if (!((control >>> 30) & 1)) return null;
	const color = blendComponent(control & 0x1f, (control >>> 5) & 7, (control >>> 8) & 0x1f);
	const alpha = (control >>> 29) & 1 ? blendComponent((control >>> 16) & 0x1f, (control >>> 21) & 7, (control >>> 24) & 0x1f) : color;
	return { color, alpha };
}
function usesConstant(control) {
	return [control & 0x1f, (control >>> 8) & 0x1f, (control >>> 16) & 0x1f, (control >>> 24) & 0x1f].some((f) => f === 13 || f === 14 || f === 19 || f === 20);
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
