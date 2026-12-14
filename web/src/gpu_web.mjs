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
		const wanted = ['clip-distances', 'rg11b10ufloat-renderable'].filter((f) => adapter.features.has(f));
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
			shader = { id: compiled.variant, wgsl, module, spirvWords: compiled.spirv.length, bindings: out.bindings };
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
		const format = colorTargetFormat(d.rtInfo, this.device.features);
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

	// The WebGPU depth texture for a guest depth buffer (DB_Z_INFO, DB_Z_WRITE_BASE), or null when
	// the draw doesn't test or write depth.
	depthTarget(d) {
		if (!(d.depthControl & 2) && !(d.renderControl & 1)) return null;
		const zFormat = d.zInfo & 3;
		const format = zFormat === 1 ? 'depth16unorm' : zFormat === 3 ? 'depth32float' : null;
		const key = d.zWriteBase || d.zReadBase;
		if (!format || !key) return null;
		// Depth buffers match their colour target in size; DB_DEPTH_SIZE_XY covers older setups.
		const width = d.depthWidth > 1 ? d.depthWidth : d.rtWidth, height = d.depthHeight > 1 ? d.depthHeight : d.rtHeight;
		let t = this.depthTargets.get(key);
		if (!t || t.width !== width || t.height !== height || t.format !== format) {
			t?.texture.destroy();
			const texture = this.device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
			t = { texture, width, height, format, address: key, fresh: true };
			this.depthTargets.set(key, t);
		}
		if (t.width !== d.rtWidth || t.height !== d.rtHeight) return null; // WebGPU needs equal sizes
		return t;
	}

	// Renders the draws a game's command buffers recorded. Returns how many were drawn; the
	// reasons for the rest are counted in drawErrors.
	executeDraws(records) {
		let drawn = 0;
		this.batch++;
		const encoder = this.device.createCommandEncoder();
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
		if (!d.rtBase || !d.rtWidth || !d.rtHeight) throw new Error('draw without a color target');
		const topology = { 4: 'triangle-list', 6: 'triangle-strip', 1: 'point-list', 2: 'line-list', 3: 'line-strip' }[d.primType];
		if (!topology) throw new Error(`primitive type ${d.primType} not supported yet`);
		const target = this.currentTarget = this.target(d);
		const vsCode = this.kyty.readShaderCode(d.vsAddr), psCode = this.kyty.readShaderCode(d.psAddr);
		const vs = this.translate(vsCode, ShaderStage.Vertex, { userData: d.vsUserData, shaderBase: d.vsAddr });
		const ps = this.translate(psCode, ShaderStage.Pixel, { userData: d.psUserData, shaderBase: d.psAddr,
			pixel: { inputNum: d.psInControl & 0x3f, settings: d.psInputCntl, inputAddr: d.psInputAddr } });
		const strip = topology.endsWith('strip') && d.indexAddr ? { stripIndexFormat: d.indexType ? 'uint32' : 'uint16' } : {};
		const blend = /int$|32float/.test(target.format) ? null : blendState(d.blend0);
		const writeMask = d.targetMask ?? 0xf;
		const cull = ((d.modeCntl & 1) ? 1 : 0) | ((d.modeCntl & 2) ? 2 : 0);
		const primitive = { topology, ...strip, frontFace: (d.modeCntl & 4) ? 'cw' : 'ccw',
			cullMode: cull === 1 ? 'front' : cull === 2 ? 'back' : 'none' };
		if (cull === 3) return; // both faces culled: nothing to draw
		const depth = this.depthTarget(d);
		const depthStencil = depth && {
			format: depth.format,
			depthWriteEnabled: !!(d.depthControl & 4),
			depthCompare: ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'][(d.depthControl >>> 4) & 7],
		};
		const pipeKey = [vs.id, ps.id, target.format, topology, strip.stripIndexFormat || '', d.blend0 >>> 0, writeMask,
			primitive.frontFace, primitive.cullMode, depth ? `${depth.format}:${depthStencil.depthWriteEnabled}:${depthStencil.depthCompare}` : ''].join('|');
		let pipeline = this.pipelines.get(pipeKey);
		if (!pipeline) {
			pipeline = this.device.createRenderPipeline({
				layout: 'auto',
				vertex: { module: vs.module, entryPoint: 'main' },
				fragment: { module: ps.module, entryPoint: 'main', targets: [{ format: target.format, writeMask, ...(blend ? { blend } : {}) }] },
				primitive,
				...(depthStencil ? { depthStencil } : {}),
			});
			this.pipelines.set(pipeKey, pipeline);
		}
		const entries = [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		const depthClear = depth && (d.renderControl & 1);
		const pass = encoder.beginRenderPass({
			colorAttachments: [{ view: target.texture.createView(),
				loadOp: target.fresh ? 'clear' : 'load', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }],
			...(depth ? { depthStencilAttachment: { view: depth.texture.createView(),
				depthLoadOp: depthClear || depth.fresh ? 'clear' : 'load', depthClearValue: Math.min(1, Math.max(0, d.depthClear)),
				depthStoreOp: 'store' } } : {}),
		});
		target.fresh = false;
		if (depth) depth.fresh = false;
		if (blend && usesConstant(d.blend0)) pass.setBlendConstant([...d.blendConst]);
		pass.setPipeline(pipeline);
		if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		const [xs, xo, ys, yo] = d.viewport;
		if (xs !== 0 && ys !== 0) {
			const x = Math.max(0, xo - Math.abs(xs)), y = Math.max(0, yo - Math.abs(ys));
			const w = Math.min(target.width - x, 2 * Math.abs(xs)), h = Math.min(target.height - y, 2 * Math.abs(ys));
			const z0 = d.viewport[5], z1 = d.viewport[5] + d.viewport[4];
			const clamp = (v) => Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0));
			const minZ = clamp(Math.min(z0, z1)), maxZ = clamp(Math.max(z0, z1));
			if (w > 0 && h > 0) pass.setViewport(x, y, w, h, minZ, maxZ === minZ && maxZ === 0 ? 1 : maxZ);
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

	// A PS5 texture (T#) read from guest memory and detiled by kyty_web.wasm.
	texture(image) {
		if (!image) return this.missingTexture('no descriptor');
		// A texture at a colour target's address is that target's WebGPU texture (post-processing
		// reads what earlier draws rendered), as long as this draw isn't rendering into it.
		const w = image.tsharp;
		const address = (w[0] + (w[1] & 0xff) * 2 ** 32) * 256;
		const rendered = this.targets.get(address);
		if (rendered && rendered !== this.currentTarget) return rendered.texture;
		// Other textures are cached by T# and re-read only when their guest bytes change, checked
		// at most once per batch of draws.
		const key = Array.prototype.join.call(w, ',');
		const cached = this.textures.get(key);
		if (cached && (cached.batch === this.batch || this.kyty.hashGuestMemory(cached.address, cached.size) === cached.hash)) {
			cached.batch = this.batch;
			return cached.texture;
		}
		const t = this.kyty.readTexture(w);
		if (!t.ok) return this.missingTexture(t.error);
		cached?.texture.destroy();
		const texture = this.device.createTexture({ size: [t.width, t.height], format: t.format,
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
		const block = t.format.startsWith('bc') ? 4 : 1;
		this.device.queue.writeTexture({ texture }, t.data, { bytesPerRow: t.bytesPerRow, rowsPerImage: Math.ceil(t.height / block) },
			[Math.ceil(t.width / block) * block, Math.ceil(t.height / block) * block]);
		this.textures.set(key, { texture, address: t.sourceAddress, size: t.sourceSize, hash: t.sourceHash, batch: this.batch });
		this.stats.textureUploads = (this.stats.textureUploads || 0) + 1;
		return texture;
	}

	missingTexture(error) {
		this.stats.textureErrors = (this.stats.textureErrors || 0) + 1;
		this.lastTextureError = error;
		this.missing ??= this.device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
		return this.missing;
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
