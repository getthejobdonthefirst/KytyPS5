// WebGPU back end for the KytyPS5 web build. PS5 (RDNA) shader binaries go through KytyPS5's own
// recompiler (compileShader in kyty_web.wasm) to SPIR-V, then through naga (spirv_to_wgsl.wasm)
// to WGSL, which WebGPU compiles for the local GPU.

import { loadSpirvToWgsl } from './spirv_to_wgsl.mjs';

// Mesh: a primitive (NGG) vertex program, which KytyPS5 runs as a mesh shader and this back end
// as compute work plus a draw (meshWork).
export const ShaderStage = { Vertex: 1, Pixel: 2, Compute: 3, Mesh: 4 };

export class GpuWeb {
	static async create(kyty, { wasmUrl = 'spirv_to_wgsl.wasm' } = {}) {
		if (!navigator.gpu) throw new Error('This browser has no WebGPU (navigator.gpu is missing).');
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
		if (!adapter) throw new Error('WebGPU found no usable GPU adapter.');
		const wanted = ['clip-distances', 'rg11b10ufloat-renderable', 'depth32float-stencil8', 'float32-filterable',
			'texture-formats-tier1', 'texture-formats-tier2', 'bgra8unorm-storage', 'subgroups', 'subgroup-size-control',
			'texture-compression-bc', 'texture-compression-bc-sliced-3d', 'texture-component-swizzle']
			.filter((f) => adapter.features.has(f));
		// The adapter's own limits where they pass WebGPU's defaults: primitive shaders use up to
		// 64 KB of workgroup memory (their LDS), and big draws want big storage buffers.
		const requiredLimits = {};
		for (const name of ['maxComputeWorkgroupStorageSize', 'maxStorageBufferBindingSize', 'maxBufferSize',
			'maxStorageBuffersPerShaderStage', 'maxStorageTexturesPerShaderStage', 'maxSampledTexturesPerShaderStage',
			'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxInterStageShaderVariables',
			'maxColorAttachmentBytesPerSample']) {
			if (typeof adapter.limits?.[name] === 'number') requiredLimits[name] = adapter.limits[name];
		}
		const device = await adapter.requestDevice({ requiredFeatures: wanted, requiredLimits });
		const spirvToWgsl = await loadSpirvToWgsl(wasmUrl);
		const gpu = new GpuWeb(kyty, adapter, device, spirvToWgsl);
		await gpu.probeFormats();
		return gpu;
	}

	// Which colour formats this device renders to and binds as storage textures, and with which
	// access (write-only, read-only, read-write), asked of WebGPU itself: the answer depends on
	// optional features (texture-formats-tier1/2, bgra8unorm-storage) and on the GPU.
	async probeFormats() {
		const caps = new Map(), pending = [];
		const probe = (make) => {
			this.device.pushErrorScope('validation');
			let threw = false;
			try { make(); } catch { threw = true; }
			const popped = this.device.popErrorScope();
			return threw ? Promise.resolve(false) : popped.then((e) => !e, () => false);
		};
		for (const format of PROBED_FORMATS) {
			const layout = (access) => () => this.device.createBindGroupLayout({ entries: [
				{ binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access, format } }] });
			const c = {};
			caps.set(format, c);
			pending.push(probe(layout('write-only')).then((v) => { c.write = v; }));
			pending.push(probe(layout('read-only')).then((v) => { c.read = v; }));
			pending.push(probe(layout('read-write')).then((v) => { c.readWrite = v; }));
			pending.push(probe(() => this.device.createTexture({ size: [1, 1], format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT }).destroy()).then((v) => { c.render = v; }));
		}
		await Promise.all(pending);
		this.formatCaps = caps;
	}

	constructor(kyty, adapter, device, spirvToWgsl) {
		this.kyty = kyty;
		this.adapter = adapter;
		this.device = device;
		this.spirvToWgsl = spirvToWgsl;
		this.clipDistances = device.features.has('clip-distances');
		// KytyPS5 runs a guest wave (32 or 64 lanes) as a host subgroup. WebGPU has subgroups only
		// with the "subgroups" feature, only in compute and fragment shaders, and at the GPU's size.
		const info = adapter.info || {};
		this.subgroups = device.features.has('subgroups')
			? { min: info.subgroupMinSize || 0, max: info.subgroupMaxSize || 0 } : null;
		// With subgroup-size-control (newer browsers), a compute shader can ask for a size in that range.
		this.subgroupSizeControl = !!this.subgroups && device.features.has('subgroup-size-control');
		// Texture views can apply a T#'s DST_SEL (texture-component-swizzle, Chrome 143 and later).
		this.componentSwizzle = device.features.has('texture-component-swizzle');
		// The most a primitive shader draw's records take before it is split into several dispatches.
		this.meshRecordsBudget = MESH_RECORDS_BYTES;
		this.passes = 0; // counts the passes (dispatches and draws) encoded, across runs
		this.reset(kyty);
	}

	// Points the renderer at another kyty_web module (a new run) and forgets that run's shaders,
	// targets and counters. The WebGPU device is kept, since browsers limit how many a page makes.
	reset(kyty) {
		this.kyty = kyty;
		// BC textures the device can't take are decoded while they are read (ARM GPUs mostly).
		kyty?.setTextureCompression?.(this.device.features.has('texture-compression-bc'),
			this.device.features.has('texture-compression-bc-sliced-3d'));
		for (const t of this.targets?.values() ?? []) t.texture.destroy();
		this.cache = new Map();
		for (const t of this.depthTargets?.values() ?? []) t.texture.destroy();
		for (const t of this.textures?.values() ?? []) t.texture.destroy();
		for (const t of this.proxies?.values() ?? []) t.destroy();
		for (const t of this.retired ?? []) t.destroy();
		this.proxies = new Map(); // "format/size/dimension" -> stand-in storage texture
		this.retired = []; // textures replaced during a batch, destroyed once it is submitted
		this.pendingCopies = []; // stand-ins to copy into their images after the pass
		this.textures = new Map(); // T# -> { texture, address, size, hash, batch, start, end, seen }
		this.guestBuffers = new Map(); // "address:size" -> this batch's copy of that guest memory (guestBuffer)
		this.pendingWrites = []; // the ones its shaders wrote, and memory operations, in order, until land()
		this.gpuWrites = new Set(); // the ones among them whose results only the GPU has
		this.memoryWrites = []; // the guest memory this batch has changed so far: { start, end, held }
		this.descriptorLandings = 0;
		this.transient = []; // buffers destroyed once the batch is submitted
		this.writebacks = Promise.resolve();
		this.queue = { batches: 0 };
		this.batch = 0;
		// Guest address -> the WebGPU texture of what the GPU drew or wrote there (colour targets and
		// storage images): { texture, width, height, depth, layers, levels, dimension, format, viewFormats }
		this.targets = new Map();
		this.depthTargets = new Map(); // guest depth buffer address -> { texture, width, height, format }
		this.pipelines = new Map(); // key -> { pipeline, checked, refused } (pipelineFor)
		this.vertexModules = new Map(); // vertex shaders linked to pixel shaders, primitive shaders' draws
		this.refusedModules = new Map(); // shader module the browser refused -> why
		this.isolate = 0; // batches left whose draws each get a command buffer
		this.meshRecords?.destroy();
		this.meshRecords = null; // primitive shaders' outputs (meshWork)
		this.lastTarget = null;
		this.drawErrors = new Map(); // message -> count
		this.textureErrors = new Map();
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
		let o = userData && userData.length === undefined ? userData : { userData };
		const threads = o.compute ? o.compute.threads.reduce((a, n) => a * Math.max(1, n), 1) : 0;
		// A primitive shader runs as a compute shader of whole waves (VGT_SHADER_STAGES_EN bit 22: wave32).
		const meshWave = o.mesh ? ((o.mesh.stages & 0x400000) ? 32 : 64) : 0;
		const waves = meshWave ? this.waveMode(ShaderStage.Compute, meshWave, meshWave)
			: this.waveMode(stage, o.compute?.waveSize ?? 64, threads);
		if (o.compute) o = { ...o, compute: { ...o.compute, hostSubgroupSize: waves.hostSubgroupSize } };
		if (o.mesh) o = { ...o, mesh: { ...o.mesh, hostSubgroupSize: waves.hostSubgroupSize } };
		// kyty_web.wasm keeps each shader's resource plan and compiled variants, so this call is
		// cheap when only constants changed: it returns fresh bindings and the variant id, and
		// SPIR-V only for a variant it has just compiled.
		let compiled = this.kyty.compileShader(code, stage, false, { ...o, spirvIfNew: true });
		if (compiled.readGpuOnly && this.descriptorLandings < MAX_DESCRIPTOR_LANDINGS) {
			// A shader of this batch may have written the descriptors.
			this.descriptorLandings++;
			this.stats.descriptorLandings = (this.stats.descriptorLandings || 0) + 1;
			throw NEEDS_GUEST_MEMORY;
		}
		if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
		// WGSL names each storage texture's format, so a shader has a variant per set of formats.
		const storage = this.planStorage(compiled.bindings);
		const key = storage ? `${compiled.variant}|${storage}` : compiled.variant;
		let shader = this.cache.get(key);
		if (!shader) {
			if (!compiled.spirv) {
				compiled = this.kyty.compileShader(code, stage, false, o);
				if (!compiled.ok) { this.stats.failed++; throw new Error('recompiler: ' + compiled.error); }
				this.planStorage(compiled.bindings);
			}
			const out = this.spirvToWgsl(compiled.spirv, stage === ShaderStage.Pixel ? 500 : 0, storage,
				{ singleLaneWaves: waves.singleLane });
			if (!out.ok) { this.stats.failed++; throw new Error('SPIR-V to WGSL: ' + out.error); }
			let wgsl = out.wgsl;
			if (waves.subgroupSize && wgsl.includes('enable subgroups;')) {
				wgsl = wgsl.replace('enable subgroups;', 'enable subgroups;\nenable subgroup_size_control;')
					.replace('@compute', `@compute @subgroup_size(${waves.subgroupSize})`);
			}
			if (!this.clipDistances) wgsl = dropClipDistances(wgsl);
			const module = this.shaderModule(wgsl);
			shader = { id: key, wgsl, module, spirvWords: compiled.spirv.length, bindings: out.bindings,
				slots: bindingKinds(wgsl) };
			// What WebGPU matches between stages: a pixel shader's inputs, a vertex shader's outputs.
			if (stage === ShaderStage.Pixel) shader.inputs = fragmentInputs(wgsl);
			if (stage === ShaderStage.Vertex) shader.vertexInterface = vertexInterface(wgsl);
			this.cache.set(key, shader);
			this.stats.compiled++;
		} else {
			this.stats.reused = (this.stats.reused || 0) + 1;
		}
		return { ...shader, resources: compiled.bindings, mesh: compiled.mesh };
	}

	// How a shader's waves run here. Pixel shaders use the GPU's subgroups when the device has
	// them, whatever their size: their cross-lane work stays within quads (derivatives) or holds
	// for any number of lanes (EXEC masks, scalar values). Compute shaders also share data between
	// the waves of a workgroup by wave index, so they use subgroups only when every subgroup is
	// exactly one guest wave, or half of a 64-lane one (KytyPS5 then runs two lanes per
	// invocation): asked for with @subgroup_size where the device allows it (its range, and a
	// workgroup that is a whole number of subgroups), else only on devices with one fixed size.
	// Everything else, and every vertex shader (WebGPU has no subgroups there), runs each
	// invocation as a wave of one lane, which suits shaders that use waves for scalar values and
	// masks but not ones that pass data between lanes.
	waveMode(stage, waveSize, threads = 0) {
		const sub = this.subgroups;
		if (stage === ShaderStage.Pixel) return { singleLane: !sub };
		const single = { singleLane: true, hostSubgroupSize: waveSize };
		if (stage !== ShaderStage.Compute || !sub) return single;
		if (this.subgroupSizeControl) {
			const fits = (n) => n >= sub.min && n <= sub.max;
			if (fits(waveSize) && threads % waveSize === 0) return { singleLane: false, hostSubgroupSize: waveSize, subgroupSize: waveSize };
			// Two lanes per invocation: KytyPS5 rounds the workgroup up to whole 32-lane halves.
			if (waveSize === 64 && fits(32)) return { singleLane: false, hostSubgroupSize: 32, subgroupSize: 32 };
		}
		if (sub.min === sub.max && (sub.min === waveSize || (waveSize === 64 && sub.min === 32))) {
			return { singleLane: false, hostSubgroupSize: sub.min };
		}
		return single;
	}

	// How each storage image (a texture a shader writes) is bound, as KytyPS5's StorageViewFormat
	// picks its view within what WebGPU allows: as the image's own texture in the T#'s format when
	// this device stores that format with the access the shader needs (sRGB images store through
	// UNorm, as in KytyPS5), or, for a shader that only writes, through a stand-in texture
	// (rgba16float, or rgba32uint for integer images) that is copied into the image after the
	// pass. Notes the plan on each image and returns the formats for naga, "binding element
	// format;...". Throws for images WebGPU can't write.
	planStorage(resources) {
		const parts = [];
		for (const image of resources?.images ?? []) {
			if (!image.storage) continue;
			image.plan = this.storagePlan(image);
			if (image.plan.error) throw new Error(image.plan.error);
			parts.push(`${image.binding} ${image.element} ${image.plan.format}`);
		}
		return parts.join(';');
	}

	storagePlan(image) {
		const fallback = image.uint ? 'r32uint' : 'r32float'; // any access works with these
		if (image.atomic) return { error: 'image atomics are not supported in WebGPU' };
		if (!image.tsharp || isNullTsharp(image.tsharp)) return { format: fallback, missing: true };
		if (!image.format) return { error: `storage image of texture format ${(image.tsharp[1] >>> 20) & 0x1ff} not supported yet` };
		if (image.dimension === 1 || image.dimension === 2) return { error: '1D storage images not supported yet' };
		const format = linearFormat(image.format);
		const access = image.read && image.written ? 'readWrite' : image.read ? 'read' : 'write';
		const caps = this.formatCaps?.get(format) ?? {};
		const shaderKind = image.uint ? 'u32' : 'f32', kind = sampleKind(format);
		// Integer images take integer stores; a uint shader may store raw bits into a sint image
		// (KytyPS5's RawSignedStorageFormat), which only a copy can reinterpret.
		if (kind !== shaderKind && !(shaderKind === 'u32' && kind === 'i32' && access === 'write'))
			return { error: `a ${shaderKind === 'u32' ? 'integer' : 'float'} shader writes ${image.format} texels` };
		if (kind === shaderKind && caps[access]) return { format, direct: true };
		if (access === 'write' && caps.render) return { format: shaderKind === 'u32' ? 'rgba32uint' : 'rgba16float', proxy: true };
		return { error: access === 'write' ? `this GPU can neither store nor render ${format} textures`
			: `a shader that reads and writes ${format} textures needs read-write storage of that format (texture-formats-tier2), which this GPU lacks` };
	}

	// Returns { pipeline, bindGroup } for a vertex and pixel shader pair with their user data.
	draw(vsCode, psCode, format, vsUserData, psUserData) {
		const vs = this.translate(vsCode, ShaderStage.Vertex, vsUserData);
		const ps = this.translate(psCode, ShaderStage.Pixel, psUserData);
		const pipeline = this.device.createRenderPipeline({
			layout: 'auto',
			vertex: { module: this.linkedVertexModule(vs, ps), entryPoint: 'main' },
			fragment: { module: ps.module, entryPoint: 'main', targets: [{ format }] },
			primitive: { topology: 'triangle-list' },
		});
		const entries = [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		const bindGroup = entries.length ? this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) : null;
		return { pipeline, bindGroup };
	}

	// One stage's bind group entries: guest buffers copied from memory, shader_data and the
	// flattened SRT uploaded as storage buffers (bindings as KytyPS5's renderer fills them).
	// `extra`: resources for other bindings (original binding number -> resource).
	bindingEntries(stage, extra = null) {
		const r = stage.resources;
		const entries = [];
		for (const { binding, element, slot } of stage.bindings) {
			let words = null, bytes = null;
			if (extra?.has(binding)) {
				entries.push({ binding: slot, resource: extra.get(binding) });
				continue;
			}
			if (binding === r.shaderDataBinding) words = r.shaderData;
			else if (binding === r.flattenedSrtBinding) words = r.flattenedSrt;
			else if (binding === r.buffersBinding) {
				entries.push({ binding: slot, resource: { buffer: this.guestBuffer(r.buffers.find((x) => x.element === element)) } });
				continue;
			} else if (r.images.some((x) => x.binding === binding)) {
				const image = r.images.find((x) => x.binding === binding && x.element === element);
				const kind = stage.slots?.get(slot);
				entries.push({ binding: slot, resource: kind?.kind === 'storage' ? this.storageView(image, kind) : this.textureView(image, kind) });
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
	// (CB_COLORn_*), created on first use and kept by address. sRGB targets are their UNorm format
	// with an sRGB view to render through, so a compute shader can write them and the screen
	// shows their bytes as they are.
	colorTarget(c) {
		const format = linearFormat(colorTargetFormat(c.info, this.device.features));
		let t = this.targets.get(c.base);
		if (!t || t.width !== c.width || t.height !== c.height || t.format !== format || t.dimension !== '2d' ||
			!(t.texture.usage & GPUTextureUsage.RENDER_ATTACHMENT)) {
			if (t) this.retire(t.texture);
			t = this.createSurface(c.base, { width: c.width, height: c.height, format });
			t.fresh = true;
		}
		return t;
	}

	// A WebGPU texture kept by guest address in this.targets: { texture, address, width, height,
	// depth (3D), layers, levels, dimension, format, viewFormats, storage }. Renderable formats
	// can be render targets; `storage` adds what compute shaders need to write it.
	createSurface(address, { width, height, depth = 1, layers = 1, levels = 1, dimension = '2d', format, storage = false }) {
		const viewFormats = SRGB_OF[format] ? [SRGB_OF[format]] : [];
		const caps = this.formatCaps?.get(format);
		let usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
		if (dimension !== '1d' && (caps ? caps.render : true)) usage |= GPUTextureUsage.RENDER_ATTACHMENT;
		if (storage) usage |= GPUTextureUsage.STORAGE_BINDING;
		const texture = this.device.createTexture({ size: [width, height, dimension === '3d' ? depth : layers], dimension: dimension === '3d' ? '3d' : '2d',
			format, viewFormats, mipLevelCount: levels, usage });
		const t = { texture, address, width, height, depth, layers, levels, dimension, format, viewFormats, storage, fresh: false };
		this.targets.set(address, t);
		return t;
	}

	// A texture replaced while a batch is being encoded is destroyed once the batch is submitted
	// (earlier passes in it may use it).
	retire(texture) {
		if (this.encoder) this.retired.push(texture);
		else texture.destroy();
	}

	// The texture of a storage image: what the GPU last drew or wrote at its address, made
	// writable if it isn't yet, or a new one holding the T#'s whole image (every level and layer)
	// read from guest memory. Kept with the colour targets, so draws that render there, shaders
	// that read it and flips of it see what compute shaders wrote. Guest memory itself is not
	// updated, as in KytyPS5 unless storage image readback is turned on.
	surface(image) {
		const w = image.tsharp, d = describeTsharp(w);
		const format = linearFormat(image.format);
		const dimension = d.type === 10 ? '3d' : '2d';
		const layers = d.type === 12 || d.type === 13 ? d.depth : d.type === 11 ? Math.max(d.depth, 6) : 1;
		let s = this.targets.get(d.address);
		const fits = s && s.format === format && s.width === d.width && s.height === d.height && s.dimension === dimension &&
			s.layers >= layers && (dimension !== '3d' || s.depth === d.depth) && s.levels >= Math.min(d.maxMip + 1, maxLevels(d, dimension));
		if (fits && (s.storage || !image.plan?.direct)) return s;
		if (fits) {
			// Same image, not writable yet (a render target): it moves to a writable copy, in the
			// same object, which draws and the screen may hold.
			const old = s.texture;
			const writable = this.createSurface(d.address, { ...s, storage: true });
			const encoder = this.encoder ?? this.device.createCommandEncoder();
			for (let level = 0; level < s.levels; level++) {
				encoder.copyTextureToTexture({ texture: old, mipLevel: level }, { texture: writable.texture, mipLevel: level },
					[Math.max(1, s.width >> level), Math.max(1, s.height >> level), dimension === '3d' ? Math.max(1, s.depth >> level) : s.layers]);
			}
			if (!this.encoder) this.device.queue.submit([encoder.finish()]);
			Object.assign(s, { texture: writable.texture, storage: true });
			this.targets.set(d.address, s);
			this.retire(old);
			this.stats.storageUpgrades = (this.stats.storageUpgrades || 0) + 1;
			return s;
		}
		if (s && s.format !== format && s.width === d.width && s.height === d.height)
			throw new Error(`a shader writes a ${s.format} render target as ${format}`);
		// The whole image: levels 0..MAX_MIP from array layer 0.
		const whole = [...w];
		whole[3] = (whole[3] & ~0xff000) | (d.maxMip << 16);
		whole[4] &= ~(0x1fff << 16);
		const t = this.kyty.readTexture(whole, 0);
		if (!t.ok) throw new Error(`storage image: ${t.error}`);
		this.needGuestMemory(t.sourceAddress, t.sourceSize);
		const largest = t.dimension === '3d' ? Math.max(t.width, t.height, t.slices) : Math.max(t.width, t.height);
		const levels = t.levels.slice(0, Math.floor(Math.log2(largest)) + 1);
		const old = s;
		s = this.createSurface(d.address, { width: t.width, height: t.height, depth: t.dimension === '3d' ? t.slices : 1,
			layers: t.dimension === '3d' ? 1 : t.slices, levels: levels.length, dimension: t.dimension, format, storage: !!image.plan?.direct });
		levels.forEach((level, mipLevel) => {
			this.device.queue.writeTexture({ texture: s.texture, mipLevel }, level.data, { bytesPerRow: level.bytesPerRow, rowsPerImage: level.rows },
				[level.columns, level.rows, level.slices]);
		});
		if (old) {
			// What the GPU drew there before (a render target of this format and size) stays.
			if (old.format === format && old.width === s.width && old.height === s.height && old.dimension === '2d' && s.dimension === '2d') {
				const encoder = this.encoder ?? this.device.createCommandEncoder();
				encoder.copyTextureToTexture({ texture: old.texture }, { texture: s.texture }, [s.width, s.height, 1]);
				if (!this.encoder) this.device.queue.submit([encoder.finish()]);
			}
			this.retire(old.texture);
		}
		this.stats.storageImages = (this.stats.storageImages || 0) + 1;
		return s;
	}

	// The subresources a T# views of a texture kept by address: BASE_LEVEL..LAST_LEVEL (or the
	// one level a run-time-mip element picks) and BASE_ARRAY on. Null if the texture lacks them.
	surfaceRange(s, image, viewDimension) {
		const d = describeTsharp(image.tsharp);
		let baseMipLevel = d.baseLevel, mipLevelCount = Math.max(1, d.lastLevel - d.baseLevel + 1);
		if (image.mip !== undefined) { baseMipLevel += image.mip; mipLevelCount = 1; }
		if (baseMipLevel >= s.levels) return null;
		mipLevelCount = Math.min(mipLevelCount, s.levels - baseMipLevel);
		if (viewDimension === '3d') return s.dimension === '3d' ? { baseMipLevel, mipLevelCount } : null;
		if (s.dimension !== '2d' || viewDimension === '1d') return null;
		const baseArrayLayer = d.type === 10 ? 0 : d.baseArray;
		if (baseArrayLayer >= s.layers) return null;
		return { baseMipLevel, mipLevelCount, baseArrayLayer, arrayLayerCount: viewDimension === '2d-array' ? s.layers - baseArrayLayer : 1 };
	}

	// A storage image's binding: one level of its texture, or of a stand-in texture loaded from
	// that level before the pass and copied back into it after.
	storageView(image, slot) {
		const dimension = slot.dimension;
		const plan = image?.plan;
		if (!plan || plan.missing) return this.missingStorage(slot.format, dimension);
		const s = this.surface(image);
		const range = this.surfaceRange(s, image, dimension);
		if (!range) throw new Error('a storage image views levels or layers its texture lacks');
		const view = { dimension, ...range, mipLevelCount: 1 };
		if (plan.direct) return s.texture.createView({ ...view, format: s.format });
		const level = range.baseMipLevel;
		const size = [Math.max(1, s.width >> level), Math.max(1, s.height >> level),
			dimension === '3d' ? Math.max(1, s.depth >> level) : view.arrayLayerCount];
		const proxy = this.proxy(plan.format, size, dimension === '3d' ? '3d' : '2d');
		const copy = { proxy, surface: s, level, layer: view.baseArrayLayer ?? 0, slices: size[2], volume: dimension === '3d' };
		this.copyThrough(copy, 'in');
		this.pendingCopies.push(copy);
		this.stats.storageProxies = (this.stats.storageProxies || 0) + 1;
		return proxy.createView({ dimension });
	}

	// A stand-in storage texture, kept for reuse (each use loads it first).
	proxy(format, size, dimension) {
		const key = `${format}/${size.join('x')}/${dimension}`;
		let texture = this.proxies.get(key);
		if (!texture) {
			texture = this.device.createTexture({ size, dimension, format,
				usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
			this.proxies.set(key, texture);
		}
		return texture;
	}

	// Copies a stand-in's slices from ('in') or into ('out') its image's level with a render pass
	// per slice, converting the texels (and reinterpreting uint bits as sint).
	copyThrough(c, direction) {
		const s = c.surface;
		const from = direction === 'in' ? { texture: s.texture, format: s.format } : { texture: c.proxy, format: c.proxy.format };
		const to = direction === 'in' ? { texture: c.proxy, format: c.proxy.format } : { texture: s.texture, format: s.format };
		const srcKind = sampleKind(from.format), dstKind = sampleKind(to.format);
		const key = `${srcKind}/${c.volume ? '3d' : '2d'}/${to.format}`;
		this.copyPipelines ??= new Map();
		let pipeline = this.copyPipelines.get(key);
		if (!pipeline) {
			const type = c.volume ? `texture_3d<${srcKind}>` : `texture_2d_array<${srcKind}>`;
			const load = c.volume ? 'textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0)' : 'textureLoad(src, vec2i(v.pos.xy), 0, 0)';
			const value = srcKind === dstKind || srcKind === 'f32' || dstKind === 'f32' ? `vec4<${dstKind}>(${load})` : `bitcast<vec4<${dstKind}>>(${load})`;
			const module = this.device.createShaderModule({ code: `
@group(0) @binding(0) var src: ${type};
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) slice: u32) -> V {
	let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return V(vec4f(p * 2.0 - 1.0, 0.0, 1.0), slice);
}
@fragment fn fs(v: V) -> @location(0) vec4<${dstKind}> { return ${value}; }` });
			pipeline = this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
				fragment: { module, entryPoint: 'fs', targets: [{ format: to.format }] } });
			this.copyPipelines.set(key, pipeline);
		}
		const srcLevel = direction === 'in' ? c.level : 0, dstLevel = direction === 'in' ? 0 : c.level;
		const srcLayer = direction === 'in' ? c.layer : 0, dstLayer = direction === 'in' ? 0 : c.layer;
		const encoder = this.encoder ?? this.device.createCommandEncoder();
		for (let i = 0; i < c.slices; i++) {
			const source = c.volume
				? from.texture.createView({ dimension: '3d', format: from.format, baseMipLevel: srcLevel, mipLevelCount: 1 })
				: from.texture.createView({ dimension: '2d-array', format: from.format, baseMipLevel: srcLevel, mipLevelCount: 1, baseArrayLayer: srcLayer + i, arrayLayerCount: 1 });
			const target = c.volume
				? { view: to.texture.createView({ dimension: '3d', format: to.format, baseMipLevel: dstLevel, mipLevelCount: 1 }), depthSlice: i }
				: { view: to.texture.createView({ dimension: '2d', format: to.format, baseMipLevel: dstLevel, mipLevelCount: 1, baseArrayLayer: dstLayer + i, arrayLayerCount: 1 }) };
			const pass = encoder.beginRenderPass({ colorAttachments: [{ ...target, loadOp: 'clear', storeOp: 'store' }] });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: source }] }));
			pass.draw(3, 1, 0, c.volume ? i : 0);
			pass.end();
		}
		if (!this.encoder) this.device.queue.submit([encoder.finish()]);
	}

	// Before a pass's bindings are made: the images its shaders write (made or found now), and
	// which levels and layers, so that reads of them in the same pass read a copy.
	prepareStorage(stages) {
		this.writing = new Map(); // surface -> [{ baseMipLevel, baseArrayLayer, arrayLayerCount }]
		this.passes++;
		for (const stage of stages) {
			for (const image of stage.resources?.images ?? []) {
				if (!image.storage || !image.plan || image.plan.missing) continue;
				const s = this.surface(image);
				const range = this.surfaceRange(s, image, viewDimensionOf(image.dimension));
				if (!range) continue;
				if (!this.writing.has(s)) this.writing.set(s, []);
				this.writing.get(s).push({ ...range, mipLevelCount: 1, volume: s.dimension === '3d' });
			}
		}
	}

	// A copy of a texture taken before the current pass (one per pass).
	snapshotOf(s) {
		if (s.snapshot?.pass === this.passes && s.snapshot.source === s.texture) return s.snapshot.texture;
		const size = [s.width, s.height, s.dimension === '3d' ? s.depth : s.layers];
		if (!s.snapshot || s.snapshot.source !== s.texture) {
			if (s.snapshot) this.retire(s.snapshot.texture);
			s.snapshot = { source: s.texture, texture: this.device.createTexture({ size, dimension: s.dimension === '3d' ? '3d' : '2d',
				format: s.format, viewFormats: s.viewFormats, mipLevelCount: s.levels,
				usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }) };
		}
		const encoder = this.encoder ?? this.device.createCommandEncoder();
		for (let level = 0; level < s.levels; level++) {
			encoder.copyTextureToTexture({ texture: s.texture, mipLevel: level }, { texture: s.snapshot.texture, mipLevel: level },
				[Math.max(1, s.width >> level), Math.max(1, s.height >> level), s.dimension === '3d' ? Math.max(1, s.depth >> level) : s.layers]);
		}
		if (!this.encoder) this.device.queue.submit([encoder.finish()]);
		s.snapshot.pass = this.passes;
		this.stats.storageSnapshots = (this.stats.storageSnapshots || 0) + 1;
		return s.snapshot.texture;
	}

	// After a pass: stand-ins back into their images.
	finishStorage() {
		const copies = this.pendingCopies;
		this.pendingCopies = [];
		this.writing = null;
		for (const c of copies) this.copyThrough(c, 'out');
	}

	// A 1x1 storage texture for a storage image without a descriptor: what the shader writes
	// there goes nowhere.
	missingStorage(format, dimension) {
		this.missingStorageTextures ??= {};
		const key = `${format}/${dimension}`;
		if (!this.missingStorageTextures[key]) {
			const texture = this.device.createTexture({ size: [1, 1, 1], dimension: dimension === '3d' ? '3d' : dimension === '1d' ? '1d' : '2d', format,
				usage: GPUTextureUsage.STORAGE_BINDING });
			this.missingStorageTextures[key] = texture.createView({ dimension });
		}
		return this.missingStorageTextures[key];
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

	// Renders a batch of draws that a game's command buffers recorded, at once when no batch is in
	// progress, else after the ones before it, which may still have results on their way to guest
	// memory. Returns this.writebacks, which resolves when every batch so far is done and guest
	// memory has what its shaders wrote. stats.drawn counts the draws made, drawErrors the reasons
	// for the rest.
	executeDraws(records) {
		const { kyty, queue, drawErrors } = this;
		const run = async () => { if (this.kyty === kyty) await this.runBatch(records); };
		const batch = queue.batches++ ? this.writebacks.then(run) : run();
		this.writebacks = batch.catch((e) => {
			drawErrors.set(`a batch of draws failed: ${e.message || e}`, 1);
		}).then(() => { queue.batches--; });
		return this.writebacks;
	}

	async runBatch(records) {
		const kyty = this.kyty;
		let restarted = null;
		this.batch++;
		this.memoryWrites = [];
		this.descriptorLandings = 0;
		if (this.isolate) this.isolate--;
		this.beginCommands();
		for (let i = 0; i < records.length; i++) {
			const d = records[i];
			try {
				if (d.kind === 2) {
					this.memoryOperation(d);
					continue;
				}
				if (this.commands.draws && (this.isolate || this.commands.unchecked.length)) this.nextCommands();
				if (d.kind === 1) this.encodeDispatch(d);
				else this.encodeDraw(d);
				this.commands.draws++;
				this.stats.drawn = (this.stats.drawn || 0) + 1;
			} catch (e) {
				this.pendingCopies = [];
				this.writing = null;
				if (e === NEEDS_GUEST_MEMORY && restarted !== d) {
					restarted = d;
					await this.finishCommands();
					if (this.kyty !== kyty) return; // another program runs now
					this.stats.landedMidBatch = (this.stats.landedMidBatch || 0) + 1;
					this.beginCommands();
					i--;
					continue;
				}
				const key = String(e.message || e);
				this.drawErrors.set(key, (this.drawErrors.get(key) || 0) + 1);
			}
		}
		await this.finishCommands();
	}

	// Submits what is encoded, frees what only it used, and brings the shaders' results to guest
	// memory. Until its first wait it runs at once, so a batch that writes no buffers needs none.
	async finishCommands() {
		this.submitCommands();
		for (const t of this.retired.splice(0)) t.destroy();
		await this.land();
	}

	// --- What the browser refuses ---
	// WebGPU checks shaders, pipelines and commands in the background, and tells only who asks: work
	// with a mistake in it just does nothing, and takes everything else in its command buffer along.
	// So a new pipeline's draws get command buffers of their own until the browser has accepted it,
	// a refused one is skipped from then on, and after any other refusal each draw is on its own for
	// a while. Draws lost either way are counted in drawErrors with the browser's reason.

	beginCommands() {
		this.device.pushErrorScope('validation');
		this.encoder = this.device.createCommandEncoder();
		this.commands = { draws: 0, unchecked: [] };
	}

	submitCommands() {
		const { commands, stats, drawErrors } = this;
		this.device.queue.submit([this.encoder.finish()]);
		this.encoder = this.commands = null;
		this.device.popErrorScope().then((error) => {
			if (!error || !commands.draws) return;
			const refused = commands.unchecked.find((p) => p.refused);
			const reason = refused ? refused.refused : `WebGPU refused a draw: ${browserReason(error.message)}`;
			if (!refused && commands.draws > 1) this.isolate = ISOLATED_BATCHES;
			drawErrors.set(reason, (drawErrors.get(reason) || 0) + commands.draws);
			stats.drawn -= commands.draws;
		}, () => {});
	}

	// Submits the draws encoded so far; the next ones go in another command buffer.
	nextCommands() {
		this.submitCommands();
		this.beginCommands();
	}

	// What make() creates. refused(reason) is called if the browser turns out not to accept it.
	checked(make, refused) {
		this.device.pushErrorScope('validation');
		try {
			return make();
		} finally {
			this.device.popErrorScope().then((error) => refused(error && browserReason(error.message)), () => refused(null));
		}
	}

	shaderModule(code) {
		const module = this.checked(() => this.device.createShaderModule({ code }), (reason) => {
			if (!reason) return;
			this.refusedModules.set(module, reason);
			this.stats.refusedShaders = (this.stats.refusedShaders || 0) + 1;
		});
		return module;
	}

	// The pipeline kept under `key`, made from the descriptor describe() returns (without its
	// layout) when it is new. Throws once the browser has refused it.
	pipelineFor(key, describe) {
		let p = this.pipelines.get(key);
		if (!p) {
			const descriptor = { layout: 'auto', ...describe() };
			p = { pipeline: null, checked: false, refused: null };
			p.pipeline = this.checked(() => (descriptor.compute ? this.device.createComputePipeline(descriptor)
				: this.device.createRenderPipeline(descriptor)), (reason) => {
				p.checked = true;
				if (!reason) return;
				const shader = [descriptor.compute, descriptor.vertex, descriptor.fragment]
					.map((stage) => this.refusedModules.get(stage?.module)).find(Boolean);
				p.refused = shader ? `WebGPU refused a shader: ${shader}` : `WebGPU refused a pipeline: ${reason}`;
			});
			this.pipelines.set(key, p);
		}
		if (p.refused) throw new Error(p.refused);
		if (!p.checked && !this.commands.unchecked.includes(p)) {
			if (this.commands.draws) this.nextCommands();
			this.commands.unchecked.push(p);
		}
		return p.pipeline;
	}

	// Compute dispatch (DISPATCH_DIRECT, DISPATCH_INDIRECT) with KytyPS5's compute input setup.
	encodeDispatch(d) {
		if (!d.csAddr) throw new Error('dispatch without a compute shader');
		// DISPATCH_INITIATOR USE_THREAD_DIMENSIONS (bit 5): x, y and z count threads, not groups.
		const threadDimensions = ((d.initiator >>> 5) & 1) !== 0;
		let groups = [...d.groups], onGpu = null;
		if (d.indirectArgs) {
			// Arguments a shader of this batch wrote are still on the GPU, and WebGPU reads them
			// there. Thread counts need dividing, which KytyPS5 also does from guest memory.
			onGpu = this.residentRange(d.indirectArgs, 12);
			if (onGpu && threadDimensions) throw NEEDS_GUEST_MEMORY;
			if (!onGpu) groups = [...this.readWords(d.indirectArgs, 3)];
			const key = onGpu ? 'indirectDispatchesOnGpu' : 'indirectDispatches';
			this.stats[key] = (this.stats[key] || 0) + 1;
		}
		if (!onGpu && groups.some((n) => n === 0)) return; // nothing to run
		const dispatchThreads = threadDimensions ? groups : null;
		if (threadDimensions) groups = groups.map((n, i) => Math.ceil(n / Math.max(1, d.threads[i])));
		const code = this.kyty.readShaderCode(d.csAddr);
		const cs = this.translate(code, ShaderStage.Compute, { userData: d.csUserData, shaderBase: d.csAddr,
			compute: { threads: [...d.threads], rsrc2: d.csRsrc2, waveSize: (d.initiator >>> 15) & 1 ? 32 : 64,
				...(dispatchThreads ? { dispatchThreads } : {}) } });
		const pipeline = this.pipelineFor(`compute|${cs.id}`, () => ({ compute: { module: cs.module, entryPoint: 'main' } }));
		this.prepareStorage([cs]);
		const entries = this.bindingEntries(cs);
		const pass = this.encoder.beginComputePass();
		pass.setPipeline(pipeline);
		if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		if (onGpu) pass.dispatchWorkgroupsIndirect(onGpu.buffer, onGpu.offset);
		else pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
		pass.end();
		this.finishStorage();
	}

	// --- Guest buffers ---
	// Shaders get copies of the guest memory their buffers cover, one per range and batch. What
	// they write stays on the GPU for the draws after them, whose own copies of the same memory are
	// brought up to date there, until the batch is done and land() puts it in guest memory.

	// A memory operation (WRITE_DATA, DMA_DATA, COPY_DATA): done at once, or, behind shaders whose
	// results are still on the GPU, once those are in guest memory. The program often waits for
	// the value one writes, as a sign that the work before it is done. Draws after it in the batch
	// do find what it writes (held), in guest memory and in their copies of it.
	memoryOperation({ op, dst, src, size, zero }) {
		const { kyty, stats } = this;
		stats.memoryOperations = (stats.memoryOperations || 0) + 1;
		if (!this.pendingWrites.length) {
			kyty.runGpuMemoryOp(op, null);
			this.memoryWrites.push({ start: dst, end: dst + size });
			return;
		}
		const onGpu = src && this.onlyOnGpu(src, size);
		if (dst % 4 || size % 4 || (onGpu && src % 4)) throw NEEDS_GUEST_MEMORY; // WebGPU copies whole words
		const write = { address: dst, start: dst, end: dst + size, op, zero, held: false, written: ++this.passes };
		if (onGpu) {
			const from = this.guestBuffer({ address: src, start: src, size });
			write.buffer = this.upload(new Uint8Array(size), RESULT_USAGE);
			this.encoder.copyBufferToBuffer(from, 0, write.buffer, 0, size);
		} else {
			write.held = kyty.holdGpuMemoryOp(op);
			if (!write.held) return; // memory that isn't there
			this.memoryWrites.push({ start: dst, end: dst + size, held: true });
		}
		this.addWrite(write);
	}

	// Puts a write at the end of the pending ones, wherever it was.
	addWrite(x) {
		const at = this.pendingWrites.lastIndexOf(x);
		if (at >= 0) this.pendingWrites.splice(at, 1);
		this.pendingWrites.push(x);
		if (x.held) return;
		this.gpuWrites.add(x);
		this.kyty.noteGpuOnly(x.start, x.end);
	}

	// The buffer with what a pending write wrote. A held operation's is made when a draw needs it.
	resultBuffer(x) {
		return x.buffer ??= this.upload(this.kyty.gpuMemoryOpData(x.op), RESULT_USAGE);
	}

	// Whether shaders before `pass` wrote some of these bytes of guest memory, and only the GPU has
	// their results yet.
	onlyOnGpu(address, size, pass = Infinity) {
		for (const x of this.gpuWrites)
			if (x.written < pass && x.start < address + size && address < x.end) return true;
		return false;
	}

	// Whether this batch has changed the guest memory of `e` (start, end) since `e` was made or last
	// asked about; held: counting what held operations changed.
	changedSince(e, held) {
		let changed = false;
		for (; e.seen < this.memoryWrites.length; e.seen++) {
			const w = this.memoryWrites[e.seen];
			if (w.start < e.end && e.start < w.end && (held || !w.held)) changed = true;
		}
		return changed;
	}

	// The GPU buffer for `b`, an entry of a shader's buffers: guest addresses start to address +
	// size, copied from address, start rounded down to WebGPU's 256-byte binding offsets.
	guestBuffer(b) {
		if (!b?.size) return (this.noBuffer ??= this.upload(new Uint8Array(4), 0, true));
		const key = `${b.address}:${b.size}`;
		const usage = RESULT_USAGE;
		// Whole words, which is what copies between buffers move. The bytes past the end are the
		// guest's too, so that such a copy changes nothing there.
		const contents = () => this.kyty.readShaderMemory(b.address, Math.ceil(b.size / 4) * 4);
		if (!this.encoder) return this.upload(contents(), usage, true); // draw(), outside a batch
		let g = this.guestBuffers.get(key);
		if (!g || this.changedSince(g, false)) {
			const bytes = contents();
			g = { address: b.address, start: b.start - (b.start % 4), end: b.address + b.size, base: b.written ? bytes : null,
				buffer: this.upload(bytes, usage), written: 0, synced: 0, bound: 0, seen: this.memoryWrites.length };
			this.guestBuffers.set(key, g);
		}
		this.syncBuffer(g);
		if (g.bound === this.passes && (b.written || g.written === this.passes)) {
			// WebGPU doesn't let a pass bind a buffer twice when it writes it: this use gets a copy, which
			// becomes the current one if only it writes.
			const buffer = this.upload(new Uint8Array(g.buffer.size), usage);
			this.encoder.copyBufferToBuffer(g.buffer, 0, buffer, 0, buffer.size);
			if (!b.written) return buffer;
			const alone = g.written !== this.passes;
			if (alone && this.gpuWrites.delete(g)) this.pendingWrites.splice(this.pendingWrites.indexOf(g), 1);
			g = { ...g, buffer };
			this.guestBuffers.set(alone ? key : `${key}/${this.guestBuffers.size}`, g);
		}
		g.bound = this.passes;
		if (b.written) {
			// Guest memory as the shaders found it, for land() to see what they changed. No guest code
			// ran since the copy was made.
			g.base ??= contents();
			g.written = this.passes;
			this.addWrite(g);
		}
		return g.buffer;
	}

	// Copies into g what earlier passes and memory operations wrote in its range since it was made
	// or last synced. (Two that one pass wrote keep their own results; land() merges those.)
	syncBuffer(g) {
		const writes = this.pendingWrites;
		// Just made, from guest memory, it has what held operations wrote.
		let fromMemory = !g.synced;
		let first = writes.length;
		if (!fromMemory || this.onlyOnGpu(g.address, g.end - g.address)) while (first > 0 && writes[first - 1].written >= g.synced) first--;
		for (let i = first; i < writes.length; i++) {
			const x = writes[i];
			if (x === g || x.written === g.written || x.start >= g.end || g.address >= x.end) continue;
			fromMemory &&= x.held;
			if (fromMemory) continue;
			const from = Math.max(x.start, g.address), to = Math.min(x.end, g.end), size = Math.ceil((to - from) / 4) * 4;
			if (x.zero) this.encoder.clearBuffer(g.buffer, from - g.address, size);
			else this.encoder.copyBufferToBuffer(this.resultBuffer(x), from - x.address, g.buffer, from - g.address, size);
			this.stats.bufferSyncs = (this.stats.bufferSyncs || 0) + 1;
		}
		g.synced = this.passes;
	}

	// Where the GPU has the `size` bytes of guest memory at `address`, if only it has some of them:
	// { buffer, offset, size } with size the bytes from offset to the buffer's end; else null.
	residentRange(address, size) {
		if (!this.onlyOnGpu(address, size)) return null;
		const last = this.pendingWrites.findLast((x) => x.start < address + size && address < x.end);
		if (last.start <= address && address + size <= last.end) return { buffer: this.resultBuffer(last), offset: address - last.address, size: last.end - address };
		// More than one write, or only part of it.
		const start = address - (address % 4);
		return { buffer: this.guestBuffer({ address: start, start, size: address + size - start }), offset: address - start, size };
	}

	// For work done from guest memory: stops the draw being encoded if passes before `pass` wrote
	// there, for runBatch to bring their results to guest memory and start the draw again.
	needGuestMemory(address, size, pass = this.passes) {
		if (this.onlyOnGpu(address, size, pass)) throw NEEDS_GUEST_MEMORY;
	}

	// Copies the bytes this batch's shaders changed in their buffers to guest memory, once the GPU is
	// done, carries out the memory operations among them, and drops the batch's buffers. Only those
	// bytes: a buffer can cover memory the program writes while the GPU runs, or that another
	// buffer's shader wrote.
	async land() {
		const writes = this.pendingWrites, buffers = this.transient;
		this.pendingWrites = [];
		this.gpuWrites = new Set();
		this.guestBuffers = new Map();
		this.transient = [];
		if (!writes.length) {
			for (const b of buffers) b.destroy();
			return;
		}
		const { kyty, stats } = this;
		kyty.releaseGpuMemoryOps();
		kyty.forgetGpuOnly();
		const encoder = this.device.createCommandEncoder();
		const staged = writes.map((g) => {
			if (g.held) return g;
			const staging = this.device.createBuffer({ size: g.buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			encoder.copyBufferToBuffer(g.buffer, 0, staging, 0, g.buffer.size);
			return { ...g, staging };
		});
		this.device.queue.submit([encoder.finish()]);
		for (const b of buffers) b.destroy();
		await Promise.all(staged.map((w) => w.staging?.mapAsync(GPUMapMode.READ)));
		staged.forEach((w, i) => {
			const live = this.kyty === kyty, size = w.end - w.address;
			const bytes = w.staging && new Uint8Array(w.staging.getMappedRange(), 0, size);
			if (live && w.op !== undefined) kyty.runGpuMemoryOp(w.op, bytes ?? null);
			else if (live) for (const [from, to] of changedSpans(bytes, w.base)) kyty.writeGuestChanges(w.address + from, bytes.subarray(from, to), w.base.subarray(from, to));
			// Where a later pass wrote through another buffer, it started from these results (syncBuffer).
			for (const later of live ? staged.slice(i + 1) : []) {
				const from = Math.max(w.start, later.address), to = Math.min(w.end, later.end);
				if (!later.base || later.written <= w.written || from >= to) continue;
				later.base.set(bytes ? bytes.subarray(from - w.address, to - w.address) : kyty.readShaderMemory(from, to - from), from - later.address);
			}
			this.memoryWrites.push({ start: w.start, end: w.end });
			if (!w.staging) return;
			w.staging.destroy();
			stats.writebacks = (stats.writebacks || 0) + 1;
			stats.bytesReadBack = (stats.bytesReadBack || 0) + size;
		});
	}

	// count little-endian dwords of guest memory.
	readWords(address, count) {
		const bytes = this.kyty.readShaderMemory(address, count * 4).slice();
		return new Uint32Array(bytes.buffer, 0, count);
	}

	// An indirect draw's records read from guest memory now, as the draws KytyPS5 makes of them
	// one by one (DrawIndirectMulti): each record's vertex offset, first instance, first index
	// and number go to the user-data registers the packet names, and the draw itself starts at
	// vertex 0 and instance 0 (the hardware passes those offsets only through the registers).
	// null when the records or their count are still on the GPU, where a shader of this batch
	// wrote them (see prepareIndirect).
	indirectRecords(d) {
		const indexed = d.indexAddr !== 0, words = indexed ? 5 : 4, stride = d.indirectStride;
		if (d.indirectCountAddr && this.onlyOnGpu(d.indirectCountAddr, 4)) return null;
		let count = d.indirectCount;
		if (d.indirectCountAddr) count = Math.min(count, this.readWords(d.indirectCountAddr, 1)[0]);
		if (count > 0 && this.onlyOnGpu(d.indirectArgs, (Math.min(count, MAX_INDIRECT_DRAWS) - 1) * stride + words * 4)) return null;
		if (count > MAX_INDIRECT_DRAWS) {
			this.drawErrors.set(`indirect draw of ${count} records: only the first ${MAX_INDIRECT_DRAWS} are drawn`, 1);
			count = MAX_INDIRECT_DRAWS;
		}
		const draws = [];
		for (let i = 0; i < count; i++) {
			const r = this.readWords(d.indirectArgs + i * stride, words);
			if (!r[0] || !r[1]) continue;
			const vsUserData = d.vsUserData.slice(), psUserData = d.psUserData.slice();
			for (const [reg, value] of indirectPatches(d.indirectRegs, indexed, (w) => (w < 0 ? i : r[w]))) {
				const at = userDataSlot(reg);
				if (at) (at.stage === 'vs' ? vsUserData : psUserData)[at.slot] = value;
			}
			const draw = { ...d, indirectArgs: 0, vsUserData, psUserData, vertexCount: r[0], instanceCount: r[1] };
			if (indexed) {
				// INDEX_BUFFER_SIZE bounds each record's count, as KytyPS5 clamps it.
				if (d.vertexCount) draw.vertexCount = Math.min(r[0], d.vertexCount);
				draw.indexAddr = d.indexAddr + r[2] * (d.indexType ? 4 : 2);
			}
			draws.push(draw);
		}
		return draws;
	}

	// The GPU side of an indirect draw whose records (or count) a shader of this batch wrote: a
	// small compute pass copies them into WebGPU's draw arguments with the vertex offset and
	// first instance zeroed, and writes those offsets and the draw number into each draw's copy
	// of shader_data where the shaders read the named user-data registers. Records past the
	// count draw nothing. Returns { count, issue(pass, layout, entries) } for the render pass.
	prepareIndirect(d, vs, ps, entries) {
		const indexed = d.indexAddr !== 0, words = indexed ? 5 : 4;
		let count = d.indirectCount, countSrc = null;
		if (d.indirectCountAddr) {
			countSrc = this.residentRange(d.indirectCountAddr, 4);
			if (!countSrc) count = Math.min(count, this.readWords(d.indirectCountAddr, 1)[0]);
		}
		if (count > MAX_INDIRECT_DRAWS) {
			this.drawErrors.set(`indirect draw of ${count} records: only the first ${MAX_INDIRECT_DRAWS} are drawn`, 1);
			count = MAX_INDIRECT_DRAWS;
		}
		if (count <= 0) return { count: 0 };
		const bytes = (count - 1) * d.indirectStride + words * 4;
		const src = this.residentRange(d.indirectArgs, bytes) ?? { buffer: this.upload(this.kyty.readShaderMemory(d.indirectArgs, bytes)), offset: 0 };
		// Each patched register the shaders read: its stage's shader_data dword and the record word.
		const stages = [];
		const patches = [];
		for (const [reg, word] of indirectPatches(d.indirectRegs, indexed, (w) => w)) {
			const at = userDataSlot(reg);
			const stage = at && (at.stage === 'vs' ? vs : ps);
			const dword = stage ? [...(stage.resources.userDataRegisters ?? [])].indexOf(at.slot) : -1;
			if (dword < 0) continue;
			let s = stages.find((x) => x.stage === stage);
			if (!s) {
				const entry = stage.bindings.find((b) => b.binding === stage.resources.shaderDataBinding);
				if (!entry) continue;
				s = { stage, slot: entry.slot, words: stage.resources.shaderData.length, base: 0 };
				stages.push(s);
			}
			patches.push({ word: word < 0 ? 0xffffffff : word, dword: s, at: dword });
		}
		let slotWords = 0;
		for (const s of stages) {
			s.base = slotWords;
			slotWords += Math.ceil(s.words * 4 / 256) * 64; // bind offsets are 256-byte aligned
		}
		const data = slotWords ? new Uint32Array(slotWords * count) : new Uint32Array(4);
		for (let i = 0; i < count && slotWords; i++)
			for (const s of stages) data.set(s.stage.resources.shaderData, i * slotWords + s.base);
		const dataBuffer = this.upload(new Uint8Array(data.buffer));
		const dst = this.device.createBuffer({ size: count * words * 4, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE });
		this.transient.push(dst);
		const params = new Uint32Array(40);
		params.set([count, d.indirectStride / 4, src.offset / 4, words, countSrc ? countSrc.offset / 4 : 0xffffffff,
			slotWords, patches.length, indexed ? 1 : 0]);
		patches.slice(0, 8).forEach((p, k) => params.set([p.word, p.dword.base + p.at], 8 + 4 * k));
		const uniform = this.device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		this.transient.push(uniform);
		this.device.queue.writeBuffer(uniform, 0, params);
		const pipeline = this.indirectPipeline ??= this.device.createComputePipeline({ layout: 'auto',
			compute: { module: this.device.createShaderModule({ code: INDIRECT_WGSL }), entryPoint: 'main' } });
		const pass = this.encoder.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
			{ binding: 0, resource: { buffer: uniform } },
			{ binding: 1, resource: { buffer: src.buffer } },
			{ binding: 2, resource: { buffer: countSrc ? countSrc.buffer : (this.zeroWords ??= this.upload(new Uint8Array(16), 0, true)) } },
			{ binding: 3, resource: { buffer: dst } },
			{ binding: 4, resource: { buffer: dataBuffer } }] }));
		pass.dispatchWorkgroups(Math.ceil(count / 64));
		pass.end();
		this.stats.indirectDrawsOnGpu = (this.stats.indirectDrawsOnGpu || 0) + 1;
		return {
			count,
			issue: (render, layout) => {
				for (let i = 0; i < count; i++) {
					if (stages.length) {
						const mine = entries.map((e) => {
							const s = stages.find((x) => x.slot === e.binding);
							return s ? { binding: e.binding, resource: { buffer: dataBuffer,
								offset: (i * slotWords + s.base) * 4, size: s.words * 4 } } : e;
						});
						render.setBindGroup(0, this.device.createBindGroup({ layout, entries: mine }));
					}
					if (indexed) render.drawIndexedIndirect(dst, i * 20);
					else render.drawIndirect(dst, i * 16);
				}
			},
		};
	}

	encodeDraw(d) {
		if (!d.vsAddr || !d.psAddr) throw new Error('draw without vertex or pixel shader');
		// A primitive (NGG) shader runs as compute work, then a draw of the primitives it made.
		const primitiveShader = isPrimitiveShaderDraw(d);
		if (d.indirectArgs) {
			const draws = this.indirectRecords(d);
			if (draws) {
				this.stats.indirectDraws = (this.stats.indirectDraws || 0) + 1;
				for (const draw of draws) this.encodeDraw(draw);
				return;
			}
			if (primitiveShader) throw NEEDS_GUEST_MEMORY;
		}
		// Rectangle lists run the vertex shader three times per vertex (rectVertexModule); triangle
		// fans, polygons, quads and line loops become lists of indices (expandPrimitives).
		const rect = !primitiveShader && isRectList(d.primType);
		let expanded = null;
		if (!primitiveShader && !rect && !TOPOLOGIES[d.primType]) {
			if (d.indirectArgs) throw NEEDS_GUEST_MEMORY;
			expanded = expandPrimitives(d.primType, d.indexAddr ? this.guestIndices(d) : Uint32Array.from({ length: d.vertexCount }, (_, i) => i));
			if (!expanded) throw new Error(`primitive type ${d.primType} not supported yet`);
			this.stats.expandedDraws = (this.stats.expandedDraws || 0) + 1;
		}
		if (rect && d.indirectArgs) throw NEEDS_GUEST_MEMORY;
		let topology = primitiveShader ? null : rect ? 'triangle-list' : expanded ? expanded.topology : TOPOLOGIES[d.primType];
		// Rectangles are drawn without culling, as KytyPS5 draws them.
		const cull = rect ? 0 : ((d.modeCntl & 1) ? 1 : 0) | ((d.modeCntl & 2) ? 2 : 0);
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
		const vs = primitiveShader
			? this.translate(vsCode, ShaderStage.Mesh, { userData: d.vsUserData, shaderBase: d.vsAddr, mesh: d.ngg })
			: this.translate(vsCode, ShaderStage.Vertex, { userData: d.vsUserData, shaderBase: d.vsAddr });
		if (primitiveShader) topology = ['point-list', 'line-list', 'triangle-list'][vs.mesh.outputPrimitiveSize - 1];
		const ps = this.translate(psCode, ShaderStage.Pixel, { userData: d.psUserData, shaderBase: d.psAddr,
			pixel: { inputNum: d.psInControl & 0x3f, settings: d.psInputCntl, inputAddr: d.psInputAddr,
				shaderMask: d.shaderMask >>> 0, colFormat: d.colFormat >>> 0, uintMask, sintMask } });
		ps.outputs ??= fragmentOutputLocations(ps.wgsl);
		// KytyPS5 skips rectangle lists whose vertex shader exports no parameters for a pixel shader
		// that reads some (RenderExecutor's DrawIndexAuto).
		if (rect && (ps.inputs ?? fragmentInputs(ps.wgsl)).length &&
			!(vs.vertexInterface ?? vertexInterface(vs.wgsl))?.outputs.some((o) => o.location >= 0)) {
			this.stats.rectListsSkipped = (this.stats.rectListsSkipped || 0) + 1;
			return;
		}
		// format: what the draw renders as (an sRGB view of a UNorm texture for sRGB targets).
		const colors = slots.filter((c) => ps.outputs.has(c.slot))
			.map((c) => ({ ...c, format: colorTargetFormat(c.info, this.device.features), target: this.colorTarget(c) }));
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

		// VGT_INDEX_TYPE 0: 16-bit, 1: 32-bit, 2: 8-bit (widened to 16 bits: WebGPU has no 8-bit indices).
		const indexFormat = expanded || (d.indexType & 3) === 1 ? 'uint32' : 'uint16';
		const strip = topology.endsWith('strip') && (d.indexAddr || expanded) && !primitiveShader ? { stripIndexFormat: indexFormat } : {};
		const primitive = { topology, ...strip, frontFace: (d.modeCntl & 4) ? 'cw' : 'ccw',
			cullMode: cull === 1 ? 'front' : cull === 2 ? 'back' : 'none' };
		const fragmentTargets = [];
		let usesBlendConstant = false;
		for (const c of colors) {
			const blend = /int$|32float/.test(c.format) ? null : blendState(c.blend);
			if (blend && usesConstant(c.blend)) usesBlendConstant = true;
			fragmentTargets[c.slot] = { format: c.format, writeMask: c.mask, ...(blend ? { blend } : {}) };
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
		// PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST: which vertex flat inputs take (WebGPU's is the first).
		const provokingLast = primitiveShader && !!d.ngg.provokingLast;
		const pipeKey = [vs.id, ps.id, primitiveShader ? `mesh${provokingLast ? 1 : 0}` : rect ? `rect${d.indexAddr ? 1 : 0}` : '',
			topology, strip.stripIndexFormat || '',
			primitive.frontFace, primitive.cullMode, JSON.stringify(fragmentTargets), JSON.stringify(depthStencil)].join('|');
		const pipeline = this.pipelineFor(pipeKey, () => {
			const module = primitiveShader ? this.meshVertexModule(vs, ps, provokingLast)
				: rect ? this.rectVertexModule(vs, ps, !!d.indexAddr) : this.linkedVertexModule(vs, ps);
			return {
				vertex: { module, entryPoint: 'main' },
				fragment: { module: ps.module, entryPoint: 'main', targets: fragmentTargets },
				primitive,
				...(depthStencil ? { depthStencil } : {}),
			};
		});
		this.prepareStorage([vs, ps]);
		const work = primitiveShader ? this.meshWork(d, vs) : null;
		const entries = primitiveShader ? this.bindingEntries(ps) : [...this.bindingEntries(vs), ...this.bindingEntries(ps)];
		if (rect && d.indexAddr)
			entries.push({ binding: RECT_INDICES_SLOT, resource: { buffer: this.upload(new Uint8Array(Uint32Array.from(this.guestIndices(d)).buffer)) } });
		const indirect = d.indirectArgs && !primitiveShader ? this.prepareIndirect(d, vs, ps, entries) : null;
		if ((indirect && !indirect.count) || (primitiveShader && !work)) {
			this.finishStorage();
			this.currentTargets = null;
			this.currentDepth = null;
			return;
		}
		// A render pass for the draw; a primitive shader draw too big for one dispatch has one per
		// dispatch (`first` clears what the draw clears).
		const begin = (first) => {
			const colorAttachments = [];
			for (const c of colors) {
				const view = c.target.texture.createView({ dimension: '2d', format: c.format, baseMipLevel: 0, mipLevelCount: 1,
					baseArrayLayer: 0, arrayLayerCount: 1 });
				colorAttachments[c.slot] = { view, loadOp: c.target.fresh ? 'clear' : 'load', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' };
				c.target.fresh = false;
			}
			for (let i = 0; i < colorAttachments.length; i++) colorAttachments[i] ??= null;
			let depthStencilAttachment;
			if (depth) {
				depthStencilAttachment = { view: depth.texture.createView() };
				if (depth.hasDepth) Object.assign(depthStencilAttachment, {
					depthLoadOp: (first && (d.renderControl & 1)) || depth.fresh ? 'clear' : 'load',
					depthClearValue: Math.min(1, Math.max(0, d.depthClear)), depthStoreOp: 'store' });
				if (depth.hasStencil) Object.assign(depthStencilAttachment, {
					stencilLoadOp: (first && (d.renderControl & 2)) || depth.fresh ? 'clear' : 'load',
					stencilClearValue: d.stencilClear & 0xff, stencilStoreOp: 'store' });
				depth.fresh = false;
			}
			const pass = this.encoder.beginRenderPass({ colorAttachments, ...(depth ? { depthStencilAttachment } : {}) });
			if (usesBlendConstant) pass.setBlendConstant([...d.blendConst]);
			if (stencil) pass.setStencilReference(stencil.reference);
			pass.setPipeline(pipeline);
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
			return pass;
		};
		if (work) {
			// Each dispatch's primitives: slot p of record r is vertices p * size .. p * size + size - 1.
			const layout = pipeline.getBindGroupLayout(0);
			const m = vs.mesh;
			work.chunks.forEach((chunk, i) => {
				this.encodeMeshDispatch(work, chunk);
				const pass = begin(i === 0);
				pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [
					{ binding: 0, resource: { buffer: work.records } },
					{ binding: 1, resource: { buffer: work.params, offset: chunk.offset, size: m.drawDwords * 4 } },
					...entries] }));
				pass.draw(chunk.groups * m.maxPrimitives * m.outputPrimitiveSize, chunk.instances);
				pass.end();
			});
			this.stats.primitiveShaderDraws = (this.stats.primitiveShaderDraws || 0) + 1;
		} else {
			const indices = rect ? null : expanded ? this.indexBuffer(expanded.indices) : d.indexAddr ? this.drawIndices(d, !!strip.stripIndexFormat) : null;
			const pass = begin(true);
			if (entries.length) pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
			if (indices) pass.setIndexBuffer(indices.buffer, indexFormat, indices.offset, indices.size);
			if (rect) {
				// Six vertices (two triangles) per rectangle of three.
				pass.draw(Math.floor(d.vertexCount / 3) * 6, d.instanceCount);
				this.stats.rectListDraws = (this.stats.rectListDraws || 0) + 1;
			} else if (indirect) {
				indirect.issue(pass, pipeline.getBindGroupLayout(0));
			} else if (indices) {
				pass.drawIndexed(expanded ? expanded.indices.length : d.vertexCount, d.instanceCount);
			} else {
				pass.draw(d.vertexCount, d.instanceCount);
			}
			pass.end();
		}
		this.finishStorage();
		this.currentTargets = null;
		this.currentDepth = null;
		if (colors.length) this.lastTarget = (colors.find((c) => c.slot === 0) ?? colors[0]).target;
	}

	// --- Primitive (NGG) shaders ---
	// KytyPS5 runs a PS5 primitive shader as a Vulkan mesh shader (PrepareProgram), which WebGPU
	// lacks. Its emitter's mesh_as_compute profile makes it a compute shader instead, launched as
	// KytyPS5 launches the mesh shader (a workgroup per group of input primitives and instance),
	// that stores each workgroup's vertices and primitives in a records buffer; a generated vertex
	// shader then draws them from there (meshVertexShader).

	// The compute half of a primitive shader draw, in dispatches whose records fit
	// meshRecordsBudget (each followed by its own render pass): { chunks: [{ x, y, groups,
	// instances, offset }], records, params, pipeline, entries, drawSlot }, or null when the draw
	// makes no primitives.
	meshWork(d, vs) {
		const m = vs.mesh, limits = this.device.limits;
		const count = d.vertexCount, instances = d.instanceCount;
		const primitives = count < m.inputPrimitiveSize ? 0 : Math.floor((count - m.inputPrimitiveSize) / m.inputPrimitiveStep) + 1;
		if (!primitives || !instances) return null;
		if (m.ldsBytes > limits.maxComputeWorkgroupStorageSize)
			throw new Error(`a primitive shader uses ${m.ldsBytes} bytes of LDS, more than this GPU's ${limits.maxComputeWorkgroupStorageSize}`);
		const groups = Math.ceil(primitives / m.primitivesPerGroup), recordBytes = m.recordDwords * 4;
		const budget = Math.min(this.meshRecordsBudget, limits.maxStorageBufferBindingSize, limits.maxBufferSize);
		const gx = Math.min(groups, limits.maxComputeWorkgroupsPerDimension, Math.floor(budget / recordBytes));
		if (gx < 1) throw new Error(`a primitive shader's workgroup outputs ${recordBytes} bytes, more than a buffer here holds`);
		const gy = Math.min(instances, limits.maxComputeWorkgroupsPerDimension, Math.floor(budget / (recordBytes * gx)));
		const chunks = [];
		for (let y = 0; y < instances; y += gy) {
			for (let x = 0; x < groups; x += gx) chunks.push({ x, y, groups: Math.min(gx, groups - x), instances: Math.min(gy, instances - y) });
		}
		// The guest's indices (VGT_INDEX_TYPE: 16-bit, 32-bit, 8-bit), which the program reads in
		// whole dwords: from where a shader of this batch wrote them, or uploaded from guest memory.
		const elementSize = d.indexAddr ? [2, 4, 1][d.indexType] ?? 2 : 0;
		let indices = { buffer: this.zeroWords ??= this.upload(new Uint8Array(16), 0, true) }, indexOffset = 0;
		if (elementSize) {
			const bytes = count * elementSize, align = limits.minStorageBufferOffsetAlignment;
			const onGpu = this.residentRange(d.indexAddr, bytes);
			if (onGpu && onGpu.size >= bytes) {
				const start = onGpu.offset - (onGpu.offset % align);
				indices = { buffer: onGpu.buffer, offset: start };
				indexOffset = onGpu.offset - start;
			} else {
				this.needGuestMemory(d.indexAddr, bytes);
				const start = d.indexAddr - (d.indexAddr % 4);
				indices = { buffer: this.upload(this.kyty.readShaderMemory(start, Math.ceil((d.indexAddr + bytes - start) / 4) * 4)) };
				indexOffset = d.indexAddr - start;
			}
		}
		// Each dispatch's draw words (MeshDrawParameter 0-4, its workgroups in x, its first workgroup).
		const stride = Math.max(m.drawDwords * 4, limits.minStorageBufferOffsetAlignment);
		const words = new Uint32Array(chunks.length * stride / 4);
		chunks.forEach((c, i) => {
			c.offset = i * stride;
			words.set([count, 0, elementSize, indexOffset, 0], c.offset / 4);
			words[c.offset / 4 + m.groupsDword] = c.groups;
			words[c.offset / 4 + m.firstGroupDword] = c.x;
			words[c.offset / 4 + m.firstGroupDword + 1] = c.y;
		});
		const params = this.upload(new Uint8Array(words.buffer));
		const needed = Math.max(...chunks.map((c) => c.groups * c.instances)) * recordBytes;
		if (!this.meshRecords || this.meshRecords.size < needed) {
			if (this.meshRecords) this.retire(this.meshRecords);
			const size = Math.min(budget, Math.max(needed, 2 * (this.meshRecords?.size ?? 0), 1 << 20));
			this.meshRecords = this.device.createBuffer({ size: Math.ceil(size / 4) * 4, usage: GPUBufferUsage.STORAGE });
		}
		const pipeline = this.pipelineFor(`mesh|${vs.id}`, () => ({ compute: { module: vs.module, entryPoint: 'main' } }));
		const extra = new Map([[m.drawBinding, { buffer: params, offset: 0, size: m.drawDwords * 4 }],
			[m.recordsBinding, { buffer: this.meshRecords }], [m.indicesBinding, indices]]);
		const entries = this.bindingEntries(vs, extra);
		const drawSlot = vs.bindings.find((b) => b.binding === m.drawBinding)?.slot;
		return { chunks, records: this.meshRecords, params, pipeline, entries, drawSlot };
	}

	// One dispatch of a primitive shader draw's compute work.
	encodeMeshDispatch(work, chunk) {
		const entries = work.entries.map((e) => (e.binding === work.drawSlot
			? { binding: e.binding, resource: { ...e.resource, offset: chunk.offset } } : e));
		const pass = this.encoder.beginComputePass();
		pass.setPipeline(work.pipeline);
		pass.setBindGroup(0, this.device.createBindGroup({ layout: work.pipeline.getBindGroupLayout(0), entries }));
		pass.dispatchWorkgroups(chunk.groups, chunk.instances, 1);
		pass.end();
		this.stats.meshDispatches = (this.stats.meshDispatches || 0) + 1;
	}

	// The vertex shader that draws a primitive shader's records for a pixel shader.
	meshVertexModule(vs, ps, provokingLast) {
		const inputs = ps.inputs ?? fragmentInputs(ps.wgsl);
		const key = `mesh|${vs.id}|${interfaceKey(inputs)}|${provokingLast ? 1 : 0}`;
		let module = this.vertexModules.get(key);
		if (!module) {
			const code = meshVertexShader(vs.mesh, inputs, { provokingLast, clipDistances: this.clipDistances });
			module = this.shaderModule(code);
			this.vertexModules.set(key, module);
		}
		return module;
	}

	// A draw's indices from guest memory (VGT_INDEX_TYPE 0: 16-bit, 1: 32-bit, 2: 8-bit).
	guestIndices(d) {
		const size = [2, 4, 1, 2][d.indexType & 3], bytes = d.vertexCount * size;
		if (bytes) this.needGuestMemory(d.indexAddr, bytes, Infinity);
		const data = this.kyty.readShaderMemory(d.indexAddr, bytes).slice();
		return size === 4 ? new Uint32Array(data.buffer, 0, d.vertexCount) : size === 2 ? new Uint16Array(data.buffer, 0, d.vertexCount) : data;
	}

	// An indexed draw's index buffer: where a shader of this batch wrote it, else a copy of guest
	// memory. restart: 0xffff ends a strip.
	drawIndices(d, restart) {
		const type = d.indexType & 3;
		// WebGPU has no 8-bit indices: as 16-bit ones, 0xff ending a strip as 0xffff does.
		if (type === 2) return this.indexBuffer(Uint16Array.from(this.guestIndices(d), (v) => (restart && v === 0xff ? 0xffff : v)));
		const size = d.vertexCount * (type === 1 ? 4 : 2);
		const onGpu = size && this.residentRange(d.indexAddr, size);
		if (onGpu && onGpu.size >= size) return { buffer: onGpu.buffer, offset: onGpu.offset, size };
		if (size) this.needGuestMemory(d.indexAddr, size, Infinity);
		return this.indexBuffer(this.kyty.readShaderMemory(d.indexAddr, size));
	}

	indexBuffer(data) {
		const buffer = this.device.createBuffer({ size: Math.max(4, Math.ceil(data.byteLength / 4) * 4), usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
		new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
		buffer.unmap();
		this.transient.push(buffer);
		return { buffer, offset: 0, size: buffer.size };
	}

	// The vertex shader that draws `vs` as a rectangle list for `ps` (rectListVertexShader).
	rectVertexModule(vs, ps, indexed) {
		const inputs = ps.inputs ?? fragmentInputs(ps.wgsl);
		const iface = vs.vertexInterface ?? vertexInterface(vs.wgsl);
		if (!iface) throw new Error('a rectangle list vertex shader whose outputs the page can\'t read');
		const key = `rect|${vs.id}|${interfaceKey(inputs)}|${indexed ? 1 : 0}`;
		let module = this.vertexModules.get(key);
		if (!module) {
			module = this.shaderModule(rectListVertexShader(vs.wgsl, iface, inputs, { indexed }));
			this.vertexModules.set(key, module);
		}
		return module;
	}

	// A vertex shader as WebGPU links it to a pixel shader: each of the pixel shader's inputs needs
	// a vertex output of the same location, type and interpolation, which Vulkan doesn't ask (and
	// KytyPS5 decorates only pixel shader inputs, flat ones among them). The vertex shader's own
	// module when they already match.
	linkedVertexModule(vs, ps) {
		const inputs = ps.inputs ?? fragmentInputs(ps.wgsl);
		const iface = vs.vertexInterface ?? vertexInterface(vs.wgsl);
		if (!iface || !needsLinking(iface, inputs)) return vs.module;
		const key = `link|${vs.id}|${interfaceKey(inputs)}`;
		let module = this.vertexModules.get(key);
		if (!module) {
			module = this.shaderModule(linkVertexShader(vs.wgsl, iface, inputs));
			this.vertexModules.set(key, module);
			this.stats.linkedVertexShaders = (this.stats.linkedVertexShaders || 0) + 1;
		}
		return module;
	}

	// Shows a render target on a WebGPU canvas context.
	present(context, target = this.lastTarget) {
		// Integer targets can't be shown as colour; sRGB ones show their bytes as the screen takes them.
		if (!target || /int$/.test(target.format) || target.dimension !== '2d') return false;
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
		const view = target.texture.createView({ dimension: '2d', format: target.format, baseMipLevel: 0, mipLevelCount: 1,
			baseArrayLayer: 0, arrayLayerCount: 1 });
		pass.setBindGroup(0, this.device.createBindGroup({ layout: this.blit.pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: view }] }));
		pass.draw(3);
		pass.end();
		this.device.queue.submit([encoder.finish()]);
		return true;
	}

	// Reads level 0, layer 0 of a render target or storage image back as its texels' bytes,
	// RGBA for 4-byte colour formats (for tests).
	async readTarget(target = this.lastTarget) {
		const { width, height } = target;
		const texel = texelBytes(target.format);
		if (!texel) throw new Error(`readTarget can't read ${target.format}`);
		const bytesPerRow = Math.ceil(width * texel / 256) * 256;
		const buffer = this.device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const encoder = this.device.createCommandEncoder();
		encoder.copyTextureToBuffer({ texture: target.texture }, { buffer, bytesPerRow }, [width, height]);
		this.device.queue.submit([encoder.finish()]);
		await buffer.mapAsync(GPUMapMode.READ);
		const src = new Uint8Array(buffer.getMappedRange());
		const out = new Uint8Array(width * height * texel);
		for (let y = 0; y < height; y++) out.set(src.subarray(y * bytesPerRow, y * bytesPerRow + width * texel), y * width * texel);
		buffer.unmap();
		return { width, height, format: target.format, data: out };
	}

	// A PS5 texture (T#) read from guest memory and detiled by kyty_web.wasm, with every level and
	// layer it views, as a view of the dimension the shader declares. `slot` is what the WGSL
	// binding expects (bindingKinds): a depth texture, or float, uint or sint texels, and whether
	// a sampler reads it (filtering) or only loads do.
	textureView(image, slot = {}) {
		const dim = image?.dimension;
		const viewDimension = viewDimensionOf(dim);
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
		// A texture at a colour target's or storage image's address is its WebGPU texture
		// (post-processing reads what earlier draws and compute shaders wrote), as long as this
		// draw isn't rendering into it.
		const rendered = this.targets.get(address);
		if (rendered && !this.currentTargets?.has(rendered)) {
			const format = image.format || rendered.format;
			if (format !== rendered.format && !rendered.viewFormats.includes(format))
				return this.missingTexture(`a ${rendered.format} texture the GPU wrote read as ${format}`, viewDimension, kind);
			const range = this.surfaceRange(rendered, image, viewDimension);
			if (!range) return this.missingTexture('a texture the GPU wrote read at levels or layers it lacks', viewDimension, kind);
			// A shader that reads what the same pass writes (KytyPS5 reads an image a shader also
			// writes through a sampled binding) reads a copy taken before the pass, as WebGPU
			// doesn't let a pass sample what it writes.
			const writes = this.writing?.get(rendered) ?? [];
			const texture = writes.some((w) => overlaps(w, range, viewDimension)) ? this.snapshotOf(rendered) : rendered.texture;
			return texture.createView({ dimension: viewDimension, format, ...range });
		}
		// Other textures are cached by T# and re-read only when their guest bytes change, checked
		// at most once per batch of draws.
		const key = `${Array.prototype.join.call(w, ',')}/${dim ?? 0}`;
		const cached = this.textures.get(key);
		if (cached) this.needGuestMemory(cached.address, cached.size);
		if (cached && ((cached.batch === this.batch && !this.changedSince(cached, true)) || this.kyty.hashGuestMemory(cached.address, cached.size) === cached.hash)) {
			cached.batch = this.batch;
			cached.seen = this.memoryWrites.length;
			return cached.view;
		}
		const t = this.kyty.readTexture(w, dim);
		if (!t.ok) return this.missingTexture(t.error, viewDimension, kind);
		this.needGuestMemory(t.sourceAddress, t.sourceSize);
		if (cached) this.retire(cached.texture);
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
		// DST_SEL that the texels don't already reflect goes to the view where WebGPU can swizzle.
		const swizzle = t.swizzle && t.swizzle !== 'rgba' ? t.swizzle : null;
		if (swizzle) {
			const counter = this.componentSwizzle ? 'swizzledViews' : 'swizzlesIgnored';
			this.stats[counter] = (this.stats[counter] || 0) + 1;
		}
		if (t.decoded) this.stats.decodedTextures = (this.stats.decodedTextures || 0) + 1;
		const view = texture.createView({ dimension: t.view, ...(swizzle && this.componentSwizzle ? { swizzle } : {}) });
		this.textures.set(key, { texture, view, address: t.sourceAddress, size: t.sourceSize, hash: t.sourceHash, batch: this.batch,
			start: t.sourceAddress, end: t.sourceAddress + t.sourceSize, seen: this.memoryWrites.length });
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
		if (this.textureErrors.size < 100 || this.textureErrors.has(error)) {
			this.textureErrors.set(error, (this.textureErrors.get(error) || 0) + 1);
		}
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

	// A storage buffer holding `bytes`. One made while a batch is encoded goes away with it, unless
	// it is to be kept.
	upload(bytes, extraUsage = 0, keep = false) {
		const size = Math.max(16, (bytes.byteLength + 3) & ~3);
		const buffer = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage, mappedAtCreation: true });
		new Uint8Array(buffer.getMappedRange()).set(bytes);
		buffer.unmap();
		if (this.encoder && !keep) this.transient.push(buffer);
		this.stats.bytesUploaded = (this.stats.bytesUploaded || 0) + size;
		return buffer;
	}

	pipeline(vsCode, psCode, format) {
		const vs = this.translate(vsCode, ShaderStage.Vertex);
		const ps = this.translate(psCode, ShaderStage.Pixel);
		return this.device.createRenderPipeline({
			layout: 'auto',
			vertex: { module: this.linkedVertexModule(vs, ps), entryPoint: 'main' },
			fragment: { module: ps.module, entryPoint: 'main', targets: [{ format }] },
			primitive: { topology: 'triangle-list' },
		});
	}
}

// The [from, to) parts of `bytes` that hold what differs from `base`, in steps of 64 KB.
export function changedSpans(bytes, base) {
	const STEP = 65536, size = bytes.length;
	const a = new Uint32Array(bytes.buffer, bytes.byteOffset, size >>> 2), b = new Uint32Array(base.buffer, base.byteOffset, size >>> 2);
	const spans = [];
	for (let from = 0; from < size; from += STEP) {
		const to = Math.min(from + STEP, size);
		let i = from >>> 2, end = to >>> 2;
		while (i < end && a[i] === b[i]) i++;
		let changed = i < end;
		for (let k = to & ~3; !changed && k < to; k++) changed = bytes[k] !== base[k];
		if (!changed) continue;
		if (spans.length && spans[spans.length - 1][1] === from) spans[spans.length - 1][1] = to;
		else spans.push([from, to]);
	}
	return spans;
}

// What buffers with this batch's results are used for besides shaders' storage: copies, indirect
// draw and dispatch arguments, and indices.
const RESULT_USAGE = 0x4 | 0x10 | 0x100; // GPUBufferUsage: COPY_SRC | INDEX | INDIRECT

const COMPARE = ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];

const MESH_RECORDS_BYTES = 32 << 20;

// Thrown while a draw is encoded that needs, in guest memory, what earlier draws of its batch wrote.
const NEEDS_GUEST_MEMORY = new Error('needs what earlier shaders wrote in guest memory');

// How often a batch may wait for the GPU because a draw's descriptors are in memory that its
// shaders can write. Most write something else there, and each wait takes milliseconds.
const MAX_DESCRIPTOR_LANDINGS = 8;

// How many batches encode each draw in its own command buffer after the browser refused one.
const ISOLATED_BATCHES = 300;

// The useful part of a WebGPU validation message, in one line. A WGSL error keeps the line of
// code it is about.
function browserReason(message) {
	const lines = String(message).split('\n').map((l) => l.trim()).filter(Boolean);
	const wgsl = /^Error while parsing WGSL: *:\d+:\d+ (.*)$/.exec(lines[0] ?? '');
	const text = wgsl ? `${wgsl[1]}${lines[1] ? ` in "${lines[1].slice(0, 160)}"` : ''}` : lines.slice(0, 2).join(' ');
	return text.slice(0, 400);
}

// Whether KytyPS5 runs a draw's vertex program as a mesh shader (PrepareProgram): when
// VGT_SHADER_STAGES_EN merges stages (bit 5), or when the program is a GS program (as
// sceAgcCreateShader saw it; 0xff: not seen) that uses LDS (SPI_SHADER_PGM_RSRC2_GS.LDS_SIZE).
export function isPrimitiveShaderDraw(d) {
	const n = d.ngg;
	if (!n) return false;
	return (n.stages & 0x20) !== 0 || (((n.rsrc2 >>> 19) & 0xff) !== 0 && (n.type === 2 || n.type === 0xff));
}

// --- Stage interfaces in WGSL (naga's output) ---

// A list's items at its top-level commas.
function splitTopLevel(text) {
	const parts = [];
	let depth = 0, start = 0;
	for (let i = 0; i < text.length; i++) {
		const c = text[i];
		if (c === '(' || c === '<' || c === '[') depth++;
		else if (c === ')' || c === '>' || c === ']') depth--;
		else if (c === ',' && depth === 0) { parts.push(text.slice(start, i)); start = i + 1; }
	}
	parts.push(text.slice(start));
	return parts.map((p) => p.trim()).filter(Boolean);
}

// The text inside the parenthesis at `open` and the index after its match.
function enclosed(text, open) {
	let depth = 0;
	for (let i = open; i < text.length; i++) {
		if (text[i] === '(') depth++;
		else if (text[i] === ')' && --depth === 0) return { inner: text.slice(open + 1, i), end: i + 1 };
	}
	return { inner: text.slice(open + 1), end: text.length };
}

// Leading attributes ("@location(0) @interpolate(flat) ...") and the text after them.
function attributes(text) {
	const attrs = [];
	let rest = text.trim();
	for (let m; (m = /^@\w+\s*/.exec(rest));) {
		let end = m[0].length;
		if (rest[end] === '(') end = enclosed(rest, end).end;
		attrs.push(rest.slice(0, end).replace(/\s+/g, ''));
		rest = rest.slice(end).trim();
	}
	return { attrs, rest };
}

// "@location(0) @interpolate(flat) name: type" -> { attrs, name, type, location (-1: none), interpolate, builtin }
function declaration(text) {
	const { attrs, rest } = attributes(text);
	const colon = rest.indexOf(':');
	const location = attrs.find((a) => a.startsWith('@location('));
	return { attrs, name: rest.slice(0, colon).trim(), type: rest.slice(colon + 1).trim().replace(/\s+/g, ''),
		location: location ? Number(/\d+/.exec(location)[0]) : -1,
		interpolate: attrs.find((a) => a.startsWith('@interpolate(')) ?? '',
		builtin: attrs.find((a) => a.startsWith('@builtin(')) ?? '' };
}

function structMembers(wgsl, name) {
	const m = new RegExp(`struct\\s+${name}\\s*\\{([^}]*)\\}`).exec(wgsl);
	return m ? splitTopLevel(m[1]).map(declaration) : null;
}

// A pixel shader's inputs from the vertex stage: [{ location, interpolate, type, ... }] by location.
export function fragmentInputs(wgsl) {
	const at = /@fragment\s+fn\s+main\s*\(/.exec(wgsl);
	if (!at) return [];
	const inputs = [];
	for (const p of splitTopLevel(enclosed(wgsl, at.index + at[0].length - 1).inner).map(declaration)) {
		if (p.location >= 0) inputs.push(p);
		else if (!p.builtin) inputs.push(...(structMembers(wgsl, p.type) ?? []).filter((x) => x.location >= 0));
	}
	return inputs.sort((a, b) => a.location - b.location);
}

// A vertex shader's entry point: { start, bodyStart (its header's span), params, returnType,
// struct (whether it returns a struct), outputs (that struct's members, or the one returned
// value as a member without a name) }, or null.
export function vertexInterface(wgsl) {
	const at = /@vertex\s+fn\s+main\s*\(/.exec(wgsl);
	if (!at) return null;
	const p = enclosed(wgsl, at.index + at[0].length - 1);
	const arrow = /^\s*->\s*([^{]*)\{/.exec(wgsl.slice(p.end));
	if (!arrow) return null;
	const { attrs, rest } = attributes(arrow[1]);
	const returnType = rest.trim();
	const members = attrs.length ? null : structMembers(wgsl, returnType);
	if (!attrs.length && !members) return null;
	return { start: at.index, bodyStart: p.end + arrow[0].length - 1, params: splitTopLevel(p.inner).map(declaration),
		returnType, struct: !!members, outputs: members ?? [{ ...declaration(`${attrs.join(' ')} value: ${returnType}`), name: '' }] };
}

const interpolation = (attr) => attr.replace(/\s+/g, '').replace('@interpolate(perspective,center)', '').replace('@interpolate(perspective)', '');
export function interfaceKey(inputs) {
	return inputs.map((i) => `${i.location}${interpolation(i.interpolate)}:${i.type}`).join(';');
}

// Whether a vertex shader's outputs miss or differ from some of a pixel shader's inputs.
export function needsLinking(iface, inputs) {
	return inputs.some((input) => {
		const out = iface.outputs.find((o) => o.location === input.location);
		return !out || out.type !== input.type || interpolation(out.interpolate) !== interpolation(input.interpolate);
	});
}

// WGSL for `expr` of type `from` as type `to` (scalars and vectors of f32, u32 and i32): the
// same bits, components past `from`'s zero.
export function convertValue(expr, from, to) {
	if (from === to) return expr;
	const shape = (type) => {
		const m = /^(?:vec([234])<(f32|u32|i32)>|(f32|u32|i32))$/.exec(type);
		return m && { n: m[1] ? Number(m[1]) : 1, scalar: m[2] ?? m[3] };
	};
	const a = shape(from), b = shape(to);
	if (!a || !b) return `${to}()`;
	if (a.n === b.n) return `bitcast<${to}>(${expr})`;
	const parts = [];
	for (let i = 0; i < b.n; i++) {
		const c = a.n === 1 ? expr : `${expr}.${'xyzw'[i]}`;
		parts.push(i >= a.n ? `${b.scalar}()` : a.scalar === b.scalar ? c : `bitcast<${b.scalar}>(${c})`);
	}
	return b.n === 1 ? parts[0] : `vec${b.n}<${b.scalar}>(${parts.join(', ')})`;
}

// A vertex shader whose outputs match `inputs` (see linkedVertexModule): its entry point becomes
// an ordinary function, called by a new one that returns its builtins and, for each input, the
// output of that location (as the input's type) or zero.
export function linkVertexShader(wgsl, iface, inputs) {
	const fields = [], values = [];
	const value = (o) => (iface.struct ? `o.${o.name}` : 'o');
	iface.outputs.forEach((o, i) => {
		if (!o.builtin) return;
		fields.push(`${o.attrs.join(' ')} b${i}: ${o.type}`);
		values.push(value(o));
	});
	for (const input of inputs) {
		const from = iface.outputs.find((o) => o.location === input.location);
		fields.push(`@location(${input.location}) ${input.interpolate} l${input.location}: ${input.type}`);
		values.push(from ? convertValue(value(from), from.type, input.type) : `${input.type}()`);
	}
	const inner = `fn kyty_vertex_main(${iface.params.map((p) => `${p.name}: ${p.type}`).join(', ')}) -> ${iface.returnType} `;
	return `${wgsl.slice(0, iface.start)}${inner}${wgsl.slice(iface.bodyStart)}
struct KytyLinkedOutput {
${fields.map((f) => `\t${f},`).join('\n')}
}

@vertex
fn main(${iface.params.map((p) => [...p.attrs, `${p.name}: ${p.type}`].join(' ')).join(', ')}) -> KytyLinkedOutput {
	let o = kyty_vertex_main(${iface.params.map((p) => p.name).join(', ')});
	return KytyLinkedOutput(${values.join(', ')});
}
`;
}

// VGT_PRIMITIVE_TYPE values WebGPU draws as they are.
const TOPOLOGIES = { 1: 'point-list', 2: 'line-list', 3: 'line-strip', 4: 'triangle-list', 6: 'triangle-strip' };

// Rectangle lists: RECTLIST (7) and its older number (17).
export const isRectList = (primType) => primType === 7 || primType === 17;

// Primitive types WebGPU lacks as lists of indices, from the draw's indices (or 0 .. n - 1):
// triangle fans and polygons as Vulkan draws fans (triangle i is vertices i + 1, i + 2 and 0, so
// the provoking vertex comes first and the winding stays), quads as a fan of four each (as
// KytyPS5 draws them), line loops as a strip back to the first vertex. Null for other types.
export function expandPrimitives(primType, indices) {
	const n = indices.length, out = [];
	if (primType === 5 || primType === 21) {
		for (let i = 1; i + 1 < n; i++) out.push(indices[i], indices[i + 1], indices[0]);
	} else if (primType === 19) {
		for (let q = 0; q + 3 < n; q += 4) out.push(indices[q + 1], indices[q + 2], indices[q], indices[q + 2], indices[q + 3], indices[q]);
	} else if (primType === 18) {
		if (n >= 2) out.push(...indices, indices[0]);
		return { topology: 'line-strip', indices: Uint32Array.from(out) };
	} else {
		return null;
	}
	return { topology: 'triangle-list', indices: Uint32Array.from(out) };
}

// The binding of a rectangle list's indices: between the vertex shader's bindings (from 0) and
// the pixel shader's (from 500).
export const RECT_INDICES_SLOT = 499;

// A vertex shader that draws a rectangle list as two triangles per rectangle. KytyPS5 expands
// rectangles with generated tessellation stages (rectListShader.cpp), which WebGPU lacks: here
// each of a rectangle's six vertices runs the game's vertex shader for the rectangle's three
// vertices and takes one corner of the quad they span. As in KytyPS5, the first corner is the
// vertex whose neighbours share its x and its y (the right angle), the next two follow it, and
// the fourth is those two minus it, for the position and every smooth input; flat inputs take
// the first vertex's value. Vertices 6r .. 6r + 5 draw rectangle r; with `indexed`, rectangle
// vertex v's index is kyty_rect_indices[v].
export function rectListVertexShader(wgsl, iface, inputs, { indexed = false } = {}) {
	const builtin = (o, name) => o.builtin === `@builtin(${name})`;
	const position = iface.outputs.find((o) => builtin(o, 'position'));
	if (!position) throw new Error('a rectangle list vertex shader without a position');
	const clip = iface.outputs.find((o) => builtin(o, 'clip_distances'));
	const value = (k, o) => (iface.struct ? `k_o${k}.${o.name}` : `k_o${k}`);
	const args = (k) => iface.params.map((p) => {
		if (builtin(p, 'vertex_index')) return `k_i${k}`;
		if (builtin(p, 'instance_index')) return 'k_instance';
		throw new Error(`a rectangle list vertex shader with input ${p.attrs.join(' ')} not supported yet`);
	}).join(', ');
	// A value at this vertex's corner, from the three vertices' values (of a float type).
	const corner = (e) => `select(select(select(${e[2]}, ${e[1]}, k_source == 1u), ${e[0]}, k_source == 0u), ` +
		`k_w.x * ${e[0]} + k_w.y * ${e[1]} + k_w.z * ${e[2]}, k_fourth)`;
	const three = (f) => [0, 1, 2].map(f);
	const fields = ['@builtin(position) position: vec4<f32>'];
	const body = [`k_out.position = ${corner(three((k) => `k_p${k}`))};`];
	if (clip) {
		fields.push(`@builtin(clip_distances) clip: ${clip.type}`);
		const n = Number(/,(\d+)u?>$/.exec(clip.type)?.[1] ?? 0);
		for (let c = 0; c < n; c++) body.push(`k_out.clip[${c}] = ${corner(three((k) => `${value(k, clip)}[${c}]`))};`);
	}
	for (const input of inputs) {
		fields.push(`@location(${input.location}) ${input.interpolate} l${input.location}: ${input.type}`);
		const from = iface.outputs.find((o) => o.location === input.location);
		if (!from) continue; // zero
		const at = (k) => convertValue(value(k, from), from.type, input.type);
		body.push(`k_out.l${input.location} = ${input.interpolate.includes('flat') ? at(0) : corner(three(at))};`);
	}
	const index = (k) => (indexed ? `kyty_rect_indices[k_rect * 3u + ${k}u]` : `k_rect * 3u + ${k}u`);
	const inner = `fn kyty_vertex_main(${iface.params.map((p) => `${p.name}: ${p.type}`).join(', ')}) -> ${iface.returnType} `;
	return `${wgsl.slice(0, iface.start)}${inner}${wgsl.slice(iface.bodyStart)}
${indexed ? `@group(0) @binding(${RECT_INDICES_SLOT}) var<storage, read> kyty_rect_indices: array<u32>;\n` : ''}
struct KytyRectOutput {
${fields.map((f) => `\t${f},`).join('\n')}
}

@vertex
fn main(@builtin(vertex_index) k_index: u32, @builtin(instance_index) k_instance: u32) -> KytyRectOutput {
	var k_corners = array<u32, 6>(0u, 1u, 3u, 0u, 3u, 2u);
	let k_rect = k_index / 6u;
	let k_corner = k_corners[k_index % 6u];
${three((k) => `\tlet k_i${k} = ${index(k)};`).join('\n')}
${three((k) => `\tlet k_o${k} = kyty_vertex_main(${args(k)});`).join('\n')}
${three((k) => `\tlet k_p${k} = ${value(k, position)};`).join('\n')}
	let k_e0 = k_p0.xy == k_p1.xy;
	let k_e1 = k_p1.xy == k_p2.xy;
	let k_e2 = k_p2.xy == k_p0.xy;
	let k_r0 = (k_e0.x && k_e2.y) || (k_e0.y && k_e2.x);
	let k_r1 = (k_e1.x && k_e0.y) || (k_e1.y && k_e0.x);
	let k_r2 = (k_e2.x && k_e1.y) || (k_e2.y && k_e1.x);
	let k_w = vec3<f32>(select(1.0, -1.0, k_r0), select(1.0, -1.0, k_r1), select(1.0, -1.0, k_r2));
	var k_first = 0u;
	if (k_r2) {
		k_first = 2u;
	}
	if (k_r1) {
		k_first = 1u;
	}
	let k_fourth = k_corner == 3u;
	let k_source = (k_first + k_corner) % 3u;
	var k_out: KytyRectOutput;
${body.map((l) => `\t${l}`).join('\n')}
	return k_out;
}
`;
}

// The vertex shader that draws a primitive shader's records (MeshComputeLayout, `m` as
// compileShader describes it) for pixel shader `inputs`. Vertex v is corner v % size of
// primitive slot v / size, which is slot p % maxPrimitives of record p / maxPrimitives in the
// instance's row of records. Empty slots, culled primitives (bit 31) and primitives wholly
// outside a cull distance's plane (or a clip distance's, where WebGPU has no clip distances)
// get a position outside the clip volume. With the provoking vertex last, corners rotate so that
// WebGPU's flat inputs (from the first) take the same vertex.
export function meshVertexShader(m, inputs, { provokingLast = false, clipDistances = false } = {}) {
	const size = m.outputPrimitiveSize, u = (n) => `${n >>> 0}u`;
	const position = m.outputs.find((o) => o.kind === 'position' && o.index === 0);
	const clips = clipDistances ? m.outputs.filter((o) => o.kind === 'clip') : [];
	const planes = m.outputs.filter((o) => o.kind === 'cull' || (o.kind === 'clip' && !clipDistances));
	const clipCount = clips.length ? Math.max(...clips.map((o) => o.index)) + 1 : 0;
	const corners = [...Array(size).keys()];
	const fields = ['@builtin(position) position: vec4<f32>'];
	for (const input of inputs) fields.push(`@location(${input.location}) ${input.interpolate} l${input.location}: ${input.type}`);
	if (clipCount) fields.push(`@builtin(clip_distances) clip: array<f32, ${clipCount}>`);
	const body = [];
	if (position) body.push(`out.position = bitcast<vec4<f32>>(word4(at + ${u(position.offset)}));`);
	for (const input of inputs) {
		const param = m.outputs.find((o) => o.kind === 'parameter' && o.location === input.location);
		if (param) body.push(`out.l${input.location} = ${convertValue(`word4(at + ${u(param.offset)})`, 'vec4<u32>', input.type)};`);
	}
	for (const c of clips) body.push(`out.clip[${c.index}] = bitcast<f32>(records[at + ${u(c.offset)}]);`);
	const outside = planes.map((p) => `(${corners.map((k) => `bitcast<f32>(records[v${k} + ${u(p.offset)}]) < 0.0`).join(' && ')})`);
	return `${clipCount ? 'enable clip_distances;\n' : ''}@group(0) @binding(0) var<storage, read> records: array<u32>;
@group(0) @binding(1) var<storage, read> draw: array<u32>;

struct Out {
${fields.map((f) => `\t${f},`).join('\n')}
}

fn word4(at: u32) -> vec4<u32> {
	return vec4<u32>(records[at], records[at + 1u], records[at + 2u], records[at + 3u]);
}

@vertex
fn main(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Out {
	var out: Out;
	out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
	let slot = index / ${u(size)};
	let base = (slot / ${u(m.maxPrimitives)} + instance * draw[${u(m.groupsDword)}]) * ${u(m.recordDwords)};
	let primitive = slot % ${u(m.maxPrimitives)};
	if (primitive >= records[base + 1u]) {
		return out;
	}
	let packed = records[base + ${u(m.primitives)} + primitive];
	let count = records[base];
${corners.map((k) => `\tlet c${k} = (packed >> ${u(10 * k)}) & 0x1ffu;`).join('\n')}
	if ((packed & 0x80000000u) != 0u || ${corners.map((k) => `c${k} >= count`).join(' || ')}) {
		return out;
	}
${corners.map((k) => `\tlet v${k} = base + ${u(m.vertices)} + c${k} * ${u(m.vertexDwords)};`).join('\n')}
${outside.length ? `\tif (${outside.join(' || ')}) {\n\t\treturn out;\n\t}\n` : ''}\tlet corner = (index + ${u(provokingLast ? size - 1 : 0)}) % ${u(size)};
	var at = v0;
${corners.slice(1).map((k) => `\tif (corner == ${u(k)}) {\n\t\tat = v${k};\n\t}`).join('\n')}
${body.map((l) => `\t${l}`).join('\n')}
	return out;
}
`;
}

// Indirect draws a frame may make before the rest are dropped (each record is a WebGPU draw).
const MAX_INDIRECT_DRAWS = 4096;

// The user-data registers an indirect draw writes (DRAW_INDIRECT's vertex offset, first instance,
// first index and draw number destinations) and the record word each gets: [register, word]
// with word -1 for the draw number. Records are Vulkan's indirect commands: vertex count,
// instance count, first vertex, first instance; or index count, instance count, first index,
// vertex offset, first instance.
export function indirectPatches(regs, indexed, value) {
	const [vertex, instance, index, draw] = regs ?? [];
	const out = [];
	if (vertex) out.push([vertex, value(indexed ? 3 : 2)]);
	if (instance) out.push([instance, value(indexed ? 4 : 3)]);
	if (indexed && index) out.push([index, value(2)]);
	if (draw) out.push([draw, value(-1)]);
	return out;
}

// SH register offset (pm4.h) -> the user-data slot it is: SPI_SHADER_USER_DATA_GS_0.. (the
// vertex shader's, s8 up) or SPI_SHADER_USER_DATA_PS_0... null for any other register
// (SH_NOP 0x280 means none).
export function userDataSlot(reg) {
	if (reg >= 0x8C && reg < 0x8C + 32) return { stage: 'vs', slot: reg - 0x8C };
	if (reg >= 0xC && reg < 0xC + 32) return { stage: 'ps', slot: reg - 0xC };
	return null;
}

// GPU-written indirect draw records to WebGPU draw arguments (see GpuWeb.prepareIndirect).
const INDIRECT_WGSL = `
struct Params {
	count: u32, stride: u32, src: u32, words: u32,
	countAt: u32, slotWords: u32, edits: u32, indexed: u32,
	edit: array<vec4<u32>, 8>, // x: record word (0xffffffff: the draw number), y: dword of the draw's data
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@group(0) @binding(4) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	let i = id.x;
	if (i >= p.count) { return; }
	var n = p.count;
	if (p.countAt != 0xffffffffu) { n = min(n, counts[p.countAt]); }
	let r = p.src + i * p.stride;
	let o = i * p.words;
	let live = i < n;
	dst[o] = select(0u, src[r], live);
	dst[o + 1u] = select(0u, src[r + 1u], live);
	if (p.indexed != 0u) {
		dst[o + 2u] = src[r + 2u];
		dst[o + 3u] = 0u;
		dst[o + 4u] = 0u;
	} else {
		dst[o + 2u] = 0u;
		dst[o + 3u] = 0u;
	}
	for (var k = 0u; k < p.edits; k++) {
		let q = p.edit[k];
		data[i * p.slotWords + q.y] = select(src[r + q.x], i, q.x == 0xffffffffu);
	}
}`;

// The colour formats probeFormats asks about: every one a T# or colour target maps to.
const PROBED_FORMATS = ['r8unorm', 'r8snorm', 'r8uint', 'r8sint', 'rg8unorm', 'rg8snorm', 'rg8uint', 'rg8sint',
	'rgba8unorm', 'rgba8unorm-srgb', 'rgba8snorm', 'rgba8uint', 'rgba8sint', 'bgra8unorm', 'bgra8unorm-srgb',
	'r16uint', 'r16sint', 'r16float', 'rg16uint', 'rg16sint', 'rg16float', 'rgba16uint', 'rgba16sint', 'rgba16float',
	'r32uint', 'r32sint', 'r32float', 'rg32uint', 'rg32sint', 'rg32float', 'rgba32uint', 'rgba32sint', 'rgba32float',
	'rgb10a2uint', 'rgb10a2unorm', 'rg11b10ufloat', 'rgb9e5ufloat'];

// UNorm formats with an sRGB view.
const SRGB_OF = { 'rgba8unorm': 'rgba8unorm-srgb', 'bgra8unorm': 'bgra8unorm-srgb' };
export function linearFormat(format) {
	return format.replace(/-srgb$/, '');
}

// The texel type shaders see for a format.
export function sampleKind(format) {
	return /uint$/.test(format) ? 'u32' : /sint$/.test(format) ? 'i32' : 'f32';
}

// Bytes per texel of uncompressed colour formats.
export function texelBytes(format) {
	if (/^r8/.test(format)) return 1;
	if (/^(rg8|r16)/.test(format)) return 2;
	if (/^(rgba8|bgra8|rgb10a2|rg11b10|rgb9e5|r32|rg16)/.test(format)) return 4;
	if (/^(rgba16|rg32)/.test(format)) return 8;
	if (/^rgba32/.test(format)) return 16;
	return 0;
}

// A T#'s address and extent (KytyPS5's ShaderTextureResource fields).
export function describeTsharp(w) {
	return {
		address: (w[0] + (w[1] & 0xff) * 2 ** 32) * 256,
		width: (((w[1] >>> 30) & 3) | ((w[2] & 0xfff) << 2)) + 1,
		height: ((w[2] >>> 14) & 0x3fff) + 1,
		depth: (w[4] & 0x1fff) + 1,
		type: (w[3] >>> 28) & 0xf, // Prospero::ImageType: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array
		baseLevel: (w[3] >>> 12) & 0xf,
		lastLevel: (w[3] >>> 16) & 0xf,
		baseArray: (w[4] >>> 16) & 0x1fff,
		maxMip: (w[5] >>> 4) & 0xf,
	};
}

// How a shader declares an image (Decoder::ImageDimension: 1 1D, 3 2D, 4 3D, 5 2D array; cubes
// are 2D arrays) as a WebGPU view dimension.
export function viewDimensionOf(dim) {
	return dim === 1 ? '1d' : dim === 4 ? '3d' : dim === 5 ? '2d-array' : '2d';
}

// Whether a write's subresources (one level) meet a view's.
function overlaps(write, range, viewDimension) {
	if (write.baseMipLevel < range.baseMipLevel || write.baseMipLevel >= range.baseMipLevel + range.mipLevelCount) return false;
	if (write.volume || viewDimension === '3d') return true;
	return write.baseArrayLayer < range.baseArrayLayer + range.arrayLayerCount && range.baseArrayLayer < write.baseArrayLayer + write.arrayLayerCount;
}

export function isNullTsharp(w) {
	return w[0] === 0 && (w[1] & 0xff) === 0;
}

// How many levels a texture of the T#'s size can have in WebGPU.
function maxLevels(d, dimension) {
	const largest = dimension === '3d' ? Math.max(d.width, d.height, d.depth) : Math.max(d.width, d.height);
	return Math.floor(Math.log2(largest)) + 1;
}

// What each WGSL binding of a shader expects, by @binding number: textures as 'depth', 'f32',
// 'u32' or 'i32' with `sampled` when a textureSample/textureGather call reads them (WebGPU's
// automatic layout then wants a filterable format), samplers as 'sampler' or 'comparison', and
// storage textures as 'storage' with their dimension, format and access.
export function bindingKinds(wgsl) {
	const slots = new Map();
	for (const m of wgsl.matchAll(/@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+(\w+)\s*:\s*([^;]+);/g)) {
		const [, slot, name, type] = m;
		let kind = null;
		const storage = /^texture_storage_(1d|2d_array|2d|3d)\s*<\s*(\w+)\s*,\s*(\w+)\s*>/.exec(type);
		if (storage) {
			slots.set(Number(slot), { kind: 'storage', name, dimension: storage[1].replace('_', '-'), format: storage[2], access: storage[3] });
			continue;
		}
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
