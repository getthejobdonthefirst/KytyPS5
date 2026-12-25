// Runs the "GPU command buffer draw test" program in run.html in headless Chromium (WebGPU on
// SwiftShader) and checks what reached the screen: draws 1-3 leave full red only if depth testing
// and blending work, and draw 4 copies that target into a second one by sampling it as a texture,
// which is the buffer the program flips to. Then the compute and raster test programs, a depth
// buffer read as a texture, compressed (BC) textures kept as blocks and decoded on the CPU,
// compute shaders that write textures (storage images), indirect draws
// and dispatches, shaders that use whole-wave operations (with and without subgroups), primitive
// (NGG) vertex shaders run as compute work, the primitive types WebGPU lacks (rectangle lists,
// fans, quads, polygons, 8-bit indices), the sound test program, and a program that calls a
// function the browser build doesn't have, with and without skipping it.
//
// Usage (after building _Build/web): node web/tests/browser_draw_test.mjs
// Needs Playwright and Chromium; set PLAYWRIGHT_CHROMIUM to use another browser binary.

import assert from 'assert';
import { createRequire } from 'module';
import http from 'http';
import fs from 'fs';
import path from 'path';

// require() so a globally installed Playwright (NODE_PATH) is found too.
const { chromium } = createRequire(import.meta.url)('playwright');

const root = process.env.KYTY_WEB_DIR || new URL('../../_Build/web/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const server = http.createServer((q, r) => {
	const f = path.join(root, path.normalize(q.url.split('?')[0]));
	if (!f.startsWith(root) || !fs.existsSync(f)) { r.writeHead(404); return r.end(); }
	r.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream' });
	fs.createReadStream(f).pipe(r);
}).listen(0);
const port = server.address().port;
const browser = await chromium.launch({
	executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
	args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan',
		'--autoplay-policy=no-user-gesture-required'],
});
try {
	const page = await browser.newPage();
	const errors = [];
	page.on('pageerror', (e) => errors.push(e.message));
	// Headless WebGPU canvases don't present, so frames are read back to the 2D canvas.
	await page.goto(`http://localhost:${port}/run.html?gpu-readback`);
	await page.waitForFunction(() => window.kytyGpu, null, { timeout: 30000 });
	await page.selectOption('#program', 'draw_test.elf');
	await page.waitForFunction(() => /exited|Error|crashed/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	await page.waitForTimeout(500);
	const log = await page.evaluate(() => document.getElementById('log').textContent);
	assert.match(log, /Guest exited/, log);
	const result = await page.evaluate(async () => {
		const g = window.kytyGpu;
		const { width, data } = await g.readTarget();
		const at = (x, y) => [...data.slice((y * width + x) * 4, (y * width + x) * 4 + 4)];
		const c = document.getElementById('screen');
		return { stats: g.stats, errors: [...g.drawErrors], inside: at(32, 32), outside: at(1, 1),
			screen: [c.width, c.height, ...c.getContext('2d').getImageData(32, 32, 1, 1).data] };
	});
	assert.deepStrictEqual(result.errors, [], 'no draw was skipped');
	assert.strictEqual(result.stats.drawn, 4);
	assert.deepStrictEqual(result.inside, [255, 0, 0, 255], 'depth, blending and render-target sampling');
	assert.deepStrictEqual(result.outside, [0, 0, 0, 255]);
	assert.deepStrictEqual(result.screen, [64, 64, 255, 0, 0, 255], 'the flipped target is on screen');
	console.log(`OK: 4 draws, ${result.stats.compiled} shader variants compiled, ${result.stats.reused} reused`);

	// Compute: the dispatch's buffer_store_dword results must come back to guest memory.
	await page.selectOption('#program', 'compute_test.elf');
	await page.waitForFunction(() => /Loaded compute_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	const compute = await page.evaluate(async () => {
		await window.kytyGpu.writebacks;
		return { errors: [...window.kytyGpu.drawErrors], stats: window.kytyGpu.stats,
			out: [...new Uint32Array(window.kyty.readGuest(0x800000000 + 0x2000 + 0x400, 256).slice().buffer)] };
	});
	assert.deepStrictEqual(compute.errors, [], 'no dispatch was skipped');
	const computeLog = await page.evaluate(() => document.getElementById('log').textContent);
	assert.match(computeLog, /exited with code 105/, 'the fence waited for the GPU results');
	assert.deepStrictEqual(compute.out, Array.from({ length: 64 }, (_, i) => i + 100), 'compute results in guest memory');
	console.log(`OK: compute dispatch wrote 64 values back to guest memory (${compute.stats.writebacks} write-back) before its fence signalled`);

	// Buffers of 8 and 16-bit elements (make_narrow_test.py), which the shader reads and writes
	// through 32-bit words: bytes, sign-extended bytes, shorts and typed 8-bit elements loaded, then
	// stored by threads that share words, up to the end of a buffer that ends mid-word. The second
	// dispatch reads, through other buffers over the same memory, what the first wrote.
	await page.selectOption('#program', 'narrow_test.elf');
	await page.waitForFunction(() => /Loaded narrow_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	const NARROW = { in: 0x800002400, out: 0x800002500, out2: 0x800002700 };
	const narrowResult = (input, threads = 64) => {
		const bytes = Uint8Array.from(input), shorts = new Uint16Array(bytes.buffer, 128, 64), want = new Uint8Array(0x200).fill(0xee);
		for (let i = 0; i < threads; i++) {
			new Uint32Array(want.buffer)[i] = 2 * bytes[i] + ((bytes[64 + i] << 24) >> 24) + shorts[i];
			want[0x100 + i] = bytes[i] + 1;
			new Uint16Array(want.buffer)[0xa0 + i] = shorts[i] ^ 0x5555;
			if (i < 62) want[0x1c0 + i] = bytes[i] + 2;
		}
		return want;
	};
	{
		const narrow = await page.evaluate(async (at) => {
			await window.kytyGpu.writebacks;
			return { errors: [...window.kytyGpu.drawErrors], log: document.getElementById('log').textContent,
				out: [...window.kyty.readGuest(at.out, 0x200)], out2: [...window.kyty.readGuest(at.out2, 0x200)] };
		}, NARROW);
		assert.deepStrictEqual(narrow.errors, [], 'no dispatch was skipped');
		const out = narrowResult(Uint8Array.from({ length: 256 }, (_, i) => 7 * i + 3));
		assert.deepStrictEqual(narrow.out, [...out], '8 and 16-bit loads and stores');
		const out2 = narrowResult(out.subarray(0, 256));
		assert.deepStrictEqual(narrow.out2, [...out2], 'the same from what the first dispatch wrote');
		assert.match(narrow.log, new RegExp(`exited with code ${out2[0x105]}\\b`), narrow.log);
	}
	console.log('OK: 8 and 16-bit buffer elements, loaded and stored through 32-bit words, and read back through overlapping buffers');

	// What shaders wrote reaches guest memory without touching what the program wrote there
	// meanwhile; a batch waits for the results of the one before it, and a draw that needs an earlier
	// one's results in guest memory (here: a dispatch size counted in threads) waits for them. The
	// test program has ended, but its shader is still in guest memory for these dispatches of it.
	await page.evaluate(() => {
		const vsharps = (src, dst) => [[src, 256, 0, 0x27, 3], [src, 256, 1, 5, 0], [dst, 0x200, 0, 0x27, 3], [dst + 0x1c0, 62, 1, 5, 0]]
			.flatMap(([base, records, stride, format, oob]) => [base >>> 0, Math.floor(base / 2 ** 32) | (stride << 16), records, (oob << 28) | (format << 12) | 0xfac]);
		window.narrow = {
			dispatch: (src, dst, more = {}) => ({ kind: 1, csAddr: 0x800002100, csRsrc2: 32, threads: [64, 1, 1], groups: [1, 1, 1],
				initiator: 1, indirectArgs: 0, csUserData: Uint32Array.from(vsharps(src, dst)), ...more }),
			read: (address) => [...window.kyty.readGuest(address, 0x200)],
			fill: (address) => window.kyty.writeGuest(address, new Uint8Array(0x200).fill(0xee)),
		};
	});
	{
		const input = Uint8Array.from({ length: 256 }, (_, i) => 255 - i), input2 = new Uint8Array(256);
		input2.set([64, 1, 1], 64); // the first three sums: 64, 1 and 1 threads
		const later = await page.evaluate(async ({ at, input, input2 }) => {
			const { kyty, kytyGpu: g, narrow } = window, out = {};
			narrow.fill(at.out);
			narrow.fill(at.out2);
			kyty.writeGuest(at.in, Uint8Array.from(input));
			g.executeDraws([narrow.dispatch(at.in, at.out)]);
			g.executeDraws([narrow.dispatch(at.in, at.out2)]);
			// The first batch has its input by now; the second reads it when it starts.
			kyty.writeGuest(at.out + 0x1fe, Uint8Array.from([1, 2]));
			kyty.writeGuest(at.in, Uint8Array.from(input2));
			await g.writebacks;
			out.first = narrow.read(at.out);
			out.second = narrow.read(at.out2);
			narrow.fill(at.out);
			narrow.fill(at.out2);
			g.executeDraws([narrow.dispatch(at.in, at.out), narrow.dispatch(at.in, at.out2, { indirectArgs: at.out, initiator: 0x21 })]);
			await g.writebacks;
			return { ...out, counted: narrow.read(at.out2), errors: [...g.drawErrors], stats: g.stats };
		}, { at: NARROW, input: [...input], input2: [...input2] });
		assert.deepStrictEqual(later.errors, []);
		const first = narrowResult(input);
		first.set([1, 2], 0x1fe);
		assert.deepStrictEqual(later.first, [...first], 'the program\'s own write during the batch stays');
		assert.deepStrictEqual(later.second, [...narrowResult(input2)], 'a second batch waits for the first');
		assert.deepStrictEqual(later.counted, [...narrowResult(input2)], 'a dispatch sized by an earlier one');
		assert.strictEqual(later.stats.landedMidBatch, 1);
	}
	console.log('OK: shader results are merged into guest memory, batch by batch');

	// A shader the browser refuses is reported with the browser's reason and skipped, and the
	// draws around it still happen.
	{
		const refused = await page.evaluate(async (at) => {
			const { kytyGpu: g, narrow } = window, convert = g.spirvToWgsl;
			narrow.fill(at.out);
			narrow.fill(at.out2);
			g.spirvToWgsl = (...args) => {
				const r = convert(...args);
				return { ...r, wgsl: `${r.wgsl}\nvar<storage> wrong: array<atomic<u32>>;\n` };
			};
			// 32 threads make another variant of the shader, translated now.
			const bad = narrow.dispatch(at.in, at.out, { threads: [32, 1, 1] }), good = narrow.dispatch(at.in, at.out2);
			const drawn = g.stats.drawn;
			g.executeDraws([bad, good]);
			await g.writebacks;
			await g.device.queue.onSubmittedWorkDone();
			g.spirvToWgsl = convert;
			const once = [...g.drawErrors];
			await g.executeDraws([bad]);
			return { once, twice: [...g.drawErrors], drawn: g.stats.drawn - drawn, out: narrow.read(at.out), out2: narrow.read(at.out2) };
		}, NARROW);
		assert.strictEqual(refused.once.length, 1, JSON.stringify(refused.once));
		assert.match(refused.once[0][0], /^WebGPU refused a shader: error: .*atomic.* in "var<storage> wrong: array<atomic<u32>>;"$/);
		assert.deepStrictEqual([refused.once[0][1], refused.twice.length, refused.twice[0][1], refused.drawn], [1, 1, 2, 1], 'counted as skipped');
		assert.ok(refused.out.every((v) => v === 0xee), 'the refused dispatch wrote nothing');
		assert.strictEqual(refused.out2[0x1c0 + 61], 2, 'the one after it ran');
	}
	console.log('OK: a shader the browser refuses is reported and skipped');

	// Memory commands among dispatches (make_order_test.py): a copy of what a shader wrote, a fill of
	// part of it, and values and V#s that change between the dispatches that read them, all without
	// waiting for the GPU. It has to twice, where a shader wrote the V#s or the thread counts of a
	// dispatch. The program doesn't see what a command wrote before the results of the shaders before it.
	await page.selectOption('#program', 'order_test.elf');
	await page.waitForFunction(() => /Loaded order_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	{
		const order = await page.evaluate(async () => {
			const { kyty, kytyGpu: g } = window;
			await g.writebacks;
			const buffer = (i) => [...new Uint32Array(kyty.readGuest(0x800002600 + 0x100 * i, 256).slice().buffer)];
			const word = (address) => new DataView(kyty.readGuest(address, 4).slice().buffer).getUint32(0, true);
			return { errors: [...g.drawErrors], stats: g.stats, log: document.getElementById('log').textContent,
				buffers: [0, 1, 2, 3, 4, 5, 6, 7, 9].map(buffer), early: word(0x800002080), keep: word(0x800002088) };
		});
		assert.deepStrictEqual(order.errors, [], 'no dispatch was skipped');
		const list = (f) => Array.from({ length: 64 }, (_, i) => f(i));
		const first = list((i) => (i ? 10 * i : 1000) + 100), last = (one) => list((i) => (i === 1 ? one : first[i] - 100));
		const want = { IN: last(11), A: list((i) => (i < 32 ? 0 : first[i])), B: first, C: list((i) => first[i] + 100),
			D: list((i) => (i < 32 ? 100 : first[i] + 100)), E: last(7).map((v) => v + 100), F: last(9).map((v) => v + 100), G: last(9).map((v) => v + 100), H: last(11).map((v) => v + 100) };
		assert.deepStrictEqual(Object.fromEntries(Object.keys(want).map((k, i) => [k, order.buffers[i]])), want);
		assert.match(order.log, /exited with code 250\b/, order.log);
		assert.deepStrictEqual([order.early, order.keep], [0, 109]);
		assert.deepStrictEqual([order.stats.landedMidBatch, order.stats.descriptorLandings], [2, 1]);
	}
	console.log('OK: memory commands in order with the dispatches around them');

	// Scissor, stencil and two colour targets: both targets are coloured only on the left half
	// of the triangle (x < 32), the right half being cut by the scissor, then the stencil test.
	await page.selectOption('#program', 'raster_test.elf');
	await page.waitForFunction(() => /Loaded raster_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	await page.waitForTimeout(300);
	const raster = await page.evaluate(async () => {
		const g = window.kytyGpu;
		const read = async (address) => {
			const { width, data } = await g.readTarget(g.targets.get(address));
			const at = (x, y) => [...data.slice((y * width + x) * 4, (y * width + x) * 4 + 4)];
			return { left: at(28, 40), right: at(36, 40) };
		};
		const rt = 0x800000000 + 0x2000;
		return { errors: [...g.drawErrors], drawn: g.stats.drawn, rt0: await read(rt + 0x1000), rt1: await read(rt + 0x5000) };
	});
	assert.deepStrictEqual(raster.errors, [], 'no draw was skipped');
	assert.strictEqual(raster.drawn, 2);
	assert.deepStrictEqual(raster.rt0, { left: [255, 0, 0, 255], right: [0, 0, 0, 255] }, 'target 0: scissor then stencil');
	assert.deepStrictEqual(raster.rt1, { left: [0, 255, 0, 255], right: [0, 0, 0, 255] }, 'target 1 written by MRT1');
	console.log('OK: scissor, stencil and a second colour target');

	// A depth buffer the GPU rendered, read back as a texture three ways: a compare sample through
	// a comparison sampler made from an S# (DEPTH_COMPARE_FUNC less), a filtered sample (through
	// the float copy) and a load. The buffer holds 0.25 everywhere.
	const depthRead = await page.evaluate(async () => {
		const g = window.kytyGpu, dev = g.device;
		const base = 0x7000000;
		const depth = g.depthTarget({ depthControl: 2, renderControl: 1, zInfo: 3, stencilInfo: 0, zWriteBase: base, zReadBase: base }, 4, 4);
		const clear = dev.createCommandEncoder();
		clear.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depth.texture.createView(),
			depthLoadOp: 'clear', depthClearValue: 0.25, depthStoreOp: 'store' } }).end();
		dev.queue.submit([clear.finish()]);
		depth.version++;
		dev.pushErrorScope('validation');
		const image = { dimension: 3, tsharp: [base / 256, 0, 0, 0, 0, 0, 0, 0] };
		const module = dev.createShaderModule({ code: `
@group(0) @binding(0) var shadow: texture_depth_2d;
@group(0) @binding(1) var cmp: sampler_comparison;
@group(0) @binding(2) var filtered: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var loaded: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32, 4>;
@compute @workgroup_size(1) fn main() {
	out[0] = textureSampleCompareLevel(shadow, cmp, vec2f(0.5), 0.2);
	out[1] = textureSampleCompareLevel(shadow, cmp, vec2f(0.5), 0.3);
	out[2] = textureSampleLevel(filtered, smp, vec2f(0.5), 0.0).x;
	out[3] = textureLoad(loaded, vec2i(1, 1), 0).x;
}` });
		const pipeline = dev.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
		const out = dev.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const staging = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const encoder = dev.createCommandEncoder();
		g.encoder = encoder; // as executeDraws has it, so the float copy lands in the same batch
		const entries = [
			{ binding: 0, resource: g.textureView(image, { kind: 'depth' }) },
			{ binding: 1, resource: g.sampler({ ssharp: [1 << 12, 0, 0, 0] }, { kind: 'comparison' }) },
			{ binding: 2, resource: g.textureView(image, { kind: 'f32', sampled: true }) },
			{ binding: 3, resource: g.sampler({ ssharp: [2 | (2 << 3), 0, (1 << 20) | (1 << 22), 0] }, { kind: 'sampler' }) },
			{ binding: 4, resource: g.textureView(image, { kind: 'f32', sampled: false }) },
			{ binding: 5, resource: { buffer: out } },
		];
		g.encoder = null;
		const pass = encoder.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, dev.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
		pass.dispatchWorkgroups(1);
		pass.end();
		encoder.copyBufferToBuffer(out, 0, staging, 0, 16);
		dev.queue.submit([encoder.finish()]);
		const error = await dev.popErrorScope();
		await staging.mapAsync(GPUMapMode.READ);
		const values = [...new Float32Array(staging.getMappedRange().slice(0))];
		g.depthTargets.delete(base);
		return { error: error?.message ?? null, values, copies: g.stats.depthCopies,
			copyFormat: depth.copy?.format, textureErrors: g.stats.textureErrors ?? 0 };
	});
	assert.strictEqual(depthRead.error, null, 'no WebGPU validation error');
	assert.deepStrictEqual(depthRead.values.slice(0, 2), [1, 0], 'compare sample: 0.2 < 0.25 passes, 0.3 < 0.25 fails');
	assert.ok(Math.abs(depthRead.values[2] - 0.25) < 1e-3, `filtered sample of the float copy: ${depthRead.values[2]}`);
	assert.strictEqual(depthRead.values[3], 0.25, 'load');
	assert.strictEqual(depthRead.copies, 1, 'one float copy');
	console.log(`OK: a rendered depth buffer read as a texture (compare, filtered through ${depthRead.copyFormat}, load)`);

	// Compressed (BC) textures: a 256x8 BC1 texture (blocks red, green / blue, white) and a BC4
	// one (all 200), read with textureLoad. As blocks where the device takes BC (SwiftShader
	// does), decoded on the CPU when the page says it doesn't (as on many ARM Chromebooks), and a
	// DST_SEL that reorders channels: in the view's swizzle for blocks, in the texels when decoded.
	const bc = await page.evaluate(async () => {
		const g = window.kytyGpu, dev = g.device, kyty = g.kyty;
		const base = 0x500000000, words = new Uint32Array(384), dv = new DataView(words.buffer);
		for (let by = 0; by < 2; by++) for (let bx = 0; bx < 64; bx++)
			dv.setUint16((by * 64 + bx) * 8, [[0xf800, 0x07e0], [0x001f, 0xffff]][by][bx < 32 ? 0 : 1], true);
		for (let b = 0; b < 64; b++) { dv.setUint8(1024 + b * 8, 200); dv.setUint8(1024 + b * 8 + 1, 200); }
		kyty.setShaderMemory(base, words);
		const tsharp = (address, height, format, dstSel) => [address / 256 >>> 0, (address / 256 / 2 ** 32) | (format << 20) | (3 << 30),
			(255 >> 2) | ((height - 1) << 14), (dstSel[0] | (dstSel[1] << 3) | (dstSel[2] << 6) | (dstSel[3] << 9) | (9 << 28)) >>> 0, 0, 0, 0, 0];
		// Read in a pixel shader, as games do: SwiftShader's compute shaders read BC textures as zeros.
		const module = dev.createShaderModule({ code: `
@group(0) @binding(0) var t: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
	let p = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
	return vec4f(p[i], 0, 1);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
	let at = array(vec2i(1, 1), vec2i(161, 1), vec2i(1, 5), vec2i(161, 5));
	return textureLoad(t, at[u32(pos.x)], 0);
}` });
		const pipeline = dev.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
			fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] } });
		const load = async (image) => {
			dev.pushErrorScope('validation');
			const target = dev.createTexture({ size: [4, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
			const staging = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			const encoder = dev.createCommandEncoder();
			const view = g.textureView(image, { kind: 'f32', sampled: false });
			const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, dev.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: view }] }));
			pass.draw(3);
			pass.end();
			encoder.copyTextureToBuffer({ texture: target }, { buffer: staging, bytesPerRow: 256 }, [4, 1, 1]);
			dev.queue.submit([encoder.finish()]);
			const error = await dev.popErrorScope();
			await staging.mapAsync(GPUMapMode.READ);
			const v = [...new Uint8Array(staging.getMappedRange().slice(0))];
			target.destroy();
			return { error: error?.message ?? null, texels: [0, 1, 2, 3].map((i) => v.slice(i * 4, i * 4 + 4).join(',')) };
		};
		const stats = () => ({ uploads: g.stats.textureUploads ?? 0, decoded: g.stats.decodedTextures ?? 0,
			swizzled: g.stats.swizzledViews ?? 0, ignored: g.stats.swizzlesIgnored ?? 0, errors: g.stats.textureErrors ?? 0 });
		const result = { native: dev.features.has('texture-compression-bc'), swizzle: g.componentSwizzle, before: stats() };
		result.blocks = await load({ dimension: 3, tsharp: tsharp(base, 8, 169, [4, 5, 6, 7]) });
		result.blocksBgra = await load({ dimension: 3, tsharp: tsharp(base, 8, 169, [6, 5, 4, 7]) });
		result.bc4 = await load({ dimension: 3, tsharp: tsharp(base + 1024, 4, 175, [4, 4, 4, 1]) });
		kyty.setTextureCompression(false, false);
		result.decodedBgra = await load({ dimension: 3, tsharp: tsharp(base, 8, 170, [6, 5, 4, 7]) }); // kBc1Srgb
		kyty.setTextureCompression(dev.features.has('texture-compression-bc'), dev.features.has('texture-compression-bc-sliced-3d'));
		result.after = stats();
		return result;
	});
	{
		const rgba = ['255,0,0,255', '0,255,0,255', '0,0,255,255', '255,255,255,255'];
		const bgra = ['0,0,255,255', '0,255,0,255', '255,0,0,255', '255,255,255,255'];
		for (const k of ['blocks', 'blocksBgra', 'bc4', 'decodedBgra']) assert.strictEqual(bc[k].error, null, `${k}: no WebGPU validation error`);
		assert.deepStrictEqual(bc.blocks.texels, rgba, 'BC1');
		// Kept as blocks, BGRA needs the view's swizzle; decoded, the texels are reordered.
		assert.deepStrictEqual(bc.blocksBgra.texels, bc.swizzle || !bc.native ? bgra : rgba, 'BC1 through a BGRA DST_SEL');
		assert.deepStrictEqual(bc.bc4.texels, Array(4).fill(bc.swizzle ? '200,200,200,255' : '200,0,0,255'), 'BC4 read as (r, r, r, 1)');
		assert.deepStrictEqual(bc.decodedBgra.texels, bgra, 'BC1 sRGB decoded with a BGRA DST_SEL (sRGB 255 and 0 stay)');
		const d = Object.fromEntries(Object.keys(bc.after).map((k) => [k, bc.after[k] - bc.before[k]]));
		const swizzles = bc.native ? 2 : 1; // BGRA blocks, and BC4's (r, r, r, 1) either way
		assert.deepStrictEqual(d, { uploads: 4, decoded: bc.native ? 1 : 4, swizzled: bc.swizzle ? swizzles : 0,
			ignored: bc.swizzle ? 0 : swizzles, errors: 0 });
		console.log(`OK: compressed (BC1, BC4) textures ${bc.native ? 'as blocks and ' : ''}decoded on the CPU, ` +
			`DST_SEL ${bc.swizzle ? 'through view swizzles' : 'without view swizzles (not supported here)'}`);
	}

	// Compute shaders writing textures (make_storage_test.py): A (rgba8unorm, then flipped), B
	// (rg16float) and C (r32uint read through a sampled binding and written back), first bound as
	// they are, then, as on a GPU without texture-formats-tier1, B and C through stand-ins.
	const storageRun = async () => {
		await page.waitForFunction(() => /Loaded storage_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
		await page.waitForTimeout(300);
		return page.evaluate(async () => {
			const g = window.kytyGpu, at = 0x800000000 + 0x2000;
			const read = async (offset) => {
				const t = g.targets.get(at + offset);
				return t ? { format: t.format, data: [...(await g.readTarget(t)).data] } : null;
			};
			const c = document.getElementById('screen');
			return { errors: [...g.drawErrors], stats: g.stats, log: document.getElementById('log').textContent,
				a: await read(0x1000), b: await read(0x2000), c: await read(0xC00), tier1: g.formatCaps.get('rg16float').write,
				screen: [c.width, c.height, ...c.getContext('2d').getImageData(15, 15, 1, 1).data] };
		});
	};
	const half = (lo, hi) => {
		const h = lo | (hi << 8), e = (h >> 10) & 0x1f, f = h & 0x3ff;
		return (h & 0x8000 ? -1 : 1) * (e === 0 ? f * 2 ** -24 : 2 ** (e - 15) * (1 + f / 1024));
	};
	const checkStorage = (r, label) => {
		assert.deepStrictEqual(r.errors, [], `${label}: no dispatch was skipped`);
		assert.match(r.log, /Guest exited/, r.log);
		assert.deepStrictEqual([r.a?.format, r.b?.format, r.c?.format], ['rgba8unorm', 'rg16float', 'r32uint'], label);
		for (let y = 0; y < 16; y++) {
			for (let x = 0; x < 16; x++) {
				const i = y * 16 + x;
				assert.deepStrictEqual(r.a.data.slice(i * 4, i * 4 + 4), [Math.round(x / 16 * 255), Math.round(y / 16 * 255), 0, 255], `${label}: A at ${x},${y}`);
				const b = r.b.data.slice(i * 4, i * 4 + 4);
				assert.deepStrictEqual([half(b[0], b[1]), half(b[2], b[3])], [x + 0.5, 2 * y], `${label}: B at ${x},${y}`);
				if (y >= 4) continue; // C is 16x4
				const cv = new DataView(new Uint8Array(r.c.data.slice(i * 4, i * 4 + 4)).buffer).getUint32(0, true);
				assert.strictEqual(cv, 3 * (y * 64 + x) + 1000 + x, `${label}: C at ${x},${y}`);
			}
		}
		assert.deepStrictEqual(r.screen, [16, 16, Math.round(15 / 16 * 255), Math.round(15 / 16 * 255), 0, 255], `${label}: the flipped image A is on screen`);
	};
	await page.selectOption('#program', 'storage_test.elf');
	const direct = await storageRun();
	checkStorage(direct, 'bound as they are');
	assert.strictEqual(direct.stats.storageProxies ?? 0, direct.tier1 ? 0 : 1, 'a stand-in for B only without texture-formats-tier1');
	await page.evaluate(() => {
		const caps = window.kytyGpu.formatCaps;
		Object.assign(caps.get('rg16float'), { write: false, read: false, readWrite: false });
		Object.assign(caps.get('r32uint'), { write: false, read: false, readWrite: false });
		document.getElementById('log').textContent = '';
	});
	await page.click('#restart');
	const proxied = await storageRun();
	checkStorage(proxied, 'through stand-ins');
	assert.strictEqual(proxied.stats.storageProxies, 2, 'B and C through stand-ins');
	console.log(`OK: compute shaders wrote three textures (${direct.stats.storageSnapshots} read through a copy; ` +
		`rg16float ${direct.tier1 ? 'stored directly' : 'needs a stand-in'} on this GPU), bound directly and through stand-ins, ` +
		'and the flipped one is on screen');

	// Indirect draws and dispatches (make_indirect_test.py): arguments a compute shader wrote are
	// used on the GPU (a dispatch, and a draw whose offsets reach the vertex shader through its
	// user data while WebGPU starts at vertex 0), records in guest memory are read by the page,
	// and a dispatch counted in threads stops at its last thread. Cells of the 4x4 grid hold one
	// triangle each, coloured by the draw that put it there.
	await page.evaluate(() => { document.getElementById('log').textContent = ''; });
	await page.selectOption('#program', 'indirect_test.elf');
	await page.waitForFunction(() => /Loaded indirect_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	await page.waitForTimeout(300);
	const indirect = await page.evaluate(async () => {
		const g = window.kytyGpu, at = 0x800000000 + 0x2000;
		const words = (offset, n) => [...new Uint32Array(window.kyty.readShaderMemory(at + offset, n * 4).slice().buffer)];
		const t = g.targets.get(at + 0x1000);
		const c = document.getElementById('screen');
		return { errors: [...g.drawErrors], stats: g.stats, log: document.getElementById('log').textContent,
			target: t ? { format: t.format, width: t.width, height: t.height, data: [...(await g.readTarget(t)).data] } : null,
			out: words(0xD00, 8), out2: words(0xE00, 16),
			screen: [c.width, c.height, ...c.getContext('2d').getImageData(48, 114, 1, 1).data] };
	});
	assert.deepStrictEqual(indirect.errors, [], 'no draw or dispatch was skipped');
	assert.match(indirect.log, /exited with code 263/, indirect.log);
	assert.deepStrictEqual(indirect.out, [0x100, 0x101, 0x102, 0x103, 0x104, 0x105, 0x106, 0x107], 'two groups from the GPU-written arguments');
	assert.deepStrictEqual(indirect.out2, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], 'ten threads');
	assert.deepStrictEqual([indirect.stats.indirectDispatchesOnGpu, indirect.stats.indirectDrawsOnGpu, indirect.stats.indirectDraws],
		[1, 1, 1], 'A and the dispatch on the GPU, B read by the page');
	assert.deepStrictEqual([indirect.target?.format, indirect.target?.width, indirect.target?.height], ['rgba8unorm', 128, 128]);
	const COLOURS = { '255,0,0': 'red', '0,255,0': 'green', '0,0,255': 'blue' };
	const wanted = { 1: 'red', 2: 'red', 4: 'green', 7: 'green', 8: 'green', 9: 'blue', 10: 'blue', 12: 'blue', 13: 'blue' };
	for (let cell = 0; cell < 16; cell++) {
		const cx = 16 + 32 * (cell & 3), cy = 112 - 32 * (cell >> 2);
		const seen = new Map();
		let minX = 999, maxX = -1, minY = 999, maxY = -1;
		for (let y = cy - 16; y < cy + 16; y++) {
			for (let x = cx - 16; x < cx + 16; x++) {
				const i = (y * 128 + x) * 4, rgb = indirect.target.data.slice(i, i + 3);
				if (!rgb[0] && !rgb[1] && !rgb[2]) continue;
				const name = COLOURS[rgb.join(',')] ?? rgb.join(',');
				seen.set(name, (seen.get(name) ?? 0) + 1);
				minX = Math.min(minX, x), maxX = Math.max(maxX, x), minY = Math.min(minY, y), maxY = Math.max(maxY, y);
			}
		}
		if (!wanted[cell]) {
			assert.strictEqual(seen.size, 0, `cell ${cell} stays empty: ${JSON.stringify([...seen])}`);
			continue;
		}
		assert.deepStrictEqual([...seen.keys()], [wanted[cell]], `cell ${cell}`);
		const count = seen.get(wanted[cell]);
		assert.ok(count > 100 && count < 160, `cell ${cell}: ${count} pixels`);
		assert.ok(minX >= cx - 9 && maxX <= cx + 8 && minY >= cy - 9 && maxY <= cy + 8, `cell ${cell}: the triangle from vertices 0-2 (${minX}-${maxX}, ${minY}-${maxY})`);
		const i = ((cy + 2) * 128 + cx) * 4;
		assert.strictEqual(COLOURS[indirect.target.data.slice(i, i + 3).join(',')], wanted[cell], `cell ${cell}: centre`);
	}
	assert.deepStrictEqual(indirect.screen, [128, 128, 255, 0, 0, 255], 'the flipped target is on screen');
	console.log('OK: indirect draws and dispatches, from GPU-written arguments and from guest memory, and a dispatch counted in threads');

	// Whole-wave operations (make_wave_test.py): EXEC counts, lane numbers and first-lane reads in
	// a compute shader, a vertex shader that reads its vertex index through v_readfirstlane, and a
	// pixel shader that reads its quad neighbour's x position with a DPP move. Vertex shaders run
	// each lane as its own wave; compute and pixel shaders use subgroups where the page found
	// them usable (SwiftShader: 4-lane subgroups, so quads work in pixel shaders but compute runs
	// one lane per wave). Then all of it again with one lane per wave everywhere, as on GPUs
	// without subgroups.
	const waveRun = async () => {
		await page.waitForFunction(() => /Loaded wave_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
		await page.waitForTimeout(300);
		return page.evaluate(async () => {
			const g = window.kytyGpu, at = 0x800000000 + 0x2000;
			const words = (offset, n) => [...new Uint32Array(window.kyty.readShaderMemory(at + offset, n * 4).slice().buffer)];
			const t = g.targets.get(at + 0x1000);
			return { errors: [...g.drawErrors], log: document.getElementById('log').textContent,
				compute: g.waveMode(3, 64, 64), pixel: g.waveMode(2, 64), subgroups: g.subgroups,
				target: t ? { format: t.format, width: t.width, height: t.height, data: [...(await g.readTarget(t)).data] } : null,
				count: words(0x900, 64), lane: words(0xA00, 64), first: words(0xB00, 64) };
		});
	};
	const ids = [...Array(64).keys()];
	const checkWave = (wave, label) => {
		assert.deepStrictEqual(wave.errors, [], `${label}: no draw or dispatch was skipped`);
		if (wave.compute.singleLane) {
			assert.deepStrictEqual([wave.count, wave.lane, wave.first], [ids.map(() => 1), ids.map(() => 0), ids], `${label}: waves of one lane`);
			assert.match(wave.log, /exited with code 64\b/, wave.log);
		} else {
			assert.deepStrictEqual([wave.count, wave.lane, wave.first], [ids.map(() => 64), ids, ids.map(() => 0)], `${label}: 64-lane waves`);
			assert.match(wave.log, /exited with code 127\b/, wave.log);
		}
		assert.deepStrictEqual([wave.target?.format, wave.target?.width, wave.target?.height], ['rgba8unorm', 64, 64], label);
		// Every pixel is drawn. Where the lanes of a quad see each other, the neighbour's x is one
		// pixel away: white. On waves of one lane there is no neighbour, so the DPP move leaves v3
		// at 0 and the colour is x squared: 0.25 (64) in the first column, white after it.
		for (let y = 0; y < 64; y++) {
			for (let x = 0; x < 64; x++) {
				const i = (y * 64 + x) * 4, grey = wave.pixel.singleLane && x === 0 ? 64 : 255;
				assert.deepStrictEqual(wave.target.data.slice(i, i + 4), [grey, grey, grey, 255], `${label}: pixel ${x},${y}`);
			}
		}
	};
	await page.evaluate(() => { document.getElementById('log').textContent = ''; });
	await page.selectOption('#program', 'wave_test.elf');
	const wave = await waveRun();
	checkWave(wave, 'this GPU');
	// Again as on a GPU without subgroups: every stage runs each lane as its own wave.
	const saved = await page.evaluate(() => {
		const g = window.kytyGpu, was = [g.subgroups, g.subgroupSizeControl];
		g.subgroups = null;
		g.subgroupSizeControl = false;
		document.getElementById('log').textContent = '';
		return was;
	});
	await page.click('#restart');
	const lanes = await waveRun();
	assert.ok(lanes.compute.singleLane && lanes.pixel.singleLane, 'one lane per wave everywhere');
	checkWave(lanes, 'without subgroups');
	await page.evaluate(([sub, control]) => { Object.assign(window.kytyGpu, { subgroups: sub, subgroupSizeControl: control }); }, saved);
	console.log(`OK: whole-wave operations (compute ${wave.compute.singleLane ? 'one lane per wave' : 'on subgroups'}, ` +
		`pixel ${wave.pixel.singleLane ? 'one lane per wave' : 'on subgroups'}, vertex one lane per wave; ` +
		`subgroups ${wave.subgroups ? `${wave.subgroups.min}-${wave.subgroups.max}` : 'none'}), and again with one lane per wave everywhere`);

	// Primitive (NGG) vertex shaders (make_ngg_test.py), which KytyPS5 runs as mesh shaders and
	// the page as compute work plus a draw of the primitives it stored: an auto-indexed draw of two
	// workgroups, a 16-bit indexed draw whose indices start mid-dword, an instanced draw, and an
	// ordinary vertex shader with the same flat pixel shader input (which WebGPU only links when
	// the vertex output is flat too). Then all of it again with records room for one workgroup at
	// a time, so that each workgroup and instance is a dispatch and a render pass of its own.
	const nggRun = async () => {
		await page.waitForFunction(() => /Loaded ngg_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
		await page.waitForTimeout(300);
		return page.evaluate(async () => {
			const g = window.kytyGpu, t = g.targets.get(0x800000000 + 0x3000);
			return { errors: [...g.drawErrors], stats: g.stats, log: document.getElementById('log').textContent,
				target: t ? { format: t.format, width: t.width, height: t.height, data: [...(await g.readTarget(t)).data] } : null };
		});
	};
	const checkNgg = (ngg, label) => {
		assert.deepStrictEqual(ngg.errors, [], `${label}: no draw was skipped`);
		assert.match(ngg.log, /exited with code 77\b/, ngg.log);
		assert.deepStrictEqual([ngg.stats.primitiveShaderDraws, ngg.stats.linkedVertexShaders, ngg.stats.drawn], [3, 1, 4], label);
		assert.deepStrictEqual([ngg.target?.format, ngg.target?.width, ngg.target?.height], ['rgba8unorm', 128, 128], label);
		const names = { '255,0,0': 'red', '0,255,0': 'green', '0,0,255': 'blue', '255,255,0': 'yellow' };
		const expected = { 0: 'red', 1: 'red', 2: 'red', 6: 'green', 7: 'green', 8: 'blue', 12: 'blue', 15: 'yellow' };
		for (let cell = 0; cell < 16; cell++) {
			const cx = 16 + 32 * (cell & 3), cy = 112 - 32 * (cell >> 2);
			const seen = new Map();
			for (let y = cy - 16; y < cy + 16; y++) {
				for (let x = cx - 16; x < cx + 16; x++) {
					const i = (y * 128 + x) * 4, rgb = ngg.target.data.slice(i, i + 3);
					if (rgb[0] || rgb[1] || rgb[2]) seen.set(names[rgb.join(',')] ?? rgb.join(','), (seen.get(names[rgb.join(',')] ?? rgb.join(',')) ?? 0) + 1);
				}
			}
			if (!expected[cell]) {
				assert.strictEqual(seen.size, 0, `${label}: cell ${cell} stays empty: ${JSON.stringify([...seen])}`);
				continue;
			}
			assert.deepStrictEqual([...seen.keys()], [expected[cell]], `${label}: cell ${cell}`);
			const count = seen.get(expected[cell]);
			assert.ok(count > 100 && count < 160, `${label}: cell ${cell}: ${count} pixels`);
		}
	};
	await page.evaluate(() => { document.getElementById('log').textContent = ''; });
	await page.selectOption('#program', 'ngg_test.elf');
	const ngg = await nggRun();
	checkNgg(ngg, 'one dispatch per draw');
	assert.strictEqual(ngg.stats.meshDispatches, 3, 'one dispatch per draw');
	await page.evaluate(() => {
		window.kytyGpu.meshRecordsBudget = 52 * 4; // one workgroup's record
		document.getElementById('log').textContent = '';
	});
	await page.click('#restart');
	const split = await nggRun();
	await page.evaluate(() => { window.kytyGpu.meshRecordsBudget = 32 << 20; });
	checkNgg(split, 'a dispatch per workgroup');
	assert.strictEqual(split.stats.meshDispatches, 5, 'A in two dispatches, B in one, C in one per instance');
	console.log('OK: primitive (NGG) vertex shaders as compute work and a draw (auto-indexed, 16-bit indices from mid-dword, instanced), ' +
		'whole and split into a dispatch per workgroup, and an ordinary vertex shader linked to a flat pixel input');

	// Primitive types WebGPU lacks (make_prim_test.py): rectangle lists (the vertex shader runs
	// three times per vertex), a triangle fan, quads, a polygon, and 8-bit indices. Each quad's
	// colour is (u, v) of its corners, interpolated, so a quad drawn from the wrong corners shows.
	await page.evaluate(() => { document.getElementById('log').textContent = ''; });
	await page.selectOption('#program', 'prim_test.elf');
	await page.waitForFunction(() => /Loaded prim_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	await page.waitForTimeout(300);
	const prim = await page.evaluate(async () => {
		const g = window.kytyGpu, t = g.targets.get(0x800000000 + 0x3000);
		return { errors: [...g.drawErrors], stats: g.stats, log: document.getElementById('log').textContent,
			target: t ? { format: t.format, width: t.width, height: t.height, data: [...(await g.readTarget(t)).data] } : null };
	});
	{
		assert.deepStrictEqual(prim.errors, [], 'no draw was skipped');
		assert.match(prim.log, /exited with code 77\b/, prim.log);
		assert.deepStrictEqual([prim.stats.rectListDraws, prim.stats.expandedDraws, prim.stats.drawn], [2, 3, 6]);
		const drawn = new Set([0, 3, 4, 5, 6, 7, 8, 10, 12, 14]);
		const px = (x, y) => prim.target.data.slice((y * 128 + x) * 4, (y * 128 + x) * 4 + 4);
		for (let cell = 0; cell < 16; cell++) {
			const cx = 16 + 32 * (cell & 3), cy = 112 - 32 * (cell >> 2);
			let covered = 0;
			for (let y = cy - 16; y < cy + 16; y++) for (let x = cx - 16; x < cx + 16; x++) if (px(x, y)[3] && px(x, y).slice(0, 3).some((c) => c)) covered++;
			if (!drawn.has(cell)) {
				assert.strictEqual(covered, 0, `cell ${cell} stays empty`);
				continue;
			}
			// The quad spans 25.6 pixels each way (0.4 of clip space) around the cell's centre.
			assert.ok(covered > 600 && covered < 720, `cell ${cell}: ${covered} pixels`);
			for (const [x, y] of [[cx - 7, cy + 6], [cx + 6, cy - 7], [cx - 9, cy - 9], [cx + 9, cy + 9]]) {
				const u = (x + 0.5 - (cx - 12.8)) / 25.6, v = (cy + 12.8 - (y + 0.5)) / 25.6;
				const seen = px(x, y), want = [u * 255, v * 255, 0, 255];
				assert.ok(seen.every((c, i) => Math.abs(c - want[i]) <= 4), `cell ${cell} at (${x}, ${y}): ${seen} for ${want.map(Math.round)}`);
			}
		}
	}
	console.log('OK: rectangle lists (auto-indexed and indexed, instanced, any right-angle corner), a triangle fan, quads, a polygon and 8-bit indices');

	// Sound: the one-second tone the program outputs through sceAudioOut (188 outputs of 256
	// frames) is scheduled on the page's AudioContext, and an analyser behind the volume control
	// hears it: the left channel peaks at a quarter of full scale.
	await page.evaluate(() => {
		const a = window.kytyAudio;
		a.resume();
		const analyser = a.ctx.createAnalyser();
		const split = a.ctx.createChannelSplitter(2);
		a.gain.connect(split);
		split.connect(analyser, 0);
		const buf = new Float32Array(analyser.fftSize);
		window.soundPeak = 0;
		window.soundTimer = setInterval(() => {
			analyser.getFloatTimeDomainData(buf);
			for (const v of buf) window.soundPeak = Math.max(window.soundPeak, Math.abs(v));
		}, 10);
	});
	await page.selectOption('#program', 'audio_test.elf');
	await page.waitForFunction(() => /Loaded audio_test[\s\S]*(exited|Error|crashed)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	await page.waitForTimeout(400);
	const sound = await page.evaluate(() => {
		clearInterval(window.soundTimer);
		return { log: document.getElementById('log').textContent, peak: window.soundPeak, running: window.kytyAudio.running,
			stats: window.kytyAudio.stats, rate: window.kytyAudio.ctx.sampleRate };
	});
	assert.match(sound.log, /exited with code 257/, sound.log);
	assert.ok(sound.running, 'the AudioContext runs');
	assert.strictEqual(sound.stats.frames, 188 * 256, JSON.stringify(sound.stats));
	assert.strictEqual(sound.stats.dropped, 0);
	assert.ok(sound.peak > 0.2 && sound.peak < 0.3, `left channel peak ${sound.peak}`);
	console.log(`OK: sound test played ${sound.stats.frames} frames in ${sound.stats.chunks} chunks on a ${sound.rate} Hz AudioContext ` +
		`(peak ${sound.peak.toFixed(3)}, ${sound.stats.underruns} gaps)`);

	// A function the browser build doesn't have: skipped (returns 0) by default, or the program
	// stops there with the option off.
	await page.selectOption('#program', 'import_test.elf');
	await page.waitForFunction(() => /Loaded import_test[\s\S]*(exited|Error|crashed|stops here)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	const lenient = await page.evaluate(() => [document.getElementById('log').textContent, document.getElementById('stats').textContent]);
	assert.match(lenient[0], /Skipped AAAAAAAAAAA from libSceMadeUp \(returned 0\); KytyPS5 does not implement it either/, lenient[0]);
	assert.match(lenient[0], /Guest exited/, lenient[0]);
	assert.match(lenient[1], /1 missing functions skipped \(1 calls\)/, lenient[1]);
	await page.uncheck('#lenient');
	await page.evaluate(() => { document.getElementById('log').textContent = ''; });
	await page.click('#restart');
	await page.waitForFunction(() => /Loaded import_test[\s\S]*(exited|Error|crashed|stops here)/.test(document.getElementById('log').textContent), null, { timeout: 30000 });
	const strict = await page.evaluate(() => document.getElementById('log').textContent);
	assert.match(strict, /The program called AAAAAAAAAAA[\s\S]*stops here/, strict);
	assert.doesNotMatch(strict, /Guest exited/, strict);
	assert.deepStrictEqual(errors, []);
	console.log('OK: a missing function is skipped with the option on and stops the program with it off');
} finally {
	await browser.close();
	server.close();
}
