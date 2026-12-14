// Runs the "GPU command buffer draw test" program in run.html in headless Chromium (WebGPU on
// SwiftShader) and checks what reached the screen: draws 1-3 leave full red only if depth testing
// and blending work, and draw 4 copies that target into a second one by sampling it as a texture,
// which is the buffer the program flips to. Then the compute, raster and sound test programs, and
// a program that calls a function the browser build doesn't have, with and without skipping it.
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
