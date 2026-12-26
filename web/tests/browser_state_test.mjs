// Runs guest/make_state_test.py's and make_clear_test.py's programs in run.html in headless Chromium
// (see browser_page.mjs): draws that each use a different piece of PS5 draw state (culling, viewports,
// depth buffers and their clears, channel orders, mips, strips, blending), and surfaces cleared without
// drawing. expected.json, which the generators write, names each target a program drew and pixels in it.
// The page draws everything twice: a pipeline's first draws get command buffers of their own (gpu_web.mjs
// runBatch), later ones share render passes.
//
// Usage (after building _Build/web): node web/tests/browser_state_test.mjs [state|clear]

import assert from 'assert';
import fs from 'fs';
import path from 'path';
import { openRunPage, root } from './browser_page.mjs';

const { page, errors, runProgram, close } = await openRunPage();

// Draws a program's targets twice and checks them. saved: how many render passes fewer the second time takes.
async function check(name, saved) {
	const expected = JSON.parse(fs.readFileSync(path.join(root, `${name}_test/expected.json`)));
	await page.evaluate(() => { window.passes = []; });
	const log = await runProgram(`${name}_test.elf`);
	assert.match(log, /exited with code 77\b/, log);
	const result = await page.evaluate(async (targets) => {
		const g = window.kytyGpu, out = [];
		await g.writebacks;
		for (const { address, pixels } of targets) {
			const t = g.targets.get(address);
			if (!t) { out.push(null); continue; }
			const { format, width, data } = await g.readTarget(t), view = new DataView(data.buffer);
			const pixel = (at) => (format === 'r32float' ? [view.getFloat32(4 * at, true)] : [...data.slice(4 * at, 4 * at + 4)]);
			out.push({ format, pixels: pixels.map(([x, y]) => pixel(y * width + x)) });
		}
		return { out, stats: g.stats, passes: window.passes, features: [...g.device.features], errors: [...g.drawErrors] };
	}, expected);
	const wrong = [], lacking = new Set();
	for (const [i, { name: what, format, pixels, needs }] of expected.entries()) {
		const got = result.out[i];
		if (needs && !result.features.includes(needs)) { lacking.add(needs); continue; }
		if (got?.format !== format) wrong.push(`${what}: ${got ? got.format : 'nothing drawn'}, not ${format}`);
		else for (const [j, [x, y, want]] of pixels.entries()) {
			const near = got.pixels[j].every((c, k) => Math.abs(c - want[k]) <= (format === 'r32float' ? 1e-6 : 1));
			if (!near) wrong.push(`${what}: (${x}, ${y}) is ${got.pixels[j]}, not ${want}`);
		}
	}
	assert.deepStrictEqual(wrong, []);
	assert.deepStrictEqual(result.errors.filter(([reason]) => ![...lacking].some((feature) => reason.includes(feature))), [], 'no draw was skipped');
	const [first, again] = result.passes;
	assert.ok(again <= first - saved, `consecutive draws to the same targets share render passes: ${first}, then ${again}`);
	console.log(`OK: ${expected.length} targets of ${name}_test drawn with ${result.stats.drawn / 2} draws, in ${first} render passes, then ${again}` +
		(lacking.size ? ` (not checked: ${[...lacking].join(', ')})` : ''));
}

try {
	await page.evaluate(() => {
		const g = window.kytyGpu, run = g.executeDraws;
		// Guest memory is filled and copied by the command processor only once: this does its fills again.
		const refill = (records) => {
			const { kyty } = g, fills = new Map(records.filter((r) => r.kind === 2 && r.fill).map((r) => [r.op, r]));
			const fill = (op, hold) => {
				const r = fills.get(op);
				return !!r && kyty.fillGuestMemory(r.dst, r.size, r.value, hold, false);
			};
			return Object.assign(Object.create(kyty), {
				runGpuMemoryOp: (op) => { fill(op, false); },
				holdGpuMemoryOp: (op) => fill(op, true),
				gpuMemoryOpData: (op) => new Uint8Array(new Uint32Array(fills.get(op).size / 4).fill(fills.get(op).value).buffer),
			});
		};
		g.executeDraws = (records) => {
			const draw = async () => {
				const before = g.stats.renderPasses ?? 0, done = run.call(g, records);
				g.writebacks = both; // the records last until then
				await done;
				window.passes.push(g.stats.renderPasses - before);
			};
			const twice = async () => {
				await draw();
				await new Promise((resolve) => { setTimeout(resolve, 200); });
				const { kyty } = g;
				g.kyty = refill(records);
				await draw();
				g.kyty = kyty;
			};
			let both = null;
			both = twice();
			g.writebacks = both;
			return both;
		};
	});
	const only = process.argv[2];
	if (!only || only === 'state') await check('state', 15);
	if (!only || only === 'clear') await check('clear', 5);
	assert.deepStrictEqual(errors, []);
} finally {
	await close();
}
