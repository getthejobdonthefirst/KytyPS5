// Runs guest/make_state_test.py's program in run.html in headless Chromium (see browser_page.mjs):
// draws that each use a different piece of PS5 draw state (culling, viewports, depth buffers and
// their clears, channel orders, mips, strips, blending). expected.json, which the generator writes,
// names each target the program drew and pixels in it. The page draws everything twice: a pipeline's
// first draws get command buffers of their own (gpu_web.mjs runBatch), later ones share render passes.
//
// Usage (after building _Build/web): node web/tests/browser_state_test.mjs

import assert from 'assert';
import fs from 'fs';
import path from 'path';
import { openRunPage, root } from './browser_page.mjs';

const expected = JSON.parse(fs.readFileSync(path.join(root, 'state_test/expected.json')));
const { page, errors, runProgram, close } = await openRunPage();
try {
	await page.evaluate(() => {
		const g = window.kytyGpu, run = g.executeDraws;
		window.passes = [];
		g.executeDraws = (records) => {
			const draw = async (wait) => {
				await wait;
				const before = g.stats.renderPasses ?? 0, done = run.call(g, records);
				g.writebacks = both; // the records last until then
				await done;
				window.passes.push(g.stats.renderPasses - before);
			};
			const both = draw().then(() => draw(new Promise((resolve) => { setTimeout(resolve, 200); })));
			g.writebacks = both;
			return both;
		};
	});
	const log = await runProgram('state_test.elf');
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
	for (const [i, { name, format, pixels, needs }] of expected.entries()) {
		const got = result.out[i];
		if (needs && !result.features.includes(needs)) { lacking.add(needs); continue; }
		if (got?.format !== format) wrong.push(`${name}: ${got ? got.format : 'nothing drawn'}, not ${format}`);
		else for (const [j, [x, y, want]] of pixels.entries()) {
			const near = got.pixels[j].every((c, k) => Math.abs(c - want[k]) <= (format === 'r32float' ? 1e-6 : 1));
			if (!near) wrong.push(`${name}: (${x}, ${y}) is ${got.pixels[j]}, not ${want}`);
		}
	}
	assert.deepStrictEqual(wrong, []);
	assert.deepStrictEqual(result.errors.filter(([reason]) => ![...lacking].some((feature) => reason.includes(feature))), [], 'no draw was skipped');
	const [first, again] = result.passes;
	assert.ok(again <= first - 15, `consecutive draws to the same targets share render passes: ${first}, then ${again}`);
	assert.deepStrictEqual(errors, []);
	console.log(`OK: ${expected.length} targets drawn with ${result.stats.drawn / 2} draws in different states, in ${first} render passes, then ${again}` +
		(lacking.size ? ` (not checked: ${[...lacking].join(', ')})` : ''));
} finally {
	await close();
}
