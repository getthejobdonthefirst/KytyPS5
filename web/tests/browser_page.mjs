// Opens run.html from _Build/web in headless Chromium (WebGPU on SwiftShader) for the browser tests.
// Needs Playwright and Chromium; set PLAYWRIGHT_CHROMIUM to use another browser binary, and
// KYTY_WEB_DIR to serve another build.

import { createRequire } from 'module';
import http from 'http';
import fs from 'fs';
import path from 'path';

// require() so a globally installed Playwright (NODE_PATH) is found too.
const { chromium } = createRequire(import.meta.url)('playwright');

export const root = process.env.KYTY_WEB_DIR || new URL('../../_Build/web/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };

// { page, errors: the page's uncaught errors, runProgram, close }
export async function openRunPage() {
	const server = http.createServer((q, r) => {
		const f = path.join(root, path.normalize(q.url.split('?')[0]));
		if (!f.startsWith(root) || !fs.existsSync(f)) { r.writeHead(404); return r.end(); }
		r.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream' });
		fs.createReadStream(f).pipe(r);
	}).listen(0);
	const browser = await chromium.launch({
		executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
		args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan',
			'--autoplay-policy=no-user-gesture-required'],
	});
	const close = async () => {
		await browser.close();
		server.close();
	};
	try {
		const page = await browser.newPage(), errors = [];
		page.on('pageerror', (e) => errors.push(e.message));
		// Headless WebGPU canvases don't present, so frames are read back to the 2D canvas.
		await page.goto(`http://localhost:${server.address().port}/run.html?gpu-readback`);
		await page.waitForFunction(() => window.kytyGpu, null, { timeout: 30000 });
		// Runs one of the page's programs until the log says that it ended; returns the log.
		const runProgram = async (name) => {
			await page.evaluate(() => { document.getElementById('log').textContent = ''; });
			await page.selectOption('#program', name);
			await page.waitForFunction((file) => new RegExp(`Loaded ${file}[\\s\\S]*(exited|Error|crashed|stops here)`).test(document.getElementById('log').textContent),
				name.replace('.elf', ''), { timeout: 60000 });
			return page.evaluate(() => document.getElementById('log').textContent);
		};
		return { page, errors, runProgram, close };
	} catch (e) {
		await close();
		throw e;
	}
}
