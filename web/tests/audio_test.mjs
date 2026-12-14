// Runs guest/make_audio_test.py's program and checks what it sends to sceAudioOut: the samples the
// page gets (stereo float, the volume change applied), the pacing by the port's sample clock, the
// error for a port that isn't open, and the exit code.
//
// Usage: python3 web/guest/make_audio_test.py /tmp/audiotest && node web/tests/audio_test.mjs /tmp/audiotest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/audiotest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory({ print: () => {}, printErr: () => {} });
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);

const FRAMES = 256, OUTPUTS = 188, RATE = 48000;
const chunks = [];
const start = performance.now();
let status;
for (;;) {
	status = m.runGuest(1e6);
	if (status !== 0) break;
	if (performance.now() - start > 10000) assert.fail('the program did not finish');
	await new Promise((res) => setTimeout(res, 1));
}
const elapsed = performance.now() - start;
// Taken only now, after sceAudioOutClose: what was output before it still plays.
chunks.push(...m.takeAudio());
assert.strictEqual(status, 1);
assert.strictEqual(m.hleIndex(), 4, 'exit');
assert.strictEqual(m.hleArg(0), 257, 'Outputs returned 256 samples, Close 0, and the handle was 1');

const BASE = 0x800000000, DATA = 0x2000;
const err = new DataView(m.readGuest(BASE + DATA + 0xB4, 4).slice().buffer).getUint32(0, true);
assert.strictEqual(err, 0x80260003, 'an output to a port that is not open fails with INVALID_PORT');

// Output n starts n * 256 / 48000 s after the first, and each call returns when its buffer is due.
const due = (OUTPUTS - 1) * FRAMES / RATE * 1000;
assert.ok(elapsed >= due - 2, `paced by the sample clock: ${elapsed.toFixed(1)} ms for ${due.toFixed(1)} ms of buffers`);

assert.strictEqual(chunks.length, 1, 'one chunk per port');
for (const c of chunks) {
	assert.strictEqual(c.port, 1);
	assert.strictEqual(c.rate, RATE);
}
const all = new Float32Array(chunks.reduce((n, c) => n + c.samples.length, 0));
chunks.reduce((off, c) => (all.set(c.samples, off), off + c.samples.length), 0);
assert.strictEqual(all.length, 2 * FRAMES * OUTPUTS);
for (let i = 0; i < FRAMES * OUTPUTS; i++) {
	const s = Math.sin(2 * Math.PI * (i % FRAMES) / 64);
	const left = Math.round(8192 * s) / 32768 * (i < 8 * FRAMES ? 1 : 0.5);
	const right = Math.round(4096 * s) / 32768;
	assert.ok(Math.abs(all[2 * i] - left) < 1e-6, `left sample ${i}: ${all[2 * i]} vs ${left}`);
	assert.ok(Math.abs(all[2 * i + 1] - right) < 1e-6, `right sample ${i}: ${all[2 * i + 1]} vs ${right}`);
}
const [outputs, frames, ports] = m.audioStats().split('/').map(Number);
assert.deepStrictEqual([outputs, frames, ports], [OUTPUTS, FRAMES * OUTPUTS, 0], 'stats after Close');
console.log(`OK: ${OUTPUTS} outputs, ${all.length / 2} frames in ${chunks.length} chunks over ${elapsed.toFixed(1)} ms, volume change applied, INVALID_PORT for a closed port`);
