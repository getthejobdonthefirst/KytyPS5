// Runs guest/make_video_test.py's program: frames drawn by the CPU, shown through VideoOut, with a
// flip event queue and the controller.
//
// Usage: python3 web/guest/make_video_test.py /tmp/videotest && node web/tests/video_test.mjs /tmp/videotest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/videotest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
for (let i = 0; i < r.imports; i++) assert.ok(m.importInfo(i)[3], `import ${m.importInfo(i)} has a web handler`);
let frames = 0, status;
for (let rounds = 0; rounds < 100000; rounds++) {
  if (frames === 10) m.setPad(0x4000, 128, 128, 128, 128, 0, 0); // hold Cross from frame 10
  status = m.runGuest(1e6);
  if (status === 4) {
    const [w, h, rgba] = m.getFrame();
    assert.strictEqual(w, 320); assert.strictEqual(h, 180);
    const px = [...rgba.subarray(0, 4)];
    assert.deepStrictEqual(px, [0x40, frames >= 10 ? 255 : 0, (frames * 4) & 0xff, 255], `frame ${frames}`);
    frames++;
    continue;
  }
  if (status !== 0) break;
}
assert.strictEqual(status, 1);
assert.strictEqual(m.hleIndex(), 4, 'program finished');
assert.strictEqual(frames, 120);
console.log('OK: 120 frames presented, controller input seen');
