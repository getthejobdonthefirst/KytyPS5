// Runs guest/make_gpu_test.py's program, which submits a GPU command buffer, and checks the memory
// writes of its WRITE_DATA, DMA_DATA and RELEASE_MEM packets and the draw count.
//
// Usage: python3 web/guest/make_gpu_test.py /tmp/gputest && node web/tests/gpu_test.mjs /tmp/gputest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/gputest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4);
const view = (addr, n) => new DataView(m.readGuest(0x800000000 + addr, n).slice().buffer);
const DATA = 0x2000;
assert.strictEqual(view(DATA + 0x200, 8).getUint32(0, true), 0xcafef00d);
assert.strictEqual(view(DATA + 0x200, 8).getUint32(4, true), 0x12345678);
const fill = view(DATA + 0x240, 68);
for (let i = 0; i < 64; i += 4) assert.strictEqual(fill.getUint32(i, true), 0xabababab);
assert.strictEqual(fill.getUint32(64, true), 0x55667788, 'fill stops at 64 bytes, where the label starts');
assert.strictEqual(view(DATA + 0x280, 8).getBigUint64(0, true), 0x1122334455667788n);
const [submits, packets, draws] = m.gpuStats().split('/').map(Number);
assert.deepStrictEqual([submits, packets, draws], [1, 4, 1]);
console.log('OK: GPU command buffer processed:', m.gpuStats());
