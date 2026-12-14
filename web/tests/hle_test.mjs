// Runs guest/make_hle_test.py's fake game, which calls the web build's own libkernel functions
// (src/hle_kernel.cpp): flexible memory, file open/read from /app0, pthread_once and __error.
//
// Usage: python3 web/guest/make_hle_test.py /tmp/hletest && node web/tests/hle_test.mjs /tmp/hletest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/hletest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.mkdirTree('/app0');
for (const f of ['eboot.bin', 'hello.txt']) m.FS.writeFile('/app0/' + f, fs.readFileSync(path.join(dir, f)));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
for (let i = 0; i < r.imports; i++) assert.strictEqual(m.importInfo(i)[3], true, `import ${i} has a web handler`);

assert.strictEqual(m.runGuest(1e6), 1);
assert.strictEqual(m.hleIndex(), 4, 'the program ran to the end');
const s = m.guestState().map(BigInt);
const [rbx, r12, r13, r14, r15] = [s[3], s[12], s[13], s[14], s[15]];
assert.strictEqual(rbx, 0x55aan, 'flexible memory is mapped and writable');
assert.strictEqual(r12, 3n, 'first guest fd');
assert.strictEqual(r13, 16n, 'read 16 bytes');
assert.strictEqual(new TextDecoder().decode(m.readGuest(r.base === '0x800000000' ? 0x800002120 : 0, 16)), 'hello from app0\n');
assert.strictEqual(r14, 0n, 'pthread_once returns 0');
assert.strictEqual(new DataView(m.readGuest(0x800002110, 4).slice().buffer).getUint32(0, true), 1, 'once routine ran once');
assert.ok(r15 !== 0n, '__error returns an address');
assert.strictEqual(m.hleCalls(), 6);
console.log('OK:', m.hleCalls(), 'libkernel calls served in the browser');
