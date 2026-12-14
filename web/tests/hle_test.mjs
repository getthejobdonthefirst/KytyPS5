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
// Run twice: once with hello.txt in the in-memory file system, once with it left "in the picked
// folder", where the read stops with status 3 and JavaScript supplies the bytes.
for (const lazy of [false, true]) {
const m = await factory();
m.FS.mkdirTree('/app0');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
const hello = fs.readFileSync(path.join(dir, 'hello.txt'));
if (lazy) m.addLazyFile('/app0/hello.txt', hello.length);
else m.FS.writeFile('/app0/hello.txt', hello);
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
for (let i = 0; i < r.imports; i++) assert.strictEqual(m.importInfo(i)[3], true, `import ${i} has a web handler`);

let status = m.runGuest(1e6), waits = 0;
while (status === 3) {
  const [file, offset, length] = m.pendingRead();
  assert.strictEqual(file, '/app0/hello.txt');
  const chunk = hello.subarray(offset, offset + length);
  m.ioBuffer(chunk.length).set(chunk);
  assert.ok(m.completeRead(chunk.length));
  waits++;
  status = m.runGuest(1e6);
}
assert.strictEqual(waits, lazy ? 1 : 0);
assert.strictEqual(status, 1);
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
console.log('OK:', m.hleCalls(), 'libkernel calls served in the browser', lazy ? '(file read on demand)' : '');
}
