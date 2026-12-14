// Links guest/make_link_test.py's fake game: eboot.bin imports a function from
// sce_module/libc.prx, libc's initializer must run before the entry point, and the entry point
// reads thread-local storage through fs.
//
// Usage: python3 web/guest/make_link_test.py /tmp/linktest && node web/tests/link_test.mjs /tmp/linktest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
// Runs until the guest stops for something other than its budget (sleeping threads give back
// the CPU with status 0, as when every thread waits for a frame).
function runUntilCall(m) {
  let status;
  do status = m.runGuest(1e6); while (status === 0);
  return status;
}
const dir = process.argv[2] || '/tmp/linktest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.mkdirTree('/app0/sce_module');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
m.FS.writeFile('/app0/sce_module/libc.prx', fs.readFileSync(path.join(dir, 'sce_module/libc.prx')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
console.log(JSON.stringify(r));
assert.ok(r.ok, r.error);
assert.strictEqual(r.modules.length, 2);
assert.strictEqual(r.resolvedImports, 1);
assert.strictEqual(r.imports, 1);

assert.deepStrictEqual(m.importInfo(0), ['1jfXLRVzisc', 'libkernel', 'libkernel', true]);
assert.strictEqual(runUntilCall(m), 1);
assert.strictEqual(m.hleIndex(), 4, 'sceKernelUsleep is served by the web HLE, then the program exits');
assert.strictEqual(m.hleCalls(), 1);
const s = m.guestState().map(BigInt);
assert.strictEqual(s[3], 42n, 'libc init ran and the libc export was called');
assert.strictEqual(s[2], 0x1234n, 'TLS variable read through fs');
assert.ok(s[1] > 0n, 'fs:[0] holds the TCB');
console.log('OK: tcb', '0x' + s[1].toString(16));
