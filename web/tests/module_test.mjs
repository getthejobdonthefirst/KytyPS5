// Runs guest/make_module_test.py's program: a semaphore and an event flag between two threads,
// then sceKernelLoadStartModule on a module whose initializer returns 5, and a call into that
// module through an import that resolves only once it is loaded; the call reads the module's TLS.
//
// Usage: python3 web/guest/make_module_test.py /tmp/moduletest && node web/tests/module_test.mjs /tmp/moduletest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/moduletest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.mkdirTree('/app0/sce_module');
m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
m.FS.writeFile('/app0/sce_module/libfoo.prx', fs.readFileSync(path.join(dir, 'sce_module/libfoo.prx')));
const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
assert.ok(r.ok, r.error);
assert.strictEqual(r.modules.length, 1, 'libfoo is only loaded when the program asks');
let status, rounds = 0;
do { status = m.runGuest(1e6); rounds++; } while (status === 0 && rounds < 1000);
assert.strictEqual(status, 1);
assert.strictEqual(m.hleIndex(), 4, 'main returned to the exit stub');
const s = m.guestState().map(BigInt);
assert.strictEqual(s[14], 4n, 'event flag pattern seen by the waiter');
assert.strictEqual(s[12], 2n, 'module handle');
assert.strictEqual(s[3], 5n, "module initializer's result in *res");
assert.strictEqual(s[13], 0x5555n, "foo, linked after the load, returns libfoo's own TLS variable");
console.log('OK: semaphore, event flag, sceKernelLoadStartModule, relinking and module TLS');
