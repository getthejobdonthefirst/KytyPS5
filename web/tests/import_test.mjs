// Loads guest/import_test.elf (a hand-made PS5-style executable, see guest/make_import_test.py)
// and checks relocations and import traps: the program calls sceKernelUsleep(1000), then stops
// at a made-up function, with the RELATIVE-relocated pointer in rax. sceKernelUsleep is served by
// the web build's own libkernel functions (src/hle_kernel.cpp).
//
// Usage: node web/tests/import_test.mjs   (KYTY_WEB_JS overrides the path to kyty_web.js)

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
// Runs until the guest stops for something other than its budget (sleeping threads give back
// the CPU with status 0, as when every thread waits for a frame).
function runUntilCall(m) {
  let status;
  do status = m.runGuest(1e6); while (status === 0);
  return status;
}
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.writeFile('/g.elf', fs.readFileSync(here + '../guest/import_test.elf'));
const r = JSON.parse(m.loadGuest('/g.elf'));
console.log(r);
assert.ok(r.ok, r.error);
assert.strictEqual(r.imports, 2);
assert.strictEqual(r.unsupportedRelocations, 0);
const base = BigInt(r.base);

// sceKernelUsleep is served inside the web build, so the first stop is the made-up function.
assert.deepStrictEqual(m.importInfo(0), ['1jfXLRVzisc', 'libkernel', 'libkernel', true]);
assert.strictEqual(runUntilCall(m), 1);
assert.strictEqual(m.hleIndex(), r.firstImport + 1);
assert.deepStrictEqual(m.importInfo(1), ['AAAAAAAAAAA', 'libSceMadeUp', 'libkernel', false]);
assert.strictEqual(m.hleCalls(), 1);
assert.strictEqual(BigInt(m.guestState()[0]), base + 0x1000n, 'rax should hold the relocated pointer');
m.hleReturn(0);

assert.strictEqual(runUntilCall(m), 1);
assert.strictEqual(m.hleIndex(), 4, 'returning from the entry point reaches the exit stub');
console.log('OK: loaded at', r.base, 'with', r.imports, 'imports');
