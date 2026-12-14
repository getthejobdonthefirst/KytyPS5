// Loads guest/import_test.elf (a hand-made PS5-style executable, see guest/make_import_test.py)
// and checks relocations and import traps: the program must stop at sceKernelUsleep(1000), then
// at a made-up function, with the RELATIVE-relocated pointer in rax.
//
// Usage: node web/tests/import_test.mjs   (KYTY_WEB_JS overrides the path to kyty_web.js)

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const m = await factory();
m.FS.writeFile('/g.elf', fs.readFileSync(here + '../guest/import_test.elf'));
const r = JSON.parse(m.loadGuest('/g.elf'));
console.log(r);
assert.ok(r.ok, r.error);
assert.strictEqual(r.imports, 2);
assert.strictEqual(r.unsupportedRelocations, 0);
const base = BigInt(r.base);

assert.strictEqual(m.runGuest(1000), 1);
assert.strictEqual(m.hleIndex(), r.firstImport);
assert.deepStrictEqual(m.importInfo(0), ['1jfXLRVzisc', 'libkernel', 'libkernel']);
assert.strictEqual(m.hleArg(0), 1000);
m.hleReturn(0);

assert.strictEqual(m.runGuest(1000), 1);
assert.strictEqual(m.hleIndex(), r.firstImport + 1);
assert.deepStrictEqual(m.importInfo(1), ['AAAAAAAAAAA', 'libSceMadeUp', 'libkernel']);
assert.strictEqual(BigInt(m.guestState()[0]), base + 0x1000n, 'rax should hold the relocated pointer');
m.hleReturn(0);

assert.strictEqual(m.runGuest(1000), 1);
assert.strictEqual(m.hleIndex(), 4, 'returning from the entry point reaches the exit stub');
console.log('OK: loaded at', r.base, 'with', r.imports, 'imports');
