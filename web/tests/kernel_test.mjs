// Runs guest/kernel_test.elf, which calls the web build's libkernel functions by NID and checks
// their results (thread attributes, keys, read/write locks, semaphores, waiting on an address,
// timers, time zones, files and directories, mmap...). The program prints only failed checks,
// then "N checks, F failed" and "done". Runs once with the translator and once with the
// interpreter alone.
//
// Usage: node web/tests/kernel_test.mjs [system_test.elf]
//
// With an argument it runs that program from web/guest instead: system_test.elf checks the system
// libraries the same way.

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/' + (process.argv[2] || 'kernel_test.elf'));

for (const jit of [true, false]) {
  const m = await factory();
  m.FS.writeFile('/t.elf', elf);
  const r = JSON.parse(m.loadGuest('/t.elf'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  let out = '', code = null;
  const start = Date.now();
  while (code === null) {
    assert.ok(Date.now() - start < 120000, `timed out; output so far:\n${out}`);
    const status = m.runGuest(20e6);
    if (status === 2) assert.fail(`guest crashed: ${m.faultInfo()}\noutput so far:\n${out}`);
    if (status !== 1) continue;
    const index = m.hleIndex();
    if (index === 0) {
      out += m.readGuestString(m.hleArg(0));
    } else if (index === 4) {
      code = m.hleArg(0) | 0;
    } else if (index >= r.firstImport) {
      const [nid] = m.importInfo(index - r.firstImport);
      assert.fail(`the program called ${nid}, which the web build doesn't implement\noutput so far:\n${out}`);
    } else {
      assert.fail(`unexpected call ${index}`);
    }
    m.hleReturn(0);
  }
  const mode = jit ? 'translator' : 'interpreter';
  assert.ok(out.endsWith('done\n'), `no "done" (${mode}):\n${out}`);
  assert.strictEqual(code, 0, `failures (${mode}):\n${out}`);
  console.log(`OK: ${out.trim().split('\n').slice(-2, -1)[0]} (${mode}, ${Date.now() - start} ms)`);
}
