// Runs web/guest/crash_test.elf, which reads through a null pointer two calls deep, with the
// translator and with the interpreter, and checks the crash report the page shows: the fault,
// the calls that led there (each return address with the call before it) and the crashed thread's
// own last system calls.

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/crash_test.elf');

for (const jit of [true, false]) {
  const mode = jit ? 'translator' : 'interpreter';
  const m = await factory();
  m.FS.writeFile('/t.elf', elf);
  const r = JSON.parse(m.loadGuest('/t.elf'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  let status = 0;
  for (let i = 0; i < 1000 && status !== 2; i++) {
    status = m.runGuest(1e6);
    if (status === 1) assert.fail(`the program called ${m.hleIndex()} instead of crashing (${mode})`);
  }
  assert.strictEqual(status, 2, `no crash (${mode})`);
  const report = m.crashReport();
  assert.strictEqual(report.signal, 11, mode);
  assert.strictEqual(report.faultAddress, '0x30', mode);
  assert.match(report.disasm, /movzwl 0x30\(%rdi\)/, mode);
  // Count was called from Show, Show from _start: two calls, each the last instruction shown.
  assert.ok(report.callSites.length >= 2, `call sites (${mode}): ${JSON.stringify(report.callSites)}`);
  for (const site of report.callSites.slice(0, 2)) {
    assert.match(site, /^\[rsp\+0x[0-9a-f]+\] \S+: .*call\S* [^;]+$/, `call site (${mode}): ${site}`);
  }
  // The first call is to Count, which crashed a few instructions in (after its prologue).
  const target = BigInt(report.callSites[0].match(/call\S* (0x[0-9a-f]+)$/)?.[1] ?? 0);
  const rip = BigInt(report.rip);
  assert.ok(target <= rip && rip - target < 16n, `the first call goes to the function that crashed (${mode}): ${report.callSites[0]}`);
  // Its own last calls: the two sceKernelGetProcessTime calls.
  const own = report.threadCalls.map((c) => m.importInfo(c.import)[0]);
  assert.deepStrictEqual(own.slice(-2), ['4J2sUJmuHZQ', '4J2sUJmuHZQ'], `thread calls (${mode})`);
  console.log(`OK (${mode}): ${report.disasm}; ${report.callSites.length} calls that led there, ` +
    `first ${report.callSites[0]}; ${own.length} calls of its own`);
}
