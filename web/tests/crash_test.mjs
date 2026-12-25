// Runs web/guest/crash_test.elf, which reads through a null pointer two calls deep, with the
// translator and with the interpreter, and checks the crash report the page shows: the fault,
// the calls that led there (each return address with the call before it), the code of those
// functions, the memory their registers point to, the crashed thread's own last system calls and
// the calls that failed.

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
  assert.match(report.disasm, /movzwl 0x30\(%rbx\)/, mode);
  // Count was called from Show, Show from _start: two calls, each the last instruction shown.
  assert.ok(report.callSites.length >= 2, `call sites (${mode}): ${JSON.stringify(report.callSites)}`);
  for (const site of report.callSites.slice(0, 2)) {
    assert.match(site, /^\[rsp\+0x[0-9a-f]+\] \S+: .*call\S* [^;]+$/, `call site (${mode}): ${site}`);
  }
  // The first call is to Count, which crashed a few instructions in (after its prologue).
  const target = BigInt(report.callSites[0].match(/call\S* (0x[0-9a-f]+)$/)?.[1] ?? 0);
  const rip = BigInt(report.rip);
  assert.ok(target <= rip && rip - target < 32n, `the first call goes to the function that crashed (${mode}): ${report.callSites[0]}`);
  // Its own last calls: the two sceKernelGetProcessTime calls.
  const own = report.threadCalls.map((c) => m.importInfo(c.import)[0]);
  assert.deepStrictEqual(own.slice(-2), ['4J2sUJmuHZQ', '4J2sUJmuHZQ'], `thread calls (${mode})`);
  // The code: Count up to the crash, then where Show called it and _start called Show.
  assert.strictEqual(report.code.length, 3, `functions (${mode}): ${report.code.map((f) => f.where)}`);
  const [count, show, start] = report.code;
  assert.ok(BigInt(count.start.match(/0x[0-9a-f]+/)[0]) === target, `the crashed function's start (${mode}): ${count.start}`);
  assert.match(count.lines[0], /^\+0x[0-9a-f]+: push %rbp; mov %rsp,%rbp; push %rbx/, mode);
  assert.match(count.lines.find((l) => l.startsWith('>> ')), /^>> \+0x[0-9a-f]+: movzwl 0x30\(%rbx\),%eax$/, mode);
  const goes = (f, to) => f.lines[f.lines.findIndex((l) => l.startsWith('>> ')) - 1].endsWith(`call +${to.start.replace(/.*\+/, '')}`);
  assert.ok(goes(show, count), `Show calls Count (${mode}):\n${show.lines.join('\n')}`);
  assert.ok(goes(start, show), `_start calls Show (${mode}):\n${start.lines.join('\n')}`);
  // The holder is only in the rbx that Count saved for Show.
  const holder = report.objects.find((l) => l.includes('"scoreboard"'));
  assert.match(holder ?? '', /\(rbx 1 up\).*: .*"scoreboard", 0, 0x7/, `the holder (${mode}): ${JSON.stringify(report.objects)}`);
  assert.match(report.locals[0], /^0x[0-9a-f]+ \(rsp/, mode);
  // The file it could not open.
  const failed = m.failedCalls();
  assert.deepStrictEqual(failed.map((f) => [m.importInfo(f.import)[0], f.result, f.count, f.note]),
    [['1G3lF1Gg1k8', '0x80020002', 3, '/app0/no_such_file.dat']], `failed calls (${mode})`);
  assert.match(failed[0].caller, /^t\.elf\+0x/, mode);
  console.log(`OK (${mode}): ${report.disasm}; ${report.callSites.length} calls that led there, ` +
    `first ${report.callSites[0]}; ${own.length} calls of its own, ${failed.length} failed; the code of ${report.code.length} functions`);
}
