// Runs guest/cpu_ext_test.elf, which exercises the instructions Blink lacked (MOVBE, BMI1, F16C,
// AES-NI, SHA, CLZERO, MONITORX, MWAITX; see web/blink_overrides/kyty_ops.c), and compares what it
// prints with tests/cpu_ext_expected.txt: the same program's output on a real CPU. Runs once with
// the translator and once with the interpreter alone.
//
// To regenerate the expected output on a CPU with F16C, AES, VAES, SHA, BMI1 and MOVBE:
//   clang -O1 -DNATIVE -mno-red-zone web/guest/cpu_ext_test.c -o /tmp/cpu_ext && /tmp/cpu_ext > web/tests/cpu_ext_expected.txt
//
// Usage: node web/tests/cpu_ext_test.mjs

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/cpu_ext_test.elf');
const expected = fs.readFileSync(here + 'cpu_ext_expected.txt', 'utf8');

function readString(m, addr) {
  let s = '';
  for (;;) {
    const chunk = m.readGuest(addr + s.length, 256);
    const end = chunk.indexOf(0);
    s += new TextDecoder().decode(chunk.subarray(0, end < 0 ? chunk.length : end));
    if (end >= 0) return s;
  }
}

for (const jit of (process.env.JIT_ONLY ? [process.env.JIT_ONLY === "1"] : [true, false])) {
  const m = await factory();
  m.FS.writeFile('/t.elf', elf);
  const r = JSON.parse(m.loadGuest('/t.elf'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  let out = '', done = false;
  const start = Date.now();
  while (!done) {
    const status = m.runGuest(50e6);
    if (status === 2) assert.fail(`guest crashed: ${m.faultInfo()}\noutput so far:\n${out}`);
    if (status !== 1) continue;
    const index = m.hleIndex();
    if (index === 0) out += readString(m, Number(BigInt(m.guestState()[7])));
    else if (index === 4) done = true;
    else assert.fail(`unexpected call ${index}`);
    m.hleReturn(0);
  }
  const got = out.split('\n'), want = expected.split('\n');
  for (let i = 0; i < Math.max(got.length, want.length); i++) {
    assert.strictEqual(got[i], want[i], `line ${i + 1} (${jit ? 'translator' : 'interpreter'})`);
  }
  console.log(`OK: ${want.length - 2} instruction checks match the real CPU (${jit ? 'translator' : 'interpreter'}, ${Date.now() - start} ms)`);
}
