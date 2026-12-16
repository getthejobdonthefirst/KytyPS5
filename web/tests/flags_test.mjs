// Runs guest/flags_test.elf (made by guest/make_flags_test.py), which reads every condition code
// with jcc, setcc and cmov right after cmp, sub, add, and, or, xor, test, inc and dec at each
// width, and checks the results against the flags worked out in C (checked on a real CPU). The
// translator works such conditions out from the instruction's operands when nothing else reads
// the flags; this checks that against the interpreter's flags. Runs once with the translator and
// once with the interpreter alone.
//
// Usage: node web/tests/flags_test.mjs

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/flags_test.elf');

function readString(m, addr) {
  let s = '';
  for (;;) {
    const chunk = m.readGuest(addr + s.length, 256);
    const end = chunk.indexOf(0);
    s += new TextDecoder().decode(chunk.subarray(0, end < 0 ? chunk.length : end));
    if (end >= 0) return s;
  }
}

for (const jit of [true, false]) {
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
  const mode = jit ? 'translator' : 'interpreter';
  const last = out.trim().split('\n').pop();
  assert.match(last, /^flags: \d+ checks, 0 wrong$/, `${mode}:\n${out}`);
  let translated = '';
  if (jit) {
    const p = m.jitProfile(0);
    const share = p.translated / Math.max(p.translated + p.interpreted, 1);
    assert.ok(share > 0.8, `only ${(100 * share).toFixed(1)}% of the instructions ran translated`);
    translated = `, ${(100 * share).toFixed(1)}% of the instructions translated`;
  }
  console.log(`OK: ${last.slice(7)} (${mode}${translated}, ${Date.now() - start} ms)`);
}
