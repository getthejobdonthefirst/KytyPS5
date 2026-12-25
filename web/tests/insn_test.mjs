// Runs the cases of guest/make_insn_test.py (every form of the x86 instructions games use, and random
// sequences of them) in the interpreter and in the translator, and compares the registers, flags and
// memory they leave with those of a real CPU (insn_expected.txt.gz, written by
// guest/build_insn_test.sh).
//
// Usage: node insn_test.mjs [interpreter|translator] [case number]
//   With a case number it prints that case round by round, like build_insn_test.sh <case number>.
import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import { fileURLToPath } from 'url';

const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const { default: factory } = await import(process.env.KYTY_WEB_JS || path.join(web, '../_Build/web/kyty_web.js'));
const elf = zlib.gunzipSync(fs.readFileSync(path.join(web, 'guest/insn_test.elf.gz')));
const expected = zlib.gunzipSync(fs.readFileSync(path.join(web, 'tests/insn_expected.txt.gz'))).toString()
  .trim().split('\n').map((l) => ({ hash: l.slice(0, 16), name: l.slice(17) }));

async function run(translate, only) {
  const m = await factory();
  m.FS.writeFile('/insn_test.elf', elf);
  const loaded = JSON.parse(m.loadGuest('/insn_test.elf'));
  if (!loaded.ok) throw new Error(loaded.error);
  // The program that compares the cases is always translated: only the cases are left to the
  // interpreter, which is several times slower.
  m.setJit(true);
  let out = '';
  for (;;) {
    const state = m.runGuest(50e6);
    if (state === 2) throw new Error('crash: ' + JSON.stringify(m.faultInfo()));
    if (state !== 1) continue;
    const call = m.hleIndex();
    if (call === 4) return out;
    if (call !== 0) throw new Error('unexpected call ' + call);
    const line = m.readGuestString(m.hleArg(0)), code = line.match(/^code (\w+) (\w+) only (\w+)/);
    if (code) {
      const [start, end, address] = code.slice(1).map((x) => parseInt(x, 16));
      if (!translate) m.setJitExclude(start, end);
      if (only !== undefined) m.writeGuest(address, new Uint8Array(new Int32Array([only]).buffer));
    } else {
      out += line;
    }
    m.hleReturn(0);
  }
}

const [mode, number] = process.argv.slice(2);
let failed = 0;
for (const [name, translate] of [['interpreter', false], ['translator', true]]) {
  if (mode && mode !== name) continue;
  const start = performance.now(), out = await run(translate, number === undefined ? undefined : +number);
  if (number !== undefined) {
    console.log(expected[+number].name + '\n' + out);
    continue;
  }
  const hashes = out.trim().split('\n');
  const wrong = expected.map((e, i) => ({ ...e, i })).filter((e) => hashes[e.i] !== e.hash);
  for (const w of wrong.slice(0, 50)) console.log(`${name}: case ${w.i} differs from a real CPU: ${w.name}`);
  failed += wrong.length;
  console.log(`${name}: ${expected.length - wrong.length} of ${expected.length} cases match a real CPU ` +
    `(${((performance.now() - start) / 1000).toFixed(1)} s)`);
}
if (failed) process.exit(1);
if (number === undefined) console.log('OK');
