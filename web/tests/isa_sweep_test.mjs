// Runs guest/isa_sweep.elf, which executes about 270 Zen 2 instructions once each, and checks that
// none of them stops the guest CPU, except the ud2 at the end. After a fault it reloads the
// program and starts from the next test (g_start).
//
// Usage: node web/tests/isa_sweep_test.mjs

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/isa_sweep.elf');

// Address of a symbol in the ELF's .symtab.
function symbol(buf, name) {
  const shoff = Number(buf.readBigUInt64LE(0x28)), shentsize = buf.readUInt16LE(0x3a), shnum = buf.readUInt16LE(0x3c);
  const sections = [...Array(shnum).keys()].map((i) => {
    const o = shoff + i * shentsize;
    return { type: buf.readUInt32LE(o + 4), offset: Number(buf.readBigUInt64LE(o + 0x18)), size: Number(buf.readBigUInt64LE(o + 0x20)), link: buf.readUInt32LE(o + 0x28) };
  });
  const symtab = sections.find((s) => s.type === 2);
  const strtab = sections[symtab.link];
  for (let o = symtab.offset; o < symtab.offset + symtab.size; o += 24) {
    const nameOff = strtab.offset + buf.readUInt32LE(o);
    if (buf.toString('latin1', nameOff, buf.indexOf(0, nameOff)) === name) return Number(buf.readBigUInt64LE(o + 8));
  }
  throw new Error(`no symbol ${name}`);
}
const gStart = symbol(elf, 'g_start');

for (const jit of [true, false]) {
  const m = await factory();
  m.FS.writeFile('/isa_sweep.elf', elf);
  const faults = [];
  let start = 0, names = 0, done = false;
  for (let round = 0; round < 300 && !done; round++) {
    assert.ok(JSON.parse(m.loadGuest('/isa_sweep.elf')).ok);
    m.setJit(jit);
    assert.ok(m.writeGuest(gStart, new Uint8Array(new Int32Array([start]).buffer)));
    let last = '', index = start - 1, status = 0;
    for (let k = 0; k < 100000; k++) {
      status = m.runGuest(1e6);
      if (status !== 1) {
        if (status !== 0) break;
        continue;
      }
      if (m.hleIndex() === 4) {
        done = true;
        break;
      }
      const text = m.readGuestString(m.hleArg(0)).trim();
      if (text !== 'done') {
        last = text;
        index++;
        names = Math.max(names, index + 1);
      }
      m.hleReturn(0);
    }
    if (done) break;
    const r = m.crashReport();
    faults.push(`${last}: signal ${r.signal}, bytes ${r.bytes}`);
    start = index + 1;
  }
  assert.ok(done, 'the sweep did not finish');
  assert.deepStrictEqual(faults.map((f) => f.split(':')[0]), ['ud2 (expected to fail)'], faults.join('\n'));
  console.log(`OK: ${names - 1} instructions ran (${jit ? 'translator' : 'interpreter'}), ud2 faulted as it should`);
}
