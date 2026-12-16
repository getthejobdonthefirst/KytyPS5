// Runs guest/jit_bench.elf (kernels typical of game code, built like PS5 code with clang -O2
// -march=znver2) once with the x86-64 to WebAssembly translator and once with the interpreter
// alone. Checks that every kernel's checksum agrees, and prints each kernel's time, the speed-up,
// the share of instructions that ran translated, and the instructions the translator left to the
// interpreter that ran most often. Timings on a shared machine vary from run to run: --runs=N
// runs each mode N times and keeps each kernel's best time.
//
// Usage: node web/tests/jit_bench.mjs [--jit-only] [--exits] [--runs=N] [top N]

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/jit_bench.elf');
const jitOnly = process.argv.includes('--jit-only');
const exits = process.argv.includes('--exits'); // count why translated code returns to the run loop
const topN = +(process.argv.filter((a) => !a.startsWith('--'))[2] || 25);
const runsArg = process.argv.find((a) => a.startsWith('--runs='));
const runs = Math.max(1, runsArg ? +runsArg.slice(7) || 1 : 1);

function readString(m, addr) {
  let s = '';
  for (;;) {
    const chunk = m.readGuest(addr + s.length, 256);
    const end = chunk.indexOf(0);
    s += new TextDecoder().decode(chunk.subarray(0, end < 0 ? chunk.length : end));
    if (end >= 0) return s;
  }
}

async function run(jit) {
  const m = await factory();
  m.FS.writeFile('/t.elf', elf);
  const r = JSON.parse(m.loadGuest('/t.elf'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  m.setJitExitStats(exits);
  let out = '', done = false;
  const t0 = process.hrtime.bigint();
  while (!done) {
    const status = m.runGuest(50e6);
    if (status === 2) assert.fail(`guest crashed (${jit ? 'translator' : 'interpreter'}): ${m.faultInfo()}\noutput so far:\n${out}`);
    if (status !== 1) continue;
    const index = m.hleIndex();
    let ret = 0;
    if (index === 0) out += readString(m, Number(BigInt(m.guestState()[7])));
    else if (index === 2) ret = Number((process.hrtime.bigint() - t0) / 1000n);
    else if (index === 4) done = true;
    else assert.fail(`unexpected call ${index}`);
    m.hleReturn(ret);
  }
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  const kernels = new Map();
  for (const line of out.trim().split('\n')) {
    const [name, sum, us] = line.split(' ');
    if (us !== undefined) kernels.set(name, { sum, us: +us });
  }
  return { m, kernels, ms, insns: m.guestInstructions() };
}

// The best of `runs` runs: each kernel's lowest time, and the lowest total.
async function best(jit) {
  let r = await run(jit);
  for (let i = 1; i < runs; i++) {
    const next = await run(jit);
    for (const [name, k] of next.kernels) {
      const kept = r.kernels.get(name);
      assert.strictEqual(k.sum, kept?.sum, `${name}: runs disagree`);
      kept.us = Math.min(kept.us, k.us);
    }
    r.ms = Math.min(r.ms, next.ms);
  }
  return r;
}

const a = await best(true);
const b = jitOnly ? null : await best(false);
const rows = [];
for (const [name, k] of a.kernels) {
  if (b) assert.strictEqual(k.sum, b.kernels.get(name)?.sum, `${name}: translator and interpreter disagree`);
  const ref = b?.kernels.get(name);
  rows.push(`${name.padEnd(14)} ${String(k.us).padStart(9)} us` + (ref ? ` ${String(ref.us).padStart(10)} us  x${(ref.us / Math.max(k.us, 1)).toFixed(2)}` : ''));
}
console.log(`kernel         translator` + (b ? `  interpreter  speed-up` : ''));
console.log(rows.join('\n'));
const p = a.m.jitProfile(topN);
const total = p.translated + p.interpreted;
console.log(`translator: ${(a.insns / 1e6).toFixed(1)}M instructions in ${a.ms.toFixed(0)} ms = ${(a.insns / a.ms / 1e3).toFixed(1)} MIPS, ` +
  `${((100 * p.translated) / Math.max(total, 1)).toFixed(1)}% of them translated, ${a.m.jitBlocks()} regions ` +
  `(${(a.m.jitCodeBytes() / 1024).toFixed(0)} KB of WebAssembly, ${a.m.jitCompileMs().toFixed(1)} ms translating), ` +
  `${(a.m.jitCalls() / 1e6).toFixed(2)}M calls into them (${(p.translated / Math.max(a.m.jitCalls(), 1)).toFixed(0)} instructions per call)`);
if (exits) console.log('returns to the run loop: ' + Object.entries(a.m.jitExitStats()).map(([k, v]) => `${k} ${v}`).join(', '));
if (b) console.log(`interpreter: ${(b.insns / 1e6).toFixed(1)}M instructions in ${b.ms.toFixed(0)} ms = ${(b.insns / b.ms / 1e3).toFixed(1)} MIPS`);
const byMnemonic = new Map();
for (const e of p.top) {
  const mn = e.text.split(/\s+/)[0];
  byMnemonic.set(mn, (byMnemonic.get(mn) || 0) + e.count);
}
console.log('interpreted most often (by mnemonic): ' +
  ([...byMnemonic].sort((x, y) => y[1] - x[1]).map(([k, v]) => `${k} ${v}`).join(', ') || 'none (only cold code and early exits)'));
for (const e of p.top) console.log(`  ${String(e.count).padStart(8)}  ${e.ip}  ${e.text}`);
console.log(`OK: ${a.kernels.size} kernels agree` + (b ? `, ${(b.ms / a.ms).toFixed(2)}x faster with the translator` : '') +
  (runs > 1 ? ` (best of ${runs} runs)` : ''));
