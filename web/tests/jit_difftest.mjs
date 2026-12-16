// Runs a guest twice in lockstep, once with the x86-64 to WebAssembly translator and once with
// the plain interpreter, and compares registers, rip, flags and ymm registers after every
// translated block.
//
// Usage: node web/tests/jit_difftest.mjs [guest.elf] [flag mask] [max steps]
// MAX_BLOCK=1 translates one instruction per block, which pinpoints a wrong translation.
// Build first (see web/README.md). KYTY_WEB_JS overrides the path to kyty_web.js.

import fs from 'fs';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(process.argv[2] || here + '../guest/demo.elf');
// Flag bits to compare (all by default). Translated code is told to compute every flag result,
// also ones it would skip because a later instruction overwrites them, since a block can stop
// before that instruction for the interpreter to run one. rdtsc reads the host clock, so guests
// that use it can't be compared. LIVE_FLAGS=1 lets translated code skip the flags no later
// instruction reads, as it normally does, and compares no flags: a flag it skipped wrongly shows
// up as a branch going the other way.
const LIVE_FLAGS = !!process.env.LIVE_FLAGS;
const FLAG_MASK = LIVE_FLAGS ? 0n : BigInt(process.argv[3] || '0xffffffff');
async function make(jit) { const m = await factory(); m.FS.writeFile('/g.elf', elf); const r = JSON.parse(m.loadGuest('/g.elf')); if (!r.ok) throw r.error; m.setJit(jit); m.setJitPreciseFlags(LIVE_FLAGS ? 0 : 1); if (process.env.MAX_BLOCK) m.setJitMaxBlock(+process.env.MAX_BLOCK); return m; }
const A = await make(true), B = await make(false);
let hleCalls = 0, steps = 0, frames = 0;
function hle(m, isA) {
  const i = m.hleIndex(); let ret = 0;
  if (i === 2) ret = (isA ? hleCalls : hleCalls) * 16000; if (i === 3) ret = (hleCalls >> 4) & 31;
  if (i === 1 && isA) frames++;
  m.hleReturn(ret);
}
const st = (m) => m.guestState();
const names = 'rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15 rip flags'.split(' ');
for (let i = 0; i < 16; i++) names.push(`xmm${i}.lo`, `xmm${i}.hi`);
for (let i = 0; i < 16; i++) names.push(`ymm${i}.upper.lo`, `ymm${i}.upper.hi`);
const MAXSTEPS = +(process.argv[4] || 3000000);
while (steps < MAXSTEPS && frames < 6) {
  const before = A.guestInstructions(); const ipBefore = A.guestIp();
  const sa = A.runGuest(1); const n = A.guestInstructions() - before;
  const sb = B.runGuest(Math.max(n, 1));
  const a = st(A), b = st(B);
  let bad = [];
  for (let k = 0; k < names.length; k++) { let x = BigInt(a[k]), y = BigInt(b[k]); if (k === 17) { x &= FLAG_MASK; y &= FLAG_MASK; } if (x !== y) bad.push(`${names[k]} jit=${a[k]} interp=${b[k]}`); }
  if (bad.length || sa !== sb) { console.log(`MISMATCH after block at ${ipBefore} (${n} insns, ${A.guestInstructions()} in all), status jit=${sa} interp=${sb}:\n  ` + bad.join('\n  ')); process.exit(1); }
  if (sa === 2) { console.log('both faulted', A.faultInfo()); break; }
  if (sa === 1) { hleCalls++; hle(A, true); hle(B, false); }
  steps++;
}
console.log(`OK: ${steps} steps, ${A.guestInstructions()} instructions, ${frames} frames, ${A.jitBlocks()} translated blocks`);
