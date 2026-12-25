// Runs guest/kernel_test.elf, which calls the web build's libkernel functions by NID and checks
// their results (thread attributes, keys, read/write locks, semaphores, waiting on an address,
// timers, time zones, files and directories, mmap...). The program prints only failed checks,
// then "N checks, F failed" and "done". Runs once with the translator and once with the
// interpreter alone.
//
// Usage: node web/tests/kernel_test.mjs [system_test.elf | ampr_test.elf | audio2_test.elf |
//                                         json_test.elf | np_test.elf | agc_test.elf |
//                                         videoout_test.elf | pad_test.elf | media_test.elf |
//                                         misc_test.elf | fiber_test.elf | big_memory_test.elf]
//
// With an argument it runs that program from web/guest instead: system_test.elf checks the system
// libraries the same way, ampr_test.elf the Ampr command buffers, audio2_test.elf AudioOut2 and
// Ajm (and the audio its ports played), json_test.elf Json2, np_test.elf the PSN libraries,
// agc_test.elf the Agc command-buffer builders and the command buffers the GPU emulator runs,
// videoout_test.elf VideoOut's ports, buffers, flips, events and output modes, pad_test.elf the
// controller, mouse and keyboard libraries. A program sets the controller the page would send by
// printing "@pad buttons lx ly rx ry l2 r2". Every program gets two game
// files, as the page would: /app0/mem.bin in the file system and /app0/lazy.bin, which stays
// "in the picked folder" and is read on demand. Reads the guest waits for are served right away;
// background reads (Ampr's) a slice later, so the guest runs on meanwhile.

import fs from 'fs';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(here + '../guest/' + (process.argv[2] || 'kernel_test.elf'));

// Byte i of either game file.
const content = (offset, length) => {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i++) {
    const at = offset + i;
    out[i] = (at * 131 + Math.floor(at / 256)) & 0xff;
  }
  return out;
};
const MEM_SIZE = 100000;
const LAZY_SIZE = (5 << 20) + 4321;

for (const jit of [true, false]) {
  const m = await factory();
  m.FS.writeFile('/t.elf', elf);
  m.FS.mkdirTree('/app0');
  m.FS.writeFile('/app0/mem.bin', content(0, MEM_SIZE));
  m.addLazyFile('/app0/lazy.bin', LAZY_SIZE);
  const lazyRead = (path, offset, length) => {
    assert.strictEqual(path, '/app0/lazy.bin');
    return content(offset, Math.max(0, Math.min(length, LAZY_SIZE - offset)));
  };
  let taken = [];
  const r = JSON.parse(m.loadGuest('/t.elf'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  let out = '', code = null;
  const start = Date.now();
  while (code === null) {
    assert.ok(Date.now() - start < 120000, `timed out; output so far:\n${out}`);
    // Background reads taken after the last slice get their data now.
    for (const [id, path, offset, length] of taken) {
      const bytes = lazyRead(path, offset, length);
      m.ioBuffer(bytes.length).set(bytes);
      assert.ok(m.completeBackgroundRead(id, bytes.length));
    }
    taken = [];
    const status = m.runGuest(20e6);
    for (let rd; (rd = m.takeBackgroundRead()); ) taken.push(rd);
    if (status === 2) assert.fail(`guest crashed: ${m.faultInfo()}\noutput so far:\n${out}`);
    if (status === 3) { // a read the guest waits for
      const [path, offset, length] = m.pendingRead();
      const bytes = lazyRead(path, offset, length);
      m.ioBuffer(bytes.length).set(bytes);
      m.completeRead(bytes.length);
      continue;
    }
    if (status !== 1) continue;
    const index = m.hleIndex();
    let ret = 0;
    if (index === 0) {
      const text = m.readGuestString(m.hleArg(0));
      if (text.startsWith('@pad ')) m.setPad(...text.slice(5).split(' ').map(Number));
      else if (text === '@jit-regions') ret = m.jitBlocks();
      else out += text;
    } else if (index === 4) {
      code = m.hleArg(0) | 0;
    } else if (index >= r.firstImport) {
      const [nid] = m.importInfo(index - r.firstImport);
      assert.fail(`the program called ${nid}, which the web build doesn't implement\noutput so far:\n${out}`);
    } else {
      assert.fail(`unexpected call ${index}`);
    }
    m.hleReturn(ret);
  }
  const mode = jit ? 'translator' : 'interpreter';
  assert.ok(out.endsWith('done\n'), `no "done" (${mode}):\n${out}`);
  assert.strictEqual(code, 0, `failures (${mode}):\n${out}`);
  if ((process.argv[2] || 'kernel_test.elf') === 'kernel_test.elf') {
    // The path it looked for that isn't there: twice (open, stat), in the report of what it does.
    const missing = m.activityReport().missingPaths;
    assert.ok(missing.some(([p, n]) => p === '/app0/not-there.bin' && n === 2), `missing paths (${mode}): ${JSON.stringify(missing)}`);
  }
  if (process.argv[2] === 'audio2_test.elf') {
    // The grains it played: (0.25, -0.5) from the channel port, (0, 0.5) from an object on the right.
    const chunks = m.takeAudio();
    const near = (a, b) => Math.abs(a - b) < 1e-3;
    const played = (left, right) => chunks.some((c) => c.rate === 48000 && c.samples.length >= 2 * 4800 &&
      near(c.samples[0], left) && near(c.samples[1], right) && near(c.samples[2 * 4799 + 1], right));
    assert.ok(played(0.25, -0.5), `no grain from the channel port (${mode})`);
    assert.ok(played(0, 0.5), `no grain from the object port (${mode})`);
  }
  console.log(`OK: ${out.trim().split('\n').slice(-2, -1)[0]} (${mode}, ${Date.now() - start} ms)`);
}
