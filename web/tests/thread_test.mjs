// Runs guest/make_thread_test.py's program: two guest threads increment a shared counter under a
// mutex (yielding inside the critical section), signal a condition variable and are joined.
//
// Usage: python3 web/guest/make_thread_test.py /tmp/threadtest && node web/tests/thread_test.mjs /tmp/threadtest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/threadtest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
for (const jit of [false, true]) {
  const m = await factory();
  m.FS.mkdirTree('/app0');
  m.FS.writeFile('/app0/eboot.bin', fs.readFileSync(path.join(dir, 'eboot.bin')));
  const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
  assert.ok(r.ok, r.error);
  m.setJit(jit);
  let status, rounds = 0;
  do { status = m.runGuest(1e6); rounds++; } while (status === 0 && rounds < 1000);
  assert.strictEqual(status, 1);
  assert.strictEqual(m.hleIndex(), 4, 'main returned to the exit stub');
  const s = m.guestState().map(BigInt);
  assert.strictEqual(s[3], 200n, 'counter: no lost updates');
  assert.strictEqual(s[12], 10n, 'thread 1 return value');
  assert.strictEqual(s[13], 20n, 'thread 2 return value');
  assert.strictEqual(s[14], 2n, 'both threads signalled');
  console.log(`OK${jit ? ' (JIT)' : ''}: 2 threads, counter 200, ${m.hleCalls()} system calls`);
}
