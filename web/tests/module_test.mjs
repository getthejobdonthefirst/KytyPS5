// Runs guest/make_module_test.py's program: a semaphore and an event flag between two threads,
// then sceKernelLoadStartModule on a module whose initializer returns 5, and a call into that
// module through an import that resolves only once it is loaded; the call reads the module's TLS.
//
// The module is loaded four ways: copied into the browser's file system, left in the picked
// folder (a lazy file that is read whole when the program loads it), left there with the program
// asking for it by a path relative to the game folder, and left there as the game's own copy of a
// system module that sceSysmoduleLoadModule(0x115) loads (eboot_sysmodule.bin).
//
// Usage: python3 web/guest/make_module_test.py /tmp/moduletest && node web/tests/module_test.mjs /tmp/moduletest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const dir = process.argv[2] || '/tmp/moduletest';
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');

const eboot = fs.readFileSync(path.join(dir, 'eboot.bin'));
const module = fs.readFileSync(path.join(dir, 'sce_module/libfoo.prx'));
const SYSMODULE_PATH = '/app0/sce_module/libSceNpCppWebApi.prx';

// The program with its module path made relative to the game folder (same length, NUL padded).
function relativeEboot() {
	const abs = Buffer.from('/app0/sce_module/libfoo.prx\0');
	const at = eboot.indexOf(abs);
	assert.ok(at > 0, 'module path in the program');
	const copy = Buffer.from(eboot);
	copy.fill(0, at, at + abs.length);
	Buffer.from('sce_module/libfoo.prx\0').copy(copy, at);
	return copy;
}

async function run(variant) {
	const m = await factory({ print: (t) => prints.push(t) });
	const prints = [];
	const program = variant === 'relative' ? relativeEboot()
		: variant === 'sysmodule' ? fs.readFileSync(path.join(dir, 'eboot_sysmodule.bin')) : eboot;
	const modulePath = variant === 'sysmodule' ? SYSMODULE_PATH : '/app0/sce_module/libfoo.prx';
	m.FS.mkdirTree('/app0');
	m.FS.writeFile('/app0/eboot.bin', program);
	if (variant === 'copied') {
		m.FS.mkdirTree('/app0/sce_module');
		m.FS.writeFile(modulePath, module);
	} else {
		m.addLazyFile(modulePath, module.length);
	}
	const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
	assert.ok(r.ok, r.error);
	assert.strictEqual(r.modules.length, 1, 'libfoo is only loaded when the program asks');
	let status, rounds = 0, wholeReads = 0;
	for (;;) {
		status = m.runGuest(1e6);
		rounds++;
		if (status === 3) { // the module stayed in the picked folder: hand it over whole
			const [file, offset, length, whole] = m.pendingRead();
			assert.strictEqual(file, modulePath);
			assert.ok(whole, 'a module is read whole');
			assert.strictEqual(offset, 0);
			assert.strictEqual(length, module.length);
			m.ioBuffer(length).set(module.subarray(offset, offset + length));
			assert.ok(m.completeRead(length));
			wholeReads++;
			continue;
		}
		if (status !== 0 || rounds >= 1000) break;
	}
	assert.strictEqual(status, 1, `stopped with status ${status}: ${m.faultInfo()}\n${prints.join('\n')}`);
	assert.strictEqual(m.hleIndex(), 4, 'main returned to the exit stub');
	assert.strictEqual(wholeReads, variant === 'copied' ? 0 : 1, 'whole-file reads');
	if (variant !== 'copied') {
		assert.ok(m.FS.analyzePath(modulePath).exists, 'the module is in the file system now');
	}
	const s = m.guestState().map(BigInt);
	assert.strictEqual(s[14], 4n, 'event flag pattern seen by the waiter');
	if (variant === 'sysmodule') {
		assert.strictEqual(s[12], 0n, 'sceSysmoduleLoadModule result');
	} else {
		assert.strictEqual(s[12], 2n, 'module handle');
		assert.strictEqual(s[3], 5n, "module initializer's result in *res");
	}
	assert.strictEqual(s[13], 0x5555n, "foo, linked after the load, returns libfoo's own TLS variable");
	const report = m.crashReport();
	const load = report.calls.find((c) => c.note.endsWith('.prx') && !c.pending);
	assert.ok(load, 'the load is in the call history with its path');
	assert.strictEqual(load.note, variant === 'relative' ? 'sce_module/libfoo.prx' : modulePath);
	console.log(`OK (${variant}): semaphore, event flag, ${variant === 'sysmodule' ? 'sceSysmoduleLoadModule' : 'sceKernelLoadStartModule'}, relinking and module TLS`);
}

for (const variant of ['copied', 'lazy', 'relative', 'sysmodule']) await run(variant);
