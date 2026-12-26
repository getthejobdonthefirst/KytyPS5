// Checks the order of a command buffer's memory commands among its dispatches (WRITE_DATA, DMA_DATA,
// COPY_DATA, fences), as the page has it with a GPU: recorded among the draws, held for the draws
// after them, and carried out, with the fences between them, once the shaders before them have
// written their results. Then what the command processor itself reads while they wait (waits,
// COND_EXEC, predication and occlusion queries). guest/make_order_test.py's program submits the
// command buffers; there is no WebGPU here, so no dispatch runs (browser_draw_test.mjs has that).
//
// Usage: python3 web/guest/make_order_test.py /tmp/ordertest && node web/tests/order_test.mjs /tmp/ordertest

import fs from 'fs';
import path from 'path';
import assert from 'assert';
const here = new URL('.', import.meta.url).pathname;
const { default: factory } = await import(process.env.KYTY_WEB_JS || here + '../../_Build/web/kyty_web.js');
const elf = fs.readFileSync(path.join(process.argv[2] || '/tmp/ordertest', 'eboot.bin'));

const DATA = 0x800002000, BUFFERS = DATA + 0x600;
const PACKET = DATA + 0x40, LABEL = DATA + 0x60, FLAG = DATA + 0x68, MORE = DATA + 0x70, DCB = DATA + 0x200;
const [IN, A, B, C, D] = [0, 1, 2, 3, 4].map((i) => BUFFERS + 0x100 * i);
const DISPATCH = 1, MEMORY = 2;

async function start(deferral) {
	const m = await factory({ print: () => {}, printErr: () => {} });
	m.FS.mkdirTree('/app0');
	m.FS.writeFile('/app0/eboot.bin', elf);
	const r = JSON.parse(m.loadGuest('/app0/eboot.bin'));
	assert.ok(r.ok, r.error);
	if (deferral) m.setGpuFenceDeferral(true);
	return m;
}
const words = (m, address, count = 1) => [...new Uint32Array(m.readGuest(address, count * 4).slice().buffer)];
const word = (m, address) => words(m, address)[0];
const write = (m, address, values) => m.writeGuest(address, new Uint8Array(Uint32Array.from(values).buffer));
const run = (m) => m.runGuest(1e6);
const exitCode = (m) => { assert.strictEqual(m.hleIndex(), 4); return m.hleArg(0); };
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));

// --- Without a GPU, everything happens as the commands are read ---
{
	const m = await start(false);
	assert.strictEqual(run(m), 1);
	assert.strictEqual(exitCode(m), 0);
	assert.deepStrictEqual(m.takeDraws().map((d) => d.kind), range(10, () => DISPATCH));
	assert.deepStrictEqual([word(m, IN), word(m, IN + 4), word(m, FLAG), word(m, LABEL)], [1000, 11, 1, 1]);
}

const m = await start(true);
assert.strictEqual(run(m), 0, 'the program waits for the flag');
let draws = m.takeDraws(), batch = m.drawBatch();
assert.strictEqual(word(m, IN), 1000, 'with nothing before it, a write happens at once');
assert.deepStrictEqual(draws.map((d) => d.kind), [DISPATCH, MEMORY, DISPATCH, MEMORY, MEMORY, DISPATCH, DISPATCH, MEMORY, DISPATCH, MEMORY,
	DISPATCH, DISPATCH, DISPATCH, MEMORY, MEMORY, DISPATCH, DISPATCH, MEMORY]);
const [, copy, , fill, seven, , , nine, , table] = draws, flag = draws.at(-1);
assert.deepStrictEqual([copy.dst, copy.src, copy.size, copy.fill], [B, A, 256, 0]);
assert.deepStrictEqual([fill.dst, fill.src, fill.size, fill.fill, fill.value], [A, 0, 128, 1, 0]);
assert.deepStrictEqual([seven.dst, seven.size, seven.fill, seven.value], [IN + 4, 4, 1, 7]);
assert.strictEqual(word(m, IN + 4), 10, 'the rest waits');

// While the page encodes the draws after them, those find what the commands write; the program doesn't.
write(m, A, range(64, (i) => i + 1));
for (const d of [fill, seven, nine, table, flag]) assert.ok(m.holdGpuMemoryOp(d.op));
assert.deepStrictEqual([word(m, A), word(m, A + 124), word(m, A + 128), word(m, IN + 4), word(m, FLAG)], [0, 0, 33, 9, 1]);
assert.deepStrictEqual([...m.gpuMemoryOpData(seven.op)], [7, 0, 0, 0]);
assert.strictEqual(m.gpuMemoryOpData(fill.op).length, 128);
m.releaseGpuMemoryOps();
assert.deepStrictEqual([word(m, A), word(m, A + 124), word(m, IN + 4), word(m, FLAG)], [1, 32, 10, 0]);
assert.strictEqual(run(m), 0, 'and waits on');
// The GPU's results are there. A copy of them comes with its bytes; carrying one out carries out
// those before it.
m.runGpuMemoryOp(copy.op, Uint8Array.from({ length: 256 }, (_, i) => i));
assert.deepStrictEqual([word(m, B), word(m, A), word(m, IN + 4)], [0x03020100, 1, 10]);
m.runGpuMemoryOp(flag.op, null);
assert.deepStrictEqual([word(m, A), word(m, A + 128), word(m, IN + 4), word(m, FLAG), word(m, LABEL)], [0, 33, 11, 1, 0]);
write(m, C + 20, [77]);
assert.strictEqual(run(m), 0, 'the program waits for the label');

// Next, a command buffer of our own (the program submits it once this batch is done).
const pm4 = (op, body, predicated = 0) => [(3 << 30 | (body.length - 1) << 16 | op << 8 | predicated) >>> 0, ...body];
const at = (address) => [address % 2 ** 32, Math.floor(address / 2 ** 32)];
const writeData = (address, values, predicated) => pm4(0x37, [0x500, ...at(address), ...values], predicated);
const dma = (dst, src, size, selectors = 3 << 20 | 3 << 29) => pm4(0x50, [selectors, ...at(src), ...at(dst), size]);
const copyData = (dst, src, control) => pm4(0x40, [control, ...at(src), ...at(dst)]);
const releaseMem = (address, value) => pm4(0x49, [0x14, 1 << 29, ...at(address), value, 0, 0]);
const waitMem = (address, value) => pm4(0x3c, [0x13, ...at(address), value, 0xffffffff, 0x10]);
const dispatch = (predicated) => pm4(0x15, [1, 1, 1, 1], predicated);
const next = (...packets) => {
	const dcb = [...packets, writeData(FLAG, [1]), releaseMem(LABEL, 1)].flat();
	assert.ok(dcb.length <= 256);
	write(m, DCB, dcb);
	write(m, PACKET + 8, [dcb.length]);
	write(m, MORE, [1]);
	m.completeDrawBatch(batch);
	assert.strictEqual(run(m), 0);
	draws = m.takeDraws();
	batch = m.drawBatch();
	return draws.map((d) => d.kind);
};
const complete = () => m.completeDrawBatch(batch);

// The command processor reads memory as the commands before leave it, though nothing is written yet.
const [X, Y, Z] = [D, D + 16, D + 32];
write(m, D, range(64, () => 0));
write(m, A, range(64, (i) => 100 + i));
assert.deepStrictEqual(next(
	dispatch(),
	writeData(X, [5]), waitMem(X, 5), copyData(Y, X, 2 | 2 << 8), writeData(X, [6]), waitMem(X, 6), // a copy keeps what it found
	writeData(X + 4, [1]), pm4(0x22, [...at(X + 4), 0, 5]), writeData(Z, [0xa]), // COND_EXEC: 5 dwords, if not 0
	writeData(X + 4, [0]), pm4(0x22, [...at(X + 4), 0, 5]), writeData(Z + 4, [0xb]),
	releaseMem(X + 8, 0x11), waitMem(X + 8, 0x11), copyData(Y + 4, X + 8, 2 | 2 << 8), // a fence's label
	dma(B, A, 64), writeData(A, [1, 2, 3]), dma(B + 64, B, 32), waitMem(B + 64, 100), // a copy of a copy
	dma(B + 128, 0x12345678, 8, 3 << 20 | 2 << 29), dma(B + 136, 0x77, 4, 2 << 29), // fills, L2 and not
	copyData(B + 144, 0x1122334455, 5 | 2 << 8 | 1 << 16), // 64 bits of the packet's own
	dma(B + 160, A, 32, 2 << 20 | 3 << 29), // nowhere: a prefetch
	pm4(0x8e, [80, ...at(D + 128), 0]), // GET_LOD_STATS
), [DISPATCH, ...range(16, () => MEMORY)]);
assert.deepStrictEqual([word(m, X), word(m, Y), word(m, B)], [0, 0, 0x03020100], 'nothing is written yet');
complete();
assert.deepStrictEqual(words(m, D, 12), [6, 0, 0x11, 0, 5, 0x11, 0, 0, 0xa, 0, 0, 0]);
assert.deepStrictEqual(words(m, A, 4), [1, 2, 3, 103]);
assert.deepStrictEqual(words(m, B, 16), range(16, (i) => 100 + i));
assert.deepStrictEqual(words(m, B + 64, 8), range(8, (i) => 100 + i));
assert.deepStrictEqual(words(m, B + 128, 3), [0x12345678, 0x12345678, 0x77]);
assert.deepStrictEqual(words(m, B + 144, 2), [0x22334455, 0x11]);
assert.deepStrictEqual(words(m, B + 160, 1), [0x2b2a2928 + 0x04040404 * 30]);
assert.deepStrictEqual([word(m, D + 128), ...words(m, D + 192, 4)], [1, 0, 15 << 24, 1 << 24, 15 << 24]);

// Occlusion queries: every draw counts as visible. SET_PREDICATION skips packets with the predicate
// bit by a query (kind 1) or a value (kind 3); 0x100 has them run if it isn't 0.
const query = (address) => pm4(0x46, [0x139, ...at(address)]);
const predicate = (kind, address, run) => pm4(0x20, [kind << 16 | run, ...at(address)]);
write(m, D, range(64, () => 0));
write(m, C, range(64, () => 0));
assert.deepStrictEqual(next(
	query(C), dispatch(), query(C + 8),
	predicate(1, C, 0x100), dispatch(1), writeData(X, [1], 1),
	predicate(1, C, 0), dispatch(1), writeData(X + 4, [1], 1), writeData(Z, [1]),
	predicate(3, Z, 0x100), dispatch(1),
	predicate(3, Y, 0x100), dispatch(1), dispatch(),
	predicate(0, 0, 0), dispatch(1),
), [DISPATCH, DISPATCH, MEMORY, MEMORY, DISPATCH, DISPATCH, DISPATCH, MEMORY]);
assert.deepStrictEqual([word(m, C + 4) >>> 31, word(m, C + 12) >>> 31], [1, 0], 'the second result waits for the draw before it');
complete();
assert.deepStrictEqual([word(m, X), word(m, X + 4), word(m, Z)], [1, 0, 1]);
for (let i = 0; i < 16; i++) {
	const [begin, beginHigh, end, endHigh] = words(m, C + 16 * i, 4);
	assert.deepStrictEqual([end, beginHigh, endHigh], [begin + 1, 0x80000000, 0x80000000]);
}
assert.strictEqual(run(m), 1);
assert.strictEqual(exitCode(m), 0x80000000, 'a query result, at C + 20 when the program saw the flag');
console.log('OK: memory commands, fences and queries in order with the dispatches around them');
