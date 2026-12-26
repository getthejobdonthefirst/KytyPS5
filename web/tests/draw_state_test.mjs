// Checks src/draw_state.mjs, which turns a draw's registers into WebGPU state, for what
// guest/make_state_test.py's pictures don't show: primitives with a last provoking vertex, 8 and
// 32-bit restart indices, viewports with depths WebGPU doesn't take, depth bias in a format's own
// steps, stencil operations and blending of targets with their channels in another order.
//
// Usage: node web/tests/draw_state_test.mjs

import assert from 'assert';
import * as state from '../src/draw_state.mjs';

const equal = (got, want, what) => assert.deepStrictEqual(got, want, what);

// --- Primitives ---
const expand = (type, indices, options) => {
	const made = state.expandPrimitives(type, indices, options);
	return made && [made.topology, ...made.indices];
};
const last = { provokingLast: true };
equal(expand(4, [0, 1, 2]), null, 'WebGPU draws triangle lists itself');
equal(expand(5, [0, 1, 2, 3]), ['triangle-list', 1, 2, 0, 2, 3, 0], 'a fan');
equal(expand(5, [0, 1, 2, 9, 3, 4, 5], { restart: 9 }), ['triangle-list', 1, 2, 0, 4, 5, 3], 'two fans');
equal(expand(19, [0, 1, 2, 3, 4]), ['triangle-list', 1, 2, 0, 2, 3, 0], 'a quad and a vertex too many');
equal(expand(18, [0, 1, 2]), ['line-strip', 0, 1, 2, 0], 'a line loop');
equal(expand(4, [0, 1, 2, 3, 4, 5], last), ['triangle-list', 2, 0, 1, 5, 3, 4], 'triangles from their last vertex');
equal(expand(6, [0, 1, 2, 3], last), ['triangle-list', 2, 0, 1, 3, 2, 1], 'a strip from the last vertices, all winding one way');
equal(expand(3, [0, 1, 2], last), ['line-list', 1, 0, 2, 1], 'a line strip from the last vertices');

const strip = { indexAddr: 1, primType: 6, resetControl: 1 };
equal(state.restartIndex({ ...strip, indexType: 0, resetIndex: 0xffffffff }), 0xffff, 'only the bits an index has count');
equal(state.restartIndex({ ...strip, indexType: 1, resetIndex: 0xffffffff }), 0xffffffff, '32-bit');
equal(state.restartIndex({ ...strip, indexType: 2, resetIndex: 0xff }), 0xff, '8-bit');
equal(state.restartIndex({ ...strip, resetControl: 3, indexType: 0, resetIndex: 0xffffffff }), -1, 'MATCH_ALL_BITS');
equal(state.restartIndex({ ...strip, primType: 4, indexType: 0, resetIndex: 0xffff }), -1, 'lists have no strips to restart');

// --- Viewport ---
const DX = 1 << 19, UNCLIPPED = 1 << 16;
const view = (viewport, clipControl = DX) => {
	const v = state.viewportState({ viewport, clipControl }, 64, 32), list = (a) => a && [...a].map((x) => x + 0); // no -0
	return v && { ...v, transform: list(v.transform), clip: list(v.clip) };
};
const whole = { x: 0, y: 0, width: 64, height: 32, minDepth: 0, maxDepth: 1, transform: null, clip: null };
equal(view([0, 0, 0, 0, 0, 0]), whole, 'never set');
equal(view([32, 32, -16, 16, 1, 0]), whole);
equal(view([0, 32, -16, 16, 1, 0]), null, 'no width');
equal(view([8, 24, -8, 16, 0.5, 0.25]), { ...whole, x: 16, y: 8, width: 16, height: 16, minDepth: 0.25, maxDepth: 0.75 });
equal(view([32, 32, -16, 16, -1, 1]), { ...whole, transform: [1, 1, -1, 1, 0, 0, 1, 0], clip: [0, 0, 64, 32] }, 'reversed depth');
equal(view([32, 32, -16, 16, 0.5, 0.5], 0), { ...whole, transform: [1, 1, 0.5, 1, 0, 0, 0.5, 0], clip: [0, 0, 64, 32] }, 'clip space depths of -w to w');
equal(view([32, 32, -16, 16, 2, 0]), { ...whole, transform: [1, 1, 2, 1, 0, 0, 0, 0], clip: [0, 0, 64, 32] }, 'depths past 1');
equal(view([32, 0, 16, 16, 1, 0]), { ...whole, transform: [1, -1, 1, 1, -1, 0, 0, 0], clip: [-32, 0, 32, 32] }, 'upside down, half outside');
equal(view([32, 0, 16, 16, 1, 0], DX | UNCLIPPED).clip, null);

// --- Depth and stencil ---
const FRONT = 1 << 11, BACK = 1 << 12;
const bias = (modeControl, depthBias, format, depthBiasFormat = 0x1e8) => state.depthBias({ modeControl, depthBias, depthBiasFormat }, format);
equal(bias(0, [0, 16, 1, 16, 1], 'depth32float'), null, 'off');
equal(bias(FRONT | BACK, [0.5, 16, 3, 32, 4], 'depth32float'), { depthBias: 3, depthBiasSlopeScale: 1, depthBiasClamp: 0.5 }, "the front's");
equal(bias(FRONT | BACK | 1, [0, 16, 3, 32, 4], 'depth32float'), { depthBias: 4, depthBiasSlopeScale: 2, depthBiasClamp: 0 }, "the back's when front faces are culled");
equal(bias(FRONT, [0, 0, 2, 0, 0], 'depth16unorm', 0xf0), { depthBias: 2, depthBiasSlopeScale: 0, depthBiasClamp: 0 }, 'steps of 16 bits');
equal(bias(FRONT, [0, 0, 512, 0, 0], 'depth16unorm', 0xe8), { depthBias: 2, depthBiasSlopeScale: 0, depthBiasClamp: 0 }, 'steps of 24 bits for a 16-bit buffer');
equal(state.depthSlices({ depthView: 5 | 7 << 13 }), [5, 7]);

const use = (d) => state.depthUse({ zInfo: 3, stencilInfo: 1, depthView: 0, renderControl: 0, depthControl: 0, ...d });
equal(use({}), null, 'neither tested nor cleared');
const none = { hasDepth: true, hasStencil: true, clearDepth: false, clearStencil: false, testDepth: false, writeDepth: false, testStencil: false, writeStencil: false };
equal(use({ depthControl: 6 }), { ...none, testDepth: true, writeDepth: true });
equal(use({ depthControl: 6, renderControl: 1 }), { ...none, testDepth: true, clearDepth: true }, 'a clear writes no depths of its own');
equal(use({ depthControl: 7, depthView: 3 << 24 }), { ...none, testDepth: true, testStencil: true }, 'read-only');

// STENCIL_ENABLE, comparing with GREATER; reference 0x05, both masks, the value for some operations.
const stencil = (stencilControl, refMask, depthControl = 1 | 4 << 8) => state.stencilState({ depthControl, stencilControl, stencilRefMask: refMask });
equal(state.stencilState({ depthControl: 0 }), null);
const s = stencil(0x360, 0x00ffff05);
equal([s.reference, s.pipeline.stencilFront], [5, { compare: 'greater', failOp: 'keep', passOp: 'decrement-clamp', depthFailOp: 'replace' }]);
equal(s.pipeline.stencilBack, s.pipeline.stencilFront, "one state for both faces unless the back's is enabled");
assert.throws(() => stencil(0x3004, 0x07ffff05, 1 | 1 << 7 | 4 << 8 | 7 << 20), /replace value differs/, 'WebGPU has one reference');
equal(stencil(0x4, 0x00ff0005, 1 | 7 << 8).pipeline.stencilFront.failOp, 'zero', 'replacing with an operation value of zero');

// --- Colour ---
const ON = 1 << 30, SEPARATE = 1 << 29, BGRA = 2 | 1 << 2 | 0 << 4 | 3 << 6, ABGR = 3 | 2 << 2 | 1 << 4 | 0 << 6;
equal(state.writeMask(BGRA, 1), 4, 'red is the third channel');
const factors = (src, dst, op = 0) => src | op << 5 | dst << 8;
const component = (srcFactor, dstFactor, operation = 'add') => ({ operation, srcFactor, dstFactor });
const over = component('src-alpha', 'one-minus-src-alpha');
equal(state.blendState(factors(4, 5)), null, 'off');
equal(state.blendState(ON | factors(4, 5)), { color: over, alpha: over });
equal(state.blendState(ON | SEPARATE | factors(4, 5) | factors(1, 0) << 16), { color: over, alpha: component('one', 'zero') });
equal(state.blendState(ON | factors(4, 5, 3)).color, component('one', 'one', 'max'), 'WebGPU wants factors of one for these');
equal(state.blendState(ON | factors(4, 5), { mapping: BGRA }), { color: over, alpha: over });
equal(state.blendState(ON | factors(13, 0), { mapping: BGRA }), null, 'a constant whose channels are not where the colour is');
equal(state.blendState(ON | factors(4, 5), { mapping: ABGR }), null, 'alpha is not in the last channel');
equal(state.blendState(ON | factors(4, 5), { mapping: ABGR, secondSource: 1 }).color, component('src1-alpha', 'one-minus-src1-alpha'), 'which a second output makes up for');
equal(state.blendConstant({ blendConst: [1, 2, 3, 4] }, [ON | factors(4, 5)]), null);
equal(state.blendConstant({ blendConst: [1, 2, 3, 4] }, [ON | factors(4, 14)]), [1, 2, 3, 4]);
equal(state.blendConstant({ blendConst: [1, 2, 3, 4] }, [ON | factors(19, 0)]), [4, 4, 4, 4], "constant alpha as every channel's");

console.log('OK: draw registers as WebGPU state');
