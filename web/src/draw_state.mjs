// What the registers of a game's draws (takeDraws' records, named as in KytyPS5's pm4.h) mean as
// WebGPU pipeline and pass state. KytyPS5 makes Vulkan's of them in GetGraphicsPipeline
// (pipelineCache.cpp), UpdateGraphicsDynamicState (renderDraw.cpp) and depthRenderTarget.cpp.

export const COMPARE = ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];

const bit = (word, n) => ((word >>> n) & 1) !== 0;

// --- Primitives ---

// VGT_PRIMITIVE_TYPE values WebGPU draws as they are.
export const TOPOLOGIES = { 1: 'point-list', 2: 'line-list', 3: 'line-strip', 4: 'triangle-list', 6: 'triangle-strip' };

// Rectangle lists: RECTLIST (7) and its older number (17).
export const isRectList = (primType) => primType === 7 || primType === 17;

// The indices of a draw's primitives as lists, for the types WebGPU lacks and for a provoking
// vertex other than its first one (flat inputs take their value from it), from the draw's
// indices (or 0 .. n - 1). Triangle fans and polygons as Vulkan draws them (triangle i is
// vertices i + 1, i + 2 and 0, so the provoking vertex comes first and the winding stays), quads
// as a fan of four each (as KytyPS5 draws them), line loops as a strip back to the first vertex.
// provokingLast: each primitive's last vertex provokes; it goes first, the others keep their
// order around it. restart: the index that starts a new strip or fan (-1: none). Null for types
// that need none of it.
export function expandPrimitives(primType, indices, { restart = -1, provokingLast = false } = {}) {
	const out = [];
	const list = (topology) => ({ topology, indices: Uint32Array.from(out) });
	const triangle = (a, b, c) => { if (provokingLast) out.push(c, a, b); else out.push(a, b, c); };
	const line = (a, b) => { if (provokingLast) out.push(b, a); else out.push(a, b); };
	const strips = (each) => {
		for (let from = 0; from < indices.length;) {
			let to = restart < 0 ? indices.length : indices.indexOf(restart, from);
			if (to < 0) to = indices.length;
			each(indices.subarray ? indices.subarray(from, to) : indices.slice(from, to));
			from = to + 1;
		}
	};
	const fan = (v) => {
		for (let i = 1; i + 1 < v.length; i++) {
			if (provokingLast) triangle(v[0], v[i], v[i + 1]);
			else triangle(v[i], v[i + 1], v[0]);
		}
	};
	switch (primType) {
		case 5: case 21: // TRIFAN, POLYGON
			strips(fan);
			return list('triangle-list');
		case 19: // QUADLIST
			for (let q = 0; q + 3 < indices.length; q += 4) fan([indices[q], indices[q + 1], indices[q + 2], indices[q + 3]]);
			return list('triangle-list');
		case 18: // LINELOOP
			if (indices.length >= 2) out.push(...(provokingLast ? [indices[0], ...Array.from(indices).reverse()] : [...indices, indices[0]]));
			return list('line-strip');
		default:
	}
	if (!provokingLast) return null;
	switch (primType) {
		case 2:
			for (let i = 0; i + 1 < indices.length; i += 2) line(indices[i], indices[i + 1]);
			return list('line-list');
		case 3:
			strips((v) => { for (let i = 0; i + 1 < v.length; i++) line(v[i], v[i + 1]); });
			return list('line-list');
		case 4:
			for (let i = 0; i + 2 < indices.length; i += 3) triangle(indices[i], indices[i + 1], indices[i + 2]);
			return list('triangle-list');
		case 6: // every other triangle of a strip winds the other way
			strips((v) => {
				for (let i = 0; i + 2 < v.length; i++) {
					if (i % 2) triangle(v[i + 1], v[i], v[i + 2]);
					else triangle(v[i], v[i + 1], v[i + 2]);
				}
			});
			return list('triangle-list');
		default: return null;
	}
}

// The index that starts a new strip or fan (GE_MULTI_PRIM_IB_RESET_EN, VGT_MULTI_PRIM_IB_RESET_INDX),
// or -1. With MATCH_ALL_BITS, a reset index wider than the draw's indices matches none.
export function restartIndex(d) {
	if (!d.indexAddr || !bit(d.resetControl, 0) || ![3, 5, 6].includes(d.primType)) return -1;
	const all = [0xffff, 0xffffffff, 0xff, 0xffff][d.indexType & 3];
	if (bit(d.resetControl, 1) && d.resetIndex > all) return -1;
	return (d.resetIndex & all) >>> 0;
}

// --- Viewport ---

// Where a draw's clip space lands in a width x height target (PA_CL_VPORT_*, PA_CL_CLIP_CNTL):
// setViewport's arguments, and for what they can't say (WebGPU's viewports lie inside the target,
// don't mirror, and take depths of 0..w to a rising range within 0..1):
//   transform: the vertex shader's positions become position * transform[0..3] + position.w *
//     transform[4..7], for a viewport over the whole target;
//   clip: the rectangle [left, top, right, bottom] that the guest's viewport then clips to.
// Null when nothing is drawn.
export function viewportState(d, width, height) {
	const [xs, xo, ys, yo, zs, zo] = d.viewport;
	const state = { x: 0, y: 0, width, height, minDepth: 0, maxDepth: 1, transform: null, clip: null };
	if (!xs && !xo && !ys && !yo && !zs && !zo) return state; // never set
	if (!xs || !ys) return null;
	const clipDisabled = bit(d.clipControl, 16), zeroToOne = bit(d.clipControl, 19); // DX_CLIP_SPACE

	const near = zeroToOne ? zo : zo - zs, far = zo + zs;
	let zScale = zeroToOne ? 1 : 0.5, zOffset = zeroToOne ? 0 : 0.5;
	if (near >= 0 && near <= 1 && far >= 0 && far <= 1) {
		state.minDepth = Math.min(near, far);
		state.maxDepth = Math.max(near, far);
		if (near > far) [zScale, zOffset] = [-zScale, 1 - zOffset];
	} else {
		[zScale, zOffset] = [zs, zo];
	}

	const x0 = xo - Math.abs(xs), x1 = xo + Math.abs(xs), y0 = yo - Math.abs(ys), y1 = yo + Math.abs(ys);
	const slack = 1 / 256;
	if (xs > 0 && ys < 0 && !clipDisabled && zScale === 1 && zOffset === 0 &&
		x0 >= -slack && y0 >= -slack && x1 <= width + slack && y1 <= height + slack) {
		state.x = Math.max(0, x0);
		state.y = Math.max(0, y0);
		state.width = Math.min(width, x1) - state.x;
		state.height = Math.min(height, y1) - state.y;
		return state;
	}
	state.transform = Float32Array.of(2 * xs / width, -2 * ys / height, zScale, 1, 2 * xo / width - 1, 1 - 2 * yo / height, zOffset, 0);
	// The pixels whose centres the viewport holds.
	if (!clipDisabled) state.clip = [x0, y0, x1, y1].map((v) => Math.ceil(v - 0.5));
	return state;
}

// ZCLIP_NEAR_DISABLE and ZCLIP_FAR_DISABLE.
export const depthClipped = (d) => !bit(d.clipControl, 26) && !bit(d.clipControl, 27);

// PA_SU_POLY_OFFSET_* as a depth buffer's format takes them, or null. WebGPU has one bias for both
// faces, as Vulkan does: the front one's when both are on and front faces are drawn.
export function depthBias(d, format) {
	const mode = d.modeControl;
	const front = bit(mode, 11) && !bit(mode, 0), back = bit(mode, 12) && !bit(mode, 1);
	if (!front && !back) return null;
	const [clamp, frontScale, frontOffset, backScale, backOffset] = d.depthBias;
	let constant = front ? frontOffset : backOffset;
	const bits = format === 'depth16unorm' ? 16 : format.startsWith('depth24plus') ? 24 : 0;
	// Counted in the guest's steps of depth (NEG_NUM_DB_BITS), unless its depths are floats.
	if (bits && !bit(d.depthBiasFormat, 8)) constant *= 2 ** (bits + ((d.depthBiasFormat << 24) >> 24));
	const whole = Math.max(-0x80000000, Math.min(0x7fffffff, Math.round(constant)));
	const slope = (front ? frontScale : backScale) / 16;
	if (!whole && !slope) return null;
	return { depthBias: whole, depthBiasSlopeScale: slope, depthBiasClamp: clamp };
}

// --- Depth and stencil ---

// The first and last slices of a draw's depth buffer (DB_DEPTH_VIEW).
export function depthSlices({ depthView: view }) {
	const first = view & 0x1fff, last = ((view >>> 13) & 0x7ff) | (((view >>> 30) & 3) << 11);
	return [Math.min(first, last), last];
}

// What a draw does with its depth and stencil buffers (ResolveRenderDepthTarget), or null when it
// uses neither.
export function depthUse(d) {
	const hasDepth = (d.zInfo & 3) !== 0, hasStencil = bit(d.stencilInfo, 0);
	const clears = bit(d.renderControl, 0), clearsStencil = bit(d.renderControl, 1);
	const tests = bit(d.depthControl, 1), testsStencil = bit(d.depthControl, 0);
	// Bits 2 and 6 of DB_RENDER_CONTROL copy depth to a colour target and expand compressed tiles
	// (Z_INFO bit 29), which carries out their pending clears.
	const depth = hasDepth && (tests || clears || bit(d.depthControl, 3) || bit(d.renderControl, 2) ||
		(bit(d.renderControl, 6) && bit(d.zInfo, 29)));
	const stencil = hasStencil && (testsStencil || clearsStencil);
	if (!depth && !stencil) return null;
	const readOnly = bit(d.depthView, 24), stencilReadOnly = bit(d.depthView, 25);
	return {
		hasDepth, hasStencil,
		clearDepth: hasDepth && clears,
		clearStencil: hasStencil && clearsStencil && !stencilReadOnly,
		testDepth: hasDepth && tests,
		writeDepth: hasDepth && tests && bit(d.depthControl, 2) && !readOnly && !clears,
		testStencil: hasStencil && testsStencil,
		writeStencil: hasStencil && testsStencil && !clearsStencil && !stencilReadOnly,
	};
}

// DB_DEPTH_CONTROL / DB_STENCIL_CONTROL / DB_STENCILREFMASK -> WebGPU stencil state, as
// KytyPS5's ConvertStencilOp / ConvertStencilState (depthRenderTarget.cpp). WebGPU has one
// reference and one pair of masks for both faces, so the back face shares the front's.
const STENCIL_OPS = { 0: 'keep', 1: 'zero', 3: 'replace', 4: 'replace', 5: 'increment-clamp', 6: 'decrement-clamp',
	7: 'invert', 8: 'increment-wrap', 9: 'decrement-wrap' };
export function stencilState(d, writes = true) {
	if (!bit(d.depthControl, 0)) return null;
	const ref = d.stencilRefMask, test = ref & 0xff, readMask = (ref >>> 8) & 0xff, opValue = (ref >>> 24) & 0xff;
	const writeMask = writes ? (ref >>> 16) & 0xff : 0;
	let reference = test;
	const face = (compareCode, ops) => {
		const compare = COMPARE[compareCode];
		let required = compareCode === 0 || compareCode === 7 ? 0 : readMask;
		const converted = ops.map((op) => {
			if (writeMask === 0) return 'keep';
			if (op === 4 && (opValue & writeMask) === 0) return 'zero';
			if (op === 12) { // XOR with the op value: an invert when it covers the write mask
				if ((writeMask & opValue) === 0) return 'keep';
				if ((writeMask & ~opValue) !== 0) throw new Error('stencil XOR with a partial mask not supported');
				return 'invert';
			}
			const out = STENCIL_OPS[op];
			if (!out) throw new Error(`stencil op ${op} not supported`);
			if (out === 'replace') {
				const replacement = op === 4 ? opValue : test;
				if (((reference ^ replacement) & required & writeMask) !== 0) throw new Error('stencil replace value differs from the test value');
				reference = (reference & ~writeMask) | (replacement & writeMask);
				required |= writeMask;
			}
			return out;
		});
		return { compare, failOp: converted[0], passOp: converted[1], depthFailOp: converted[2] };
	};
	const c = d.stencilControl;
	const front = face((d.depthControl >>> 8) & 7, [c & 0xf, (c >>> 4) & 0xf, (c >>> 8) & 0xf]);
	const back = bit(d.depthControl, 7)
		? face((d.depthControl >>> 20) & 7, [(c >>> 12) & 0xf, (c >>> 16) & 0xf, (c >>> 20) & 0xf])
		: front;
	return { reference: reference & 0xff, pipeline: { stencilFront: front, stencilBack: back, stencilReadMask: readMask, stencilWriteMask: writeMask } };
}

// --- Colour targets ---

// CB_COLOR_CONTROL's MODE: 1 draws; 0 writes no colour; 2, 5 and 6 carry out what a target's
// compression metadata says, which this renderer's textures don't need; 3 resolves target 0
// into target 1.
export const ColorMode = { Disable: 0, Normal: 1, EliminateFastClear: 2, Resolve: 3, FmaskDecompress: 5, DccDecompress: 6 };
export const colorMode = (d) => (d.colorControl >>> 4) & 7;

// A ColorComponentMapping (gpu_format.h) as KytyPS5 packs it: for each channel of the texture, two
// bits with the exported one it gets.
const mapped = (mapping, channel) => (mapping >>> (2 * channel)) & 3;
export const IDENTITY = 0xe4;

// The texture's channels that a write mask of exported channels lets through.
export function writeMask(mapping, mask) {
	let out = 0;
	for (let channel = 0; channel < 4; channel++) out |= ((mask >>> mapped(mapping, channel)) & 1) << channel;
	return out;
}

// CB_BLENDn_CONTROL's factors and operations (Prospero::BlendFactor, BlendOp in gpu_defs.h).
// WebGPU has one constant factor, for the constant's colour; constant alpha is one whose channels
// are all alpha (blendConstant).
const BLEND_FACTORS = { 0: 'zero', 1: 'one', 2: 'src', 3: 'one-minus-src', 4: 'src-alpha', 5: 'one-minus-src-alpha',
	6: 'dst-alpha', 7: 'one-minus-dst-alpha', 8: 'dst', 9: 'one-minus-dst', 10: 'src-alpha-saturated',
	13: 'constant', 14: 'one-minus-constant', 15: 'src1', 16: 'one-minus-src1', 17: 'src1-alpha', 18: 'one-minus-src1-alpha',
	19: 'constant', 20: 'one-minus-constant' };
const BLEND_OPS = ['add', 'subtract', 'min', 'max', 'reverse-subtract'];

function blendFields(control) {
	const color = { src: control & 0x1f, op: (control >>> 5) & 7, dst: (control >>> 8) & 0x1f };
	const alpha = bit(control, 29) ? { src: (control >>> 16) & 0x1f, op: (control >>> 21) & 7, dst: (control >>> 24) & 0x1f } : color;
	return { color, alpha };
}

function blendComponent({ src, op, dst }) {
	const operation = BLEND_OPS[op];
	if (!operation) throw new Error(`blend op ${op} not supported`);
	if (operation === 'min' || operation === 'max') return { operation, srcFactor: 'one', dstFactor: 'one' };
	const srcFactor = BLEND_FACTORS[src], dstFactor = BLEND_FACTORS[dst];
	if (!srcFactor || !dstFactor) throw new Error(`blend factor ${srcFactor ? dst : src} not supported`);
	return { operation, srcFactor, dstFactor };
}

const isConstantColor = (factor) => factor === 13 || factor === 14;
const isConstantAlpha = (factor) => factor === 19 || factor === 20;

// Whether blending works on a target whose channels the exports reach in this order without a
// second source for alpha (ClassifyBlendMapping in blendMapping.cpp).
function blendsInOrder({ color, alpha }, mapping) {
	if (mapping !== IDENTITY && (isConstantColor(color.src) || isConstantColor(color.dst))) return false;
	if (mapped(mapping, 3) === 3) return true;
	if (alpha.src !== color.src || alpha.dst !== color.dst || alpha.op !== color.op) return false;
	return ![color.src, color.dst].some((factor) => (factor >= 4 && factor <= 7) || factor === 10 || (factor >= 15 && factor <= 18));
}

// WebGPU blend state for CB_BLENDn_CONTROL, or null when blending is off or, as in KytyPS5, can't
// work with the target's channel order. secondSource (compileShader): 0, the shader has a second
// colour; 1 to 3, its second output carries the first one's alpha to all channels, because the
// target's order moves alpha (for 2 and 3, with one or zero as the factor of alpha itself).
export function blendState(control, { mapping = IDENTITY, secondSource } = {}) {
	if (!bit(control, 30)) return null;
	const { color, alpha } = blendFields(control);
	if (secondSource === 1) {
		const second = (factor) => (factor === 4 || factor === 5 ? factor + 13 : factor);
		const all = blendComponent({ ...color, src: second(color.src), dst: second(color.dst) });
		return { color: all, alpha: all };
	}
	if (secondSource > 1) {
		const all = blendComponent({ src: 15, op: color.op, dst: 18 });
		return { color: all, alpha: all };
	}
	if (!blendsInOrder({ color, alpha }, mapping)) return null;
	return { color: blendComponent(color), alpha: blendComponent(alpha) };
}

// The blend constant that these CB_BLENDn_CONTROL values use, or null when none does.
export function blendConstant(d, controls) {
	let used = false, colour = false, alpha = false;
	for (const control of controls) {
		if (!bit(control, 30)) continue;
		const f = blendFields(control);
		colour ||= isConstantColor(f.color.src) || isConstantColor(f.color.dst);
		alpha ||= isConstantAlpha(f.color.src) || isConstantAlpha(f.color.dst);
		used ||= [f.color.src, f.color.dst, f.alpha.src, f.alpha.dst].some((factor) => isConstantColor(factor) || isConstantAlpha(factor));
	}
	if (!used) return null;
	const [r, g, b, a] = d.blendConst;
	return alpha && !colour ? [a, a, a, a] : [r, g, b, a];
}
