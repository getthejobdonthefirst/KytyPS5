// Loads spirv_to_wgsl.wasm (naga, built from web/spirv_to_wgsl) and turns SPIR-V into WGSL.
export async function loadSpirvToWgsl(source) {
	const bytes = source instanceof ArrayBuffer || ArrayBuffer.isView(source)
		? source : await (await fetch(source)).arrayBuffer();
	const { instance } = await WebAssembly.instantiate(bytes, {});
	const x = instance.exports;
	// storageFormats: "binding element format;..." for the storage images (WebGPU format names).
	// singleLaneWaves: each invocation runs as a wave of one lane, for shaders that can't use
	// WebGPU subgroups (vertex shaders, or devices whose subgroups don't fit the guest's waves).
	return function spirvToWgsl(words, bindingBase = 0, storageFormats = '', { singleLaneWaves = false } = {}) {
		const input = new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
		const ptr = x.alloc(input.length);
		new Uint8Array(x.memory.buffer, ptr, input.length).set(input);
		const formats = new TextEncoder().encode(storageFormats);
		const fptr = x.alloc(formats.length);
		new Uint8Array(x.memory.buffer, fptr, formats.length).set(formats);
		const ok = x.translate_opts(ptr, input.length, bindingBase, fptr, formats.length, singleLaneWaves ? 1 : 0);
		x.dealloc(fptr, formats.length);
		x.dealloc(ptr, input.length);
		const text = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.result_ptr(), x.result_len()).slice());
		if (!ok) return { ok: false, error: text };
		// First line: "// kyty-bindings: group binding element newBinding;..."
		const first = text.slice(0, text.indexOf('\n'));
		const bindings = first.replace('// kyty-bindings:', '').trim().split(';').filter(Boolean)
			.map((entry) => { const [group, binding, element, slot] = entry.split(' ').map(Number); return { group, binding, element, slot }; });
		return { ok: true, wgsl: text, bindings };
	};
}
