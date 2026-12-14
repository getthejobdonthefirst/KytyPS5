// Loads spirv_to_wgsl.wasm (naga, built from web/spirv_to_wgsl) and turns SPIR-V into WGSL.
export async function loadSpirvToWgsl(source) {
	const bytes = source instanceof ArrayBuffer || ArrayBuffer.isView(source)
		? source : await (await fetch(source)).arrayBuffer();
	const { instance } = await WebAssembly.instantiate(bytes, {});
	const x = instance.exports;
	return function spirvToWgsl(words) {
		const input = new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
		const ptr = x.alloc(input.length);
		new Uint8Array(x.memory.buffer, ptr, input.length).set(input);
		const ok = x.translate(ptr, input.length);
		x.dealloc(ptr, input.length);
		const text = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.result_ptr(), x.result_len()).slice());
		return ok ? { ok: true, wgsl: text } : { ok: false, error: text };
	};
}
