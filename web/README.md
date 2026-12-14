# KytyPS5 web proof of concept

An experiment in running parts of KytyPS5 in a browser, for example on a Chromebook. **It does not
run games.** It compiles two self-contained pieces of the emulator to WebAssembly and puts them on a
small web page:

- `src/loader/elf.cpp`: the ELF/SELF parser. It shows the entry point, program segments and
  needed modules of an `eboot.bin`, `.elf` or `.prx`.
- `src/graphics/guest_gpu/pm4.cpp`: the PM4 GPU command stream decoder.

Files you open are written to Emscripten's in-memory filesystem and never leave the browser. Use
only files you dumped legally yourself.

## Building

You need the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html), CMake
3.22.1 or newer and Ninja.

```bash
git submodule update --init 3rdparty/fmt 3rdparty/magic_enum
source /path/to/emsdk/emsdk_env.sh

emcmake cmake -S web -B _Build/web -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build _Build/web
```

This produces `_Build/web/index.html`, `kyty_web.js` and `kyty_web.wasm` (about 300 KB).

## Running

The page loads a WebAssembly module, so it has to be served over HTTP instead of opened as a file:

```bash
cd _Build/web
python3 -m http.server 8000
```

Then open <http://localhost:8000>. On a Chromebook, any static host such as GitHub Pages works too.

## What is web-specific

- `web/src/web_main.cpp` exports `inspectElf(path)` and `dumpPm4(bytes)` to JavaScript through
  embind.
- `web/src/web_platform.cpp` replaces the desktop logging and assertion back ends. A fatal check
  throws a C++ exception, and the JavaScript caller gets an error message back. Packed game
  archives (zarchive) are stubbed out.
- `web/include/cmake_config.h` stands in for the header CMake generates for the desktop build.

No files outside `web/` were changed.

## Why games don't run in the browser

KytyPS5 is a translation layer. It loads the game's x86-64 code into memory and jumps straight into
it on the host CPU. Running that in a browser needs:

1. **An x86-64 CPU emulator** (interpreter or JIT that writes WebAssembly), including AVX. This is
   the largest blocker, and it would make guest code 10 to 100 times slower.
2. **A new memory model.** The desktop build reserves fixed host address ranges up to about 1 TB
   and relies on `mmap`, `mprotect` and fault signals to track GPU memory. WebAssembly has a flat
   heap of at most 4 to 16 GB and no page protection.
3. **A WebGPU renderer.** The current renderer targets Vulkan 1.3 and SPIR-V. Browsers only offer
   WebGPU and WGSL.
4. **Threads, audio, video and input** on top of Web Workers, Web Audio, WebCodecs and the Gamepad
   API, in place of host threads, OpenAL, FFmpeg and SDL3.

Possible next steps, in rough order of effort: run the dynamic linker over a module and list its
imported symbols, then decode PS5 shaders with the shader recompiler, then translate them to WGSL.
