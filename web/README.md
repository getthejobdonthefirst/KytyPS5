# KytyPS5 web proof of concept

An experiment in running parts of KytyPS5 in a browser, for example on a Chromebook. **It does not
run PS5 games.** It has two pages:

- **`run.html` runs x86-64 guest code in the browser.** An ELF is parsed with KytyPS5's
  `Loader::Elf64`, its segments are loaded into the [Blink](https://github.com/jart/blink) x86-64
  interpreter compiled to WebAssembly, and imported calls are serviced in JavaScript. It ships with
  `guest/demo.elf`, a small test program that animates a framebuffer and moves a square with the
  arrow keys or a gamepad.
- **`index.html` is an ELF inspector and PM4 decoder.** It uses `src/loader/elf.cpp` to show the
  entry point, segments and needed modules of an `eboot.bin`, `.elf` or `.prx`, and
  `src/graphics/guest_gpu/pm4.cpp` to decode a GPU command buffer.

Files you open are written to Emscripten's in-memory filesystem and never leave the browser. Use
only files you dumped legally yourself.

## Building

You need the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html), CMake
3.22.1 or newer and Ninja.

```bash
git submodule update --init 3rdparty/fmt 3rdparty/magic_enum web/third_party/blink
source /path/to/emsdk/emsdk_env.sh

emcmake cmake -S web -B _Build/web -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build _Build/web
```

This produces `index.html`, `run.html`, `demo.elf`, `kyty_web.js` and `kyty_web.wasm` (about
600 KB) in `_Build/web`.

To rebuild the guest test program you need clang and ld.lld:

```bash
web/guest/build_demo.sh
```

## Running

The page loads a WebAssembly module, so it has to be served over HTTP instead of opened as a file:

```bash
cd _Build/web
python3 -m http.server 8000
```

Then open <http://localhost:8000/run.html>. On a Chromebook, any static host such as GitHub Pages works too.

## How guest code runs

1. `web/src/guest_loader.cpp` parses the ELF with `Loader::Elf64`, maps each `PT_LOAD` segment
   into guest memory, and sets up a 1 MiB stack.
2. Imports are resolved through a table at a fixed guest address (`web/guest/hle_abi.h`). Each
   entry points to a trap stub. This stands in for KytyPS5's runtime linker, which resolves real
   PS5 imports by NID and needs the real system modules.
3. `web/src/guest_cpu.c` steps Blink one instruction at a time. When the instruction pointer
   reaches a stub, it stops and the page runs the matching JavaScript function (print, present a
   framebuffer, time, buttons, exit), then returns to the guest.
4. Blink uses software page tables, so guest addresses never need to match WebAssembly addresses.
   A guest crash stops the run with the faulting address instead of killing the page.

On a desktop browser the interpreter runs about 20 million x86-64 instructions per second, and the
demo reaches around 50 fps at 320x180.

## What is web-specific

- `web/src/web_main.cpp` exports `inspectElf(path)` and `dumpPm4(bytes)` to JavaScript through
  embind. `web/src/guest_loader.cpp` exports the guest run API.
- `web/blink_config/config.h` configures Blink for Emscripten (no JIT, threads, sockets or
  filesystem layers). Blink's own configure script isn't used. `compress.c` (zlib, only used by
  Blink's debugger UI) is left out.
- `web/src/web_platform.cpp` replaces the desktop logging and assertion back ends. A fatal check
  throws a C++ exception, and the JavaScript caller gets an error message back. Packed game
  archives (zarchive) are stubbed out.
- `web/include/cmake_config.h` stands in for the header CMake generates for the desktop build.

No files outside `web/` were changed, apart from `.gitmodules`.

## Why games don't run in the browser

KytyPS5 is a translation layer. It loads the game's x86-64 code into memory and jumps straight into
it on the host CPU. Running that in a browser needs:

1. **A much faster CPU emulator.** The Blink interpreter runs about 20 million instructions per
   second here. A PS5 game's CPU work is in the tens of billions per second, so it is roughly a
   thousand times too slow. A JIT that writes WebAssembly would close only part of that gap.
2. **A new memory model.** The desktop build reserves fixed host address ranges up to about 1 TB
   and relies on `mmap`, `mprotect` and fault signals to track GPU memory. WebAssembly has a flat
   heap of at most 4 to 16 GB and no page protection.
3. **A WebGPU renderer.** The current renderer targets Vulkan 1.3 and SPIR-V. Browsers only offer
   WebGPU and WGSL.
4. **Threads, audio, video and input** on top of Web Workers, Web Audio, WebCodecs and the Gamepad
   API, in place of host threads, OpenAL, FFmpeg and SDL3.

5. **The real runtime linker and system libraries.** Real PS5 executables are SELF files that
   import hundreds of functions from system modules by NID. The HLE table here covers five
   functions for the demo.

Possible next steps, in rough order of effort: port `src/loader/runtimeLinker.cpp` so it resolves a
module's imports to trap stubs by NID, then hook a few HLE libraries such as `libKernel` and
`libVideoOut`, then decode PS5 shaders with the shader recompiler and translate them to WGSL.
