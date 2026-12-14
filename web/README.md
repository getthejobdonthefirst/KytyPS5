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
3. `web/src/guest_cpu.c` runs Blink for a budget of instructions. Each stub holds a `hlt`
   instruction, which faults in user mode; the fault handler recognizes the stub address and stops,
   and the page runs the matching JavaScript function (print, present a framebuffer, time, buttons,
   exit), then returns to the guest. The hot loop needs no per-instruction checks.
4. Blink uses software page tables, so guest addresses never need to match WebAssembly addresses.
   A guest crash stops the run with the faulting address instead of killing the page.
5. Hot code is translated to WebAssembly (see below).

## x86-64 to WebAssembly translator

`web/src/jit/` translates hot guest code into WebAssembly at runtime. It follows the same shape as
KytyPS5's guest instruction patcher (`src/loader/guestInstructionPatcher.cpp`): decode guest code
into straight-line blocks that end at control flow, analyze liveness, and emit replacement code.

- **When.** The run loop counts how often each guest address is interpreted. After 32 visits, the
  block starting there (up to 64 instructions, ending at a jump, call or return) is translated.
  Blocks that can't be translated are marked and stay interpreted.
- **Registers** stay in Blink's register file in linear memory, so the interpreter and translated
  code can hand over at any instruction boundary.
- **Memory** goes through a 4096-entry TLB (guest page to host page) checked inline. A miss calls
  back into Blink's page tables. An access that would fault or crosses a page ends the block at
  that instruction, and the interpreter runs it, so faults stay precise.
- **Flags** are only computed when a later instruction can observe them (backwards liveness over
  the block), in Blink's format, including lazy parity.
- **Coverage.** `mov`, `movzx`/`movsx`/`movsxd`, `lea`, `add`/`or`/`and`/`sub`/`xor`/`cmp`/`test`,
  `inc`/`dec`/`neg`/`not`, shifts by an immediate, `imul`, `cmovcc`, `setcc`, `push`/`pop`,
  `jcc`/`jmp`/`call`/`ret` (direct), and nops, at 32 and 64 bits plus byte stores. Everything
  else (SSE/AVX, 8/16-bit arithmetic, `adc`/`sbb`, string instructions, indirect branches)
  ends the block and runs in the interpreter.
- **Each block is its own WebAssembly module** that imports the main module's memory and a
  translation helper, and is added to the function table.
- **Not handled yet:** self-modifying code. Writes to code that has already been translated are
  not detected.

`web/tests/jit_difftest.mjs` runs a guest twice in lockstep, translated and interpreted, and
compares every register, `rip` and the flags after each translated block. On the demo it checks
about 2.5 million instructions with no differences.

## Performance

Measured with Node 24 on the build machine, best of five runs of 300 demo frames:

| Build | Million x86-64 instructions/s |
| --- | --- |
| Initial build (`-O3`, JavaScript-based setjmp) | 19 |
| Native WebAssembly exceptions for setjmp/longjmp | 28.5 |
| + full LTO (`-flto`) and `hlt` trap stubs | about 34 |
| + x86-64 to WebAssembly translator | about 350 |

With the translator the demo's CPU work runs at over 800 fps in Node; in the browser it is capped
by the display refresh rate. WebAssembly SIMD (`-msimd128`) made no difference to the interpreter.

The build uses WebAssembly exception handling, so it needs a browser from 2022 or later (Chrome 95,
Firefox 100, Safari 15.2).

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

1. **A much faster CPU.** With the translator, simple integer code runs at about 350 million
   instructions per second on one thread. A PS5 game runs billions per second on several cores,
   mostly with SSE/AVX floating point and vector code that the translator doesn't cover yet, so
   it is still on the order of 30 times or more too slow, before counting threads.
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

Possible next steps, in rough order of effort: translate SSE scalar and vector instructions, chain
translated blocks directly instead of returning to the run loop, port `src/loader/runtimeLinker.cpp` so it resolves a
module's imports to trap stubs by NID, then hook a few HLE libraries such as `libKernel` and
`libVideoOut`, then decode PS5 shaders with the shader recompiler and translate them to WGSL.
