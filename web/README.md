# KytyPS5 web proof of concept

An experiment in running parts of KytyPS5 in a browser, for example on a Chromebook. **It does not
run PS5 games.** It has two pages:

- **`run.html` runs x86-64 guest code in the browser.** An ELF is parsed with KytyPS5's
  `Loader::Elf64`, its segments are loaded into the [Blink](https://github.com/jart/blink) x86-64
  interpreter compiled to WebAssembly, hot code is translated to WebAssembly, and imported calls
  are serviced in JavaScript. It ships with two test programs: `guest/demo.elf` animates a
  framebuffer with integer code and moves a square with the arrow keys or a gamepad, and
  `guest/sse_demo.elf` renders an animated Julia set with SSE scalar and packed float math.
- **Your game files.** `run.html` also has a "Your game files" section. You pick the folder of a
  game you dumped from your own console, and the page copies `eboot.bin`, `sce_module/*.prx` and
  `sce_sys/param.json`/`param.sfo`/`icon0.png` into the browser's private storage (the Origin
  Private File System), so they are still there next visit. Every other file stays in the folder
  and is read when the game asks for it, so big games don't need copying. Where the browser has
  the File System Access API (Chrome, including on ChromeOS), "Link game folder" remembers the
  folder between visits; after a restart "Reconnect game folder" asks for read access again. It shows the title and what the
  loader sees in each executable, and "Run eboot.bin" mounts the files at `/app0` and starts the
  game's `eboot.bin`. No firmware is needed, because KytyPS5 implements the system libraries
  itself. Nothing is uploaded to a server. A real game won't get far yet: it stops at its first
  call into a system library (see below).
- **`index.html` is an ELF inspector and PM4 decoder.** It uses `src/loader/elf.cpp` to show the
  entry point, segments and needed modules of an `eboot.bin`, `.elf` or `.prx`, and
  `src/graphics/guest_gpu/pm4.cpp` to decode a GPU command buffer.

Files you open are written to Emscripten's in-memory filesystem and never leave the browser. Use
only files you dumped legally yourself.

## Building

You need the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html), CMake
3.22.1 or newer and Ninja.

```bash
git submodule update --init 3rdparty/fmt 3rdparty/magic_enum 3rdparty/SPIRV-Headers 3rdparty/xxHash 3rdparty/LibAtrac9 web/third_party/blink
rustup target add wasm32-unknown-unknown   # for spirv_to_wgsl.wasm (naga)
source /path/to/emsdk/emsdk_env.sh

emcmake cmake -S web -B _Build/web -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build _Build/web
```

This produces `index.html`, `run.html`, `gpu.html`, `demo.elf`, `kyty_web.js`, `kyty_web.wasm`
(about 2.5 MB with the shader recompiler) and `spirv_to_wgsl.wasm` (about 850 KB) in `_Build/web`.
Without cargo the build skips `spirv_to_wgsl.wasm` and `gpu.html` can't run.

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
`python3 web/tools/stage_site.py _Build/web <folder>` puts the pages in one folder for a host,
with the run page as `index.html`. Hosts that serve only common file types get the test programs
in `programs.js` instead of `.elf` files, and `.js` in place of `.mjs`. The run page also works
inside a sandboxed frame: there the folder picker button is hidden, and if the browser gives the
page no storage, a picked game folder's files are kept only for the visit.

## How guest code runs

1. `web/src/guest_loader.cpp` parses the ELF with `Loader::Elf64` and lays the program out in
   guest memory as KytyPS5's `LoadProgramToMemory` does: one block from the first `PT_LOAD` or
   `PT_SCE_RELRO` segment to the end of the last, in 16 KiB pages, filled from each segment.
   KytyPS5 keeps all of it writable on the host and each segment's protection only for the game
   to query; here everything but code is writable too, and code is readable and executable. It
   also sets up an 8 MiB stack (KytyPS5 gives the main thread 2 MiB).
2. Imports are resolved through a table at a fixed guest address (`web/guest/hle_abi.h`). Each
   entry points to a trap stub. A test program can also ask for any PS5 function by NID
   (`resolve`), which gets a stub like a real import. This stands in for KytyPS5's runtime linker, which resolves real
   PS5 imports by NID and needs the real system modules.
3. `web/src/guest_cpu.c` runs Blink for a budget of instructions. Each stub holds a `hlt`
   instruction. The run loop stops when the guest reaches a stub (a range check before it
   interprets an instruction or enters translated code), and the loader runs the matching
   function: C++ for the system libraries, JavaScript on the page for print, present a
   framebuffer, time, buttons and exit. Then it returns to the guest. Stopping there, rather than
   letting the `hlt` fault and unwinding from the fault, made a system call about 4x cheaper:
   about 0.3 µs with the translator on a desktop (`web/tests/jit_bench.mjs` measures code; a
   polling loop around `sceKernelGetProcessTime` measured the calls). Games that poll call the
   system millions of times a second.
4. Blink uses software page tables, so guest addresses never need to match WebAssembly addresses.
   A guest crash stops the run instead of killing the page. `crashReport()` describes it: the
   module and offset, the instruction's bytes and disassembly (Blink's disassembler), registers,
   the module, segment and page protection at the fault address, likely return addresses found on
   the stack, the calls that led there (each return address on the stack with the call before it
   and the few instructions before that, disassembled, so it shows where a bad pointer was
   loaded), the crashed thread's own last 12 system calls, and the last 24 system calls of all
   threads with their arguments and results (and the path or name given to file, module and
   symbol calls). It also follows the frame pointers, which PS5 programs keep, to the crashed
   function and four of its callers: each one's code from its start (around the crash or the
   call), the memory that the registers point to, with the callers' registers read from where
   the prologues saved them, and the crashed function's stack. Addresses in modules, text and
   memory that the GPU changed are named. That is enough to see which field of which object held
   a bad pointer. `failedCalls()` lists each system function that returned an error, with how
   often, its last arguments and where it was called from: a game often crashes long after the
   call it relied on failed. `tests/crash_test.mjs` crashes a program two calls deep on a null
   pointer and checks all of these. `run.html` prints it
   with the names of the functions skipped so far, and its "Copy log" button copies the whole log
   for a bug report. For a program that runs but never draws, the copy adds `activityReport()`:
   the functions called most, the paths the program looked for that aren't there, and for each
   thread whether it runs, waits (in which call, on what object, called from where) or sleeps,
   its likely return addresses and its last call. It also adds the renderer's counts, every
   reason draws were skipped, and the parts of the program's memory that the GPU changed.
5. Hot code is translated to WebAssembly (see below).

## x86-64 to WebAssembly translator

`web/src/jit/` translates hot guest code into WebAssembly at runtime. It follows the same shape as
KytyPS5's guest instruction patcher (`src/loader/guestInstructionPatcher.cpp`): decode guest code
into straight-line blocks that end at control flow, analyze liveness, and emit replacement code.

- **When.** The run loop counts how often each guest address is interpreted. After 32 visits, the
  code reachable from there is translated as one region. The run loop finds translated code
  through a cache of 262,144 entries in two-way sets, backed by an index of every address a region
  can be entered at (and every address the translator couldn't start one at). Before the index, an
  entry pushed out of the then 65,536-entry direct-mapped cache was translated again when its code
  came back, into yet another region: NHL made 397,000 regions, 1.4 GB of WebAssembly, and spent
  140 s translating. The kernel test calls three functions whose addresses share a cache set in
  turn: the build before made 32 new regions for 60 calls, this one none.
- **Regions.** A region holds up to 48 blocks (1,024 instructions), found by following direct
  jumps, branches and calls from the hot address. Its blocks branch to each other through a loop
  around a `br_table`, so a guest loop runs inside one WebAssembly call. A `ret` compares the
  address it pops with the return addresses of the region's calls (indirect ones too, see below)
  whose function reaches that `ret`, and goes straight to the block after the call that matches. A region goes back
  to the run loop after about 20,000 instructions, so other guest threads and timers keep running.
- **Each piece of code is translated once.** The run loop can enter a region at any of its blocks
  (where a return, an indirect jump or a budget exit lands), and a new region stops where an
  existing one can be entered. Before this, overlapping regions translated the benchmark below
  about 20 times over: it now makes 14 times less WebAssembly and spends 8 times less time
  compiling it. Small functions are the exception: a region that calls a function another region
  already holds copies it in when it makes no calls and has at most 48 instructions in 12 blocks,
  so the call and its return stay in the caller's region. Going from one region to another costs
  about 11 ns on a desktop; a loop calling such a function ran 2.4 times faster.
- **Indirect jumps and calls** (through a register or memory: switch tables, virtual calls,
  function pointers). The run loop records up to 16 targets for each one, both when the
  interpreter runs it and when it leaves a region. A region translated after that compares the
  target with the recorded ones and goes straight to the matching block; it takes in those
  targets' code, and copies small functions an indirect call reaches the way it does for direct
  calls. When a branch has left its region 64 times, a new region is translated from where it went
  on (the call's return address, or the jump's target) with the targets seen so far, and it takes
  over the old region's blocks; each branch gets at most two such rebuilds (counted apart from the
  table of targets, where a collision used to reset the count and allow endless rebuilds). Run side by side with
  the build before, the bytecode interpreter kernel below (a `switch` in a loop) ran 3.3 times
  faster, the virtual calls 2.3 times, and the benchmark went back to the run loop 5 times less
  often (0.14 million times instead of 0.68 million).
- **Registers.** While a region runs, the guest's general registers and flags live in WebAssembly
  locals, which the browser's compiler can keep in host registers: the region loads the ones it
  uses when it starts and stores the ones it changed whenever it leaves, so the interpreter and
  translated code still hand over at any instruction boundary. The vector registers stay in
  Blink's register file in linear memory (the upper halves of the ymm registers too).
- **Memory** goes through a 4096-entry TLB (guest page to host page) checked inline. A miss calls
  back into Blink's page tables. An access that would fault or crosses a page leaves the region at
  that instruction, and the interpreter runs it, so faults stay precise. A change to the memory
  map (map, unmap, protect) clears the TLB, but drops the translated code only when the range
  held some (the translator keeps the 64 KiB pieces its regions were made from): games map fresh
  memory all the time, and NHL's allocation loop ran interpreted while every map dropped it all.
- **Flags** are only computed when a later instruction can read them, in Blink's format,
  including lazy parity. Liveness runs backwards over the whole region: flags are live at the end
  of a block only if a block it may go to next reads them before writing them, and wherever the
  region may be left (a return, an indirect branch, code elsewhere) they count as live. `inc`,
  `dec`, rotates and the other instructions that keep some flags pass liveness through instead of
  making the flags before them live. When the only reader is the next instruction, a `jcc`, a
  `setcc` to a register or a `cmov` from a register right after `cmp`, `sub`, `add`, `and`, `or`,
  `xor`, `test`, `inc` or `dec`, no flags are computed at all: the reader compares the operands
  directly (`jl` after `cmp` is a signed less-than). Together these made the benchmark below 1.2
  times faster: the hash map and strings 1.5 times, sorting and LZ compression 1.4 times.
- **Integer coverage.** The general-purpose instructions at 8, 16, 32 and 64 bits (a few forms
  that use `ah`, `bh`, `ch` or `dh` excepted, but not `movzx`/`movsx` from them): moves and sign or
  zero extensions, `movbe`, `cmpxchg16b`, `lea`, every ALU
  operation including `adc`/`sbb`, `inc`/`dec`/`neg`/`not`, shifts and `rol`/`ror` by an
  immediate or `cl`, `imul`/`mul`/`div`/`idiv`, `cbw` to `cqo`, `cmovcc`/`setcc`, `xchg`, `xadd`
  and `cmpxchg` (with or without `lock`), `bt`/`bts`/`btr`/`btc`, `bsf`/`bsr`/`tzcnt`/`lzcnt`/
  `popcnt`, `bswap`, `push`/`pop`/`leave`, and direct and indirect jumps and calls. BMI1 and BMI2
  too: `andn`, `bextr`, `blsi`/`blsmsk`/`blsr`, `bzhi`, `shlx`/`shrx`/`sarx`, `rorx` and `mulx`
  (not `pdep`/`pext`).
- **Vector coverage** (`web/src/jit/sse.cpp`), using WebAssembly SIMD: SSE to SSE4.1 in legacy
  and VEX (AVX) encodings, and AVX/AVX2 on 256-bit ymm registers as two 128-bit halves. That
  covers moves, loads and stores of every width, float arithmetic, comparisons (all 32 VEX
  predicates), conversions, packed integer arithmetic including `pmulhw`, `pmulhrsw`, `pmaddwd`,
  `pmaddubsw`, `pmuldq` and `psadbw`, shifts (AVX2's per-lane `vpsllv`/`vpsrlv`/`vpsrav` too),
  packs, unpacks, sign and zero extensions, shuffles, `pshufb`, `palignr`, `psign`, blends
  including `blendv`, permutes (`vpermq`, `vpermd`, `vperm2f128`, `vpermilps` with an immediate
  or a control vector), broadcasts, 128-bit inserts and extracts, `ptest`, `vtestps`/`vtestpd`,
  `movntdqa`, rounding, `dpps`/`dppd`,
  horizontal adds, and the masked loads and stores `vmaskmovps`/`vmaskmovpd`/`vpmaskmovd`/
  `vpmaskmovq` (when the whole operand is on one page the region can access; otherwise the
  interpreter runs them, touching only the lanes the mask selects). FMA3 runs translated in single precision: product and sum are computed in
  double precision and rounded once, and the rare inputs where that could differ from a fused
  result (a sum exactly halfway between two floats, a denormal or a NaN) go to the interpreter.
  Double-precision FMA stays interpreted. Float-to-integer conversions return the x86 "integer
  indefinite" value for out-of-range inputs, `min`/`max` follow x86 NaN rules, legacy SSE checks
  the alignment of 16-byte accesses and VEX doesn't (as on the CPU), and 128-bit VEX writes clear
  the upper half of the ymm register. The MXCSR rounding mode is assumed to be the default (round
  to nearest).
- **Everything else** (x87, string instructions, `fs:`/`gs:` accesses, `cpuid`, `rdtsc`, AES,
  SHA, F16C, `crc32`, `pclmulqdq`, the SSE4.2 string compares, gathers and double-precision FMA)
  runs in the interpreter without leaving the region: the region stores the
  cached registers, calls the interpreter for that one instruction, loads the registers again and
  goes on, or leaves if the instruction jumped. That is about 25% faster than leaving and
  re-entering translated code around it. Only instructions that stop the machine or enter the
  kernel (`hlt`, `syscall`, `int`, `ud2`, far jumps) end a region. The run page's "Copy log"
  gives the share of instructions that ran translated, the time spent translating, and the
  instructions the interpreter ran most often, so a game's log shows what to translate next.
- **Each region is its own WebAssembly module** that imports the main module's memory and a
  translation helper, and is added to the function table, which the translator grows 256 slots
  at a time (Emscripten's `addFunction` grows it one slot per call and first reads every slot,
  which cost about as much as compiling the benchmark's regions).
- **Not handled yet:** self-modifying code. Writes to code that has already been translated are
  not detected.

`web/tests/jit_difftest.mjs` runs a guest twice in lockstep, translated and interpreted, and
compares every general register, `rip`, all flags and all 16 ymm registers (both halves) after each
translated region. For this test the translator computes every flag result, even ones a later
instruction overwrites, so the state also matches where a region stops early for the interpreter.
`MAX_BLOCK=1` translates one instruction per block to pinpoint a wrong translation, and
`LIVE_FLAGS=1` lets the translator skip dead flags as it normally does and compares everything
but the flags, so a flag skipped wrongly shows up as a branch going the other way. It checks about
2.5 million instructions of the integer demo, 85 million of the SSE demo, 15 million of the
instruction tests, 5 million of the AVX test and 23 million of the benchmark below, with no
differences. A guest that reads `rdtsc` can't be compared this way, because it reads the host's
clock.

The lockstep test also found bugs in Blink itself. `cmpps`/`cmpss`/`cmppd`/`cmpsd` wrote the
comparison result as the float -1.0 instead of an all-ones mask, and their "not less than" forms
were wrong for NaNs. `web/blink_overrides/ssefloat.c` is Blink's file with that fixed (and
`comiss`/`ucomiss` clearing AF, as the CPU does), and the build uses it in place of the original.
`inc` and `neg` set AF differently from the CPU, which the build patches (see below).

Translator bugs the tests found: a block that ended early at a 64-bit `imul` whose flags were
needed kept the old instruction addresses, so it jumped into the middle of an instruction
afterwards (blocks are now cut together with their address list, and flag liveness is
recomputed); `bsf` and `bsr` returned 0 for a nonzero source; and `imul` overwrote SF, ZF and PF,
which Blink keeps (the CPU leaves them undefined).

### Benchmark

`web/guest/jit_bench.c` holds 15 kernels typical of game code: LZ compression and decompression,
xxHash32, CRC32, particles, 4x4 matrix transforms, sorting, strings, a hash map, atomics, bit
manipulation, a bytecode interpreter, virtual calls, copies and a mix. It is built the way PS5 code
is (`clang -O2 -march=znver2`), so the compiler uses AVX, AVX2, FMA and BMI encodings throughout.
`jit_bench.mjs` runs it with the translator and with the interpreter alone, checks that both give
the same checksums (which match a native run of the same code), and prints each kernel's speed-up:

```bash
node web/tests/jit_bench.mjs --runs=3
```

On the shared build machine, where single runs vary by up to two times, the best of at least
eight runs (the translator's times include translating the code):

| Kernel | Translator (ms) | Interpreter (ms) | Speed-up |
| --- | --- | --- | --- |
| lz_compress | 3.1 | 53.2 | 17.3x |
| lz_decompress | 9.0 | 142.4 | 15.8x |
| xxhash32 | 0.1 | 2.1 | 21.3x |
| crc32 | 1.8 | 10.6 | 5.8x |
| particles | 1.3 | 11.9 | 9.3x |
| transform | 2.9 | 46.6 | 16.2x |
| sort | 3.5 | 53.6 | 15.2x |
| strings | 2.1 | 66.6 | 32.2x |
| hashmap | 1.4 | 30.0 | 21.0x |
| atomics | 0.4 | 17.0 | 41.5x |
| bits | 0.2 | 22.9 | 110.7x |
| vm | 2.1 | 48.7 | 23.0x |
| virtual | 2.6 | 49.4 | 19.1x |
| copy | 1.3 | 21.1 | 16.1x |
| mix | 0.1 | 7.0 | 48.0x |
| All 23.9 million instructions | 37 | 626 | 16.8x |

99.9% of the instructions ran translated; the interpreter ran one double-precision FMA in
place, and code run fewer than 32 times. That is about 600 million
instructions per second against 38 million for the interpreter. Step by step, the total went
from 201 ms (regions and AVX translation) to 130 ms with registers in locals, to 88 ms once
each piece of code was translated only once, to 53 ms once small functions, switch tables
and virtual calls stayed inside regions, to 40 ms with flag liveness across regions and
conditions worked out from the operands, and to 37 ms with masked moves translated (the
particles kernel ran 1.4 times faster). Translating the 38 regions takes about 8 ms once the
JavaScript engine has optimized the translator's own code, as in these best runs, and about 25 ms
in the first run of a page, while that code is still running unoptimized.

## Instructions Blink lacked

The PS5's CPU is an AMD Zen 2, and games are built for it. Blink raised SIGILL on several of its
instructions. `web/blink_overrides/kyty_ops.c` adds them: MOVBE; BMI1 (`andn`, `bextr`, `blsi`,
`blsmsk`, `blsr`); F16C (`vcvtph2ps`, `vcvtps2ph` with every rounding mode); AES-NI in legacy and
VEX forms (128 and 256 bit); SHA (`sha1*`, `sha256*`); SSE4a `extrq` and `insertq` (clang uses them
for byte shuffles on Zen 2); `xsavec`; and AMD's `clzero`, `monitorx` and `mwaitx`. The build
copies a few Blink sources with exact text replacements (`kyty_patch_blink` in `CMakeLists.txt`),
so the submodule stays untouched: `GetOp` is renamed so `kyty_ops.c` sees every opcode first, VEX
instructions are offered to `kyty_ops.c` before Blink's own dispatch, `0F 78` is decoded with its
two immediate bytes, `xrstor` accepts the compacted header `xsavec` writes, `lzcnt` returns the
count of leading zeros (Blink returned the index of the highest set bit), `inc` and `neg` set
AF as the CPU does, and the mistakes `insn_test` found (below) are corrected.

Five tests cover the instruction set, each run with the translator and with the interpreter:

- `guest/make_insn_test.py` generates 10,521 cases for `insn_test.c`: 7,521 forms of integer, SSE,
  AVX, FMA, BMI and x87 instructions (every operand width, addressing mode and prefix, high byte
  registers, conditions right after the instruction that sets them, MXCSR's rounding modes) and
  3,000 random sequences of 3 to 20 instructions with branches and loops. Each runs 80 times with
  other values, a quarter of them with the memory operand across a page boundary, and must leave the
  same registers, flags and memory as on a real CPU (`tests/insn_expected.txt.gz`). It found 12
  mistakes in Blink, now patched: `movnti` stored a vector register instead of the general one,
  `imul r32` left the sign in the high half of `rdx`, `bsf` and `bsr` cleared the destination for a
  zero source, `scas` subtracted the wrong way round, `cvtss2si` ignored the rounding mode, `lodsd`
  kept the high half of `rax`, `cmpxchg8b` and `maskmovdqu` lost or damaged bytes across a page
  boundary, `cmpxchg` cleared the high half of a register it didn't write, and `popcnt`, `lahf` and
  `cmpps` differed in rarer ways. The translator ignored MXCSR's rounding mode too.
  `build_insn_test.sh` builds the program and records a CPU's results; with a case number,
  it and `insn_test.mjs translator <number>` print that case round by round.
- `guest/cpu_ext_test.c` runs the added instructions on fixed and random inputs and compares with
  the same program run natively (`tests/cpu_ext_expected.txt`). It also runs the instructions NHL's
  log showed the interpreter running most (`vtestps`, `movzx` from `ch`, `movbe`, `cmpxchg16b`,
  `vmovntdqa`) in loops long enough for the translator to take them over; breaking any one of
  their translations on purpose makes the test fail. The AMD-only ones are checked
  against the documented behaviour.
- `guest/make_avx_test.py` generates `avx_test.c`, 315 AVX, AVX2, FMA, BMI2, ADX and SSE4.2
  instruction forms (masked loads and stores included) on random inputs (NaNs, infinities and
  denormals included), compared with a native run (`tests/avx_expected.txt`). It found the `lzcnt` and `ucomiss` bugs above. Left out
  are `vrcpps`/`vrsqrtps`, whose approximations are the CPU maker's own, and NaN inputs to FMA,
  where Blink returns a different NaN than the CPU.
- `guest/isa_sweep.c` runs 268 Zen 2 instructions once each and checks none of them faults.
- `guest/make_flags_test.py` generates `flags_test.c`, which reads all 16 condition codes with
  `jcc`, `setcc` and `cmov` right after `cmp`, `sub`, `add`, `and`, `or`, `xor`, `test`, `inc` and
  `dec` at 8, 16, 32 and 64 bits, on edge-case operands, and checks them against flags worked out
  in C (762,048 checks; the same program built natively finds none wrong on a real CPU). It covers
  the conditions the translator works out from the operands instead of the flags.

```bash
node web/tests/insn_test.mjs
node web/tests/cpu_ext_test.mjs
node web/tests/avx_test.mjs
node web/tests/isa_sweep_test.mjs
node web/tests/flags_test.mjs
```

## Performance

Measured with Node 24 on the build machine, best of five runs of 300 demo frames:

| Build | Million x86-64 instructions/s |
| --- | --- |
| Initial build (`-O3`, JavaScript-based setjmp) | 19 |
| Native WebAssembly exceptions for setjmp/longjmp | 28.5 |
| + full LTO (`-flto`) and `hlt` trap stubs | about 34 |
| + x86-64 to WebAssembly translator | about 350 |

With the translator the integer demo's CPU work runs at over 700 fps in Node; in the browser it is
capped by the display refresh rate. WebAssembly SIMD (`-msimd128`) made no difference to the
interpreter.

The SSE demo needs about 21 million instructions per frame:

| Build | Million instructions/s | fps |
| --- | --- | --- |
| Integer-only translator | 59 | 3 |
| + SSE translation | about 570 (520 in Chromium) | about 27 (25 in Chromium) |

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

## Loading PS5 executables

`src/guest_loader.cpp` loads plain ELF files and decrypted, uncompressed SELF files through
KytyPS5's own `Elf64::LoadSegment`. It does not decrypt anything. Position-independent programs
linked at 0, which is what PS5 executables are, are loaded at `0x800000000`.

It then reads the SCE dynamic info the same way `src/loader/runtimeLinker.cpp` does: the string
and symbol tables, the library and module ids (`DT_OS_IMPORT_LIB`/`EXPORT_LIB`,
`DT_OS_NEEDED_MODULE`/`MODULE_INFO` and their `_1` forms), each module's exports, and the
`DT_OS_RELA` and `DT_OS_JMPREL` relocation tables. Like `ParseProgramDynamicInfo`, it also takes
the standard tags (`DT_STRTAB`, `DT_SYMTAB`, `DT_RELA`, `DT_JMPREL` and their sizes), which newer
PS5 executables use: those tables are addresses in the loaded image rather than offsets into the
SCE dynlib data. Without a symbol count (`DT_OS_SYMTABSZ`), the symbols are counted by the hash
table. `run.html` warns when a module has neither kind, since nothing in it can be linked then.

Like `RuntimeLinker::Execute`, it also loads the game's own `/app0/sce_module/libc.prx` when it is
there, at the next free address after the program. Imports (`NID#library#module`) are linked to
the loaded modules' exports by NID, library and module, with the same `libSceLibcInternal` to
`libc` fallback. Imports nothing exports get their own `hlt` trap stub, and unresolved data imports
point at a zero page. It applies `R_X86_64_RELATIVE`, `_64`, `_GLOB_DAT`, `_JUMP_SLOT` and
`_DTPMOD64` relocations.

Thread-local storage follows `CreateThreadTls`: the main program's `PT_TLS` image is copied into a
block right below the thread control block, `fs` points at the TCB, and the TCB's first qword
points to itself. Blink handles `fs:` accesses (the translator leaves those instructions to the
interpreter). Before the entry point, libc's `DT_INIT` runs; it returns to an internal stub that
starts the next call. The entry point gets the parameter block (`argc`, `argv`) in `rdi` and an
exit handler in `rsi`.

### libkernel in the browser

`src/hle_kernel.cpp` implements every libkernel function KytyPS5 has, about 370 counting the
POSIX ones; the AMPR file functions (`sceKernelApr*`) are in `src/hle_ampr.cpp`. They follow
KytyPS5's versions in `src/libs/libKernel.cpp` and
`src/kernel/` but read and write guest memory through `kyty_cpu_read`/`kyty_cpu_write`. They cover
time and time zones, `__error`, `__tls_get_addr`, the procparam, `getargc`/`getargv`, `exit`,
threads (below), memory (below), modules, timer and user events, and files on the in-browser file
system, with `/app0` as the game folder (read-only, as on the console) and other mount points
under `/ps5`: open, read, write, `pread`/`pwrite`, `preadv`/`writev`/`pwritev`, seek, stat,
truncate, `fsync`, rename, unlink, `mkdir`/`rmdir`, directory listings (`getdents`,
`getdirentries` and `read` on a directory, in FreeBSD's dirent format) and asynchronous requests
(`sceKernelAio*`, with KytyPS5's ids, states and errors; a read from the game folder goes to the
page in the background while the program runs on, where KytyPS5 reads before the submit returns).
Writes to stdout and stderr show up in `run.html`'s log. There is no network: `socket` fails with `ENETDOWN`.

**Memory** follows `src/kernel/memory.cpp`: every mapping is recorded with its range, protection,
kind (reserved, flexible, direct, pooled, stack) and name, so `sceKernelVirtualQuery`,
`QueryMemoryProtection`, `IsStack` and the range names answer as on KytyPS5. Mapping honours
`MAP_FIXED`, `MAP_NO_OVERWRITE` and the alignment in the flags, with 16 KiB pages and 448 MiB of
flexible memory. Also there: `ReserveVirtualRange` (reserved pages fault until mapped),
`Munmap`/`Mprotect`/`Mtypeprotect`, direct memory allocation, release and query, `BatchMap`/
`BatchMap2`, memory pools (`Expand`, `Reserve`, `Commit`, `Decommit`, `Batch`, `GetBlockStats`),
PRT apertures and page table stats. Mapped memory is always fresh: two mappings of the same direct
memory don't share pages yet.

Direct memory is 12 GiB, KytyPS5's size for a PS5 game (its 12800 MiB budget less the 64 MiB
cache and the flexible memory), handed out like its `PhysicalMemory`: the first free range in the
search window that fits at the alignment, `EAGAIN` when none does, and released ranges (whole
blocks or parts of them) are free again and merged with their neighbours. A release unmaps every
mapping of that memory, and a checked release refuses with `ENOENT` when part of the range isn't
allocated. Only touched pages take memory in the browser, which can grow to 4 GB
(`-sMAXIMUM_MEMORY=4GB`; Emscripten's default stops at 2 GB). When it runs out, the guest gets a
bad memory access on memory it mapped, and the crash report says the browser most likely ran out
of memory. It also says when a game stopped itself with `int 0x41`, the abort PS5 games use on a
fatal error.

**Modules.** `sceKernelGetModuleInfoForUnwind` gives libc's unwinder a module's name,
`eh_frame_hdr`, `eh_frame` and loaded range, which C++ exceptions need. `GetModuleInfoFromAddr`,
`GetModuleInfo`, `GetModuleList` and `sceKernelDlsym` (by symbol name, hashed to a NID as KytyPS5
does) work on every loaded module.

Game folder paths are matched the way KytyPS5 finds them on Windows: a path the program spells
in another letter case, or with `.`, `..` or doubled slashes, still finds the file (the kernel test
opens `/app0/MEM.Bin` and `/app0/./sub/../LAZY.bin`). Paths the program looks for that aren't there
are counted, and the report of what it is doing lists them.

Game data files that weren't copied are registered with `addLazyFile(path, size)`. Opening one
gives a file handle without touching the data; a read on it returns status 3 (`IO_WAIT`) from
`runGuest` with the guest still inside the call. `run.html` then reads that slice of the file with
`File.slice()`, copies it in through `ioBuffer(n)` and calls `completeRead(n)`, which finishes the
guest's call, and the run loop carries on. Imports without a handler still stop the
program and are reported.

**Threads.** Guest threads take turns on the one emulated CPU, 200,000 instructions at a time.
A turn spans the system calls the thread makes, each counting as 200 instructions, so a thread
that polls a flag and calls the system on every pass (as NHL's main thread did, about once
every 35 instructions) still hands the CPU on. Before, each call started its turn afresh: such a
thread kept the CPU for good, and the threads it waited for never ran. A `pause` instruction (the
spin-wait hint in spinlocks and job systems) ends the turn at once while several threads take
turns, so a thread spinning on a flag another thread sets lets that thread run instead of
spinning for the rest of its turn. The kernel test checks both cases.
`scePthreadCreate` gives each thread its own registers (`kyty_cpu_save`/`kyty_cpu_load`), a stack
(4 MiB, or the attribute's size) and its own copy of the static TLS block with `fs` pointing at its
TCB, or runs on a stack the program allocated itself (`scePthreadAttrSetstack`). Thread
attributes are kept (`scePthreadAttrGet` reports a thread's real stack), and so are names,
priorities and affinity, though nothing schedules by them. Thread keys hold a value per thread.
Mutexes (recursive), read/write locks (several readers or one writer, with try and timed
variants), condition variables (including `scePthreadCondSignalto`), join, exit, cancel, yield
and sleeps are real: a call that has to wait returns `Action::Block`, the loader puts the thread back on the
trap stub so the call runs again when the thread next gets the CPU, and another thread runs.
Sleeping threads wake on the clock. When every thread is waiting or asleep, `runGuest` returns and
the page tries again on the next frame. There is no parallelism: one browser core runs every
thread.

Semaphores (`sceKernel*Sema`, `scePthreadSem*` and POSIX `sem_*`), event flags,
`sceKernelSyncOnAddressWait`/`Wake` and `_umtx_op` wait the same way, with timeouts. Mutexes,
conditions, attributes and the other objects the guest holds a handle to live in a 1 GiB guest
area mapped as it fills; destroyed ones are reused.
`sceKernelLoadStartModule` loads a module from the game folder at run time, links it against
everything loaded so far (new imports get trap stubs from a pre-mapped area of 65,536), and runs
its initializer through a small guest trampoline that stores the result in `*res` and returns the
module handle. Like KytyPS5's `RuntimeLinker`, it then retries every relocation that was still
unresolved in every module, so a program can call into a module it only loads later. A module
that stayed in the picked folder (anything outside `sce_module` is read on demand) is first read
whole by the page and put in the browser's file system, then the call runs again; a relative path
is taken from the game folder. A module that isn't in the game folder is named once in the log. Each module
has its own TLS block per thread: `__tls_get_addr` finds the module from the `DTPMOD64` value
(its handle) and copies in that module's TLS image the first time a thread asks.

### The other system libraries

`src/hle_system.cpp` has about 350 functions from the libraries games call while they start,
each following the KytyPS5 function of the same name and registered under the same NID:

- **SystemService, UserService, AppContent:** one user (id 1000, "Player") who is logged in,
  system settings (language, date and time format, the browser's time zone), the system event
  queue (with the entitlement update AppContent posts), app parameters from
  `sce_sys/param.json`, no add-ons, and `/temp0` for temporary data.
- **Sysmodule:** modules count as loaded; `libSceNpCppWebApi` is loaded from the game's
  `sce_module` folder, as KytyPS5 does.
- **PlayGo:** the chunk count comes from `sce_sys/playgo-chunk.dat`, the chunk XML files or
  `Data/chunkmanifest`, and everything is installed. Without any of them PlayGo reports that it
  wasn't started, as on KytyPS5.
- **Rtc and Random:** dates and ticks, RFC 3339 text, `time_t` and Win32 times, tick arithmetic.
- **Network and PSN, offline and signed out** (KytyPS5's default): NetCtl reports no connection
  and calls the game's callbacks once to say so, Net sockets exist but nothing arrives (an epoll
  wait sleeps for its timeout and reports no events), numeric
  addresses resolve, Ssl and Http create contexts, templates, connections and requests whose
  sending times out, and NpManager answers that the user is signed out, through state callbacks
  and requests. Http2 (`libHttp2.cpp`) has its own contexts, templates and requests with their
  options; sending and reading time out, and the asynchronous calls finish at once and fire the
  game's user event. The other PSN libraries (`src/hle_np.cpp`) follow: NpWebApi2 requests fail with
  NOT_SIGNED_IN, NpAuth requests finish with SIGNED_OUT, the store dialog (NpCommerce) is
  cancelled, NpEntitlementAccess reports the full game, KytyPS5's add-on licenses and no server
  entitlements, NpGameIntent has no intent, and Universal Data System events (how PS5 games report
  activity and unlock trophies) are accepted and checked. Trophy contexts register without the
  game's trophy list, so they report no trophies.
- **Save data:** saves are folders under `/ps5/savedata/<title id>` in the browser's file system,
  mounted at `/savedata0`-`15` as on KytyPS5 (create, open, unmount, delete, parameters, search
  with sorting and wildcards, save data memory, events). They last until the page is closed.
- **Dialogs:** message, save data, error and text input dialogs finish as if the player pressed
  OK; what they would show goes to the log.
- **Share, ContentExport and ConvertKeycode:** screenshots and video capture report that they
  aren't supported, as on KytyPS5, and feature and parameter calls are checked.
- **Ime** (`src/hle_ime.cpp`, from `ime.cpp`): the on-screen keyboard and the hardware keyboard
  open with all of KytyPS5's checks, the game's text goes into its work area and back, and
  `sceImeUpdate` hands the open events to the game's handlers. Nobody can type into it in the
  browser build, so the text stays as the game set it.
- **Fiber** (`src/hle_fiber.cpp`, from KytyPS5's `Fiber` namespace in `libKernel.cpp`): fibers that
  a thread runs (`sceFiberRun`) and that switch between each other (`sceFiberSwitch`) or back to
  the thread (`sceFiberReturnToThread`), which some engines build their job systems on. KytyPS5
  switches the host registers and stack; here a switch saves the guest registers the caller will
  have when its call returns and loads the other side's, and a fiber starts at its entry on its
  own stack, returning through a stub that ends it and goes back to the thread.

`src/hle_ampr.cpp` ports Ampr and the libkernel `sceKernelApr*` functions (`src/libs/libAmpr.cpp`),
which games use to load data in the background: file ids, command buffers, and the I/O (APR) and
memory (AMM) engines with their queues and priorities. Both engines run between guest
instructions, each command as soon as what it waits for (an address, a counter) is there. A read
from a file that stays in the picked folder goes to JavaScript, which reads it in 4 MB pieces in
the background while the game runs on; finished buffers write their result, fire AMPR events on
the game's event queues and wake threads waiting on them.

`src/hle_audio.cpp` ports AudioOut2, Ajm, Audiodec, Voice, Acm and AudioIn
(`src/libs/libAudio2.cpp`, `audioSpeakerArray.cpp`, `ajm.cpp`, `libAudio.cpp`, `libVoice.cpp`,
`acm.cpp` and `audio.cpp`):

- **AudioOut2:** users, contexts with their grain queue (which drains in real time, as on
  KytyPS5), channel and object ports, PCM, gain, position, spread and ambisonic attributes, port,
  system and speaker state, mastering states and speaker arrays (KytyPS5's VBAP panning and
  ambisonic decoding). Each channel port plays through an `sceAudioOut` port as stereo; object
  ports are panned into one stereo port per context (KytyPS5 renders them with OpenAL). A blocking
  push on a full queue sleeps the thread until a grain has played.
- **Ajm:** instances, batches and every job type, run as they are appended, as on KytyPS5.
  ATRAC9 is decoded by LibAtrac9 through KytyPS5's own `AjmAt9Decoder`. MP3, AAC and Opus need
  FFmpeg on the desktop, so here their frames are found as KytyPS5 finds them and decoded to
  silence of the right length: the game's streams keep their pace, without sound.
- **Audiodec:** ATRAC9, MP3 and AAC decoders with their parameter and stream information structs,
  KytyPS5's checks and error codes. AAC goes through the same decoder as Ajm's (frames found,
  FFmpeg's two frames of delay unless the game asks for none, silence); ATRAC9 and MP3 frames
  come out as silence of a frame's length, as on KytyPS5.
- **Voice:** voice chat ports with their types, bit rates, volumes, connections and attributes.
  No voice comes in or goes out, as on KytyPS5.
- **Acm:** contexts and batches; each job moves its batch on by its size, as on KytyPS5.
- **AudioIn:** ports with KytyPS5's checks, and no microphone: input is silence, paced like a
  real one.

`src/hle_videodec.cpp` ports the video decoders games use for cut scenes and menus, Vdecsw
(`src/libs/libVdecsw.cpp`) and Videodec2 (`libVideoDec2.cpp` and `videoDec2Decoder.cpp`):
compute queues, decoders and their memory, decoding, flushing and resetting, and picture
information, with KytyPS5's structs, checks and error codes. KytyPS5 decodes with FFmpeg, which
the browser build doesn't have, so this reads the streams' headers instead (H.264 and HEVC
parameter sets and slice headers, VP9 frame headers and superframes) to find each picture, its
size, bit depth, cropping, aspect ratio and colour, and hands the pictures out in display order
with their timestamps, as FFmpeg would, in KytyPS5's NV12 layouts. The pictures are black, so
a game's videos play for their full length without an image.

Psml, the PS5 Pro upscaler (PSSR and MFSR2, `src/libs/libPsml.cpp`), is in `src/hle_agc.cpp`.
Like KytyPS5 by default, the browser build is a base PS5: initializing it fails, and the other
functions report that it isn't initialized.

`src/hle_json.cpp` ports Json2 (`src/libs/libJson2.cpp`), `sce::Json`, the JSON library the PSN
web APIs and many games use for their own data. A game builds its `Value`, `String`, `Array` and
`Object` objects in its own memory with KytyPS5's layouts; their contents (string characters,
array elements and the values in objects) live in guest memory too, so the pointers the library
hands out work as the game expects, and freed contents are reused. Parsing types numbers as
KytyPS5 does, and serializing escapes strings and writes reals that read back the same.

At build time `tools/gen_nid_table.py` scans KytyPS5's `src/libs` for `LIB_NAME`/`LIB_FUNC` and
writes `kyty_nids.json`, which maps the 1,833 NIDs KytyPS5 implements (`LIB_FUNC_POSIX_KERNEL`
ones included) to their library and C++ function. When a program loads, `run.html` lists its unresolved imports per library with how many
KytyPS5 implements. When the program calls an import the browser build doesn't have,
`run.html` does what KytyPS5's `UnresolvedImportStub` does: the call returns 0 and the program
runs on. Each such function is logged the first time it is called (named from the table, and
marked when KytyPS5 doesn't implement it either), and the stats line counts them. With "Skip
missing system functions" unchecked, the page names the first one and stops there instead.

`guest/make_import_test.py` writes `import_test.elf`, a small hand-assembled program laid out like a
PS5 executable, with a RELATIVE relocation and two imports. `tests/import_test.mjs` checks that the
loader applies the relocations and stops at each import with the right NID, library and module:

`guest/make_link_test.py` writes a fake game folder (`eboot.bin` and `sce_module/libc.prx`) where
the program calls a function exported by libc, libc's initializer has to run first, and the program
reads a TLS variable through `fs`. `tests/link_test.mjs` checks all three:

`guest/make_hle_test.py` writes a program that maps flexible memory, reads a file from `/app0`,
calls `pthread_once` twice and calls `__error`; `tests/hle_test.mjs` checks the results, once with
the file in memory and once read on demand.

`guest/kernel_test.c` is a C program that looks up libkernel functions by NID at run time (through
a sixth HLE call, `resolve`) and checks 330 results: thread attributes and user stacks,
per-thread keys, errno and core numbers, the time stamp counter, mutexes, conditions, rwlocks,
semaphores, `SyncOnAddress`, `_umtx_op`, event queues (asking without waiting, events that stay
triggered and ones delivered once, waking a thread, deleted queues), timer events, time zones, `mmap`, direct memory (allocation in a window, reuse after a release, partial
and checked releases, releases unmapping, the requests the kernel refuses), translated code kept
when fresh memory is mapped and dropped when its own memory is replaced, code that loses its
translation cache entry found again instead of translated again, `argc`/`argv`, file and
directory calls, game folder paths spelled another way, and `sceKernelAio` reads (some in the
background) and writes.
`guest/big_memory_test.c` maps 2.5 GiB of direct memory and touches every page, so the browser's
memory grows past 2 GB, and reads it back with translated code (it needs about 3 GB of RAM). `tests/kernel_test.mjs`
runs it with the translator and the interpreter and names any function it reaches that isn't
implemented. `guest/system_test.c` does the same for the other system libraries (210 checks:
the services, PlayGo, Sysmodule, Rtc, NetCtl and NpManager callbacks into the program, sockets,
epoll waits, Http and its URI parsing, escaping and building, save data with files, parameters, search and
memory, and the dialogs);
`tests/kernel_test.mjs system_test.elf` runs it. `guest/ampr_test.c` (146 checks) reads files
through APR command buffers, from the file system and from a lazy file in several background
pieces, and checks waits, counters, AMPR events, AMM mappings and thread-exit destructors.
`guest/audio2_test.c` (162 checks) drives AudioOut2 contexts, ports and the grain queue, speaker
arrays (with float arguments), and Ajm: a real ATRAC9 superframe whose decoded samples must match
LibAtrac9's on the desktop, MP3 and Opus frames, gapless decoding and sideband results;
`tests/kernel_test.mjs` then checks the grains the ports played. `guest/json_test.c` (491 checks)
parses, builds, copies, serializes and iterates Json2 values, `guest/np_test.c` (211 checks)
drives the PSN libraries signed out, and `guest/agc_test.c` (633 checks) compares every packet the
Agc builders write with the encodings in KytyPS5's `agc.cpp`, patches packets, creates and fuses
shaders, grows command buffers through guest callbacks (one of them nested in another) and runs
command buffers with writes, branches, `COND_EXEC`, the driver's blocks, flips on both queues,
and waits (`WAIT_REG_MEM` of both sizes, a semaphore signalled from a compute queue, `REWIND`)
that hold their queue while other queues carry on.
`guest/videoout_test.c` (178 checks) opens ports on each bus, registers and changes buffer sets,
flips (with masters and slaves) and checks the flip and vblank status, the four kinds of events
with their counts and data, and the output modes. `guest/pad_test.c` (228 checks) opens the
controller ports of each player, reads samples while `tests/kernel_test.mjs` moves the controller
(the program prints `@pad` lines for it), sets trigger effects and follows their states as the
triggers move, and calls the Sense controller, mouse and keyboard functions.
`guest/media_test.c` (2,037 checks) drives Voice ports and the Audiodec decoders, then both video
decoders on real streams from FFmpeg's encoders (`guest/make_media_streams.py` writes them into
`guest/media_streams.h`): H.264 with B-frames, cropping, a sample aspect ratio and BT.709 colour,
HEVC Main 10, and VP9 with hidden frames in superframes and a picture shown again. Each picture
must come out once, in display order, with the size and picture information ffprobe reports.
`guest/misc_test.c` (290 checks) covers the last libraries in a commercial game's import list:
Acm batches, AudioIn ports and their pacing, Http2 with its asynchronous events, Share,
ContentExport, ConvertKeycode, and Ime with every check of opening it, its text and the events
`sceImeUpdate` hands to the program's handler. `guest/fiber_test.c` runs a fiber from a thread,
switches between two fibers and back to the thread, resumes them, ends one by returning from its
entry, and checks the values each side gets, their stacks and the states that refuse a call.
`tests/module_test.mjs` also checks that a
program can call a function in a module it loads at run time, and that the function's
`__tls_get_addr` gets the module's own TLS rather than the program's. It loads the module four
ways: copied into the browser's file system, left in the picked folder (read whole on demand),
asked for by a path relative to the game folder, and as the game's own copy of a system module
that `sceSysmoduleLoadModule` loads.

```bash
node web/tests/import_test.mjs
python3 web/guest/make_link_test.py /tmp/linktest && node web/tests/link_test.mjs /tmp/linktest
python3 web/guest/make_link_test.py /tmp/linktest-std --std-tags && node web/tests/link_test.mjs /tmp/linktest-std
python3 web/guest/make_hle_test.py /tmp/hletest && node web/tests/hle_test.mjs /tmp/hletest
python3 web/guest/make_thread_test.py /tmp/threadtest && node web/tests/thread_test.mjs /tmp/threadtest
python3 web/guest/make_module_test.py /tmp/moduletest && node web/tests/module_test.mjs /tmp/moduletest
node web/tests/kernel_test.mjs
node web/tests/kernel_test.mjs system_test.elf
node web/tests/kernel_test.mjs ampr_test.elf
node web/tests/kernel_test.mjs audio2_test.elf
node web/tests/kernel_test.mjs json_test.elf
node web/tests/kernel_test.mjs np_test.elf
node web/tests/kernel_test.mjs agc_test.elf
node web/tests/kernel_test.mjs videoout_test.elf
node web/tests/kernel_test.mjs pad_test.elf
node web/tests/kernel_test.mjs media_test.elf
node web/tests/kernel_test.mjs misc_test.elf
node web/tests/kernel_test.mjs fiber_test.elf
node web/tests/kernel_test.mjs big_memory_test.elf  # needs about 3 GB of RAM
python3 web/guest/make_video_test.py /tmp/videotest && node web/tests/video_test.mjs /tmp/videotest
python3 web/guest/make_gpu_test.py /tmp/gputest && node web/tests/gpu_test.mjs /tmp/gputest
python3 web/guest/make_audio_test.py /tmp/audiotest && node web/tests/audio_test.mjs /tmp/audiotest
```

### Display and controller

Event queues (`sceKernelCreateEqueue`, `WaitEqueue` with timeouts, user events), VideoOut and
the controller run in the browser too:

- **VideoOut:** `src/hle_videoout.cpp` ports KytyPS5's `videoOut.cpp` and VideoOutVrrStatus: the
  main, overlay, sub and headset ports, buffer sets and their attributes, flips (from
  `sceVideoOutSubmitFlip` or a command buffer's flip packet) with their status, flip masters, flip,
  vblank (60 Hz), pre-vblank and output-mode events with KytyPS5's counts and data, and output
  modes, all with its checks and error codes. A flip is shown once the draws submitted before it
  are drawn, rather than at the next vblank, and there is no Hmd2 library for the headset's own
  buffers. On a flip of the main port, `runGuest` returns status 4 (`PRESENT`); `getFrame()`
  converts the flipped buffer (A8R8G8B8 or A8B8G8R8) to RGBA and `run.html` draws it on the
  canvas, one frame per animation frame. This shows images the CPU drew in linear layout; games
  draw with the GPU into tiled buffers (see "GPU command buffers" below).
- **Controller:** `src/hle_pad.cpp` ports KytyPS5's `controller.cpp`, `padVr.cpp` and `libPad.cpp`:
  standard and special ports for four players (user ids 1000 to 1768), samples read with
  `scePadRead` (the unread ones, up to 64) and `ReadState`, controller information, trigger effects
  and their states, device classes, and the Mouse and Keyboard libraries, with KytyPS5's checks and
  error codes. Player 1 is the keyboard (arrows, Z/X/A/S = Cross/Circle/Square/Triangle, Q/W =
  L1/R1, 1/2 = L2/R2, Enter = Options, I/J/K/L = left stick) and any gamepad, through the Gamepad
  API, sent once a frame. There is no motion sensor or touch pad, light bar and vibration aren't
  shown, and without a virtual headset the Sense controller ports don't open, as in KytyPS5.
- **UserService:** one signed-in user (id 1000, "Player").
- **Sound:** `sceAudioOutInit`, `Open`, `Output`, `Outputs`, `SetVolume`, `GetPortState`,
  `GetSystemState` and `Close`, following KytyPS5's `src/libs/audio.cpp`: 32 ports, all eight
  sample formats (16-bit and float; mono, stereo and 7.1), per-channel volume. Each output is
  converted to stereo float (7.1 mixed down) and queued; `takeAudio()` hands it to the page, and
  `src/audio_web.mjs` schedules it back to back on a WebAudio `AudioContext`, a little ahead of
  the current time. Like KytyPS5 with a port that has no device, an output returns when its buffer
  is due by the port's sample clock, so the game produces sound at the speed it plays. Browsers
  start audio only after a click or key press, and the run page's "Sound" box mutes it.
  `AudioOut2`, the newer PS5 interface, plays through these ports (see "The other system
  libraries").

`guest/make_audio_test.py` (the "Sound test" program) plays a one-second 750 Hz tone through
`sceAudioOutOutput`, halving the left channel with `SetVolume` part way, and closes the port right
after its last `Outputs` call. `tests/audio_test.mjs` checks every sample, the pacing and the
error for a closed port; the browser test checks that an analyser on the page hears the tone.

`guest/make_video_test.py` draws 120 frames with the CPU into two VideoOut buffers, flips them and
waits for the flip event, turning green while Cross is held.

`guest/make_thread_test.py` starts two threads that increment a shared counter under a mutex,
yielding inside the critical section so a broken mutex would lose updates, then signal a condition
variable and get joined.

### GPU command buffers

`sceAgcDriverSubmitDcb`, `SubmitMultiDcbs`, `SubmitCommandBuffer(s)` and `SubmitAcb` hand the
command buffers to a PM4 front end in `src/hle_kernel.cpp` that walks them like KytyPS5's
`CommandProcessor` (`pm4Handlers.cpp`), following `INDIRECT_BUFFER` calls and chains. It carries
out the packets whose effects the CPU can see: `WRITE_DATA`, `COPY_DATA`, `DMA_DATA` copies and
fills, and `RELEASE_MEM`/`EVENT_WRITE_EOP` fence labels (32-bit, 64-bit and clock) with interrupts
that wake `sceAgcDriverAddEqEvent` queues. So programs that wait on GPU fences carry on.
Occlusion queries (`EVENT_WRITE` of the depth buffers' counters) report every draw as visible, as
KytyPS5 does without `--occlusion-queries`, and `SET_PREDICATION` skips the packets it should, by an
occlusion query's result or a value in memory.
`guest/make_gpu_test.py` and `tests/gpu_test.mjs` check the packets.

What the packets do to memory happens in the order of the command buffer, also with the draws and
dispatches among them, which the page carries out later. So once something is recorded for the page,
fences, flips, query results and memory commands queue up behind it, and each takes effect when
everything before it has (`GpuEvent`). The page meets a memory command among the draws: it is carried
out there and then if no shader before it has results on their way to guest memory. If one has, it has
to wait for them (a game may take the value it writes as the sign that they are there), but the draws
after it must already see what it writes. So it is held: guest memory has what it writes only while the
page encodes the rest of the batch, and gets its old contents back before the program runs again, until
the results have landed. A copy of memory that only the GPU has the results of yet is made on the GPU.
"GPU memory commands in order" (`guest/make_order_test.py`, `tests/order_test.mjs`) mixes them with
dispatches.

The queues work like KytyPS5's `GuestGpu`: queue 0 is graphics and each driver compute queue
(0x20 to 0x57) has its own, each with its own registers, running its submissions in order. A
`WAIT_REG_MEM` (32 or 64-bit) whose compare fails, a `MEM_SEMAPHORE` wait on a zero counter or a
`REWIND` not yet marked valid suspends the submission at that packet (KytyPS5's `SuspendPm4`),
and the queue's later submissions wait behind it while other queues carry on. The condition is
checked again whenever the guest calls a system function and when the page finishes a batch of
GPU work; the submission then resumes from that packet, re-reading its command buffers. A label
that a fence held for the browser GPU is about to write counts as written, since WebGPU runs the
recorded work in order. A wait that nothing satisfies for 5 seconds is let through, with a line
in the log, so that a label this build never writes doesn't stop the GPU for good (KytyPS5 would
wait forever). Copy log lists each waiting queue: the packet, the address, the compare and what
is in memory there.

`src/hle_agc.cpp` ports libSceAgc, the library games build those command buffers with
(`src/libs/agc.cpp`): all 184 of KytyPS5's functions besides the submits. The `Dcb`/`Acb`/`Cb`
builders write the same PM4 packets as KytyPS5, including its driver blocks tagged through
`SQ_THREAD_TRACE_USERDATA_2` (flips, waits until a buffer is safe to draw to, workloads, queue
resets, context state), into the game's command buffer in guest memory. When the buffer is full,
the builder calls the game's grow callback (it runs in the guest, and may itself build packets)
and then finishes the packet in the room it made. Also there: the helpers that patch packets,
`CreateShader`, fusing shader halves, primitive state, GS oversubscription, interpolant mappings,
KytyPS5's register defaults tables and the driver's queries. The command processor runs what the
builders write: `WRITE_DATA` (one address or many), `CbBranch`'s compare-and-branch, `COND_EXEC`,
flips from either queue (shown as `sceVideoOutSubmitFlip` would, with their flip labels), and it
skips the driver blocks it has no use for. Resource registration (a debugging aid) is off, as on
KytyPS5.

### Shaders: KytyPS5's recompiler, naga and WebGPU

PS5 shaders are translated by KytyPS5's own shader recompiler (`src/graphics/shader/recompiler`,
RDNA2 decode, control flow, IR passes and the SPIR-V back end), compiled into `kyty_web.wasm`
unchanged apart from three web stand-ins:

- `src/srt_walker_web.cpp` replaces `SrtWalker.cpp`. The SRT walker works out, before a draw,
  which descriptors and constants a shader will read from the game's resource tables. The desktop
  build compiles that walk to x86 with Xbyak, which can't run in WebAssembly. The web version
  keeps KytyPS5's analysis code as is and runs the result with a small interpreter that follows
  the x86 code's rules (reachability passes, restarts, gating, bounds checks, scratch layout).
  Its loads read the running game's memory through `SetSrtGuestRead`.
  `tests/native_walker/run.sh` builds KytyPS5's own walker test suites (ResourceMaterialization,
  ScalarProvenance and ResourceTracking) natively against this file, and all three pass.
- `shims/xbyak/xbyak.h` gives `ResourcePlan::srt_code` a type to point to.
- `shims/graphics/host_gpu/renderer/cache/bufferCache.h` supplies the page constants the SPIR-V
  back end needs instead of the Vulkan buffer cache.

`compileShader(code, stage, wantIr, userData)` (embind) returns the SPIR-V and what to bind:
the `shader_data` words and the guest range of each buffer, filled the way KytyPS5's
`RenderExecutor` fills them (`descriptors.cpp`). WebGPU has no push constants, so shaders are
compiled with an empty push window and take that data from a storage buffer instead.

`spirv_to_wgsl/` is a small Rust crate around [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga)
that turns the SPIR-V into WGSL. It first drops the float-controls modes (denormal and rounding
control) that WebGPU doesn't have. WebGPU also has no arrays of buffers, textures or samplers, so
each array element becomes its own binding (array indices must be constant), and bindings are
renumbered with a map back to KytyPS5's. Arrays of images are split in the SPIR-V itself, one
variable per element used, since naga can only sample through an array element, not load or
store. KytyPS5 declares storage images without a format, which WGSL needs, so
`translate_with` takes a list of `binding element format` entries that the page fills in from
each image's T#, and sets read, write or read-write access from what the shader does with it.
Storage buffers a shader never writes are made read-only, since WebGPU vertex shaders can't have
writable ones. naga can't read `OpUMulExtended` and `OpSMulExtended` (from `v_mul_hi_u32` and
friends), which become 16-bit-limb arithmetic. WGSL has no `isNan` or `isInf`, so naga's WGSL
writer refuses `OpIsNan` and `OpIsInf`, which KytyPS5 emits for the GPU's NaN-aware `v_max_f32`,
`v_min_f32`, `v_cvt_u32_f32` and the like: on 32-bit floats they become tests of the bits (the
magnitude above an infinity's for a NaN, equal to it for an infinity), which also hold where the
browser's shader compiler assumes there are no NaNs. NHL's log showed 719 draws skipped over it.
KytyPS5 keeps integers unsigned and picks the signed instruction where one is meant
(`OpShiftRightArithmetic`, `OpBitFieldSExtract`, `OpConvertSToF`, `SMin` and so on), but naga goes
by the operands' type, so negative numbers came out as large ones: `lower_signs` casts the
operands and results to the sign the instruction names. It also turns "unordered" float
comparisons, which naga reads as ordered ones, into the opposite comparison negated, so that a
NaN gives what the GPU does. `OpMemoryBarrier`, which KytyPS5 puts after every atomic, is dropped:
WGSL's barriers also wait for the workgroup's other threads, so browsers only take them where
every thread goes.
KytyPS5 runs a guest wave on a host subgroup; naga can't read
`OpGroupNonUniformBallotBitExtract`, which becomes plain bit arithmetic, WGSL that uses subgroups
gets `enable subgroups;`, and `translate_opts` can lower every subgroup operation to a wave of one
lane (below). `src/gpu_web.mjs` ties the two together for WebGPU, caches the results and drops clip distances on
devices without the `clip-distances` feature.

Two fields of KytyPS5's SPIR-V `Profile` say what WebGPU lacks (both are true for Vulkan).
Without `narrow_storage`, buffers of 8 and 16-bit elements are read and written as 32-bit words:
a load shifts and masks its word, and a store merges its bits into the word in a
compare-exchange loop, since other threads may write the rest of it. Without `signed_atomics`,
which naga can't tell from unsigned ones, `buffer_atomic_smin` and `smax` are such loops too. The
"GPU 8 and 16-bit buffer elements test" (`guest/make_narrow_test.py`) loads and stores both sizes,
sign-extended and through typed buffers, twice, the second time reading what the first wrote
through buffers that overlap; NHL's log showed one compute shader skipped every frame over them.

`gpu.html` is the self test. Hand-assembled RDNA2 shaders go through the whole path: a vertex
shader that places a triangle by vertex index, a pixel shader that writes magenta, and a pixel
shader that loads a buffer descriptor from a table in PS5 memory and reads a constant through it.
A third pixel shader samples a Standard4KB-tiled PS5 texture through a T# and S#. The page draws
them with WebGPU, reads the pixels back and checks them. `tests/shader_test.mjs` checks the
recompiler, walker and naga steps in Node, including a pixel shader whose NaN-aware `v_max_f32`
and `v_cvt_u32_f32` become `OpIsNan`, NaN and infinity tests on vectors, 8 and 16-bit buffers and
signed operations.

Textures (`src/texture_web.cpp`): a T# is decoded, the texture is read from guest memory and
detiled on the CPU with KytyPS5's own tiling tables (`graphics/guest_gpu/tile.cpp`), addressed the
way KytyPS5's `gpu_tiler_*.comp` shaders do, then uploaded with WebGPU. The formats follow
KytyPS5's Vulkan format table wherever WebGPU has the same one: 8, 16 and 32-bit channels as
UNorm, SNorm, UInt, SInt or float (one, two or four of them), 11:11:10 and 9:9:9:5 float,
10:10:10:2, sRGB, and BC1 to BC7. 16-bit UNorm and SNorm channels become half floats, since
WebGPU needs an optional feature for them. BC textures stay compressed where the device has
`texture-compression-bc` (and `-sliced-3d` for 3D ones); elsewhere, as on many ARM Chromebooks,
they are decoded on the CPU with [bcdec](third_party/bcdec/README.md) into RGBA8 (BC1, BC2, BC3,
BC7), R8 or RG8 (BC4, BC5) or RGBA16F (BC6H). DST_SEL is applied to RGBA8 texels as they are
read; other formats get it as a view swizzle (`texture-component-swizzle`, Chrome 143 and
later), and are read unswizzled on browsers without it. Whole mip chains are read,
laid out as KytyPS5's `TileGetTiledTextureLayout` and `TileGetTextureSize` describe them (each
layer or slice holds the tail block first, then the levels from the smallest to level 0, linear
rows padded to 256 bytes), and the view follows the T#'s `BASE_LEVEL`, `LAST_LEVEL`,
`BASE_ARRAY` and `DEPTH`, as KytyPS5's `ResolveTexture` does. 2D arrays and cube maps become
WebGPU 2D array textures (a cube has at least six faces and is sampled as an array, like
KytyPS5's SPIR-V does), 3D textures keep their slices, and 1D textures are read as one row. A
shader that samples one layer of an array as a plain 2D texture gets a view of that layer.
S# samplers become WebGPU samplers as KytyPS5's `SamplerCache` makes them: wrap, mirror and
clamp modes, point or linear filtering, the LOD range (level 0 only without a mip filter),
anisotropy, and `DEPTH_COMPARE_FUNC` for shaders that compare depth. WebGPU has no border
colours, LOD bias or unnormalized coordinates. `tests/texture_test.mjs` checks linear and tiled
reads against the tiler's swizzle, a 256x256 Standard4KB chain of 9 levels and 3 layers against
offsets captured from KytyPS5's tiler, a cube, a linear mip chain, a linear 3D texture, 16-bit
normalized channels, 32-bit integers, and BC1, BC4 and BC6H kept as blocks or decoded; the browser
test reads BC1 and BC4 textures back from the GPU both ways.

Not done yet: image atomics (WebGPU has none), 1D storage images, 1D arrays, multisampled
textures, resource arrays indexed at run time, and WebGPU's limit of 8 storage buffers per stage.

### Game draws

The PM4 front end in `hle_kernel.cpp` keeps the SH, context and uconfig registers that
`SET_SH_REG`, `SET_CONTEXT_REG` and `SET_UCONFIG_REG` write (and their indirect forms), plus
`INDEX_BASE`, `INDEX_TYPE`, `INDEX_BUFFER_SIZE`, `NUM_INSTANCES`, `SET_BASE` and `CLEAR_STATE`.
Each `DRAW_INDEX_AUTO`, `DRAW_INDEX_2`, `DRAW_INDEX_OFFSET_2`, `DRAW_INDEX_MULTI_INST` or
indirect draw (below) snapshots what a draw needs (`src/draw_record.cpp`): the NGG vertex shader
(`SPI_SHADER_PGM_*_ES`) and pixel shader addresses, user data and `RSRC` words, the pixel shader's
inputs, all eight colour targets with their metadata, blending and write masks, the colour export
setup, the depth and stencil buffers, tests and clears, the viewport, clipping, culling and depth
bias, the primitive type and restart index, and the scissor rectangle, worked out as KytyPS5's
`calc_final_scissor` does from the screen, window, generic, viewport and clip-rectangle scissors.
Registers the program never set take KytyPS5's `HardwareContext` defaults. `compileShader` sets up a
stage's inputs from the record as KytyPS5's pipeline cache does: which export goes to which target
and in what channel order, integer and packed targets, what a shader's second colour is for,
early exits, wave size.

`run.html` hands these records every frame to `src/gpu_web.mjs`, which recompiles the shaders read
from guest memory, renders into a WebGPU texture per guest colour target (8, 16 and 32-bit per
channel, 10:10:10:2 and 11:11:10 layouts) and depth buffer, and caches pipelines by shader and
state. `src/draw_state.mjs` makes WebGPU state of the registers the way KytyPS5 makes Vulkan's,
where WebGPU has the same:

- A viewport that mirrors the picture, reaches past the target or has depths outside 0 to 1 becomes
  one over the whole target, with the vertex shader's positions transformed and a scissor for what
  the guest's would clip.
- Targets with their channels in another order are BGRA textures or get the shader's channels in
  that order, and a texture read puts them right again. Where that moves alpha, blending takes it
  from a second output (KytyPS5's `ClassifyBlendMapping`), as shaders with two colours do; both need
  the device's `dual-source-blending`.
- WebGPU has one depth bias, one stencil reference and one pair of stencil masks for both faces, and
  restarts strips only at the index that is all ones: other restart indices, and flat inputs from a
  primitive's last vertex, make the page rewrite the indices (`expandPrimitives`).
- Draws without a pixel shader or colour targets draw to the depth buffer alone.
- `CB_COLOR_CONTROL`'s modes that carry out compression metadata draw nothing, one resolves target 0
  into target 1, and `DB_RENDER_CONTROL` can copy a depth buffer to a colour target.

Consecutive draws to the same attachments share a render pass, unless a shader of theirs writes memory
or textures, which WebGPU keeps apart from what a pass reads. A pass's attachments have one size in
WebGPU, so a colour target of another is drawn through a stand-in and copied back.

PS5 games clear most surfaces without drawing. They fill a surface's compression metadata (HTILE for
depth, DCC or CMASK for colour) with a code, or its own memory with one value, by `DMA_DATA` or a
compute shader. KytyPS5's images are never compressed, and neither are these. As there, a fill at the
address of a depth buffer's HTILE clears each of its slices to `DB_DEPTH_CLEAR` at the next draw to it.
The metadata of a colour target or texture is read when a draw is about to use it: if all of a slice's
is one code, the slice is cleared to what the code stands for (black, white, either with alpha of zero
or one, or `CB_COLOR_CLEAR_WORD`), and the metadata gets the code for texels stored as they are
(`TextureCache::MaterializeColorClear`; `src/fast_clear_web.cpp`). A render pass that draws to the slice
next starts with the clear. Compute shaders that only store one value all over a buffer or a stencil
plane, which KytyPS5's recompiler recognizes, are carried out without the GPU (`clearOrFill`). A fill of
all of a surface's memory clears its texture.

"GPU draw state test" (`guest/make_state_test.py`) draws 29 pictures with 62 draws that each use a
different piece of that state, and "GPU clear test" (`guest/make_clear_test.py`) 24 pictures of cleared
surfaces. `tests/browser_state_test.mjs` checks their pixels, twice, since a pipeline's first draws get
command buffers of their own (below) and only later ones share passes. `tests/draw_state_test.mjs` checks
the rest of `draw_state.mjs` in Node.

When the game flips (`sceVideoOutSubmitFlip`) to a buffer
the GPU rendered, that texture is shown directly; otherwise the buffer is read from guest memory
as before. Programs that never flip show the last target drawn, and a flip a program makes
just before it exits is shown once the GPU work before it is done. sRGB colour targets are
WebGPU textures of the linear format drawn through an sRGB view, so a flip shows their bytes as
they are. `run.html?gpu-readback` shows frames through the 2D canvas instead, for browsers
whose WebGPU canvas does not work (headless test runs).

Textures are cached by T# and re-read (with one bulk read of guest memory, then detiled) only
when an XXH3 hash of their guest bytes changes, checked at most once per batch of draws. A T#
that points at a colour target the GPU rendered binds that WebGPU texture instead, so
post-processing passes read what earlier draws produced. A T# that points at a depth buffer the
GPU rendered (shadow maps, depth read by post-processing) binds that depth buffer: as it is for
compare samples and loads, and through a float copy for filtered samples (WebGPU can't filter
depth formats; the copy is 32-bit where the device filters `r32float`, 16-bit otherwise, and is
made again only after the depth buffer was drawn to). What each binding of a shader expects is
read from its WGSL. The browser test reads a rendered depth buffer all three ways.

The "GPU command buffer draw test" program in `run.html` (from `guest/make_draw_test.py`)
draws a triangle purely from its own command buffer three times, so that its red only reaches
1.0 if both the depth test and blending work, copies that target into a second one by sampling
it as a texture, then flips to the second. `tests/draw_test.mjs` checks the records and
`tests/browser_draw_test.mjs` (Playwright, headless Chromium with SwiftShader WebGPU) checks the
pixels that reach the screen.

`DISPATCH_DIRECT` is recorded in the same stream (compute program, user data,
`COMPUTE_NUM_THREAD_*`, `COMPUTE_PGM_RSRC2`), compiled with the compute input setup of KytyPS5's
`ShaderGetStaticInputInfoCS` and run as a WebGPU compute pass. Shaders get a copy of the guest memory each buffer covers, one per range and batch. What they
write stays on the GPU for later draws and dispatches in the batch, whose own copies of the same
memory are brought up to date there, and is copied back to guest memory afterwards. Only the
bytes that changed are: a buffer often covers more than its shader writes (KytyPS5's unbounded
V#s are cut at 16 MB here), and copying all of it back would undo what the program wrote there
while the GPU ran. A batch starts once the one before it is done, and work that has to read
guest memory an earlier dispatch of its batch wrote (thread-counted indirect dispatches,
primitives and indices rewritten on the CPU, textures) waits for those results to land first.
WebGPU can't block, so `run.html` turns on fence
deferral: a `RELEASE_MEM` / `EVENT_WRITE_EOP` behind recorded draws is held in `hle_kernel.cpp`
until the page reports that batch's GPU work and write-backs are done (`completeDrawBatch`), and
only then is the label written and the graphics event triggered. A game polling or waiting on
its fence keeps running in the meantime and sees the results once it is signalled. The "GPU
compute dispatch test" program (`guest/make_compute_test.py`) stores 64 values with
`buffer_store_dword`, spins on its label and exits with thread 5's value; a `WAIT_REG_MEM` for
that label follows in its command buffer. `tests/compute_test.mjs` checks the deferral and that
the wait passes while the label is held, and the browser test checks the program exits with 105. Batches complete
in order, so a later batch with nothing to write back can't release an earlier batch's fence.

WebGPU checks shaders and commands in the background and only tells a page that asks: work with a
mistake in it does nothing, and neither does anything else in its command buffer. So the draws of
a new pipeline get a command buffer of their own until the browser has accepted the pipeline; the
page counts draws lost to a refused shader, with the browser's reason, and skips them from then on.

Compute and pixel shaders that write textures (`image_store`, `image_store_mip`) bind WebGPU
storage textures, typed from the T#. When the page starts it checks which formats this device
can write, read, and read and write as storage (`texture-formats-tier1` and `-tier2`,
`bgra8unorm-storage`) and can render to. A shader writes the texture directly where the device
allows it; otherwise a write-only image goes through an `rgba32uint` or `rgba16float` stand-in
that a small render pass copies into the real texture after the pass. sRGB images are written
through their UNorm format, and integer shaders may write SInt images, both as KytyPS5's
`StorageViewFormat` does. Images a shader writes live on the GPU like colour targets: later draws
and dispatches that sample the same address get the written texture (whole mip chains, array
layers and 3D slices; the T#'s `BASE_LEVEL` and `BASE_ARRAY` pick what is written, and
`image_store_mip` gets one view per level from `BASE_LEVEL` to `LAST_LEVEL`, as in KytyPS5), a
colour target is turned into a storage texture in place when a compute shader first writes it,
and a flip to an image shows it directly. A shader that
reads and writes the same image (`image_load` and `image_store`) gets two bindings, as in
KytyPS5; WebGPU won't let one pass sample a texture and store to it, so such a pass reads a copy
made just before it. The "GPU compute shaders writing textures test" (`guest/make_storage_test.py`,
`tests/storage_test.mjs`) writes an RGBA8 gradient, a two-channel half-float image and a 32-bit
integer image the shader also reads, then flips the gradient; the browser test checks all three
and the screen, then runs it again with those formats marked unsupported so the stand-ins are
used. Written textures are not copied back to guest memory yet.

The "GPU scissor, stencil and two render targets test" (`guest/make_raster_test.py`,
`tests/raster_test.mjs`) draws once with a scissor that writes stencil, then once through the
stencil test into two targets; only the left half of its triangle may end up coloured in either.

Indirect draws and dispatches (`DRAW_INDIRECT`, `DRAW_INDEX_INDIRECT`, their `_MULTI` forms with
a count in the packet or in memory, and `DISPATCH_INDIRECT`) read their arguments from the
address `SET_BASE` gave, as KytyPS5's `DrawIndirectMulti` does. The hardware hands the draw's
bases to the shader only through user SGPRs the packet names (vertex offset, instance offset,
first index, draw index), so each record is drawn with those words of its user data patched.
Arguments in guest memory are read when the batch is drawn and become one draw per record
(at most 4096). Arguments a compute shader of the same batch wrote are still on the GPU, so a
small compute pass turns each record into WebGPU's indirect layout and writes its patched user
data, and the draws use `drawIndirect` / `drawIndexedIndirect` (a record past the count draws
nothing); `DISPATCH_INDIRECT` uses `dispatchWorkgroupsIndirect` the same way. Dispatches whose
initiator counts threads rather than groups are compiled with KytyPS5's thread-dimension
masking. Vertex shaders take their user data from s8, as KytyPS5's pipeline cache sets them up
(s2 and s3 carry NGG system values). The "GPU indirect draws and dispatches test"
(`guest/make_indirect_test.py`, `tests/indirect_test.mjs`) has a compute shader copy draw and
dispatch arguments into place, dispatches through them, draws from them and from arguments in
memory (with a count, an index buffer and instances), and dispatches 10 threads in groups of 8;
the browser test checks each cell it draws and the values it writes.

Most game shaders use whole-wave operations: reading EXEC as a mask (`s_bcnt1`, `s_and_saveexec`
used as data), `v_readfirstlane`, `v_mbcnt`, DPP and `ds_swizzle` lane moves (which is how RDNA
code takes derivatives), and wave reductions. KytyPS5 runs a 32- or 64-lane wave on a Vulkan
subgroup of that size. WebGPU has subgroups only with the `subgroups` feature (Chrome 134 and
later), only in compute and pixel shaders, and at the GPU's own size, which a compute shader can
only ask for with the newer `subgroup-size-control` feature. So `gpu_web.mjs` (`waveMode`) runs pixel shaders on
subgroups of any size when the device has them (their lane moves stay within quads), and compute
shaders on subgroups only where each one is exactly a guest wave or half of a 64-lane one
(KytyPS5 then runs two lanes per invocation): asked for with `@subgroup_size` where the device
allows that size, or on devices with one fixed subgroup size. Everything else, and every vertex
shader, runs each invocation as a wave of one lane (`spirv_to_wgsl` rewrites the subgroup
operations): a ballot holds only lane 0, reads of another lane give the lane's own value, and the
lane number is 0. That is right for shaders that use waves for scalar values, masks and
compaction, but not for ones that pass data between lanes. The page's log names the GPU and its
subgroup sizes. The "GPU whole-wave shader operations test" (`guest/make_wave_test.py`) counts EXEC,
numbers lanes and reads the first lane in a compute shader, takes its vertex index through
`v_readfirstlane` in the vertex shader, and reads the next pixel's x position in its quad with a
DPP move in the pixel shader; the browser test checks it on SwiftShader's 4-lane subgroups and
again with one lane per wave everywhere.

PS5 games compile most vertex shaders for the GE's primitive (NGG) stage: a workgroup takes a
run of the draw's vertices, asks for output space (`s_sendmsg GS_ALLOC_REQ`), and exports each
primitive's vertex numbers and each vertex's position and parameters, often after sharing data
through LDS. KytyPS5 decides as its `PrepareProgram` does (merged stages, or a GS program that
uses LDS) and runs these as Vulkan mesh shaders, which WebGPU doesn't have. So its SPIR-V emitter
has a `mesh_as_compute` profile (`SpirvEmitter.h`): the same program becomes a compute shader,
launched as KytyPS5 launches the mesh shader (a workgroup per group of input primitives, per
instance), that reads the draw's parameters and the guest's indices (16-, 32- or 8-bit, in whole
dwords) from storage buffers and stores each workgroup's vertices and primitives in a records
buffer. `gpu_web.mjs` (`meshWork`) runs it, then draws the records with a vertex shader it
generates for the pixel shader's inputs (`meshVertexShader`): one triangle, line or point per
primitive slot, with empty slots, culled primitives and primitives outside a cull distance's plane
moved off screen, and corners rotated when the provoking vertex is the last. A draw whose records
would pass 32 MB (or a dispatch's workgroup limit) runs as several dispatches, each followed by its
own render pass. Primitive shaders compiled in two halves are not supported yet. The page also asks
for the adapter's own limits (workgroup memory for LDS, storage buffer sizes). Separately, WebGPU
wants each pixel shader input matched by a vertex output of the same type and interpolation,
which Vulkan doesn't, and KytyPS5 decorates only pixel shader inputs (flat shading among them):
where they differ, `linkVertexShader` wraps the vertex shader in an entry point that returns
exactly what the pixel shader reads (zeros for outputs the vertex shader lacks). The "GPU
primitive (NGG) vertex shader test" (`guest/make_ngg_test.py`) draws auto-indexed, 16-bit indexed
(from mid-dword) and instanced primitives, and an ordinary vertex shader into the same flat pixel
shader; the browser test checks every cell, also with each workgroup in a dispatch of its own.

WebGPU draws points, lines, line strips, triangles and triangle strips with 16 or 32-bit indices.
Rectangle lists, which games use for full-screen passes and clears, KytyPS5 expands with
tessellation stages it generates (`rectListShader.cpp`); WebGPU has no tessellation, so
`rectListVertexShader` wraps the vertex shader in one that draws two triangles per rectangle and,
for each of their six vertices, runs it for the rectangle's three vertices and works out its
corner the way KytyPS5's stages do (the right-angle vertex, the two after it, and a fourth that is
those two minus it, for the position and every smooth input; flat inputs take the first vertex).
Indexed rectangle lists read their indices from a storage buffer, they are drawn without culling,
and those whose pixel shader reads parameters the vertex shader never exports are skipped, as in
KytyPS5. Triangle fans and polygons (which KytyPS5 draws as Vulkan fans), quads (a fan of four
each) and line loops become lists of indices (`expandPrimitives`), and 8-bit indices are widened to
16 bits. The "GPU rectangle lists, fans, quads and 8-bit indices test" (`guest/make_prim_test.py`)
draws each with smoothly shaded corners, and the browser test checks their colours.

Not done yet: multisampling, tessellation, drawing to several layers at once, user clip planes, lines
and points as polygon modes, separate back-face stencil references and masks, the depth bounds test,
5:6:5, 5:5:5:1 and 4:4:4:4 targets and textures, and copying render targets back to guest memory for
games that read them on the CPU (or loading what the CPU put in a target's memory).

Shaders are cached the way KytyPS5's shader cache works: `kyty_web.wasm` extracts a shader's
resource plan once, re-materializes resources from each draw's user data, and compiles a new
SPIR-V variant only when the resource specialization (buffer formats and strides, image kinds)
changes. A draw whose constants moved gets new bindings from the same WebGPU shader module and
pipeline (`tests/draw_test.mjs` checks this).

## Status

What runs in the browser today: loading decrypted PS5 executables and the game's own modules,
linking (including modules loaded at run time), TLS, about 1,480 system functions (all of
KytyPS5's libkernel and POSIX ones, VideoOut and VideoOutVrrStatus, AGC
and its command builders, Psml, Pad, Mouse and Keyboard, AudioOut, AudioOut2,
Ajm, Audiodec, Voice, Acm, AudioIn, the video decoders, Ampr, Json2, Ime, Fiber, and the services,
PlayGo, Rtc, offline network (Http and Http2) and PSN, save data, Share and dialog libraries), threads
taking turns on one core, game files read on demand, CPU-drawn frames on the canvas, GPU draws and
compute dispatches through WebGPU, sound through WebAudio and controller input, with x86-64 code
translated to WebAssembly (about 99.9% of the instructions of AVX-compiled benchmark code).

What doesn't: much of what the PS5 GPU draws (see "Not done yet" above), MP3, AAC and Opus sound
(decoded as silence), video pictures (found and timed from the streams, but black), a real
network, typing into the on-screen keyboard, the remaining system libraries (the trophy list and
others), and real parallelism. In practice a commercial game soon calls functions the browser build doesn't have. By default those
return 0 and the game runs on, which gets it further but often into a crash or a wait that never
ends; the log lists every function it skipped.

## Why games don't run in the browser

KytyPS5 is a translation layer. It loads the game's x86-64 code into memory and jumps straight into
it on the host CPU. Running that in a browser needs:

1. **A much faster CPU.** With the translator, game-like code compiled for the PS5's CPU (AVX,
   AVX2, FMA and BMI included) runs at roughly 100 to 600 million instructions per second on one
   thread, depending on the code. A PS5 game runs billions per second on several cores, so it is
   still well over ten times too slow on one core, before counting threads.
2. **A new memory model.** The desktop build reserves fixed host address ranges up to about 1 TB
   and relies on `mmap`, `mprotect` and fault signals to track GPU memory. WebAssembly has a flat
   heap of at most 4 to 16 GB and no page protection.
3. **A WebGPU renderer.** The current renderer targets Vulkan 1.3 and SPIR-V. Browsers only offer
   WebGPU and WGSL.
4. **Threads, audio, video and input** on top of Web Workers, Web Audio, WebCodecs and the Gamepad
   API, in place of host threads, OpenAL, FFmpeg and SDL3.

5. **The system libraries.** The loader resolves a game's imports to traps, and about 1,480
   functions run behind them (libkernel and POSIX, and the libraries games call while they
   start), but the rest of KytyPS5's library code can't run there yet. It dereferences guest pointers directly, because on the desktop
   guest and host addresses are the same, and here guest memory lives in Blink's page table. Each
   library function needs a version that copies its arguments in and out of guest memory, the
   way `src/hle_kernel.cpp` does. Games' threads all share one core here.

Possible next steps for the CPU, in rough order of effort: translate whatever a game's "Copy log"
shows the interpreter running most, chain regions to each other without going back to the run
loop, and run guest threads in Web Workers for real parallelism.
