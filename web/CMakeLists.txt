# KytyPS5 web proof of concept.
#
# Build with Emscripten:
#   emcmake cmake -S web -B _Build/web -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build _Build/web
#
# Output: _Build/web/kyty_web.js, kyty_web.wasm and index.html.

cmake_minimum_required(VERSION 3.22.1)
project(kyty_web LANGUAGES C CXX)

if(NOT EMSCRIPTEN)
	message(FATAL_ERROR "The web proof of concept must be configured with emcmake (Emscripten).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Full link-time optimization lets the interpreter's dispatch inline across Blink's files. It is
# measurably faster than ThinLTO here, which CMAKE_INTERPROCEDURAL_OPTIMIZATION would pick.
add_compile_options(-flto)
add_link_options(-flto)

set(KYTY_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Blink x86-64 interpreter (web/third_party/blink), built without its own configure script.
set(BLINK_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/blink)
if(NOT EXISTS ${BLINK_ROOT}/blink/machine.c)
	message(FATAL_ERROR "Blink is missing. Run: git submodule update --init web/third_party/blink")
endif()
file(GLOB BLINK_SOURCES ${BLINK_ROOT}/blink/*.c)
list(REMOVE_ITEM BLINK_SOURCES
	${BLINK_ROOT}/blink/blink.c
	${BLINK_ROOT}/blink/blinkenlights.c
	${BLINK_ROOT}/blink/oneoff.c
	${BLINK_ROOT}/blink/compress.c  # zlib, only used by the blinkenlights debugger UI
	${BLINK_ROOT}/blink/ssefloat.c  # replaced by blink_overrides/ssefloat.c (cmpps mask fix)
)
list(APPEND BLINK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/blink_overrides/ssefloat.c)

# Copies a Blink source into the build directory with exact text replacements (pairs of old and
# new text), so the submodule stays untouched. Each old text must occur exactly once. CMake lists
# split on semicolons, so write them as %SEMI%.
function(kyty_patch_blink name)
	set(src ${BLINK_ROOT}/blink/${name})
	file(READ ${src} text)
	set(pairs ${ARGN})
	list(LENGTH pairs n)
	math(EXPR last "${n} - 1")
	foreach(i RANGE 0 ${last} 2)
		math(EXPR j "${i} + 1")
		list(GET pairs ${i} old)
		list(GET pairs ${j} new)
		string(REPLACE "%SEMI%" ";" old "${old}")
		string(REPLACE "%SEMI%" ";" new "${new}")
		string(FIND "${text}" "${old}" first)
		string(FIND "${text}" "${old}" again REVERSE)
		if(first EQUAL -1 OR NOT first EQUAL again)
			message(FATAL_ERROR "blink/${name}: expected one occurrence of: ${old}")
		endif()
		string(REPLACE "${old}" "${new}" text "${text}")
	endforeach()
	file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/blink_patched/${name} "${text}")
	set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${src})
	list(REMOVE_ITEM BLINK_SOURCES ${src})
	list(APPEND BLINK_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/blink_patched/${name})
	set(BLINK_SOURCES ${BLINK_SOURCES} PARENT_SCOPE)
endfunction()
# Instructions Blink lacks (blink_overrides/kyty_ops.c): its GetOp becomes BlinkGetOp, which
# kyty_ops.c's GetOp falls back to, and VEX instructions are offered to KytyVexSpecial first.
kyty_patch_blink(machine.c
	"nexgen32e_f GetOp(long op) {" "nexgen32e_f BlinkGetOp(long op) {"
	# XRSTOR: also take the compacted header XSAVEC writes (same layout for x87, SSE and AVX).
	"  if (Load64(hdr + 8) || (bv & ~7)) {"
	"  if ((Load64(hdr + 8) & ~0x8000000000000007ull) || (bv & ~7)) {"
	# LZCNT (F3 0F BD, Blink's AluTzcnt: its names are swapped) returned the index of the highest
	# set bit instead of the number of leading zeros.
	"  u64 r = x ? bsr(x) : bits%SEMI%"
	"  u64 r = x ? bits - 1 - bsr(x) : bits%SEMI%")
# AF after INC (the carry out of bit 3: the result's low nibble is 0) and NEG (a borrow into bit 4:
# the operand's low nibble isn't 0). Blink compared with an operand INC doesn't have and used CF
# for NEG; the translator computes them as the CPU does, and the lockstep test compares AF too.
kyty_patch_blink(alu.c
	"  sf = z >> 7%SEMI%\n  af = (z & 15) < (y & 15)%SEMI%" "  sf = z >> 7%SEMI%\n  af = (z & 15) == 0%SEMI%"
	"  sf = z >> 15%SEMI%\n  af = (z & 15) < (y & 15)%SEMI%" "  sf = z >> 15%SEMI%\n  af = (z & 15) == 0%SEMI%"
	"  sf = z >> 31%SEMI%\n  af = (z & 15) < (y & 15)%SEMI%" "  sf = z >> 31%SEMI%\n  af = (z & 15) == 0%SEMI%"
	"  sf = z >> 63%SEMI%\n  af = (z & 15) < (y & 15)%SEMI%" "  sf = z >> 63%SEMI%\n  af = (z & 15) == 0%SEMI%"
	"  af = cf = !!x%SEMI%\n  of = x == 0x80%SEMI%" "  cf = !!x%SEMI%\n  af = (x & 15) != 0%SEMI%\n  of = x == 0x80%SEMI%"
	"  af = cf = !!x%SEMI%\n  of = x == 0x8000%SEMI%" "  cf = !!x%SEMI%\n  af = (x & 15) != 0%SEMI%\n  of = x == 0x8000%SEMI%"
	"  af = cf = !!x%SEMI%\n  of = x == 0x80000000%SEMI%" "  cf = !!x%SEMI%\n  af = (x & 15) != 0%SEMI%\n  of = x == 0x80000000%SEMI%"
	"  af = cf = !!x%SEMI%\n  of = x == 0x8000000000000000%SEMI%" "  cf = !!x%SEMI%\n  af = (x & 15) != 0%SEMI%\n  of = x == 0x8000000000000000%SEMI%")
# 0F 78 (SSE4a EXTRQ/INSERTQ) has two immediate bytes; Blink's decoder reads one.
kyty_patch_blink(x86.c
	"        if (Osz(x->op.rde) || Rep(x->op.rde) == 2) {\n          *imm_width = xed_bytes2bits(1)%SEMI%"
	"        if (Osz(x->op.rde) || Rep(x->op.rde) == 2) {\n          *imm_width = xed_bytes2bits(2)%SEMI%")
kyty_patch_blink(avx.c
	"static void OpVexImpl(P) {" "bool KytyVexSpecial(P)%SEMI%\nstatic void OpVexImpl(P) {"
	"  if (!DispatchSpecial(A)) {" "  if (!KytyVexSpecial(A) && !DispatchSpecial(A)) {")
list(APPEND BLINK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/blink_overrides/kyty_ops.c)
add_library(blink_cpu STATIC ${BLINK_SOURCES})
target_include_directories(blink_cpu PUBLIC
	${CMAKE_CURRENT_SOURCE_DIR}/blink_config
	${BLINK_ROOT}
)
target_compile_definitions(blink_cpu PUBLIC _GNU_SOURCE)
# Native WebAssembly exceptions for setjmp/longjmp and C++ exceptions. Emscripten's default
# JavaScript-based setjmp routes every call made from a function that calls setjmp through a
# JavaScript trampoline, which cost about a third of the interpreter's time.
set(KYTY_WEB_EH_FLAGS -fwasm-exceptions -sSUPPORT_LONGJMP=wasm)
target_compile_options(blink_cpu PRIVATE -Wno-everything ${KYTY_WEB_EH_FLAGS})

# KytyPS5's own shader recompiler (RDNA ISA -> IR -> SPIR-V), built for the browser. The x86
# SRT walker is replaced by web/src/srt_walker_web.cpp and web/shims supplies the few host-GPU
# definitions it names.
file(GLOB_RECURSE KYTY_RECOMPILER_SOURCES ${KYTY_ROOT}/src/graphics/shader/recompiler/*.cpp)
list(REMOVE_ITEM KYTY_RECOMPILER_SOURCES ${KYTY_ROOT}/src/graphics/shader/recompiler/ir/passes/SrtWalker.cpp)
add_library(kyty_recompiler STATIC ${KYTY_RECOMPILER_SOURCES} src/srt_walker_web.cpp
	${KYTY_ROOT}/src/graphics/shader/shaderPixelParameter.cpp
	${KYTY_ROOT}/src/graphics/guest_gpu/gpu_format.cpp)
set_target_properties(kyty_recompiler PROPERTIES CXX_STANDARD 23)
target_include_directories(kyty_recompiler PUBLIC
	${CMAKE_CURRENT_SOURCE_DIR}/shims
	${CMAKE_CURRENT_SOURCE_DIR}/include
	${CMAKE_CURRENT_SOURCE_DIR}
	${CMAKE_CURRENT_SOURCE_DIR}/src
	${KYTY_ROOT}/src
	${KYTY_ROOT}/3rdparty/fmt/include
	${KYTY_ROOT}/3rdparty/magic_enum/include
	${KYTY_ROOT}/3rdparty/magic_enum/include/magic_enum
	${KYTY_ROOT}/3rdparty/SPIRV-Headers/include
	${KYTY_ROOT}/3rdparty/xxHash
)
target_compile_definitions(kyty_recompiler PUBLIC FMT_HEADER_ONLY)
target_compile_options(kyty_recompiler PRIVATE ${KYTY_WEB_EH_FLAGS} -Wno-everything)

# ATRAC9 decoding for Ajm: KytyPS5's AjmAt9Decoder (src/libs/ajm/atrac9_decoder.h) over LibAtrac9.
file(GLOB KYTY_ATRAC9_SOURCES ${KYTY_ROOT}/3rdparty/LibAtrac9/C/src/*.c)
add_library(atrac9 STATIC ${KYTY_ATRAC9_SOURCES})
target_compile_options(atrac9 PRIVATE -Wno-everything)

add_executable(kyty_web
	src/web_main.cpp
	src/web_platform.cpp
	src/guest_loader.cpp
	src/hle_kernel.cpp
	src/hle_system.cpp
	src/hle_ampr.cpp
	src/hle_audio.cpp
	src/hle_json.cpp
	src/hle_np.cpp
	src/hle_agc.cpp
	src/hle_videoout.cpp
	src/hle_pad.cpp
	src/hle_videodec.cpp
	src/hle_ime.cpp
	src/hle_fiber.cpp
	src/shader_web.cpp
	src/texture_web.cpp
	${KYTY_ROOT}/src/graphics/guest_gpu/tile.cpp
	src/guest_cpu.c
	src/jit/translator.cpp
	src/jit/sse.cpp
	src/jit/x64_decoder.cpp
	${KYTY_ROOT}/src/loader/elf.cpp
	${KYTY_ROOT}/src/graphics/guest_gpu/pm4.cpp
	${KYTY_ROOT}/src/common/file.cpp
	${KYTY_ROOT}/src/common/platform/sysLinuxFileIO.cpp
)

target_include_directories(kyty_web PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/shims
	${CMAKE_CURRENT_SOURCE_DIR}/include
	${CMAKE_CURRENT_SOURCE_DIR}
	${CMAKE_CURRENT_SOURCE_DIR}/src
	${KYTY_ROOT}/src
	${KYTY_ROOT}/3rdparty/fmt/include
	${KYTY_ROOT}/3rdparty/magic_enum/include
)

target_compile_definitions(kyty_web PRIVATE FMT_HEADER_ONLY)
target_compile_options(kyty_web PRIVATE ${KYTY_WEB_EH_FLAGS})
target_link_libraries(kyty_web PRIVATE blink_cpu kyty_recompiler atrac9)
# Only the Ajm port sees LibAtrac9's headers: their names (decoder.h, utility.h) are too common.
set_source_files_properties(src/hle_audio.cpp PROPERTIES INCLUDE_DIRECTORIES ${KYTY_ROOT}/3rdparty/LibAtrac9/C/src)
set_target_properties(kyty_web PROPERTIES CXX_STANDARD 23)

target_link_options(kyty_web PRIVATE
	${KYTY_WEB_EH_FLAGS}
	-lembind
	-sALLOW_MEMORY_GROWTH=1
	-sMODULARIZE=1
	-sEXPORT_ES6=1
	-sENVIRONMENT=web,node
	-sEXPORTED_RUNTIME_METHODS=FS
	# The translator installs generated WebAssembly functions in the function table.
	-sALLOW_TABLE_GROWTH=1
	-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$addFunction
	-sINITIAL_MEMORY=64MB
	# Guest memory is backed only where the game touches it, but big games touch more than the
	# default 2 GB ceiling. Pointers above 2 GB reach JavaScript as negative numbers unless they
	# are made unsigned (see kyty_jit_install_js).
	-sMAXIMUM_MEMORY=4GB
)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/index.html ${CMAKE_CURRENT_BINARY_DIR}/index.html COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/run.html ${CMAKE_CURRENT_BINARY_DIR}/run.html COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/gpu.html ${CMAKE_CURRENT_BINARY_DIR}/gpu.html COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_web.mjs ${CMAKE_CURRENT_BINARY_DIR}/gpu_web.mjs COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/audio_web.mjs ${CMAKE_CURRENT_BINARY_DIR}/audio_web.mjs COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/spirv_to_wgsl.mjs ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl.mjs COPYONLY)

# SPIR-V -> WGSL (naga) for WebGPU, built with Rust when cargo and the wasm32 target are present.
find_program(CARGO cargo)
if(CARGO)
	set(S2W_DIR ${CMAKE_CURRENT_SOURCE_DIR}/spirv_to_wgsl)
	add_custom_command(
		OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl.wasm
		COMMAND ${CARGO} build --release --target wasm32-unknown-unknown --manifest-path ${S2W_DIR}/Cargo.toml
		        --target-dir ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl_target
		COMMAND ${CMAKE_COMMAND} -E copy
		        ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl_target/wasm32-unknown-unknown/release/spirv_to_wgsl.wasm
		        ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl.wasm
		DEPENDS ${S2W_DIR}/Cargo.toml ${S2W_DIR}/src/lib.rs
		COMMENT "Building spirv_to_wgsl.wasm (naga)")
	add_custom_target(spirv_to_wgsl ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/spirv_to_wgsl.wasm)
else()
	message(WARNING "cargo not found: gpu.html needs spirv_to_wgsl.wasm (see web/spirv_to_wgsl)")
endif()
foreach(guest demo.elf sse_demo.elf import_test.elf)
	if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/guest/${guest})
		configure_file(${CMAKE_CURRENT_SOURCE_DIR}/guest/${guest} ${CMAKE_CURRENT_BINARY_DIR}/${guest} COPYONLY)
	endif()
endforeach()

# Small programs whose command buffers draw and dispatch, for run.html's GPU path.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
foreach(test draw compute raster audio storage indirect wave ngg prim narrow)
	add_custom_command(
		OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${test}_test.elf
		COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_${test}_test.py ${CMAKE_CURRENT_BINARY_DIR}/${test}_test
		COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_BINARY_DIR}/${test}_test/eboot.bin ${CMAKE_CURRENT_BINARY_DIR}/${test}_test.elf
		DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_${test}_test.py ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_draw_test.py
		        ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_compute_test.py ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_wave_test.py
		        ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_ngg_test.py
		COMMENT "Building ${test}_test.elf")
	add_custom_target(${test}_test_elf ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${test}_test.elf)
endforeach()

# Table of the PS5 functions KytyPS5 implements (NID -> library, module, function), used by
# run.html to report which of a game's imports the emulator covers.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
file(GLOB_RECURSE KYTY_LIB_SOURCES CONFIGURE_DEPENDS ${KYTY_ROOT}/src/libs/*.cpp)
add_custom_command(
	OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kyty_nids.json
	COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_nid_table.py
	        ${KYTY_ROOT}/src/libs ${CMAKE_CURRENT_BINARY_DIR}/kyty_nids.json
	DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_nid_table.py ${KYTY_LIB_SOURCES}
	COMMENT "Listing the PS5 functions KytyPS5 implements")
add_custom_target(kyty_nids ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/kyty_nids.json)
