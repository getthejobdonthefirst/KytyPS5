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

add_executable(kyty_web
	src/web_main.cpp
	src/web_platform.cpp
	src/guest_loader.cpp
	src/hle_kernel.cpp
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
target_link_libraries(kyty_web PRIVATE blink_cpu kyty_recompiler)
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
foreach(test draw compute raster audio)
	add_custom_command(
		OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${test}_test.elf
		COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_${test}_test.py ${CMAKE_CURRENT_BINARY_DIR}/${test}_test
		COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_BINARY_DIR}/${test}_test/eboot.bin ${CMAKE_CURRENT_BINARY_DIR}/${test}_test.elf
		DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_${test}_test.py ${CMAKE_CURRENT_SOURCE_DIR}/guest/make_draw_test.py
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
