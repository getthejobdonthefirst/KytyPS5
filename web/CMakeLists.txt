# KytyPS5 web proof of concept.
#
# Build with Emscripten:
#   emcmake cmake -S web -B _Build/web -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build _Build/web
#
# Output: _Build/web/kyty_web.js, kyty_web.wasm and index.html.

cmake_minimum_required(VERSION 3.22.1)
project(kyty_web LANGUAGES CXX)

if(NOT EMSCRIPTEN)
	message(FATAL_ERROR "The web proof of concept must be configured with emcmake (Emscripten).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(KYTY_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(kyty_web
	src/web_main.cpp
	src/web_platform.cpp
	${KYTY_ROOT}/src/loader/elf.cpp
	${KYTY_ROOT}/src/graphics/guest_gpu/pm4.cpp
	${KYTY_ROOT}/src/common/file.cpp
	${KYTY_ROOT}/src/common/platform/sysLinuxFileIO.cpp
)

target_include_directories(kyty_web PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/include
	${KYTY_ROOT}/src
	${KYTY_ROOT}/3rdparty/fmt/include
	${KYTY_ROOT}/3rdparty/magic_enum/include
)

target_compile_definitions(kyty_web PRIVATE FMT_HEADER_ONLY)
target_compile_options(kyty_web PRIVATE -fexceptions)

target_link_options(kyty_web PRIVATE
	-fexceptions
	-lembind
	-sALLOW_MEMORY_GROWTH=1
	-sMODULARIZE=1
	-sEXPORT_ES6=1
	-sENVIRONMENT=web,node
	-sEXPORTED_RUNTIME_METHODS=FS
)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/index.html ${CMAKE_CURRENT_BINARY_DIR}/index.html COPYONLY)
