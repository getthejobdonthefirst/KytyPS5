#!/bin/sh
# Builds demo.elf, sse_demo.elf, cpu_ext_test.elf, avx_test.elf, isa_sweep.elf, flags_test.elf, kernel_test.elf, system_test.elf, ampr_test.elf, audio2_test.elf, json_test.elf, np_test.elf, agc_test.elf, videoout_test.elf, pad_test.elf, media_test.elf, misc_test.elf, fiber_test.elf, big_memory_test.elf and jit_bench.elf: static x86-64 executables marked with the PS5 ELF type (ET_DYNEXEC) and the
# FreeBSD OS ABI, so KytyPS5's ELF parser accepts them. Needs clang and ld.lld.
set -e
cd "$(dirname "$0")"
clang --target=x86_64-unknown-freebsd -O2 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -mno-sse4.1 -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o demo.elf demo.c
python3 mark_ps5_elf.py demo.elf
clang --target=x86_64-unknown-freebsd -O2 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o sse_demo.elf sse_demo.c
python3 mark_ps5_elf.py sse_demo.elf
clang --target=x86_64-unknown-freebsd -O2 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o cpu_ext_test.elf cpu_ext_test.c
python3 mark_ps5_elf.py cpu_ext_test.elf
python3 make_avx_test.py avx_test.c
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o avx_test.elf avx_test.c
python3 mark_ps5_elf.py avx_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o isa_sweep.elf isa_sweep.c
python3 mark_ps5_elf.py isa_sweep.elf
python3 make_flags_test.py > flags_test.c
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o flags_test.elf flags_test.c
python3 mark_ps5_elf.py flags_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o kernel_test.elf kernel_test.c
python3 mark_ps5_elf.py kernel_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o system_test.elf system_test.c
python3 mark_ps5_elf.py system_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o ampr_test.elf ampr_test.c
python3 mark_ps5_elf.py ampr_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o audio2_test.elf audio2_test.c
python3 mark_ps5_elf.py audio2_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o json_test.elf json_test.c
python3 mark_ps5_elf.py json_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o np_test.elf np_test.c
python3 mark_ps5_elf.py np_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o agc_test.elf agc_test.c
python3 mark_ps5_elf.py agc_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o videoout_test.elf videoout_test.c
python3 mark_ps5_elf.py videoout_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o pad_test.elf pad_test.c
python3 mark_ps5_elf.py pad_test.elf
# media_streams.h, which media_test.c includes, comes from make_media_streams.py (it needs ffmpeg).
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o media_test.elf media_test.c
python3 mark_ps5_elf.py media_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o misc_test.elf misc_test.c
python3 mark_ps5_elf.py misc_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o big_memory_test.elf big_memory_test.c
python3 mark_ps5_elf.py big_memory_test.elf
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o fiber_test.elf fiber_test.c
python3 mark_ps5_elf.py fiber_test.elf
# jit_bench is built the way PS5 games are (-O2 for Zen 2), so it uses AVX, AVX2, FMA and BMI encodings.
clang --target=x86_64-unknown-freebsd -O2 -march=znver2 -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pic -mno-red-zone -nostdlib -static -fuse-ld=lld \
	-Wl,-e,_start -Wl,--image-base=0x400000 -Wl,-z,norelro -Wl,--build-id=none \
	-o jit_bench.elf jit_bench.c
python3 mark_ps5_elf.py jit_bench.elf
