#!/bin/sh
# Builds demo.elf and sse_demo.elf: static x86-64 executables marked with the PS5 ELF type (ET_DYNEXEC) and the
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
