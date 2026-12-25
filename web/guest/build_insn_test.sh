#!/bin/bash
# Builds insn_test.elf.gz and, on an x86-64 Linux machine with AVX2, FMA, BMI, F16C, MOVBE and AES,
# runs the same cases natively to write tests/insn_expected.txt.gz. Needs clang and lld.
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
python3 "$here/make_insn_test.py" "$out"

clang --target=x86_64-unknown-freebsd -c "$out/insn_cases.S" -o "$out/guest.o"
clang --target=x86_64-unknown-freebsd -O1 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic \
	-mno-red-zone -nostdlib -static -fuse-ld=lld -Wl,-e,_start -Wl,-T,"$here/insn_test.ld" \
	-Wl,-z,norelro -Wl,--build-id=none -Wl,-s -o "$out/insn_test.elf" "$here/insn_test.c" "$out/guest.o"
python3 "$here/mark_ps5_elf.py" "$out/insn_test.elf"
gzip -9nc "$out/insn_test.elf" > "$here/insn_test.elf.gz"

clang -c "$out/insn_cases.S" -o "$out/native.o"
clang -O1 -DNATIVE -static -no-pie -mno-red-zone -Wl,--section-start=.scratch=0x700000 \
	-o "$out/native" "$here/insn_test.c" "$out/native.o"
if [ -n "$1" ]; then # one case, round by round
	"$out/native" "$1"
	exit
fi
"$out/native" | tail -n +2 | paste -d ' ' - "$out/insn_names.txt" | gzip -9nc > "$here/../tests/insn_expected.txt.gz"
