#!/usr/bin/env python3
"""Writes a fake game folder whose eboot.bin calls some of the web build's libkernel functions.

    <out>/eboot.bin     hand-assembled PS5-style program (see below)
    <out>/hello.txt     "hello from app0\\n", read back by the program

The program, with results left in callee-saved registers for tests/hle_test.mjs to check:

    sceKernelMapNamedFlexibleMemory(&slot, 0x10000, 3, 0, "heap")  -> writes 0x55aa into it, rbx
    sceKernelOpen("/app0/hello.txt", 0, 0)                         -> r12 (fd)
    sceKernelRead(fd, buf, 16)                                     -> r13 (bytes read)
    scePthreadOnce(&once, init) twice                              -> init runs once, r14
    __error()                                                      -> r15 (errno address)
    ret                                                            -> exits through the EXIT stub

Usage: python3 make_hle_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_link_test import CODE, DATA, write_elf  # noqa: E402

IMPORTS = ["mL8NDH86iQI", "1G3lF1Gg1k8", "Cg4srZ6TKbU", "14bOACANTBo", "9BcDykPmo1I"]
GOT = {nid: DATA + 8 * i for i, nid in enumerate(IMPORTS)}
SLOT, ONCE, COUNTER, BUF, PATH, NAME = (DATA + 0x100, DATA + 0x108, DATA + 0x110, DATA + 0x120,
                                        DATA + 0x140, DATA + 0x160)


class Asm:
    def __init__(self):
        self.code = bytearray()
        self.fixups = []  # (offset of rel32, insn end offset, label)
        self.labels = {}

    def emit(self, b):
        self.code += b

    def rip(self, prefix, target, tail=b""):
        """Instruction `prefix rel32 tail`, with rel32 relative to the end of the instruction."""
        start = len(self.code)
        self.code += prefix + b"\0\0\0\0" + tail
        self.fixups.append((start + len(prefix), len(self.code), target))

    def label(self, name):
        self.labels[name] = CODE + len(self.code)

    def build(self):
        for off, end, target in self.fixups:
            addr = self.labels[target] if isinstance(target, str) else target
            self.code[off:off + 4] = struct.pack("<i", addr - (CODE + end))
        return bytes(self.code)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hello.txt"), "wb") as f:
        f.write(b"hello from app0\n")

    a = Asm()
    lea_rdi, lea_rsi, lea_r8 = b"\x48\x8d\x3d", b"\x48\x8d\x35", b"\x4c\x8d\x05"
    call = b"\xff\x15"
    a.emit(b"\x48\x83\xec\x08")                                     # sub rsp, 8
    # sceKernelMapNamedFlexibleMemory(&slot, 0x10000, 3, 0, "heap")
    a.rip(lea_rdi, SLOT)
    a.emit(b"\xbe" + struct.pack("<I", 0x10000))                    # mov esi, 0x10000
    a.emit(b"\xba\x03\x00\x00\x00")                                 # mov edx, 3
    a.emit(b"\x31\xc9")                                             # xor ecx, ecx
    a.rip(lea_r8, NAME)
    a.rip(call, GOT["mL8NDH86iQI"])
    a.rip(b"\x48\x8b\x05", SLOT)                                    # mov rax, [slot]
    a.emit(b"\xc7\x80\x00\x01\x00\x00" + struct.pack("<I", 0x55AA)) # mov dword [rax+0x100], 0x55aa
    # fd = sceKernelOpen("/app0/hello.txt", 0, 0)
    a.rip(lea_rdi, PATH)
    a.emit(b"\x31\xf6\x31\xd2")                                     # xor esi, esi; xor edx, edx
    a.rip(call, GOT["1G3lF1Gg1k8"])
    a.emit(b"\x49\x89\xc4")                                         # mov r12, rax
    # sceKernelRead(fd, buf, 16)
    a.emit(b"\x4c\x89\xe7")                                         # mov rdi, r12
    a.rip(lea_rsi, BUF)
    a.emit(b"\xba\x10\x00\x00\x00")                                 # mov edx, 16
    a.rip(call, GOT["Cg4srZ6TKbU"])
    a.emit(b"\x49\x89\xc5")                                         # mov r13, rax
    # scePthreadOnce(&once, init), twice
    for _ in range(2):
        a.rip(lea_rdi, ONCE)
        a.rip(lea_rsi, "init")
        a.rip(call, GOT["14bOACANTBo"])
    a.emit(b"\x49\x89\xc6")                                         # mov r14, rax
    # __error()
    a.rip(call, GOT["9BcDykPmo1I"])
    a.emit(b"\x49\x89\xc7")                                         # mov r15, rax
    a.rip(b"\x48\x8b\x05", SLOT)                                    # mov rax, [slot]
    a.emit(b"\x8b\x98\x00\x01\x00\x00")                             # mov ebx, [rax+0x100]
    a.emit(b"\x48\x83\xc4\x08\xc3")                                 # add rsp, 8; ret
    a.label("init")
    a.rip(b"\xff\x05", COUNTER)                                     # inc dword [counter]
    a.emit(b"\xc3")
    code = a.build()

    data = bytearray(0x200)
    path = b"/app0/hello.txt\0"
    data[PATH - DATA:PATH - DATA + len(path)] = path
    data[NAME - DATA:NAME - DATA + 5] = b"heap\0"

    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, code, data,
              libs=[("IMPORT_LIB", 0, "libkernel")], modules=[("NEEDED_MODULE", 0, "libkernel")],
              symbols=[(nid + "#A#A", 0, 2) for nid in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, nid in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
