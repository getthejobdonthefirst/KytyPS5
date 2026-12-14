#!/usr/bin/env python3
"""Writes import_test.elf: a tiny hand-assembled program laid out like a PS5 executable.

It is position independent (linked at 0), keeps its symbols, relocations and library list in the
SCE dynlib data segment, and calls two imported functions through its GOT:

    mov edi, 1000
    call [GOT0]          ; 1jfXLRVzisc#A#A  (sceKernelUsleep, implemented by KytyPS5)
    mov rax, [PTR]       ; PTR holds base + 0x1000 after an R_X86_64_RELATIVE relocation
    call [GOT1]          ; AAAAAAAAAAA#B#A  (made-up NID from a made-up library)
    ret

The web loader test checks that the loader applies both kinds of relocation and stops at each
import with the right NID, library and module.

Usage: python3 make_import_test.py <output.elf>
"""

import struct
import sys

CODE, GOT, PTR, DYNLIB, DYNAMIC = 0x1000, 0x2000, 0x2010, 0x3000, 0x3800
LOAD_SIZE = 0x3000

DT_OS = dict(NEEDED_MODULE=0x6100000F, IMPORT_LIB=0x61000015, JMPREL=0x61000029,
             PLTRELSZ=0x6100002D, RELA=0x6100002F, RELASZ=0x61000031, RELAENT=0x61000033,
             STRTAB=0x61000035, STRSZ=0x61000037, SYMTAB=0x61000039, SYMENT=0x6100003B,
             SYMTABSZ=0x6100003F)
R_JUMP_SLOT, R_RELATIVE = 7, 8


def rip_rel(insn_end, target):
    return struct.pack("<i", target - insn_end)


def main():
    out = sys.argv[1]

    code = bytearray()
    code += b"\xbf" + struct.pack("<I", 1000)                       # mov edi, 1000
    code += b"\xff\x15" + rip_rel(CODE + len(code) + 6, GOT)       # call [rip+GOT0]
    code += b"\x48\x8b\x05" + rip_rel(CODE + len(code) + 7, PTR)   # mov rax, [rip+PTR]
    code += b"\xff\x15" + rip_rel(CODE + len(code) + 6, GOT + 8)   # call [rip+GOT1]
    code += b"\xc3"                                                # ret

    # Dynlib data: string table, symbol table and relocation tables. Offsets in the dynamic
    # section are relative to the start of this block.
    strtab = bytearray(b"\0")

    def string(s):
        off = len(strtab)
        strtab.extend(s.encode() + b"\0")
        return off

    lib_kernel = string("libkernel")
    lib_fake = string("libSceMadeUp")
    sym1 = string("1jfXLRVzisc#A#A")
    sym2 = string("AAAAAAAAAAA#B#A")

    def sym(name):
        return struct.pack("<IBBHQQ", name, (1 << 4) | 2, 0, 0, 0, 0)  # GLOBAL FUNC, undefined

    symtab = bytes(24) + sym(sym1) + sym(sym2)
    jmprel = (struct.pack("<QQq", GOT, (1 << 32) | R_JUMP_SLOT, 0) +
              struct.pack("<QQq", GOT + 8, (2 << 32) | R_JUMP_SLOT, 0))
    rela = struct.pack("<QQq", PTR, R_RELATIVE, CODE)

    dynlib = bytearray()

    def put(blob):
        while len(dynlib) % 8:
            dynlib.append(0)
        off = len(dynlib)
        dynlib.extend(blob)
        return off

    str_off, sym_off, jmp_off, rela_off = put(strtab), put(symtab), put(jmprel), put(rela)

    dyn = [
        (DT_OS["STRTAB"], str_off), (DT_OS["STRSZ"], len(strtab)),
        (DT_OS["SYMTAB"], sym_off), (DT_OS["SYMTABSZ"], len(symtab)), (DT_OS["SYMENT"], 24),
        (DT_OS["JMPREL"], jmp_off), (DT_OS["PLTRELSZ"], len(jmprel)),
        (DT_OS["RELA"], rela_off), (DT_OS["RELASZ"], len(rela)), (DT_OS["RELAENT"], 24),
        (DT_OS["IMPORT_LIB"], (0 << 48) | lib_kernel), (DT_OS["IMPORT_LIB"], (1 << 48) | lib_fake),
        (DT_OS["NEEDED_MODULE"], (0 << 48) | lib_kernel), (0, 0),
    ]
    dynamic = b"".join(struct.pack("<qQ", t, v) for t, v in dyn)

    image = bytearray(DYNAMIC + len(dynamic))
    image[CODE:CODE + len(code)] = code
    image[DYNLIB:DYNLIB + len(dynlib)] = dynlib
    image[DYNAMIC:DYNAMIC + len(dynamic)] = dynamic

    phdrs = [
        # type, flags, offset, vaddr, paddr, filesz, memsz, align
        (1, 7, 0, 0, 0, LOAD_SIZE, LOAD_SIZE, 0x1000),                       # PT_LOAD rwx
        (2, 4, DYNAMIC, 0, 0, len(dynamic), len(dynamic), 8),                # PT_DYNAMIC
        (0x61000000, 4, DYNLIB, 0, 0, len(dynlib), len(dynlib), 16),        # PT_SCE_DYNLIBDATA
    ]
    ident = b"\x7fELF" + bytes([2, 1, 1, 9, 0]) + bytes(7)                 # 64-bit LE FreeBSD
    ehdr = ident + struct.pack("<HHIQQQIHHHHHH", 0xFE10, 0x3E, 1, CODE, 64, 0, 0, 64, 56,
                               len(phdrs), 64, 0, 0)
    image[0:64] = ehdr
    for i, p in enumerate(phdrs):
        image[64 + i * 56:64 + (i + 1) * 56] = struct.pack("<IIQQQQQQ", *p)

    with open(out, "wb") as f:
        f.write(image)


if __name__ == "__main__":
    main()
