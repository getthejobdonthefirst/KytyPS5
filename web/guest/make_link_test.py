#!/usr/bin/env python3
"""Writes a tiny fake game folder that tests module linking, module start-up and TLS.

    <out>/eboot.bin              main program (PS5-style ELF, linked at 0)
    <out>/sce_module/libc.prx    a stand-in libc module with an initializer and one export

libc.prx:
    init:    mov dword [rip+flag], 1 ; ret                (DT_INIT, run before the entry point)
    answer:  mov eax, [rip+flag] ; add rax, rdi ; ret     (exported as "answerNID00#A#A")

eboot.bin:
    entry:   mov edi, 41 ; call [GOT0]                    (answer -> 42 if init ran)
             mov rbx, rax
             mov rcx, fs:[0]                              (TCB self pointer)
             mov rdx, fs:[-8]                             (TLS variable, 0x1234 in the TLS image)
             call [GOT1]                                  (sceKernelUsleep, served by the web HLE)
             ret

With --std-tags, both files name their string, symbol, hash and relocation tables with the
standard ELF tags (DT_STRTAB, DT_SYMTAB, DT_HASH, DT_RELA, DT_JMPREL...) as addresses in the loaded
image, and their libraries and modules with the newer DT_OS_*_1 tags, the way newer PS5
executables do, instead of DT_OS_* offsets into the SCE dynlib data.

The files are hand-made test data, not from any game.
Usage: python3 make_link_test.py <out dir> [--std-tags]
"""

import os
import struct
import sys

DT = dict(INIT=0x0C, NEEDED_MODULE=0x6100000F, MODULE_INFO=0x6100000D, EXPORT_LIB=0x61000013,
          IMPORT_LIB=0x61000015, JMPREL=0x61000029, PLTRELSZ=0x6100002D, RELA=0x6100002F,
          RELASZ=0x61000031, STRTAB=0x61000035, STRSZ=0x61000037, SYMTAB=0x61000039,
          SYMTABSZ=0x6100003F, NEEDED_MODULE_1=0x61000045, MODULE_INFO_1=0x61000043,
          EXPORT_LIB_1=0x61000047, IMPORT_LIB_1=0x61000049)
STD_DT = dict(PLTRELSZ=2, HASH=4, STRTAB=5, SYMTAB=6, RELA=7, RELASZ=8, RELAENT=9, STRSZ=10,
              SYMENT=11, PLTREL=20, JMPREL=23)
R_JUMP_SLOT = 7
CODE, DATA, DYNLIB, DYNAMIC, TLS = 0x1000, 0x2000, 0x3000, 0x3800, 0x2800
TABLES = 0x2A00  # with --std-tags: the tables, inside the loaded image
LOAD_SIZE = 0x3000


def write_elf(path, e_type, entry, code, data, libs, modules, symbols, jmprel, init=0, tls=None,
              std_tags=False, rela=(), bss=0):
    """symbols: list of (name, value, type); jmprel: list of (got vaddr, symbol index); rela: other
    relocations, as (vaddr, symbol index, type, addend); bss: bytes of zeros after the data's last page.
    Data past LOAD_SIZE moves the tables after it."""
    load_size = max(LOAD_SIZE, (DATA + len(data) + 0xfff) & ~0xfff)
    dynlib_at, dynamic_at = load_size, load_size + DYNAMIC - DYNLIB
    strtab = bytearray(b"\0")

    def string(s):
        off = len(strtab)
        strtab.extend(s.encode() + b"\0")
        return off

    dyn = []
    for tag, ident, name in libs + modules:
        dyn.append((DT[tag + "_1" if std_tags else tag], (ident << 48) | string(name)))
    symtab = bytes(24)
    for name, value, typ in symbols:
        symtab += struct.pack("<IBBHQQ", string(name), (1 << 4) | typ, 0, 1 if value else 0, value, 0)
    data_rela = b"".join(struct.pack("<QQq", at, (idx << 32) | typ, add) for at, idx, typ, add in rela)
    assert not (std_tags and data_rela)
    rela = b"".join(struct.pack("<QQq", got, (idx << 32) | R_JUMP_SLOT, 0) for got, idx in jmprel)

    dynlib = bytearray()

    def put(blob):
        while len(dynlib) % 8:
            dynlib.append(0)
        off = len(dynlib)
        dynlib.extend(blob)
        return off

    tables = b""
    if std_tags:
        # SysV hash table: nbucket 1, nchain = the number of symbols; the loader counts them by it.
        n = len(symtab) // 24
        chain = [0] + [i + 1 if i + 1 < n else 0 for i in range(1, n)]
        hash_table = struct.pack(f"<II{1 + n}I", 1, n, 1 if n > 1 else 0, *chain)
        sym_at = TABLES
        str_at = sym_at + len(symtab)
        hash_at = (str_at + len(strtab) + 7) & ~7
        rel_at = (hash_at + len(hash_table) + 7) & ~7
        tables = bytearray(rel_at + len(rela) - TABLES)
        for at, blob in ((sym_at, symtab), (str_at, strtab), (hash_at, hash_table), (rel_at, rela)):
            tables[at - TABLES:at - TABLES + len(blob)] = blob
        assert TABLES + len(tables) <= LOAD_SIZE
        dyn += [(STD_DT["STRTAB"], str_at), (STD_DT["STRSZ"], len(strtab)), (STD_DT["SYMTAB"], sym_at),
                (STD_DT["SYMENT"], 24), (STD_DT["HASH"], hash_at), (STD_DT["JMPREL"], rel_at),
                (STD_DT["PLTRELSZ"], len(rela)), (STD_DT["PLTREL"], STD_DT["RELA"]),
                (STD_DT["RELA"], rel_at), (STD_DT["RELASZ"], 0), (STD_DT["RELAENT"], 24)]
    else:
        str_off, sym_off, rel_off = put(strtab), put(symtab), put(rela)
        data_rel_off = put(data_rela) if data_rela else rel_off
        dyn += [(DT["STRTAB"], str_off), (DT["STRSZ"], len(strtab)), (DT["SYMTAB"], sym_off),
                (DT["SYMTABSZ"], len(symtab)), (DT["JMPREL"], rel_off), (DT["PLTRELSZ"], len(rela)),
                (DT["RELA"], data_rel_off), (DT["RELASZ"], len(data_rela))]
    if init:
        dyn.append((DT["INIT"], init))
    dyn.append((0, 0))
    dynamic = b"".join(struct.pack("<qQ", t, v) for t, v in dyn)

    image = bytearray(dynamic_at + len(dynamic))
    image[CODE:CODE + len(code)] = code
    image[DATA:DATA + len(data)] = data
    image[dynlib_at:dynlib_at + len(dynlib)] = dynlib
    image[TABLES:TABLES + len(tables)] = tables
    image[dynamic_at:dynamic_at + len(dynamic)] = dynamic

    phdrs = [(1, 7, 0, 0, 0, load_size, load_size + bss, 0x1000),
             (2, 4, dynamic_at, 0, 0, len(dynamic), len(dynamic), 8)]
    if not std_tags:
        phdrs.append((0x61000000, 4, dynlib_at, 0, 0, len(dynlib), len(dynlib), 16))
    if tls:
        vaddr, filesz, memsz = tls
        phdrs.append((7, 4, vaddr, vaddr, vaddr, filesz, memsz, 8))
    ident = b"\x7fELF" + bytes([2, 1, 1, 9, 0]) + bytes(7)
    image[0:64] = ident + struct.pack("<HHIQQQIHHHHHH", e_type, 0x3E, 1, entry, 64, 0, 0, 64, 56,
                                      len(phdrs), 64, 0, 0)
    for i, p in enumerate(phdrs):
        image[64 + i * 56:64 + (i + 1) * 56] = struct.pack("<IIQQQQQQ", *p)
    with open(path, "wb") as f:
        f.write(image)


def rel(insn_end, target):
    return struct.pack("<i", target - insn_end)


def main():
    out = sys.argv[1]
    std_tags = "--std-tags" in sys.argv[2:]
    os.makedirs(os.path.join(out, "sce_module"), exist_ok=True)

    # libc.prx
    flag = DATA
    code = bytearray()
    init = CODE + len(code)
    code += b"\xc7\x05" + rel(CODE + len(code) + 10, flag) + struct.pack("<I", 1)  # mov [flag], 1
    code += b"\xc3"
    answer = CODE + len(code)
    code += b"\x8b\x05" + rel(CODE + len(code) + 6, flag)                          # mov eax, [flag]
    code += b"\x48\x01\xf8"                                                        # add rax, rdi
    code += b"\xc3"
    write_elf(os.path.join(out, "sce_module", "libc.prx"), 0xFE18, 0, code, bytes(8),
              libs=[("EXPORT_LIB", 0, "libc")], modules=[("MODULE_INFO", 0, "libc")],
              symbols=[("answerNID00#A#A", answer, 2)], jmprel=[], init=init, std_tags=std_tags)

    # eboot.bin
    got = DATA
    code = bytearray()
    code += b"\xbf" + struct.pack("<I", 41)                         # mov edi, 41
    code += b"\xff\x15" + rel(CODE + len(code) + 6, got)            # call [GOT0]
    code += b"\x48\x89\xc3"                                          # mov rbx, rax
    code += b"\x64\x48\x8b\x0c\x25" + struct.pack("<i", 0)          # mov rcx, fs:[0]
    code += b"\x64\x48\x8b\x14\x25" + struct.pack("<i", -8)         # mov rdx, fs:[-8]
    code += b"\xff\x15" + rel(CODE + len(code) + 6, got + 8)        # call [GOT1]
    code += b"\xc3"
    data = bytearray(0x900)
    data[TLS - DATA:TLS - DATA + 8] = struct.pack("<Q", 0x1234)     # TLS image
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, code, data,
              libs=[("IMPORT_LIB", 0, "libc"), ("IMPORT_LIB", 1, "libkernel")],
              modules=[("NEEDED_MODULE", 0, "libc"), ("NEEDED_MODULE", 1, "libkernel")],
              symbols=[("answerNID00#A#A", 0, 2), ("1jfXLRVzisc#B#B", 0, 2)],
              jmprel=[(got, 1), (got + 8, 2)], tls=(TLS, 8, 8), std_tags=std_tags)


if __name__ == "__main__":
    main()
