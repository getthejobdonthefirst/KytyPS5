#!/usr/bin/env python3
"""Writes a fake game that submits one GPU command buffer with sceAgcDriverSubmitDcb.

The command buffer (built here, at the program's load address 0x800000000) has WRITE_DATA (two
dwords), DMA_DATA (fill 64 bytes with 0xabababab), DRAW_INDEX_AUTO and RELEASE_MEM (64-bit label
0x1122334455667788 plus an interrupt). tests/gpu_test.mjs checks the memory writes.

Usage: python3 make_gpu_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

BASE = 0x800000000
GOT = DATA
PACKET, DCB, WRITE, FILL, LABEL = DATA + 0x10, DATA + 0x40, DATA + 0x200, DATA + 0x240, DATA + 0x280


def pm4(op, body):
    return [(3 << 30) | ((len(body) - 1) << 16) | (op << 8)] + body


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    w, f, l = BASE + WRITE, BASE + FILL, BASE + LABEL
    dcb = []
    dcb += pm4(0x37, [5 << 8, w & 0xffffffff, w >> 32, 0xcafef00d, 0x12345678])           # WRITE_DATA
    dcb += pm4(0x50, [2 << 29, 0xabababab, 0, f & 0xffffffff, f >> 32, 64])               # DMA_DATA fill
    dcb += pm4(0x2D, [3, 2])                                                             # DRAW_INDEX_AUTO
    dcb += pm4(0x49, [0x14, (2 << 29) | (2 << 24), l & 0xffffffff, l >> 32, 0x55667788,
                      0x11223344, 0])                                                    # RELEASE_MEM

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8d\x3d", PACKET)                                                       # lea rdi, [packet]
    a.rip(b"\xff\x15", GOT)
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(0x300)
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    raw = struct.pack(f"<{len(dcb)}I", *dcb)
    data[DCB - DATA:DCB - DATA + len(raw)] = raw
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), data,
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(GOT, 1)])


if __name__ == "__main__":
    main()
