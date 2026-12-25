#!/usr/bin/env python3
"""Writes a fake game whose compute shader reads and writes 8 and 16-bit buffer elements.

KytyPS5 views such buffers as arrays of 8 or 16-bit elements, which WebGPU doesn't have, so the
browser build asks its emitter for 32-bit words instead (Profile::narrow_storage): a narrow load
shifts and masks a word, a narrow store merges its bits into one in a compare-exchange loop, as
other threads write the rest of that word. The hand-assembled RDNA2 shader runs one group of 64
threads; thread i

  - loads IN[i] (buffer_load_ubyte), IN[64 + i] sign-extended (buffer_load_sbyte), the 16-bit
    element at IN + 128 + 2 * i (buffer_load_ushort) and element i of an 8-bit unsigned typed
    buffer over IN (buffer_load_format_x), and stores their sum at OUT + 4 * i,
  - stores IN[i] + 1 at OUT + 0x100 + i (buffer_store_byte),
  - stores the 16-bit element with 0x5555 xored in at OUT + 0x140 + 2 * i (buffer_store_short),
  - stores IN[i] + 2 in element i of an 8-bit unsigned typed buffer over OUT + 0x1c0, which ends
    after 62 bytes, in the middle of a word (buffer_store_format_x): the last two are dropped.

A second dispatch does the same from OUT's first 256 bytes to OUT2, through buffers that overlap
the ones the first wrote. OUT and OUT2 start filled with 0xee. The program spins on a RELEASE_MEM
label, then exits with the byte at OUT2 + 0x105. tests/browser_draw_test.mjs checks all of OUT and
OUT2 in guest memory.

Usage: python3 make_narrow_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, pm4, vop2  # noqa: E402

PACKET, LABEL, CS, DCB, IN, OUT = DATA + 0x40, DATA + 0x60, DATA + 0x100, DATA + 0x200, DATA + 0x400, DATA + 0x500
THREADS, OUT_SIZE = 64, 0x200
OUT2 = OUT + OUT_SIZE
V = lambda n: 256 + n  # noqa: E731
LOAD_FORMAT_X, STORE_FORMAT_X, LOAD_UBYTE, LOAD_SBYTE, LOAD_USHORT = 0, 4, 8, 9, 10
STORE_BYTE, STORE_SHORT, STORE_DWORD = 0x18, 0x1a, 0x1c
ADD, XOR, LSHL = 0x25, 0x1d, 0x1a  # v_add_nc_u32, v_xor_b32, v_lshlrev_b32
OFFEN, IDXEN = 1 << 12, 1 << 13


def mubuf(op, vdata, vaddr, srsrc, offset=0, mode=OFFEN):
    return [(0x38 << 26) | (op << 18) | mode | offset, vaddr | (vdata << 8) | ((srsrc // 4) << 16) | (0x80 << 24)]


COMPUTE = [
    *mubuf(LOAD_UBYTE, 2, 0, 0), *mubuf(LOAD_SBYTE, 3, 0, 0, 64),
    vop2(LSHL, 1, 0x81, 0), *mubuf(LOAD_USHORT, 4, 1, 0, 128),            # v1 = v0 << 1
    *mubuf(LOAD_FORMAT_X, 5, 0, 4, 0, IDXEN),
    vop2(ADD, 6, V(2), 3), vop2(ADD, 6, V(6), 4), vop2(ADD, 6, V(6), 5),
    vop2(LSHL, 7, 0x82, 0), *mubuf(STORE_DWORD, 6, 7, 8),                 # v7 = v0 << 2
    vop2(ADD, 8, 0x81, 2), *mubuf(STORE_BYTE, 8, 0, 8, 0x100),
    vop2(XOR, 9, 0xff, 4), 0x5555, *mubuf(STORE_SHORT, 9, 1, 8, 0x140),
    vop2(ADD, 10, 0x82, 5), *mubuf(STORE_FORMAT_X, 10, 0, 12, 0, IDXEN),
    END]


def vsharp(address, records, stride=0, fmt=0x27):
    # The format is in bits 12-18: 5 is 8-bit unsigned integer. OOB_SELECT 3 (bits 28-29) for the
    # raw buffers, 0 (index >= records is out of range) for the typed ones.
    return [address & 0xffffffff, ((address >> 32) & 0xffff) | (stride << 16), records,
            (0 if stride else 3 << 28) | (fmt << 12) | 0xfac]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    cs = BASE + CS
    dcb = []
    # COMPUTE_PGM_LO/HI, RSRC2 (16 user SGPRs), 64 threads; then the four V#s and DISPATCH_DIRECT.
    dcb += pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, (cs >> 40) & 0xff])
    dcb += pm4(0x76, [0x213, 16 << 1])
    dcb += pm4(0x76, [0x207, THREADS, 1, 1])
    for src, dst in ((BASE + IN, BASE + OUT), (BASE + OUT, BASE + OUT2)):
        dcb += pm4(0x76, [0x240] + vsharp(src, 256) + vsharp(src, 256, 1, 5) +
                   vsharp(dst, OUT_SIZE) + vsharp(dst + 0x1c0, 62, 1, 5))
        dcb += pm4(0x15, [1, 1, 1, 1])
    label = BASE + LABEL
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8d\x3d", PACKET)     # lea rdi, [packet]
    a.rip(b"\xff\x15", DATA)           # call [got]
    a.label("wait")                    # spin until the GPU signals the label
    a.rip(b"\x8b\x05", LABEL)          # mov eax, [label]
    a.emit(b"\x85\xc0")                # test eax, eax
    a.rip(b"\x0f\x84", "wait")         # jz wait
    a.rip(b"\x0f\xb6\x3d", OUT2 + 0x105)  # movzx edi, byte [out2 + 0x105]: the exit code
    a.emit(b"\x89\xf8")                # mov eax, edi
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(OUT - DATA + 2 * OUT_SIZE)
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    data[DCB - DATA:DCB - DATA + 4 * len(dcb)] = struct.pack(f"<{len(dcb)}I", *dcb)
    data[CS - DATA:CS - DATA + 4 * len(COMPUTE)] = struct.pack(f"<{len(COMPUTE)}I", *COMPUTE)
    data[IN - DATA:IN - DATA + 256] = bytes((7 * i + 3) & 0xff for i in range(256))
    data[OUT - DATA:] = b"\xee" * (2 * OUT_SIZE)
    assert 4 * len(COMPUTE) <= DCB - CS and 4 * len(dcb) <= IN - DCB
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(DATA, 1)])


if __name__ == "__main__":
    main()
