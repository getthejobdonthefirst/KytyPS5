#!/usr/bin/env python3
"""Writes a fake game whose command buffer mixes compute dispatches with memory commands.

WRITE_DATA and DMA_DATA run in order with the dispatches around them: a dispatch reads what the
commands before it wrote, and the program, which waits for the value a WRITE_DATA writes, then
finds the results of the dispatches before that. The hand-assembled RDNA2 shader runs 64 threads;
thread i stores IN[i] + 100 at OUT + 4 * i. The buffers hold 64 dwords each, IN[i] = 10 * i:

    WRITE_DATA IN[0] = 1000
    dispatch IN -> A
    DMA_DATA copies A to B           (from memory only the GPU has the results of yet)
    dispatch B -> C
    DMA_DATA fills A[0..31] with 0
    WRITE_DATA IN[1] = 7
    dispatch A -> D
    dispatch IN -> E
    WRITE_DATA IN[1] = 9
    dispatch IN -> F
    WRITE_DATA the V#s IN and G to TABLE
    dispatch IN -> G                 (by a shader that loads its V#s from TABLE)
    dispatch SOURCE -> TABLE2        (V#s IN and H, and a dispatch size of 64 threads)
    dispatch IN -> H                 (V#s from TABLE2: the page has to wait for the GPU)
    WRITE_DATA IN[1] = 11
    DMA_DATA copies H[1] to KEEP
    dispatch SOURCE -> TABLE2
    dispatch IN -> H                 (as many threads as TABLE2 says: it has to wait again)
    WRITE_DATA FLAG = 1
    RELEASE_MEM LABEL = 1

The program waits for FLAG, keeps C[5], waits for LABEL and exits with what it kept: 250. While it
waits it sets EARLY if it finds IN[1] = 9 before E has the results of the dispatch before that. If
MORE isn't 0 it clears FLAG, LABEL and MORE and submits the command buffer again instead of exiting,
for tests/order_test.mjs, which puts others there. tests/browser_draw_test.mjs checks the buffers
after a run with WebGPU.

Usage: python3 make_order_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, pm4, smem, vop2  # noqa: E402
from make_compute_test import mubuf  # noqa: E402

PACKET, LABEL, FLAG, MORE, SEEN = DATA + 0x40, DATA + 0x60, DATA + 0x68, DATA + 0x70, DATA + 0x78
EARLY, KEEP, TABLE = DATA + 0x80, DATA + 0x88, DATA + 0xa0
CS, CS2, DCB, BUFFERS = DATA + 0x100, CODE + 0x200, DATA + 0x200, DATA + 0x600  # shaders start at multiples of 256
IN, A, B, C, D, E, F, G, SOURCE, H = (BUFFERS + 0x100 * i for i in range(10))
TABLE2 = SOURCE + 0x80
SIZE = 256


def add_100(srsrc):
    # v1 = thread id << 2; v2 = IN[v1] (buffer_load_dword) + 100; OUT[v1] = v2 (buffer_store_dword).
    return [vop2(0x1a, 1, 0x82, 0), *mubuf(0x0c, 2, 1, srsrc), vop2(0x25, 2, 0xff, 2), 100, *mubuf(0x1c, 2, 1, srsrc + 4), END]


COMPUTE = add_100(0)                                         # the V#s in s[0:7]
COMPUTE2 = [*smem(3, 8, 0, 0), 0xbf8cc07f, *add_100(8)]      # s_load_dwordx8 s[8:15] from s[0:1]


def split(offset):
    return [BASE + offset & 0xffffffff, BASE + offset >> 32]


def vsharp(offset, size=SIZE):
    return [*split(offset), size, 0x30027fac]


def shader(offset, sgprs):
    return pm4(0x76, [0x20C, (BASE + offset) >> 8 & 0xffffffff, (BASE + offset) >> 40]) + pm4(0x76, [0x213, sgprs << 1])


def dispatch(src, dst, size=SIZE):
    return pm4(0x76, [0x240] + vsharp(src) + vsharp(dst, size)) + pm4(0x15, [1, 1, 1, 1])


def write_data(offset, *values):
    return pm4(0x37, [0x500, *split(offset), *values])


def dma_data(dst, src, size):
    """DMA_DATA through the L2 cache, as the PS5's own command builders write it. src: the memory
    to copy, or None to fill with 0."""
    return pm4(0x50, [3 << 20 | (3 if src is not None else 2) << 29, *(split(src) if src is not None else (0, 0)), *split(dst), size])


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dcb = shader(CS, 8) + pm4(0x76, [0x207, 64, 1, 1])  # COMPUTE_NUM_THREAD_X/Y/Z
    dcb += write_data(IN, 1000) + dispatch(IN, A) + dma_data(B, A, SIZE) + dispatch(B, C)
    dcb += dma_data(A, None, SIZE // 2) + write_data(IN + 4, 7) + dispatch(A, D) + dispatch(IN, E)
    dcb += write_data(IN + 4, 9) + dispatch(IN, F) + write_data(TABLE, *vsharp(IN), *vsharp(G))
    dcb += shader(CS2, 2) + pm4(0x76, [0x240, *split(TABLE)]) + pm4(0x15, [1, 1, 1, 1])
    fill_table2 = shader(CS, 8) + dispatch(SOURCE, TABLE2, 44) + shader(CS2, 2) + pm4(0x76, [0x240, *split(TABLE2)])
    dcb += fill_table2 + pm4(0x15, [1, 1, 1, 1]) + write_data(IN + 4, 11) + dma_data(KEEP, H + 4, 4)
    dcb += fill_table2 + pm4(0x16, [*split(TABLE2 + 32), 0x21])  # DISPATCH_INDIRECT, counting threads
    dcb += write_data(FLAG, 1) + pm4(0x49, [0x14, 1 << 29, *split(LABEL), 1, 0, 0])

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.label("submit")
    a.rip(b"\x48\x8d\x3d", PACKET)     # lea rdi, [packet]
    a.rip(b"\xff\x15", DATA)           # call [got]
    a.label("flag")
    a.rip(b"\x83\x3d", IN + 4, b"\x09")  # cmp dword [in + 4], 9
    a.rip(b"\x0f\x85", "look")         # jne look
    a.rip(b"\x83\x3d", E + 20, b"\0")   # cmp dword [e + 20], 0
    a.rip(b"\x0f\x85", "look")
    a.rip(b"\xc7\x05", EARLY, b"\1\0\0\0")
    a.label("look")
    a.rip(b"\x8b\x05", FLAG)           # mov eax, [flag]
    a.emit(b"\x85\xc0")                # test eax, eax
    a.rip(b"\x0f\x84", "flag")         # jz flag
    a.rip(b"\x8b\x05", C + 20)         # mov eax, [c + 20]
    a.rip(b"\x89\x05", SEEN)           # mov [seen], eax
    a.label("wait")
    a.rip(b"\x8b\x05", LABEL)
    a.emit(b"\x85\xc0")
    a.rip(b"\x0f\x84", "wait")
    a.rip(b"\x8b\x05", MORE)
    a.emit(b"\x85\xc0")
    a.rip(b"\x0f\x84", "done")
    for cell in (MORE, FLAG, LABEL):
        a.rip(b"\xc7\x05", cell, b"\0\0\0\0")  # mov dword [cell], 0
    a.rip(b"\xe9", "submit")
    a.label("done")
    a.rip(b"\x8b\x3d", SEEN)           # mov edi, [seen]: the exit code
    a.emit(b"\x89\xf8")                # mov eax, edi
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(H + SIZE - DATA)
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    data[DCB - DATA:DCB - DATA + 4 * len(dcb)] = struct.pack(f"<{len(dcb)}I", *dcb)
    data[CS - DATA:CS - DATA + 4 * len(COMPUTE)] = struct.pack(f"<{len(COMPUTE)}I", *COMPUTE)
    data[IN - DATA:IN - DATA + SIZE] = struct.pack("<64I", *(10 * i for i in range(64)))
    source = [v - 100 & 0xffffffff for v in (*vsharp(IN), *vsharp(H), 64, 1, 1)]
    data[SOURCE - DATA:SOURCE - DATA + 44] = struct.pack("<11I", *source)
    code = a.build()
    assert len(code) <= CS2 - CODE and 4 * len(COMPUTE) <= DCB - CS and 4 * len(dcb) <= BUFFERS - DCB
    code = code.ljust(CS2 - CODE, b"\xcc") + struct.pack(f"<{len(COMPUTE2)}I", *COMPUTE2)
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, code, bytes(data),
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(DATA, 1)])


if __name__ == "__main__":
    main()
