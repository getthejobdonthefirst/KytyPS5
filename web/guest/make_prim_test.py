#!/usr/bin/env python3
"""Writes a fake game whose draws use the primitive types WebGPU lacks, hand-assembled RDNA2.

WebGPU draws points, lines, line strips, triangles and triangle strips, with 16 or 32-bit
indices. PS5 command buffers also draw rectangle lists, which KytyPS5 expands with generated
tessellation stages (WebGPU has none: the page runs the vertex shader three times per vertex,
gpu_web.mjs rectListVertexShader), triangle fans, polygons and quads, which KytyPS5 draws as
Vulkan triangle fans (the page as lists of indices, expandPrimitives), and 8-bit indices (the page
widens them to 16 bits).

An ordinary vertex shader (no LDS) puts vertex i at corner (i & 1, (i >> 1) & 1) of a quad in cell
s8 + instance (v8) + 2 * (i >> 2) of a 4x4 grid on a 128x128 RGBA8 target, and exports parameter 0
= (u, v, s12, 1) from that corner; the pixel shader writes it, interpolated (smooth), so a quad
covered with the wrong corners or a wrongly made fourth rectangle corner shows in its colours.

  A  RECTLIST (17), DRAW_INDEX_AUTO of 3 vertices (right angle at the first): cell 0.
  B  RECTLIST (7), 16-bit indices [1, 0, 2, 6, 5, 4] (right angle at the second, then the third),
     2 instances: cells 4, 5 (first rectangle), 6, 7 (second).
  C  Triangle fan, 16-bit indices [0, 1, 3, 2]: cell 8.
  D  Quad list, 8-bit indices [0, 1, 3, 2, 4, 5, 7, 6]: cells 12 and 14.
  E  Triangle list, 8-bit indices [0, 1, 2, 2, 1, 3]: cell 10.
  F  Polygon, 16-bit indices [0, 1, 3, 2]: cell 3.

A RELEASE_MEM label follows; the program flips to the target, waits for the label and exits
with 77. tests/browser_draw_test.mjs checks every cell.

Usage: python3 make_prim_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, HALF, ONE, ZERO, exp0, exp1, f32, pm4, vop1, vop2  # noqa: E402
from make_ngg_test import (ADD_F, ADD_U, AND, ATTR, BUFS, CVT, DCB, GOT, I, IMPORTS, INT2, INT3, LABEL, LIBS,  # noqa: E402
                           LITERAL, LSHL, LSHR, MOV, MUL_F, PACKET, PIXEL, SIZE, V, lo_hi)

PS, VS = DATA + 0x700, DATA + 0x900
INDEX16, INDEX8 = DATA + 0x800, DATA + 0x840
RT = DATA + 0x1000    # past the loaded page: only ever a GPU texture
RECTS = [1, 0, 2, 6, 5, 4]
QUAD = [0, 1, 3, 2]
QUADS8 = [0, 1, 3, 2, 4, 5, 7, 6]
TRIS8 = [0, 1, 2, 2, 1, 3]
EXPECTED = [0, 3, 4, 5, 6, 7, 8, 10, 12, 14]  # the cells drawn

# Vertex i: cell = s8 + v8 + 2 * (i >> 2), u = i & 1, v = (i >> 1) & 1; position = cell centre
# ((cell & 3) / 2 - 0.75, (cell >> 2) / 2 - 0.75) + 0.4 * (u, v) - 0.2; parameter 0 = (u, v, s12, 1).
VERTEX = [
    vop2(ADD_U, 9, 8, 8),
    vop2(LSHR, 10, INT2, 5), vop2(LSHL, 10, I(1), 10), vop2(ADD_U, 9, V(10), 9),
    vop2(AND, 11, INT3, 9), vop1(CVT, 11, V(11)), vop2(MUL_F, 11, HALF, 11), vop2(ADD_F, 11, LITERAL, 11), f32(-0.75),
    vop2(LSHR, 12, INT2, 9), vop1(CVT, 12, V(12)), vop2(MUL_F, 12, HALF, 12), vop2(ADD_F, 12, LITERAL, 12), f32(-0.75),
    vop2(AND, 13, I(1), 5), vop1(CVT, 13, V(13)),
    vop2(LSHR, 14, I(1), 5), vop2(AND, 14, I(1), 14), vop1(CVT, 14, V(14)),
    vop2(MUL_F, 1, LITERAL, 13), f32(0.4), vop2(ADD_F, 1, LITERAL, 1), f32(-0.2), vop2(ADD_F, 1, V(11), 1),
    vop2(MUL_F, 2, LITERAL, 14), f32(0.4), vop2(ADD_F, 2, LITERAL, 2), f32(-0.2), vop2(ADD_F, 2, V(12), 2),
    vop1(MOV, 3, ZERO), vop1(MOV, 4, ONE),
    vop1(MOV, 5, V(13)), vop1(MOV, 6, V(14)), vop1(MOV, 7, 12),
    exp0(32, 0xf, False), exp1(5, 6, 7, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]


def submit_and_flip():
    """x86 code: submit the command buffer, flip to the target (VideoOut open, RegisterBuffers2,
    SubmitFlip), spin on the label, exit with 77 (as make_ngg_test.py)."""
    call = b"\xff\x15"
    a = Asm()
    a.emit(b"\x41\x54")                                                     # push r12
    a.rip(b"\x48\x8d\x3d", PACKET)                                          # lea rdi, [packet]
    a.rip(call, GOT["UglJIZjGssM"])
    a.emit(b"\x31\xff\x31\xf6\x31\xd2\x31\xc9")                             # zero edi, esi, edx, ecx
    a.rip(call, GOT["Up36PTk687E"])
    a.emit(b"\x49\x89\xc4")                                                 # mov r12, rax
    a.emit(b"\x44\x89\xe7\x31\xf6\x31\xd2")                                 # mov edi, r12d; xor esi; xor edx
    a.rip(b"\x48\x8d\x0d", BUFS)                                            # lea rcx, [bufs]
    a.emit(b"\x41\xb8\x01\x00\x00\x00")                                     # mov r8d, 1
    a.rip(b"\x4c\x8d\x0d", ATTR)                                            # lea r9, [attr]
    a.emit(b"\x6a\x00\x6a\x00")                                             # push 0; push 0
    a.rip(call, GOT["rKBUtgRrtbk"])
    a.emit(b"\x48\x83\xc4\x10")                                             # add rsp, 16
    a.emit(b"\x44\x89\xe7\x31\xf6\xba\x01\x00\x00\x00\x31\xc9")              # edi = handle, esi = 0, edx = 1, ecx = 0
    a.rip(call, GOT["U46NwOiJpys"])
    a.label("wait")
    a.rip(b"\x8b\x05", LABEL)                                               # mov eax, [label]
    a.emit(b"\x85\xc0")                                                     # test eax, eax
    a.rip(b"\x0f\x84", "wait")                                              # jz wait
    a.emit(b"\xbf\x4d\x00\x00\x00\x41\x5c\xc3")                             # mov edi, 77; pop r12; ret
    return a.build()


def write_program(out, dcb, dcb_at, target, size, pieces, bss=0):
    """The program with its command buffer at dcb_at, a size x size target to flip to, pieces of data
    at their offsets, and bss bytes of zeros after them."""
    end = max([dcb_at + 4 * len(dcb)] + [at + len(raw) for at, raw in pieces])
    data = bytearray(end - DATA)
    for at, raw in [(PACKET, struct.pack("<QII", BASE + dcb_at, len(dcb), 0)), (dcb_at, struct.pack(f"<{len(dcb)}I", *dcb)),
                    (BUFS, struct.pack("<Q", target)), (ATTR, struct.pack("<IIIIIIQQ", 0, 0, 0, size, size, size, 0, 0x80002200)), *pieces]:
        data[at - DATA:at - DATA + len(raw)] = raw
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, submit_and_flip(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{'AB'[lib]}#{'AB'[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)], bss=bss)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a_ = lambda off: BASE + off  # noqa: E731
    vs, ps, rt = a_(VS), a_(PS), a_(RT)
    dcb = []
    # An ordinary vertex shader on the GS stage (SPI_SHADER_PGM_LO_ES 0xC8, RSRC2_GS 0x8B: 5 user
    # SGPRs, no LDS), as make_ngg_test.py's draw D sets it up.
    dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, (vs >> 40) & 0xff])
    dcb += pm4(0x76, [0x8A, 0, 5 << 1])
    dcb += pm4(0x69, [0x1FF, 6])
    dcb += pm4(0x69, [0x29B, 2])
    dcb += pm4(0x69, [0x2D3, 1])
    dcb += pm4(0x69, [0x2D5, 1 << 13])
    dcb += pm4(0x79, [0x25B, 2 | (6 << 9)])
    # Pixel side as make_ngg_test.py, with input 0 smooth (SPI_PS_INPUT_CNTL_0 = 0).
    dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, (ps >> 40) & 0xff])
    dcb += pm4(0x69, [0x191, 0])
    dcb += pm4(0x69, [0x1B3, 2, 2])
    dcb += pm4(0x69, [0x1B6, 1])
    dcb += pm4(0x69, [0x318, (rt >> 8) & 0xffffffff])
    dcb += pm4(0x69, [0x31C, 0xA << 2])
    dcb += pm4(0x69, [0x390, (rt >> 40) & 0xff])
    dcb += pm4(0x69, [0x3B0, ((SIZE - 1) << 14) | (SIZE - 1)])
    dcb += pm4(0x69, [0x3B8, 0])
    h = SIZE / 2
    dcb += pm4(0x69, [0x10F, f32(h), f32(h), f32(-h), f32(h), f32(1.0), f32(0.0)])
    dcb += pm4(0x69, [0x8E, 0xF, 0xF])
    dcb += pm4(0x69, [0x1C5, 9])
    dcb += pm4(0x69, [0x202, 1 << 4])
    # User data s8-s12 (SPI_SHADER_USER_DATA_GS_0 0x8C): first cell, unused, unused, unused, blue.
    user = lambda cell: pm4(0x76, [0x8C, cell, 0, 0, 0, f32(0.0)])  # noqa: E731
    prim = lambda t: pm4(0x79, [0x242, t])  # noqa: E731  VGT_PRIMITIVE_TYPE
    index_type = lambda t: pm4(0x2A, [t])  # noqa: E731  INDEX_TYPE: 0 16-bit, 1 32-bit, 2 8-bit
    draw_index = lambda address, count: pm4(0x27, [count, *lo_hi(address), count, 0])  # noqa: E731  DRAW_INDEX_2
    # A: a rectangle from 3 auto-indexed vertices.
    dcb += prim(17) + user(0) + pm4(0x2D, [3, 2])
    # B: two rectangles from 16-bit indices, 2 instances.
    dcb += prim(7) + user(4) + index_type(0) + pm4(0x2F, [2]) + draw_index(a_(INDEX16), len(RECTS)) + pm4(0x2F, [1])
    # C: a triangle fan.
    dcb += prim(5) + user(8) + draw_index(a_(INDEX16 + 0x10), len(QUAD))
    # D: two quads from 8-bit indices.
    dcb += prim(19) + user(12) + index_type(2) + draw_index(a_(INDEX8), len(QUADS8))
    # E: two triangles from 8-bit indices.
    dcb += prim(4) + user(10) + draw_index(a_(INDEX8 + 0x10), len(TRIS8))
    # F: a polygon.
    dcb += prim(21) + user(3) + index_type(0) + draw_index(a_(INDEX16 + 0x10), len(QUAD))
    label = a_(LABEL)
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1

    for code in (VERTEX, PIXEL):
        assert 4 * len(code) <= 0x100, len(code)
    assert DCB + 4 * len(dcb) <= PS
    words = lambda code: struct.pack(f"<{len(code)}I", *code)  # noqa: E731
    halves = lambda indices: struct.pack(f"<{len(indices)}H", *indices)  # noqa: E731
    write_program(out, dcb, DCB, rt, SIZE, [(VS, words(VERTEX)), (PS, words(PIXEL)), (INDEX16, halves(RECTS)), (INDEX16 + 0x10, halves(QUAD)),
                                            (INDEX8, bytes(QUADS8)), (INDEX8 + 0x10, bytes(TRIS8))])


if __name__ == "__main__":
    main()
