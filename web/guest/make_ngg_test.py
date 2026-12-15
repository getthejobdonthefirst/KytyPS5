#!/usr/bin/env python3
"""Writes a fake game whose vertex shader is a PS5 primitive (NGG) shader, hand-assembled RDNA2.

PS5 games compile vertex shaders for the GE's primitive shader stage: a workgroup takes a run
of the draw's vertices and primitives, asks for output space (s_sendmsg GS_ALLOC_REQ with the
counts in m0), exports each primitive's vertices (exp prim) and each vertex's position and
parameters. KytyPS5 runs these as Vulkan mesh shaders; WebGPU has none, so the page runs them as
compute work that stores the exports, then draws the stored triangles (gpu_web.mjs meshWork).

The shader here is native NGG (SPI_SHADER_PGM_RSRC2_GS.LDS_SIZE != 0): groups of up to two
triangles (GE_CNTL 2 primitives / 6 vertices, GE_MAX_OUTPUT_PER_SUBGROUP 6). Each lane exports
primitive `lane` from the GE's local vertex numbers in v0/v1, and vertex `lane` as a small
triangle corner in a cell of a 4x4 grid on a 128x128 RGBA8 target: triangle t = index / 3 (the
vertex index in v5, from the index buffer when there is one) goes to cell s8 + t + 4 * instance
(v8), corner index % 3. Its colour, parameter 0, is s10-s12 (user data, which NGG shaders get
from s8 up), read flat by the pixel shader (SPI_PS_INPUT_CNTL FLAT_SHADE).

  A  DRAW_INDEX_AUTO of 9 vertices (two groups, the second half full), s8 = 0: red cells 0-2.
  B  DRAW_INDEX_2 of 6 16-bit indices at an address 2 bytes past a DWORD, [9, 10, 11, 6, 7, 8],
     s8 = 4: green cells 7 and 6. Indices read as zeros would draw nothing, read as 0-5 cells
     4 and 5.
  C  DRAW_INDEX_AUTO of 3 vertices, 2 instances (NUM_INSTANCES), s8 = 8: blue cells 8 and 12.
  D  An ordinary vertex shader (LDS_SIZE 0) with the same flat pixel shader, 3 vertices, s8 = 15:
     yellow cell 15. WebGPU wants the vertex output flat too, which KytyPS5 leaves undecorated.

A RELEASE_MEM label follows; the program flips to the target, waits for the label and exits
with 77. tests/browser_draw_test.mjs checks every cell.

Usage: python3 make_ngg_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, HALF, ONE, ZERO, exp0, exp1, f32, pm4, vintrp, vop1, vop2  # noqa: E402
from make_wave_test import sop1, vop3  # noqa: E402

IMPORTS = [  # (nid, library id)
    ("UglJIZjGssM", 0),  # sceAgcDriverSubmitDcb
    ("Up36PTk687E", 1),  # sceVideoOutOpen
    ("rKBUtgRrtbk", 1),  # sceVideoOutRegisterBuffers2
    ("U46NwOiJpys", 1),  # sceVideoOutSubmitFlip
]
LIBS = ["libSceAgcDriver", "libSceVideoOut"]
GOT = {nid: DATA + 8 * i for i, (nid, _) in enumerate(IMPORTS)}
PACKET, LABEL, BUFS, ATTR, DCB = DATA + 0x40, DATA + 0x50, DATA + 0x60, DATA + 0x80, DATA + 0x100
# Shaders start on 256-byte boundaries (their PGM_LO registers count 256 bytes).
VS, PS, VS_PLAIN = DATA + 0x600, DATA + 0x700, DATA + 0x900
INDEX = DATA + 0x802  # 2 bytes past a DWORD: the shader's index reads start mid-word
RT = DATA + 0x1000    # past the loaded page: only ever a GPU texture
SIZE = 128
V = lambda n: 256 + n  # noqa: E731
LITERAL, INT2, INT3, M0 = 0xff, 0x82, 0x83, 124
I = lambda n: 0x80 + n  # inline integer 0-64  # noqa: E731
EXPECTED = {0: "red", 1: "red", 2: "red", 6: "green", 7: "green", 8: "blue", 12: "blue", 15: "yellow"}
INDICES = [9, 10, 11, 6, 7, 8]
# SOP2: s_and_b32 0x0e, s_or_b32 0x10, s_lshl_b32 0x1e, s_lshr_b32 0x20. SOP1: s_mov_b32 3.
# VOP1: v_mov_b32 1, v_cvt_f32_u32 6. VOP2: v_add_f32 3, v_mul_f32 8, v_mul_u32_u24 0x0b,
# v_lshrrev_b32 0x16, v_lshlrev_b32 0x1a, v_and_b32 0x1b, v_or_b32 0x1c, v_add_nc_u32 0x25,
# v_sub_nc_u32 0x26. VOP3: v_mul_hi_u32 0x16a.
S_AND, S_OR, S_LSHL, S_LSHR, S_MOV = 0x0e, 0x10, 0x1e, 0x20, 3
MOV, CVT, ADD_F, MUL_F, MUL_U24, LSHR, LSHL, AND, OR, ADD_U, SUB_U = 1, 6, 3, 8, 0x0b, 0x16, 0x1a, 0x1b, 0x1c, 0x25, 0x26


def sop2(op, sdst, ssrc0, ssrc1):
    return (0b10 << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0


def sopp(op, simm16):
    return (0x17f << 23) | (op << 16) | simm16


NGG = [
    # m0 = this group's vertices | primitives << 12, from s2 (vertices << 12 | primitives << 22),
    # then GS_ALLOC_REQ.
    sop2(S_LSHR, 0, 2, I(12)), sop2(S_AND, 0, 0, LITERAL), 0x3ff,
    sop2(S_LSHR, 1, 2, I(22)), sop2(S_LSHL, 1, 1, I(12)), sop2(S_OR, M0, 0, 1),
    sopp(0x10, 9),
    # Primitive `lane`: its local vertices sit in v0[10:2], v0[26:18] and v1[10:2]; the export
    # packs them at bits 0, 10 and 20.
    vop2(LSHR, 10, INT2, 0), vop2(AND, 10, LITERAL, 10), 0x1ff,
    vop2(LSHR, 11, I(18), 0), vop2(LSHL, 11, I(10), 11), vop2(OR, 10, V(11), 10),
    vop2(LSHR, 11, INT2, 1), vop2(LSHL, 11, I(20), 11), vop2(OR, 10, V(11), 10),
    exp0(20, 0x1, False), exp1(10, 0, 0, 0),
    # t = index / 3 (v_mul_hi_u32 by 0x55555556), corner = index - 3t, cell = s8 + t + 4 * instance.
    sop1(S_MOV, 20, LITERAL), 0x55555556,
    *vop3(0x16a, 12, V(5), 20), vop2(MUL_U24, 13, INT3, 12), vop2(SUB_U, 13, V(5), 13),
    vop2(LSHL, 14, INT2, 8), vop2(ADD_U, 14, 8, 14), vop2(ADD_U, 14, V(12), 14),
    # Cell centre (cell & 3) / 2 - 0.75, (cell >> 2) / 2 - 0.75; corner c at x + c / 8 - 1/8,
    # y + (c & 1) / 4 - 1/8 (as make_indirect_test.py).
    vop2(AND, 15, INT3, 14), vop1(CVT, 15, V(15)), vop2(MUL_F, 15, HALF, 15), vop2(ADD_F, 15, LITERAL, 15), f32(-0.75),
    vop2(LSHR, 16, INT2, 14), vop1(CVT, 16, V(16)), vop2(MUL_F, 16, HALF, 16), vop2(ADD_F, 16, LITERAL, 16), f32(-0.75),
    vop1(CVT, 1, V(13)), vop2(MUL_F, 1, LITERAL, 1), f32(0.125), vop2(ADD_F, 1, LITERAL, 1), f32(-0.125),
    vop2(ADD_F, 1, V(15), 1),
    vop2(AND, 2, I(1), 13), vop1(CVT, 2, V(2)), vop2(MUL_F, 2, LITERAL, 2), f32(0.25), vop2(ADD_F, 2, LITERAL, 2), f32(-0.125),
    vop2(ADD_F, 2, V(16), 2),
    vop1(MOV, 3, ZERO), vop1(MOV, 4, ONE),
    exp0(12, 0xf), exp1(1, 2, 3, 4),
    # Parameter 0: (s10, s11, s12, 1).
    vop1(MOV, 5, 10), vop1(MOV, 6, 11), vop1(MOV, 7, 12),
    exp0(32, 0xf), exp1(5, 6, 7, 4), END]
# The same triangles from an ordinary vertex shader: cell s8 + instance (v8), corner from the
# vertex index (v5), parameter 0 = (s10, s11, s12, 1).
PLAIN = [
    vop2(ADD_U, 9, 8, 8),
    vop2(AND, 10, INT3, 9), vop1(CVT, 10, V(10)), vop2(MUL_F, 10, HALF, 10), vop2(ADD_F, 10, LITERAL, 10), f32(-0.75),
    vop2(LSHR, 11, INT2, 9), vop1(CVT, 11, V(11)), vop2(MUL_F, 11, HALF, 11), vop2(ADD_F, 11, LITERAL, 11), f32(-0.75),
    vop1(CVT, 1, V(5)), vop2(MUL_F, 1, LITERAL, 1), f32(0.125), vop2(ADD_F, 1, LITERAL, 1), f32(-0.125),
    vop2(ADD_F, 1, V(10), 1),
    vop2(AND, 2, I(1), 5), vop1(CVT, 2, V(2)), vop2(MUL_F, 2, LITERAL, 2), f32(0.25), vop2(ADD_F, 2, LITERAL, 2), f32(-0.125),
    vop2(ADD_F, 2, V(11), 2),
    vop1(MOV, 3, ZERO), vop1(MOV, 4, ONE),
    vop1(MOV, 5, 10), vop1(MOV, 6, 11), vop1(MOV, 7, 12),
    exp0(32, 0xf, False), exp1(5, 6, 7, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]
# Colour = parameter 0 (P1/P2 interpolation of each channel; flat, so the provoking vertex's).
PIXEL = [vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 1), vintrp(0, 3, 0, 1, 0), vintrp(1, 3, 0, 1, 1),
         vintrp(0, 4, 0, 2, 0), vintrp(1, 4, 0, 2, 1), vop1(MOV, 5, ONE),
         exp0(0, 0xf), exp1(2, 3, 4, 5), END]


def lo_hi(address):
    return [address & 0xffffffff, address >> 32]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a_ = lambda off: BASE + off  # noqa: E731
    vs, ps, rt, plain = a_(VS), a_(PS), a_(RT), a_(VS_PLAIN)
    dcb = []
    # The primitive shader: SPI_SHADER_PGM_LO_ES 0xC8, SPI_SHADER_PGM_RSRC1/2_GS 0x8A/0x8B (5 user
    # SGPRs, LDS_SIZE 1), and the GE: GE_MAX_OUTPUT_PER_SUBGROUP 0x1FF, VGT_GS_OUT_PRIM_TYPE 0x29B
    # (triangles), GE_NGG_SUBGRP_CNTL 0x2D3 (one primitive per input primitive),
    # VGT_SHADER_STAGES_EN 0x2D5 (PRIMGEN_EN, 64-lane waves), GE_CNTL 0x25B (uconfig).
    dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, (vs >> 40) & 0xff])
    dcb += pm4(0x76, [0x8A, 0, (5 << 1) | (1 << 19)])
    dcb += pm4(0x69, [0x1FF, 6])
    dcb += pm4(0x69, [0x29B, 2])
    dcb += pm4(0x69, [0x2D3, 1])
    dcb += pm4(0x69, [0x2D5, 1 << 13])
    dcb += pm4(0x79, [0x25B, 2 | (6 << 9)])
    # Pixel side as make_indirect_test.py, with input 0 flat (SPI_PS_INPUT_CNTL_0 FLAT_SHADE).
    dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, (ps >> 40) & 0xff])
    dcb += pm4(0x69, [0x191, 1 << 10])
    dcb += pm4(0x69, [0x1B3, 2, 2])
    dcb += pm4(0x69, [0x1B6, 1])
    dcb += pm4(0x69, [0x318, (rt >> 8) & 0xffffffff])
    dcb += pm4(0x69, [0x31C, 0xA << 2])
    dcb += pm4(0x69, [0x390, (rt >> 40) & 0xff])
    dcb += pm4(0x69, [0x3B0, ((SIZE - 1) << 14) | (SIZE - 1)])
    dcb += pm4(0x69, [0x3B8, 0])
    h = SIZE / 2
    dcb += pm4(0x69, [0x10F, f32(h), f32(h), f32(-h), f32(h), f32(1.0), f32(0.0)])
    dcb += pm4(0x79, [0x242, 4])
    dcb += pm4(0x69, [0x8E, 0xF, 0xF])
    dcb += pm4(0x69, [0x1C5, 9])
    dcb += pm4(0x69, [0x202, 1 << 4])
    # User data s8-s12 (SPI_SHADER_USER_DATA_GS_0 0x8C): first cell, unused, colour.
    user = lambda cell, r, g, b: pm4(0x76, [0x8C, cell, 0, f32(r), f32(g), f32(b)])  # noqa: E731
    # A: 9 auto-indexed vertices.
    dcb += user(0, 1.0, 0.0, 0.0)
    dcb += pm4(0x2D, [9, 2])
    # B: INDEX_TYPE 16-bit, DRAW_INDEX_2 (max size, address, count, initiator).
    dcb += user(4, 0.0, 1.0, 0.0)
    dcb += pm4(0x2A, [0])
    dcb += pm4(0x27, [len(INDICES), *lo_hi(a_(INDEX)), len(INDICES), 0])
    # C: NUM_INSTANCES 2, 3 auto-indexed vertices.
    dcb += user(8, 0.0, 0.0, 1.0)
    dcb += pm4(0x2F, [2])
    dcb += pm4(0x2D, [3, 2])
    dcb += pm4(0x2F, [1])
    # D: the ordinary vertex shader (no LDS: KytyPS5 runs it as a vertex shader).
    dcb += pm4(0x76, [0xC8, (plain >> 8) & 0xffffffff, (plain >> 40) & 0xff])
    dcb += pm4(0x76, [0x8A, 0, 5 << 1])
    dcb += user(15, 1.0, 1.0, 0.0)
    dcb += pm4(0x2D, [3, 2])
    label = a_(LABEL)
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1

    # Submit, flip to the target (VideoOut open, RegisterBuffers2, SubmitFlip), spin on the
    # label, exit with 77.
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

    data = bytearray(VS_PLAIN - DATA + 0x100)

    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    data[BUFS - DATA:BUFS - DATA + 8] = struct.pack("<Q", rt)
    attr = struct.pack("<IIIIIIQQ", 0, 0, 0, SIZE, SIZE, SIZE, 0, 0x80002200)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    for where, code in ((VS, NGG), (PS, PIXEL), (VS_PLAIN, PLAIN)):
        assert 4 * len(code) <= 0x100, (where, len(code))
        put(where, code)
    data[INDEX - DATA:INDEX - DATA + 2 * len(INDICES)] = struct.pack(f"<{len(INDICES)}H", *INDICES)
    assert DCB + 4 * len(dcb) <= VS
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{'AB'[lib]}#{'AB'[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
