#!/usr/bin/env python3
"""Writes a fake game whose command buffer draws a triangle the way a PS5 game sets one up.

The DCB sets the vertex (NGG, SPI_SHADER_PGM_*_ES) and pixel shader addresses and user data with
SET_SH_REG, the pixel inputs, colour target 0 (64x64 linear RGBA8 at RT) and viewport with
SET_CONTEXT_REG, the primitive type with SET_UCONFIG_REG, then DRAW_INDEX_AUTO 3 and a
RELEASE_MEM label. The shaders are hand-assembled RDNA2 (the same as web/src/gpu_web.mjs's
TestShaders.vertex and pixelConstant): the pixel shader reads red = 0.75 from a constant buffer
whose V# is in its user data. tests/draw_test.mjs checks the recorded draw; run.html renders it.

Usage: python3 make_draw_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

BASE = 0x800000000
GOT = DATA
PACKET, LABEL, DCB = DATA + 0x10, DATA + 0x20, DATA + 0x100
VS, PS, CB = DATA + 0x800, DATA + 0x900, DATA + 0xA00
RT = DATA + 0x1000
SIZE = 64


def pm4(op, body):
    return [(3 << 30) | ((len(body) - 1) << 16) | (op << 8)] + body


def f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


# RDNA2 encodings (as in gpu_web.mjs TestShaders).
def exp0(t, en, done=True):
    return (0x3e << 26) | ((t & 0x3f) << 4) | (en & 0xf) | ((1 << 11) if done else 0)


def exp1(a, b, c, d):
    return a | (b << 8) | (c << 16) | (d << 24)


def vop1(op, d, s):
    return 0x7e000000 | (d << 17) | (op << 9) | s


def vop2(op, d, s0, v1):
    return (op << 25) | (d << 17) | (v1 << 9) | s0


def smem(op, sdst, sbase, offset):
    return [(0x3d << 26) | (op << 18) | (sdst << 6) | (sbase >> 1), (0x7d << 25) | offset]


V = lambda n: 256 + n  # noqa: E731
ONE, HALF, NEG_HALF, ZERO, INT1, END = 0xf2, 0xf0, 0xf1, 0x80, 0x81, 0xbf810000
VERTEX = [vop1(6, 1, V(5)), vop2(8, 1, HALF, 1), vop2(3, 1, NEG_HALF, 1),
          vop2(0x1b, 2, INT1, 5), vop1(6, 2, V(2)), vop2(3, 2, NEG_HALF, 2),
          vop1(1, 3, ZERO), vop1(1, 4, ONE),
          exp0(32, 0xf, False), exp1(1, 2, 3, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]
PIXEL = [*smem(8, 4, 0, 0), 0xbf8cc07f,
         vop1(1, 0, 4), vop1(1, 1, ZERO), vop1(1, 2, ZERO), vop1(1, 3, ONE),
         exp0(0, 0xf), exp1(0, 1, 2, 3), END]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    vs, ps, cb, rt, label = BASE + VS, BASE + PS, BASE + CB, BASE + RT, BASE + LABEL
    vsharp = [cb & 0xffffffff, (cb >> 32) & 0xffff, 16, 0x00027fac]
    dcb = []
    # SH registers (pm4.h): SPI_SHADER_PGM_LO/HI_ES 0xC8/0xC9, USER_DATA_GS_0 0x8C,
    # SPI_SHADER_PGM_LO/HI_PS 0x8/0x9, USER_DATA_PS_0 0xC.
    dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, (vs >> 40) & 0xff])
    dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, (ps >> 40) & 0xff])
    dcb += pm4(0x76, [0xC] + vsharp)
    # Context registers: SPI_PS_INPUT_CNTL_0 0x191, SPI_PS_INPUT_ENA/ADDR 0x1B3/0x1B4 (perspective
    # centre), SPI_PS_IN_CONTROL 0x1B6 (one input), CB_COLOR0_BASE 0x318, CB_COLOR0_INFO 0x31C
    # (format 8_8_8_8), CB_COLOR0_BASE_EXT 0x390, CB_COLOR0_ATTRIB2 0x3B0 (64x64),
    # CB_COLOR0_ATTRIB3 0x3B8 (linear), PA_CL_VPORT_XSCALE.. 0x10F.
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
    dcb += pm4(0x79, [0x242, 4])                                                        # VGT_PRIMITIVE_TYPE: tri list
    dcb += pm4(0x2D, [3, 2])                                                            # DRAW_INDEX_AUTO
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])      # RELEASE_MEM label

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8d\x3d", PACKET)                                                      # lea rdi, [packet]
    a.rip(b"\xff\x15", GOT)
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(RT - DATA + SIZE * SIZE * 4)
    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    put(VS, VERTEX)
    put(PS, PIXEL)
    put(CB, [f32(0.75)])
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(GOT, 1)])


if __name__ == "__main__":
    main()
