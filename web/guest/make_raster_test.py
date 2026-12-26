#!/usr/bin/env python3
"""Writes a fake game whose command buffer exercises scissors, stencil and two colour targets.

Colour targets 0 and 1 (64x64 linear RGBA8 at RT0 and RT1, CB_TARGET_MASK / CB_SHADER_MASK 0xFF,
SPI_SHADER_COL_FORMAT 32_ABGR for both) share a 32-bit float depth buffer with 8-bit stencil.
The triangle is the one make_draw_test.py draws.

0: clears depth and stencil (DB_RENDER_CONTROL), writing no colour.
1: the generic scissor limited to x < 32, stencil ALWAYS / REPLACE with reference 1, draws red
   0.25 to target 0 only.
2: full scissor, stencil EQUAL 1 (no writes), a pixel shader exporting red 1.0 to MRT0 and
   green 1.0 to MRT1.

So both targets end up coloured only on the left half of the triangle: the right half is cut by
the scissor in draw 1 and by the stencil test in draw 2. tests/raster_test.mjs checks the records
and tests/browser_draw_test.mjs the pixels.

Usage: python3 make_raster_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, ONE, PIXEL, VERTEX, ZERO, exp0, exp1, f32, pm4, smem, vop1  # noqa: E402

PACKET, LABEL, DCB = DATA + 0x40, DATA + 0x60, DATA + 0x100
VS, PS, PS_MRT, CB1, CB2 = DATA + 0x800, DATA + 0x900, DATA + 0xC00, DATA + 0xA00, DATA + 0xA40  # shaders 256-byte aligned
RT0, RT1 = DATA + 0x1000, DATA + 0x5000
ZB, SB = DATA + 0x10000, DATA + 0x20000  # depth and stencil buffers (only their addresses are used)
SIZE = 64

# red = s_buffer_load_dword(V# in s[0:3]); MRT0 = (red, 0, 0, 1), MRT1 = (0, red, 0, 1).
PIXEL_MRT = [*smem(8, 4, 0, 0), 0xbf8cc07f,
             vop1(1, 0, 4), vop1(1, 1, ZERO), vop1(1, 2, ZERO), vop1(1, 3, ONE),
             exp0(0, 0xf, False), exp1(0, 1, 2, 3), exp0(1, 0xf), exp1(1, 0, 2, 3), END]


def vsharp(addr):
    return [addr & 0xffffffff, (addr >> 32) & 0xffff, 16, 0x00027fac]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    vs, ps, ps_mrt = BASE + VS, BASE + PS, BASE + PS_MRT
    rt0, rt1, zb, sb, label = BASE + RT0, BASE + RT1, BASE + ZB, BASE + SB, BASE + LABEL
    lo = lambda a: (a >> 8) & 0xffffffff  # noqa: E731
    hi = lambda a: (a >> 40) & 0xff  # noqa: E731
    dcb = []
    dcb += pm4(0x76, [0xC8, lo(vs), hi(vs)])                       # SPI_SHADER_PGM_LO/HI_ES
    dcb += pm4(0x76, [0x8, lo(ps), hi(ps)])                        # SPI_SHADER_PGM_LO/HI_PS
    dcb += pm4(0x76, [0xC] + vsharp(BASE + CB1))                   # SPI_SHADER_USER_DATA_PS_0
    dcb += pm4(0x69, [0x191, 0])                                   # SPI_PS_INPUT_CNTL_0
    dcb += pm4(0x69, [0x1B3, 2, 2])                                # SPI_PS_INPUT_ENA / ADDR
    dcb += pm4(0x69, [0x1B6, 1])                                   # SPI_PS_IN_CONTROL
    dcb += pm4(0x69, [0x1C5, 0x99])                                # SPI_SHADER_COL_FORMAT: 32_ABGR x2
    for i, rt in enumerate((rt0, rt1)):                            # CB_COLORn_*: BASE/INFO every 15
        dcb += pm4(0x69, [0x318 + 15 * i, lo(rt)])
        dcb += pm4(0x69, [0x31C + 15 * i, 0xA << 2])
        dcb += pm4(0x69, [0x390 + i, hi(rt)])
        dcb += pm4(0x69, [0x3B0 + i, ((SIZE - 1) << 14) | (SIZE - 1)])
        dcb += pm4(0x69, [0x3B8 + i, 0])
    dcb += pm4(0x69, [0x8E, 0, 0xFF])                              # CB_TARGET_MASK, CB_SHADER_MASK
    dcb += pm4(0x69, [0x202, 1 << 4])                              # CB_COLOR_CONTROL: normal
    h = SIZE / 2
    dcb += pm4(0x69, [0x10F, f32(h), f32(h), f32(-h), f32(h), f32(1.0), f32(0.0)])
    dcb += pm4(0x69, [0x10, 3, 1])                                 # DB_Z_INFO Z32F, DB_STENCIL_INFO S8
    dcb += pm4(0x69, [0x12, lo(zb), lo(sb), lo(zb), lo(sb)])       # DB_Z/STENCIL_READ/WRITE_BASE
    dcb += pm4(0x69, [0x1A, hi(zb), hi(sb), hi(zb), hi(sb)])       # ..._HI
    dcb += pm4(0x69, [0x7, (SIZE - 1) | ((SIZE - 1) << 16)])       # DB_DEPTH_SIZE_XY
    dcb += pm4(0x69, [0xA, 0, f32(1.0)])                           # DB_STENCIL_CLEAR, DB_DEPTH_CLEAR
    dcb += pm4(0x79, [0x242, 4])                                   # VGT_PRIMITIVE_TYPE: tri list
    ALWAYS, EQUAL, REPLACE_TEST = 7, 2, 3
    dcb += pm4(0x69, [0x0, 3])                                     # DB_RENDER_CONTROL: clear Z and S
    dcb += pm4(0x2D, [3, 2])                                       # DRAW_INDEX_AUTO
    # 1: generic scissor x < 32 (TL with WINDOW_OFFSET_DISABLE), stencil ALWAYS with zpass
    # REPLACE_TEST, reference 1, masks 0xFF; red 0.25 to target 0.
    dcb += pm4(0x69, [0x0, 0])
    dcb += pm4(0x69, [0x8E, 0xFF])
    dcb += pm4(0x69, [0x90, 1 << 31, 32 | (SIZE << 16)])           # PA_SC_GENERIC_SCISSOR_TL/BR
    dcb += pm4(0x69, [0x200, 1 | (ALWAYS << 8)])                   # DB_DEPTH_CONTROL: stencil only
    dcb += pm4(0x69, [0x10B, REPLACE_TEST << 4])                   # DB_STENCIL_CONTROL
    dcb += pm4(0x69, [0x10C, 1 | (0xFF << 8) | (0xFF << 16) | (1 << 24)])  # DB_STENCILREFMASK
    dcb += pm4(0x2D, [3, 2])
    # 2: full scissor, stencil EQUAL 1 without writes, red and green 1.0 to targets 0 and 1.
    dcb += pm4(0x69, [0x90, 1 << 31, 0x4000 | (0x4000 << 16)])
    dcb += pm4(0x69, [0x200, 1 | (EQUAL << 8)])
    dcb += pm4(0x69, [0x10B, 0])
    dcb += pm4(0x69, [0x10C, 1 | (0xFF << 8)])
    dcb += pm4(0x76, [0x8, lo(ps_mrt), hi(ps_mrt)])
    dcb += pm4(0x76, [0xC] + vsharp(BASE + CB2))
    dcb += pm4(0x2D, [3, 2])
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8d\x3d", PACKET)                                 # lea rdi, [packet]
    a.rip(b"\xff\x15", DATA)                                       # call sceAgcDriverSubmitDcb
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(RT0 - DATA)  # the targets only ever hold GPU data
    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    put(VS, VERTEX)
    put(PS, PIXEL)
    put(PS_MRT, PIXEL_MRT)
    put(CB1, [f32(0.25)])
    put(CB2, [f32(1.0)])
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(DATA, 1)])


if __name__ == "__main__":
    main()
