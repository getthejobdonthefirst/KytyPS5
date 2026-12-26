#!/usr/bin/env python3
"""Writes a fake game whose draws each use a different piece of PS5 draw state, hand-assembled RDNA2.

One vertex shader draws squares: vertex i is corner (i & 1, (i >> 1) & 1) of the square with
centre (s8, s9), depth s10 and half its size s11 (user data), every four vertices s12 further
right. Its parameter 0 is the corner's place in the target as texture coordinates, minus 0.5. The
pixel shaders write a colour from their user data, with a depth or a second colour, or a texture,
or parameter 0.

Each draw sets every register it depends on. What the targets hold in the end goes to expected.json
beside the program, for tests/browser_state_test.mjs: [{ name, address, format, pixels: [[x, y,
[r, g, b, a]], ...], needs (a WebGPU feature, or null) }, ...]. The program flips to the first
target, waits for a RELEASE_MEM label and exits with 77.

Usage: python3 make_state_test.py <out dir>
"""

import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_link_test import DATA  # noqa: E402
from make_draw_test import BASE, END, HALF, NEG_HALF, ONE, PIXEL_TEXTURE, V, ZERO, exp0, exp1, f32, pm4, vintrp, vop1, vop2  # noqa: E402
from make_ngg_test import ADD_F, AND, CVT, I, INT2, LABEL, LSHR, MOV, MUL_F, lo_hi  # noqa: E402
from make_prim_test import write_program  # noqa: E402

SUB_F, NEG_ONE, TWO = 4, 0xf3, 0xf4  # v_sub_f32; -1.0 and 2.0
VS, PS_COLOR, PS_DEPTH, PS_DUAL, PS_TEXTURE, PS_PARAM = [DATA + 0x100 * i for i in range(1, 7)]
INDICES, DCB = DATA + 0x700, DATA + 0xC00
MEMORY = DATA + 0x100000  # for the GPU
SIZE = 32  # of most targets

VERTEX = [
    vop2(AND, 13, I(1), 5), vop1(CVT, 13, V(13)),                                    # u
    vop2(LSHR, 14, I(1), 5), vop2(AND, 14, I(1), 14), vop1(CVT, 14, V(14)),          # v
    vop2(LSHR, 15, INT2, 5), vop1(CVT, 15, V(15)), vop2(MUL_F, 15, 12, 15),          # i / 4 * s12
    vop2(MUL_F, 1, TWO, 13), vop2(ADD_F, 1, NEG_ONE, 1), vop2(MUL_F, 1, 11, 1), vop2(ADD_F, 1, 8, 1), vop2(ADD_F, 1, V(15), 1),
    vop2(MUL_F, 2, TWO, 14), vop2(ADD_F, 2, NEG_ONE, 2), vop2(MUL_F, 2, 11, 2), vop2(ADD_F, 2, 9, 2),
    vop1(MOV, 3, 10), vop1(MOV, 4, ONE), vop1(MOV, 5, ZERO),
    vop2(ADD_F, 6, NEG_HALF, 13), vop2(SUB_F, 7, HALF, 14),
    exp0(32, 0xf, False), exp1(6, 7, 5, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]
COLOR = [vop1(MOV, i, i) for i in range(4)]
PIXELS = {
    PS_COLOR: COLOR + [exp0(0, 0xf), exp1(0, 1, 2, 3), END],
    PS_DEPTH: COLOR + [vop1(MOV, 4, 4), exp0(8, 1, False), exp1(4, 4, 4, 4), exp0(0, 0xf), exp1(0, 1, 2, 3), END],
    PS_DUAL: COLOR + [vop1(MOV, 4 + i, 4 + i) for i in range(4)] + [exp0(0, 0xf, False), exp1(0, 1, 2, 3), exp0(1, 0xf), exp1(4, 5, 6, 7), END],
    PS_TEXTURE: PIXEL_TEXTURE,
    PS_PARAM: [vintrp(0, 0, 0, 0, 0), vintrp(1, 0, 0, 0, 1), vintrp(0, 1, 0, 1, 0), vintrp(1, 1, 0, 1, 1), vop2(ADD_F, 0, HALF, 0), vop2(ADD_F, 1, HALF, 1),
               vop1(MOV, 2, ZERO), vop1(MOV, 3, ONE), exp0(0, 0xf), exp1(0, 1, 2, 3), END],
}
# Strips of 16-bit indices: two squares, with 0xffff and with 9 between them.
STRIPS = [[0, 1, 2, 3, 0xffff, 4, 5, 6, 7], [0, 1, 2, 3, 9, 4, 5, 6, 7]]

RED, GREEN, BLUE, WHITE, ORANGE = (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 1), (1, 0.5, 0, 1)
NONE = [0, 0, 0, 0]
# The squares in the middle of each quarter of the target, and the middle of each in pixels.
TL, TR, BL, BR = [(x, y, 0.25) for y in (0.5, -0.5) for x in (-0.5, 0.5)]
AT_TL, AT_TR, AT_BL, AT_BR = (8, 8), (24, 8), (8, 24), (24, 24)
EVERYWHERE = (0, 0, 1)

# Context registers (pm4.h).
DB_RENDER_CONTROL, DB_DEPTH_VIEW, DB_RENDER_OVERRIDE, DB_HTILE_DATA_BASE, DB_DEPTH_SIZE_XY = 0x0, 0x2, 0x3, 0x5, 0x7
DB_STENCIL_CLEAR, DB_DEPTH_CLEAR, DB_Z_INFO, DB_STENCIL_INFO, DB_Z_READ_BASE, DB_HTILE_DATA_BASE_HI = 0xA, 0xB, 0x10, 0x11, 0x12, 0x1E
CB_TARGET_MASK, CB_SHADER_MASK, VGT_RESET_INDX, CB_BLEND_RED, PA_CL_VPORT_XSCALE = 0x8E, 0x8F, 0x103, 0x105, 0x10F
SPI_PS_INPUT_CNTL_0, SPI_PS_INPUT_ENA, SPI_PS_IN_CONTROL, SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT = 0x191, 0x1B3, 0x1B6, 0x1C4, 0x1C5
CB_BLEND0_CONTROL, DB_DEPTH_CONTROL, CB_COLOR_CONTROL, DB_SHADER_CONTROL, PA_CL_CLIP_CNTL, PA_SU_SC_MODE_CNTL = 0x1E0, 0x200, 0x202, 0x203, 0x204, 0x205
DB_STENCILREFMASK, POLY_OFFSET_FMT, CB_COLOR0_BASE, CB_COLOR0_BASE_EXT, CB_COLOR0_ATTRIB2, CB_COLOR0_ATTRIB3 = 0x10C, 0x2DE, 0x318, 0x390, 0x3B0, 0x3B8
# CB_COLORn_INFO: layout, type and channel order.
RGBA8, BGRA8, R32F = 0xA << 2, 0xA << 2 | 1 << 11, 4 << 2 | 7 << 8
CULL_FRONT, CULL_BACK, CW_FRONT, BIAS_FRONT, PROVOKING_LAST = 1, 2, 4, 1 << 11, 1 << 19
# DB_DEPTH_CONTROL, and its comparisons.
Z_TEST, Z_WRITE = 2, 4
LESS, EQUAL, LEQUAL, ALWAYS = [i << 4 for i in (1, 2, 3, 7)]
CONST, SRC1 = 13, 15  # blend factors
TRI_LIST, TRI_STRIP, RECT_LIST = 4, 6, 17


def target(address, size=SIZE, info=RGBA8, slot=0, levels=1, level=0, layer=0):
    """A colour target's registers: { register: values }."""
    base = CB_COLOR0_BASE + 15 * slot
    return {base: [(address >> 8) & 0xffffffff], base + 3: [layer | layer << 13 | level << 26, info], CB_COLOR0_BASE_EXT + slot: [address >> 40],
            CB_COLOR0_ATTRIB2 + slot: [(levels - 1) << 28 | (size - 1) << 14 | (size - 1)], CB_COLOR0_ATTRIB3 + slot: [27 << 14 | 1 << 24]}


def depth(address, test=0, size=SIZE, slice_=0, last=0, clear=1.0, htile=0, write_to=None, stencil=0):
    """A 32-bit float depth buffer's registers, maybe with a stencil plane."""
    lo = lambda a: (a >> 8) & 0xffffffff  # noqa: E731
    to = write_to or address
    return {DB_Z_INFO: [3 | (1 << 29 if htile else 0), 1 if stencil else 0, lo(address), lo(stencil), lo(to), lo(stencil)],
            0x1A: [address >> 40, stencil >> 40, to >> 40, stencil >> 40],
            DB_HTILE_DATA_BASE: [lo(htile)], DB_HTILE_DATA_BASE_HI: [htile >> 40], DB_DEPTH_SIZE_XY: [(size - 1) << 16 | (size - 1)],
            DB_DEPTH_VIEW: [slice_ | last << 13], DB_DEPTH_CLEAR: [f32(clear)], DB_DEPTH_CONTROL: [test]}


def viewport(size=SIZE, x=1, y=-1, left=0, top=0):
    """PA_CL_VPORT_* for a size x size rectangle, mirrored as the signs of x and y say, with depths 0 to 1."""
    h = size / 2
    return {PA_CL_VPORT_XSCALE: [f32(v) for v in (x * h, left + h, y * h, top + h, 1, 0)]}


def tsharp(address, size=SIZE, fmt=56, select=(4, 5, 6, 7), levels=1, level=0, layer=0, layers=1, dcc=0):
    """A T# (format 56: 8_8_8_8 UNorm, 22: 32 float), of a texture compressed with the DCC there if
    any, and a clamping point S#."""
    kind = 13 if layers > 1 else 9  # 2D array or 2D
    return [(address >> 8) & 0xffffffff, (address >> 40) | fmt << 20 | ((size - 1) & 3) << 30, (size - 1) >> 2 | (size - 1) << 14,
            sum(s << 3 * i for i, s in enumerate(select)) | level << 12 | level << 16 | 27 << 20 | kind << 28,
            layers - 1 | layer << 16, (levels - 1) << 4, (3 << 21 | (dcc >> 8 & 0xff) << 24) if dcc else 0, dcc >> 16, 2 | 2 << 3, 0, 0, 0]


DEFAULTS = {
    DB_RENDER_CONTROL: [0], DB_RENDER_OVERRIDE: [0], DB_STENCIL_CLEAR: [0], CB_TARGET_MASK: [0xF, 0xF], VGT_RESET_INDX: [0xffff], CB_BLEND_RED: [0] * 4,
    DB_STENCILREFMASK: [0, 0],
    SPI_PS_INPUT_CNTL_0: [0], SPI_PS_INPUT_ENA: [2, 2], SPI_PS_IN_CONTROL: [1], SPI_SHADER_Z_FORMAT: [0, 9], CB_BLEND0_CONTROL: [0],
    CB_COLOR_CONTROL: [0xCC0010, 0, 1 << 19, 0],  # normal; DB_SHADER_CONTROL; PA_CL_CLIP_CNTL: depths 0 to w; PA_SU_SC_MODE_CNTL
    POLY_OFFSET_FMT: [0x1E9, 0, 0, 0, 0, 0],
}


class Commands:
    """A command buffer of draws, and what they should leave in their targets."""

    def __init__(self):
        self.dcb = []
        self.memory = 0
        self.expected = []
        # The vertex shader's side (SPI_SHADER_PGM_LO_ES 0xC8, SPI_SHADER_PGM_RSRC2_GS 0x8B: 5 user SGPRs, no
        # LDS), as make_prim_test.py sets it up.
        vs = BASE + VS
        self.dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, vs >> 40]) + pm4(0x76, [0x8A, 0, 5 << 1])
        self.dcb += pm4(0x69, [0x1FF, 6]) + pm4(0x69, [0x29B, 2]) + pm4(0x69, [0x2D3, 1]) + pm4(0x69, [0x2D5, 1 << 13]) + pm4(0x79, [0x25B, 2 | 6 << 9])

    def draw(self, square, color, *states, ps=PS_COLOR, prim=TRI_STRIP, count=4, z=0.0, dx=0.0, user=None, indices=None, reset=0):
        """Draws `square` with the registers of `states` over the defaults."""
        regs = {}
        for state in [DEFAULTS, target(0), target(0, slot=1), depth(0) | {DB_Z_INFO: [0] * 6}, viewport(), *states]:
            for first, values in state.items():
                regs.update({first + i: v for i, v in enumerate(values)})
        for register, value in sorted(regs.items()):
            self.dcb += pm4(0x69, [register, value])
        ps += BASE
        cx, cy, half = square
        self.dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, ps >> 40]) + pm4(0x76, [0xC] + (user or [f32(c) for c in color]))
        self.dcb += pm4(0x76, [0x8C] + [f32(v) for v in (cx, cy, z, half, dx)]) + pm4(0x79, [0x242, prim]) + pm4(0x79, [0x24B, reset])
        if indices is None:
            self.dcb += pm4(0x2D, [count, 2])                                                       # DRAW_INDEX_AUTO
        else:
            self.dcb += pm4(0x2A, [0]) + pm4(0x27, [count, *lo_hi(BASE + INDICES + 32 * indices), count, 0])  # INDEX_TYPE, DRAW_INDEX_2

    def fill(self, address, size, value):
        self.dcb += pm4(0x50, [2 << 29, value, 0, *lo_hi(address), size])                           # DMA_DATA: a constant

    def new(self, size=0x10000):
        """The address of new memory for the GPU, all zeros."""
        self.memory += size
        return BASE + MEMORY + self.memory - size

    def expect(self, name, address, *pixels, fmt="rgba8unorm", needs=None):
        self.expected.append({"name": name, "address": address, "format": fmt, "pixels": [[x, y, list(value)] for (x, y), value in pixels], "needs": needs})

    def write(self, out, shaders=()):
        """Writes the program, which ends once a fence says that the GPU is done, and expected.json.
        shaders: more of them than this file's, as (offset, code)."""
        os.makedirs(out, exist_ok=True)
        dcb = self.dcb + pm4(0x49, [0x14, 2 << 29, *lo_hi(BASE + LABEL), 1, 0, 0])                    # RELEASE_MEM label = 1
        shaders = [(VS, VERTEX), *PIXELS.items(), *shaders]
        for _, code in shaders:
            assert 4 * len(code) <= 0x100, len(code)
        write_program(out, dcb, DCB, self.expected[0]["address"], SIZE,
                      [*[(at, struct.pack(f"<{len(code)}I", *code)) for at, code in shaders],
                       *[(INDICES + 32 * i, struct.pack(f"<{len(strip)}H", *strip)) for i, strip in enumerate(STRIPS)]], bss=MEMORY + self.memory - DATA)
        with open(os.path.join(out, "expected.json"), "w", encoding="utf-8") as f:
            json.dump(self.expected, f)


def rgba(color):
    return [int(c * 255 + 0.5) for c in color]


def frame():
    c = Commands()
    mode = lambda bits: {PA_SU_SC_MODE_CNTL: [bits]}  # noqa: E731
    control = lambda bits: {DB_RENDER_CONTROL: [bits]}  # noqa: E731
    color_mode = lambda m: {CB_COLOR_CONTROL: [0xCC0000 | m << 4]}  # noqa: E731
    no_color = {CB_TARGET_MASK: [0]}
    red, green, blue, white = [rgba(x) for x in (RED, GREEN, BLUE, WHITE)]

    # Culling: a strip's triangles are counterclockwise, which is the front unless FACE is set.
    t = c.new()
    for square, color, bits in [(TL, RED, CULL_BACK), (TR, RED, CULL_BACK | CW_FRONT), (BL, RED, CULL_FRONT), (BR, GREEN, CULL_FRONT | CW_FRONT),
                                (EVERYWHERE, BLUE, CULL_FRONT | CULL_BACK)]:
        c.draw(square, color, target(t), mode(bits))
    c.expect("culling", t, (AT_TL, red), (AT_TR, NONE), (AT_BL, NONE), (AT_BR, green), ((16, 16), NONE))

    # Upside down, which turns the triangles' winding around, mirrored both ways, and a viewport half
    # outside the target, which clips what is larger than it.
    t = c.new()
    for square, color, bits in [(TL, BLUE, 0), (TR, RED, CULL_BACK), (BR, GREEN, CULL_BACK | CW_FRONT)]:
        c.draw(square, color, target(t), viewport(y=1), mode(bits))
    c.expect("upside down", t, (AT_TL, NONE), (AT_BL, blue), (AT_BR, NONE), (AT_TR, green))
    t = c.new()
    c.draw(TL, RED, target(t), viewport(x=-1, y=1))
    c.expect("mirrored", t, (AT_TL, NONE), (AT_TR, NONE), (AT_BL, NONE), (AT_BR, red))
    t = c.new()
    c.draw((0, 0, 2), GREEN, target(t), viewport(left=-16))
    c.draw(TR, RED, target(t), viewport(left=-16))
    c.expect("viewport past the edge", t, (AT_TL, red), ((15, 16), green), ((0, 31), green), ((16, 16), NONE), (AT_TR, NONE))

    # A depth buffer that a draw clears, then draws that only write depth, or test it.
    t, z = c.new(), c.new()
    c.draw(EVERYWHERE, RED, target(t), depth(z), control(1), no_color)
    c.draw(TL, RED, target(t), depth(z, Z_TEST | Z_WRITE | ALWAYS), no_color, z=0.25)
    c.draw(EVERYWHERE, RED, target(t), depth(z, Z_TEST | LESS), z=0.5)
    c.draw(TL, GREEN, target(t), depth(z, Z_TEST | EQUAL), z=0.25)
    c.expect("depth", t, (AT_TL, green), (AT_TR, red), ((0, 0), red))
    # A target smaller than the depth buffer.
    t = c.new()
    c.draw(EVERYWHERE, RED, target(t, size=16), depth(z, Z_TEST | LESS), z=0.5)
    c.expect("a target smaller than the depth buffer", t, ((8, 8), NONE), ((2, 2), red), ((15, 15), red))
    # Another slice of it, with a clear of its own.
    t = c.new()
    c.draw(EVERYWHERE, RED, depth(z, slice_=1, last=1, clear=0.0), control(1), no_color)
    c.draw(EVERYWHERE, RED, target(t), depth(z, Z_TEST | LESS, slice_=1, last=1), z=0.5)
    c.draw(TL, BLUE, target(t), depth(z, Z_TEST | EQUAL), z=0.25)
    c.expect("a slice", t, (AT_TL, blue), (AT_TR, NONE))
    # Read as a texture by a draw that tests it, and by one that also writes it.
    for name, writes in (("read while bound", 0), ("read while written", Z_WRITE)):
        t = c.new()
        c.draw(EVERYWHERE, WHITE, target(t), depth(z, Z_TEST | LEQUAL | writes), z=0.25, ps=PS_TEXTURE, user=tsharp(z, fmt=22, select=(4, 0, 0, 1), layers=2))
        c.expect(f"a depth buffer {name}", t, (AT_TL, rgba((0.25, 0, 0, 1))), (AT_TR, red))
    # It is 0.25 everywhere now. Copied to another depth buffer, then to a colour target.
    t, copy = c.new(), c.new()
    c.draw(EVERYWHERE, RED, depth(z, write_to=copy), color_mode(0), {DB_RENDER_OVERRIDE: [0x28000000]}, no_color)
    c.draw(TL, GREEN, target(t), depth(copy, Z_TEST | EQUAL), z=0.25)
    c.draw(TR, RED, target(t), depth(copy, Z_TEST | LESS), z=0.5)
    c.expect("a copied depth buffer", t, (AT_TL, green), (AT_TR, NONE))
    t = c.new()
    c.draw(EVERYWHERE, RED, target(t, info=R32F), depth(copy), control(4), prim=RECT_LIST, count=3)
    c.expect("depth copied to colour", t, ((8, 8), [0.25]), ((31, 31), [0.25]), fmt="r32float")

    # Depth bias (not of a face that is culled), and depths that the pixel shader writes, also with no
    # depth buffer to go to.
    t, z = c.new(), c.new()
    c.draw(EVERYWHERE, RED, depth(z), control(1), no_color)
    c.draw(EVERYWHERE, RED, target(t), depth(z, Z_TEST | Z_WRITE | LESS), z=0.5)
    bias = {POLY_OFFSET_FMT: [0x1E9, 0, 0, f32(-1000), 0, 0]}
    c.draw(TL, GREEN, target(t), depth(z, Z_TEST | LESS), mode(BIAS_FRONT), bias, z=0.5)
    c.draw(TR, GREEN, target(t), depth(z, Z_TEST | LESS), mode(BIAS_FRONT | CULL_FRONT | CW_FRONT), bias, z=0.5)
    exports_depth = {DB_SHADER_CONTROL: [1], SPI_SHADER_Z_FORMAT: [1, 9]}
    c.draw(BL, None, target(t), depth(z, Z_TEST | LESS), exports_depth, z=0.75, ps=PS_DEPTH, user=[f32(v) for v in (*BLUE, 0.125)])
    c.draw(BR, None, target(t), depth(z, Z_TEST | LESS), exports_depth, z=0.25, ps=PS_DEPTH, user=[f32(v) for v in (*BLUE, 0.75)])
    c.expect("depth bias and shader depth", t, (AT_TL, green), (AT_TR, red), (AT_BL, blue), (AT_BR, red))
    t = c.new()
    c.draw(TL, None, target(t), exports_depth, ps=PS_DEPTH, user=[f32(v) for v in (*BLUE, 0.125)])
    c.draw(EVERYWHERE, RED, {DB_SHADER_CONTROL: [1 << 6]}, no_color)  # may discard pixels: runs for nothing
    c.expect("shader depth without a depth buffer", t, (AT_TL, blue), (AT_TR, NONE))

    # A depth buffer cleared through its HTILE: by its first draw, then by a fill.
    t, z, htile = c.new(), c.new(), c.new()
    state = lambda test: depth(z, test, htile=htile)  # noqa: E731
    c.draw(EVERYWHERE, RED, target(t), state(Z_TEST | Z_WRITE | LESS), z=0.25)
    c.draw(EVERYWHERE, GREEN, target(t), state(Z_TEST | LESS), z=0.5)
    c.fill(htile, 0x1000, 0xFFFFFFF0)
    c.draw(TL, BLUE, target(t), state(Z_TEST | Z_WRITE | LESS), z=0.5)
    c.draw(TL, GREEN, target(t), state(Z_TEST | LESS), z=0.6)
    c.expect("HTILE clear", t, (AT_TL, blue), (AT_TR, red))
    # Cleared again, and read before anything is drawn.
    t = c.new()
    c.fill(htile, 0x1000, 0xFFFFFFF0)
    c.draw(EVERYWHERE, None, target(t), ps=PS_TEXTURE, user=tsharp(z, fmt=22, select=(4, 0, 0, 1)))
    c.expect("HTILE clear read as a texture", t, (AT_TL, red), (AT_TR, red))

    # Channels in another order, read back through a T# that puts them right, and a write mask.
    t, copy = c.new(), c.new()
    c.draw(EVERYWHERE, ORANGE, target(t, info=BGRA8))
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, select=(6, 5, 4, 7)))
    c.expect("BGRA", t, ((3, 3), [0, 128, 255, 255]), fmt="bgra8unorm")
    c.expect("BGRA read as a texture", copy, ((3, 3), rgba(ORANGE)))
    t = c.new()
    c.draw(EVERYWHERE, WHITE, target(t), {CB_TARGET_MASK: [0xA]})
    c.expect("write mask", t, ((3, 3), [0, 255, 0, 255]))
    t = c.new()
    c.draw(EVERYWHERE, WHITE, target(t, info=BGRA8), {CB_TARGET_MASK: [0x9]})
    c.expect("write mask of BGRA", t, ((3, 3), [0, 0, 255, 255]), fmt="bgra8unorm")

    # CB_COLOR_CONTROL modes that carry out metadata or write no colour, and a resolve.
    t, copy = c.new(), c.new()
    c.draw(EVERYWHERE, RED, target(t))
    for m in (0, 2, 5, 6):
        c.draw(EVERYWHERE, BLUE, target(t), color_mode(m))
    c.draw(EVERYWHERE, BLUE, target(t), target(copy, slot=1), color_mode(3))
    c.expect("colour control modes", t, (AT_TL, red))
    c.expect("resolved", copy, (AT_TL, red), (AT_BR, red))

    # A level of a texture, and a layer of another.
    t, copy = c.new(), c.new()
    c.draw(EVERYWHERE, RED, target(t, levels=3))
    c.draw(EVERYWHERE, GREEN, target(t, levels=3, level=1), viewport(size=16))
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, levels=3, level=1))
    c.expect("level 0", t, (AT_TL, red), (AT_BR, red))
    c.expect("level 1", copy, (AT_TL, green), (AT_BR, green))
    t, copy = c.new(), c.new()
    c.draw(EVERYWHERE, RED, target(t))
    c.draw(EVERYWHERE, BLUE, target(t, layer=2))
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, layer=2, layers=3))
    c.expect("layer 0", t, (AT_TL, red))
    c.expect("layer 2", copy, (AT_TL, blue))

    # Strips that start anew at the all ones index, or at another one, and not at all.
    t = c.new()
    c.draw(TL, RED, target(t), prim=TRI_STRIP, count=9, dx=1.0, indices=0, reset=1)
    c.draw(BL, GREEN, target(t), {VGT_RESET_INDX: [9]}, prim=TRI_STRIP, count=9, dx=1.0, indices=1, reset=1)
    c.expect("restarted strips", t, (AT_TL, red), (AT_TR, red), ((16, 8), NONE), (AT_BL, green), (AT_BR, green), ((16, 24), NONE))

    # A flat input from a triangle's first vertex, and from its last.
    t = c.new()
    flat = {SPI_PS_INPUT_CNTL_0: [1 << 10]}
    c.draw(TL, None, target(t), flat, ps=PS_PARAM, user=[0], prim=TRI_LIST, count=3)
    c.draw(TR, None, target(t), flat, mode(PROVOKING_LAST), ps=PS_PARAM, user=[0], prim=TRI_LIST, count=3)
    c.expect("provoking vertex", t, ((6, 10), [0, 255, 0, 255]), ((22, 10), [0, 0, 0, 255]))

    # Blending with a constant, and with the shader's second colour.
    t, t2 = c.new(), c.new()
    blend = lambda src, dst: {CB_BLEND0_CONTROL: [1 << 30 | src | dst << 8]}  # noqa: E731
    c.draw(EVERYWHERE, RED, target(t))
    c.draw(TL, WHITE, target(t), blend(CONST, 0), {CB_BLEND_RED: [f32(v) for v in (0, 0.5, 1, 1)]})
    c.expect("blend constant", t, (AT_TL, [0, 128, 255, 255]), (AT_TR, red))
    c.draw(EVERYWHERE, RED, target(t2))
    c.draw(TL, None, target(t2), blend(SRC1, 1), {CB_SHADER_MASK: [0xFF], SPI_SHADER_COL_FORMAT: [0x99]}, ps=PS_DUAL, user=[f32(v) for v in (*WHITE, *GREEN)])
    c.expect("blending with two colours", t2, (AT_TL, [255, 255, 0, 255]), (AT_TR, red), needs="dual-source-blending")
    return c


if __name__ == "__main__":
    frame().write(sys.argv[1])
