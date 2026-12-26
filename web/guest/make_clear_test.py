#!/usr/bin/env python3
"""Writes a fake game that clears colour, depth and stencil buffers without drawing, as PS5 games do.

They fill a surface's compression metadata (DCC, CMASK or HTILE) with a code that stands for a
colour or for DB_DEPTH_CLEAR, or its own memory with one value. The command processor does that
(DMA_DATA), or a compute shader. A surface is cleared once somebody looks at it: a draw to it, a
shader that samples it, or a draw with CB_COLOR_CONTROL's mode for that. The draws, and what is
checked, are make_state_test.py's.

Usage: python3 make_clear_test.py <out dir>
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_link_test import DATA  # noqa: E402
from make_compute_test import mubuf  # noqa: E402
from make_draw_test import BASE, END, V, f32, mimg, pm4, vop1, vop2  # noqa: E402
from make_ngg_test import I, MOV, lo_hi  # noqa: E402
from make_state_test import (  # noqa: E402
    AT_BL, AT_BR, AT_TL, AT_TR, BL, BLUE, BR, CB_COLOR0_BASE, CB_COLOR_CONTROL, DB_DEPTH_CONTROL, DB_RENDER_CONTROL, DB_STENCILREFMASK, EQUAL, EVERYWHERE,
    GREEN, LESS, PS_TEXTURE, RED, RGBA8, SIZE, TL, TR, Z_TEST, Z_WRITE, Commands, depth, rgba, target, tsharp, viewport)

CS_FILL, CS_STORE, CS_STENCIL = [DATA + 0x100 * i for i in (8, 9, 10)]
ADD_U, SHL, SHL_S = 0x25, 0x1a, 0x1e  # v_add_nc_u32, v_lshlrev_b32, s_lshl_b32


def sop2(op, dst, s0, s1):
    return 2 << 30 | op << 23 | dst << 16 | s1 << 8 | s0


# Stores s4 to every word of the buffer s[0:3], in groups of 64 threads. The first is what KytyPS5
# recognizes as a fill and does without a shader (AnalyzeUniformFill), the second isn't.
FILL = [sop2(SHL_S, 5, 5, I(6)), vop2(ADD_U, 0, 5, 0), vop1(MOV, 1, 4)]
FILLS = {
    CS_FILL: FILL + [*mubuf(4, 1, 0, 0, offen=False)] + [END],                                      # buffer_store_format_x, idxen
    CS_STORE: FILL + [vop2(SHL, 0, I(2), 0), *mubuf(0x1c, 1, 0, 0), END],                           # buffer_store_dword, offen
}
FILLS[CS_FILL][3] |= 1 << 13  # idxen
# Stores s8 to every texel of the 2D array image s[0:7], in groups of 8x8 threads.
STENCIL = [sop2(SHL_S, 9, 9, I(3)), vop2(ADD_U, 0, 9, 0), sop2(SHL_S, 10, 10, I(3)), vop2(ADD_U, 1, 10, 1), vop1(MOV, 2, 11), vop1(MOV, 3, 8),
           *mimg(8, 1, 3, 0, 0, 0), END]
STENCIL[6] = STENCIL[6] & ~(7 << 3) | 5 << 3  # the image dimension: 2D array

DCC, CMASK = 1 << 28, 1 << 13  # CB_COLOR0_INFO: which metadata the target has
SRGB, BGRA = 6 << 8, 1 << 11
KIB4 = 0x1000  # a level's or slice's metadata, for targets of up to 512x512 pixels
WHITE_CODE, BLACK_CODE, WHITE_CLEAR_CODE, WORD_CODE = 0xC0C0C0C0, 0x40404040, 0x80808080, 0x20202020


def cleared(address, metadata, kind=DCC, info=RGBA8, word=0, **view):
    """A colour target's registers (target()) with DCC or CMASK there. word: the texel that a code
    stands for (CB_COLOR0_CLEAR_WORD0)."""
    regs = target(address, info=info | kind, **view)
    regs.update({CB_COLOR0_BASE + 7: [(metadata >> 8) & 0xffffffff], 0x398: [metadata >> 40], CB_COLOR0_BASE + 11: [word, 0],
                 CB_COLOR0_BASE + 13: [(metadata >> 8) & 0xffffffff], 0x3A8: [metadata >> 40]})
    return regs


class Clears(Commands):
    def dispatch(self, shader, user, groups, threads):
        """A compute shader that gets the workgroup's id after its user data."""
        cs, flat = BASE + shader, threads[1] == 1
        self.dcb += pm4(0x76, [0x207, *threads]) + pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, cs >> 40])
        self.dcb += pm4(0x76, [0x213, len(user) << 1 | (1 if flat else 7) << 7 | (0 if flat else 1) << 11]) + pm4(0x76, [0x240, *user])
        self.dcb += pm4(0x15, [*groups, 0x41])                                                      # DISPATCH_DIRECT

    def shader_fill(self, address, size, value, shader=CS_FILL):
        lo, hi = lo_hi(address)
        # A V#: 32-bit words, or bytes for the shader that computes offsets.
        vsharp = [lo, hi | 4 << 16, size // 4, 20 << 12 | 0xfac] if shader == CS_FILL else [lo, hi, size, 0x27fac]
        self.dispatch(shader, [*vsharp, value], [size // 256, 1, 1], [64, 1, 1])


def frame():
    c = Clears()
    red, green, blue = [rgba(x) for x in (RED, GREEN, BLUE)]
    white, black, clear_white, orange = [255] * 4, [0, 0, 0, 255], [255, 255, 255, 0], [255, 128, 0, 255]
    resolve_clear = {CB_COLOR_CONTROL: [0xCC0000 | 2 << 4]}  # EliminateFastClear

    # What the metadata says once it is filled: the first draw starts with that, and only that one.
    t, m = c.new(), c.new()
    c.draw(EVERYWHERE, RED, cleared(t, m))
    c.fill(m, KIB4, WHITE_CODE)
    c.draw(TL, GREEN, cleared(t, m))
    c.draw(TR, BLUE, cleared(t, m))
    c.expect("DCC clear to white", t, (AT_TL, green), (AT_TR, blue), (AT_BL, white), ((0, 0), white))
    # The colour in the clear words, twice: the second clear covers what was drawn after the first.
    t, m = c.new(), c.new()
    c.fill(m, KIB4, WORD_CODE)
    c.draw(TL, GREEN, cleared(t, m, word=0xFFFF0000))
    c.fill(m, KIB4, WORD_CODE)
    c.draw(BR, BLUE, cleared(t, m, word=0xFF0080FF))
    c.expect("DCC clear to a colour", t, (AT_TL, orange), (AT_BR, blue))
    # Metadata that isn't all one code clears nothing.
    t, m = c.new(), c.new()
    c.draw(EVERYWHERE, RED, cleared(t, m))
    c.fill(m, KIB4, WHITE_CODE)
    c.fill(m + 0x800, 0x100, 0xffffffff)
    c.draw(TL, GREEN, cleared(t, m))
    c.expect("DCC of a target that is partly drawn", t, (AT_TL, green), (AT_BR, red))
    # A draw that only carries out the clear, then a shader that reads the target, then one that reads
    # one that nobody has cleared yet.
    t, m, copy = c.new(), c.new(), c.new()
    c.fill(m, KIB4, BLACK_CODE)
    c.draw(EVERYWHERE, RED, cleared(t, m), resolve_clear)
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t))
    c.expect("DCC clear without a draw", copy, (AT_TL, black), (AT_BR, black))
    copy = c.new()
    c.fill(m, KIB4, WHITE_CLEAR_CODE)
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, dcc=m))
    c.expect("DCC clear that a texture read finds", copy, (AT_TL, clear_white), (AT_BR, clear_white))
    # CMASK, with the channels in another order, and an sRGB target (whose texels are encoded values).
    t, m = c.new(), c.new()
    c.draw(EVERYWHERE, RED, cleared(t, m, CMASK, info=RGBA8 | BGRA))
    c.fill(m, KIB4, 0)
    c.draw(TL, GREEN, cleared(t, m, CMASK, info=RGBA8 | BGRA, word=0xFF804020))
    c.expect("CMASK clear of BGRA", t, (AT_TL, green), (AT_BR, [0x20, 0x40, 0x80, 0xFF]), fmt="bgra8unorm")
    t, m, copy, encoded = c.new(), c.new(), c.new(), [0x40, 0x80, 0xC0, 0x80]
    srgb = cleared(t, m, info=RGBA8 | SRGB, word=0x80C08040)
    c.fill(m, KIB4, WORD_CODE)
    c.draw(TL, GREEN, srgb)
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t))
    c.fill(m, KIB4, WORD_CODE)
    c.draw(EVERYWHERE, RED, srgb, resolve_clear)
    c.expect("drawn to a cleared sRGB target", copy, (AT_TL, green), (AT_BR, encoded))
    c.expect("a cleared sRGB target", t, (AT_TL, encoded), (AT_BR, encoded))

    # One level (the metadata of the smallest comes first) and one layer.
    size = 512
    t, m, copy = c.new(0x200000), c.new(), c.new()
    level = lambda i: (cleared(t, m, size=size, levels=3, level=i), viewport(size=size >> i))  # noqa: E731
    for i in range(3):
        c.draw(EVERYWHERE, RED, *level(i))
    c.fill(m + KIB4, KIB4, WHITE_CODE)
    c.draw(TL, GREEN, *level(1))
    c.draw(TR, BLUE, *level(0))
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, size=size, levels=3, level=1))
    c.expect("a level that isn't cleared", t, ((64, 64), red), ((384, 128), blue), ((384, 384), red))
    c.expect("a cleared level", copy, (AT_TL, green), (AT_TR, white), (AT_BR, white))
    t, m, copy, copy0 = c.new(0x30000), c.new(), c.new(), c.new()
    layer = lambda i: cleared(t, m, layer=i)  # noqa: E731
    c.draw(EVERYWHERE, RED, layer(0))
    c.draw(EVERYWHERE, RED, layer(2))
    c.fill(m + 2 * KIB4, KIB4, BLACK_CODE)
    c.draw(TL, GREEN, layer(0))
    c.draw(TL, GREEN, layer(2))
    c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t, layer=2, layers=3))
    c.expect("a layer that isn't cleared", t, (AT_TL, green), (AT_BR, red))
    c.expect("a cleared layer", copy, (AT_TL, green), (AT_BR, black))

    # The metadata filled by shaders: one that is no more than a fill, and one that has to run.
    for shader, name in ((CS_FILL, "a fill shader"), (CS_STORE, "another shader")):
        t, m = c.new(), c.new()
        c.draw(EVERYWHERE, RED, cleared(t, m))
        c.shader_fill(m, KIB4, WHITE_CODE, shader)
        c.draw(TL, GREEN, cleared(t, m))
        c.draw(TR, BLUE, cleared(t, m))
        c.expect(f"DCC clear by {name}", t, (AT_TL, green), (AT_TR, blue), (AT_BR, white))
        t, z, htile = c.new(), c.new(), c.new()
        state = lambda test, z=z, htile=htile: depth(z, test, htile=htile)  # noqa: E731
        c.draw(EVERYWHERE, RED, target(t), state(Z_TEST | Z_WRITE | LESS), z=0.25)
        c.shader_fill(htile, KIB4, 0xFFFFFFF0, shader)
        c.draw(TL, BLUE, target(t), state(Z_TEST | Z_WRITE | LESS), z=0.5)
        c.draw(EVERYWHERE, GREEN, target(t), state(Z_TEST | LESS), z=0.75)
        c.expect(f"HTILE clear by {name}", t, (AT_TL, blue), (AT_TR, green))
    # By the command processor while a shader's results are still on their way.
    t, m, other = c.new(), c.new(), c.new()
    c.draw(EVERYWHERE, RED, cleared(t, m))
    c.shader_fill(other, KIB4, 1, CS_STORE)
    c.fill(m, KIB4, WHITE_CODE)
    c.draw(TL, GREEN, cleared(t, m))
    c.draw(TR, BLUE, cleared(t, m))
    c.expect("DCC clear behind a shader", t, (AT_TL, green), (AT_TR, blue), (AT_BR, white))

    # All of a surface's own memory.
    fills = {"the command processor": c.fill, "a fill shader": c.shader_fill}
    for name, fill in fills.items():
        t, copy = c.new(), c.new()
        c.draw(EVERYWHERE, RED, target(t))
        fill(t, 0x10000, 0xFF0080FF)
        c.draw(EVERYWHERE, None, target(copy), ps=PS_TEXTURE, user=tsharp(t))
        c.draw(TL, GREEN, target(t))
        c.expect(f"a target filled by {name}", t, (AT_TL, green), (AT_BR, orange))
        c.expect(f"a target filled by {name}, read", copy, (AT_TL, orange), (AT_BR, orange))
        t, z = c.new(), c.new()
        c.draw(EVERYWHERE, RED, target(t), depth(z, clear=0.0), {DB_RENDER_CONTROL: [1]})
        fill(z, 0x10000, f32(0.5))
        c.draw(TL, GREEN, target(t), depth(z, Z_TEST | LESS), z=0.25)
        c.draw(TR, GREEN, target(t), depth(z, Z_TEST | LESS), z=0.75)
        c.draw(BR, BLUE, target(t), depth(z, Z_TEST | EQUAL), z=0.5)
        c.expect(f"a depth buffer filled by {name}", t, (AT_TL, green), (AT_TR, red), (AT_BR, blue))
    # The stencil plane, as an image and as memory.
    equal = lambda value: {DB_DEPTH_CONTROL: [1 | 2 << 8], DB_STENCILREFMASK: [0xFFFF00 | value]}  # noqa: E731
    t, z, s = c.new(), c.new(), c.new()
    c.draw(EVERYWHERE, RED, target(t), depth(z, stencil=s), {DB_RENDER_CONTROL: [2]})
    image = [(s >> 8) & 0xffffffff, (s >> 40) | 5 << 20 | ((SIZE - 1) & 3) << 30, (SIZE - 1) >> 2 | (SIZE - 1) << 14,
             4 | 5 << 3 | 6 << 6 | 7 << 9 | 24 << 20 | 13 << 28, 0, 0, 0, 0]
    c.dispatch(CS_STENCIL, [*image, 5], [SIZE // 8, SIZE // 8, 1], [8, 8, 1])
    c.draw(TL, GREEN, target(t), depth(z, stencil=s), equal(5))
    c.draw(TR, GREEN, target(t), depth(z, stencil=s), equal(0))
    c.fill(s, 0x10000, 0x07070707)
    c.draw(BL, BLUE, target(t), depth(z, stencil=s), equal(7))
    c.draw(BR, BLUE, target(t), depth(z, stencil=s), equal(5))
    c.expect("a filled stencil plane", t, (AT_TL, green), (AT_TR, red), (AT_BL, blue), (AT_BR, red))
    return c


if __name__ == "__main__":
    frame().write(sys.argv[1], [*FILLS.items(), (CS_STENCIL, STENCIL)])
