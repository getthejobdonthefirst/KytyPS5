#!/usr/bin/env python3
"""Writes a fake game whose command buffer draws a triangle the way a PS5 game sets one up.

The DCB sets the vertex (NGG, SPI_SHADER_PGM_*_ES) and pixel shader addresses and user data with
SET_SH_REG, the pixel inputs, colour target 0 (64x64 linear RGBA8 at RT), a depth buffer and
viewport with SET_CONTEXT_REG, the primitive type with SET_UCONFIG_REG, then a draw that clears
the depth buffer, three that exercise depth testing and blending (red ends at 1.0 only if both
work) and one that copies RT into RT2 by sampling it as a texture, and a RELEASE_MEM label.
After the submit it registers RT2 as a VideoOut buffer and flips to it. The shaders are hand-assembled RDNA2 (the same as web/src/gpu_web.mjs's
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
IMPORTS = [  # (nid, library id)
    ("UglJIZjGssM", 0),  # sceAgcDriverSubmitDcb
    ("Up36PTk687E", 1),  # sceVideoOutOpen
    ("rKBUtgRrtbk", 1),  # sceVideoOutRegisterBuffers2
    ("U46NwOiJpys", 1),  # sceVideoOutSubmitFlip
]
LIBS = ["libSceAgcDriver", "libSceVideoOut"]
GOT = {nid: DATA + 8 * i for i, (nid, _) in enumerate(IMPORTS)}
PACKET, LABEL, BUFS, ATTR, DCB = DATA + 0x40, DATA + 0x50, DATA + 0x60, DATA + 0x80, DATA + 0x100
VS, PS, CB, PS2 = DATA + 0x800, DATA + 0x900, DATA + 0xA00, DATA + 0xB00
RT = DATA + 0x1000
RT2 = RT + 0x20000  # second colour target: draw 4 copies RT into it through a texture
ZB = RT + 0x10000  # depth buffer (only its address is used)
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
def mimg(op, dmask, vdata, vaddr, srsrc, ssamp):
    return [(0x3c << 26) | ((op >> 7) & 1) | (1 << 3) | (dmask << 8) | ((op & 0x7f) << 18),
            (ssamp << 21) | (srsrc << 16) | (vdata << 8) | vaddr]


def vintrp(op, dst, attr, chan, src):
    return (0x32 << 26) | (dst << 18) | (op << 16) | (attr << 10) | (chan << 8) | src


# uv = param0.xy + 0.5, colour = image_sample(T# s[0:7], S# s[8:11]) (gpu_web.mjs pixelTexture).
PIXEL_TEXTURE = [vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 1), vintrp(0, 3, 0, 1, 0), vintrp(1, 3, 0, 1, 1),
                 vop2(3, 2, HALF, 2), vop2(3, 3, HALF, 3), *mimg(0x20, 0xf, 4, 2, 0, 2), 0xbf8c3f70,
                 exp0(0, 0xf), exp1(4, 5, 6, 7), END]
PIXEL = [*smem(8, 4, 0, 0), 0xbf8cc07f,
         vop1(1, 0, 4), vop1(1, 1, ZERO), vop1(1, 2, ZERO), vop1(1, 3, ONE),
         exp0(0, 0xf), exp1(0, 1, 2, 3), END]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    vs, ps, cb, rt, label = BASE + VS, BASE + PS, BASE + CB, BASE + RT, BASE + LABEL
    zb, ps2, rt2 = BASE + ZB, BASE + PS2, BASE + RT2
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
    # Output merger: CB_TARGET_MASK / CB_SHADER_MASK 0x8E/0x8F (RGBA), SPI_SHADER_COL_FORMAT
    # 0x1C5 (MRT0 exported as 32-bit floats), CB_COLOR_CONTROL 0x202 (normal), and a 32-bit
    # float depth buffer: DB_Z_INFO 0x10, DB_Z_READ/WRITE_BASE 0x12/0x14 (HI 0x1A/0x1C),
    # DB_DEPTH_SIZE_XY 0x7, DB_DEPTH_CLEAR 0xB.
    dcb += pm4(0x69, [0x8E, 0, 0xF])                                                    # CB_TARGET_MASK, CB_SHADER_MASK
    dcb += pm4(0x69, [0x1C5, 9])                                                        # SPI_SHADER_COL_FORMAT: 32_ABGR
    dcb += pm4(0x69, [0x202, 1 << 4])
    dcb += pm4(0x69, [0x10, 3])
    dcb += pm4(0x69, [0x12, (zb >> 8) & 0xffffffff])
    dcb += pm4(0x69, [0x14, (zb >> 8) & 0xffffffff])
    dcb += pm4(0x69, [0x1A, (zb >> 40) & 0xff])
    dcb += pm4(0x69, [0x1C, (zb >> 40) & 0xff])
    dcb += pm4(0x69, [0x7, (SIZE - 1) | ((SIZE - 1) << 16)])
    dcb += pm4(0x69, [0xB, f32(1.0)])
    # DB_DEPTH_CONTROL 0x200: Z enable (bit 1), Z write (bit 2), ZFUNC bits 4-6.
    # CB_BLEND0_CONTROL 0x1E0: src bits 0-4, op bits 5-7, dst bits 8-12, enable bit 30.
    LESS, LEQUAL = 1, 3
    # 0: clear depth to 1.0 (DB_RENDER_CONTROL 0x0). No colour is written, so no pixel shader runs.
    dcb += pm4(0x69, [0x0, 1])
    dcb += pm4(0x2D, [3, 2])                                                            # DRAW_INDEX_AUTO
    # 1: draw 0.75 red with depth 0.
    dcb += pm4(0x69, [0x0, 0])
    dcb += pm4(0x69, [0x8E, 0xF])
    dcb += pm4(0x69, [0x200, 2 | 4 | (LESS << 4)])
    dcb += pm4(0x2D, [3, 2])
    # 2: depth LESS fails at equal depth; had it passed, src - dst would make the triangle black.
    dcb += pm4(0x69, [0x200, 2 | (LESS << 4)])
    dcb += pm4(0x69, [0x1E0, (1 << 30) | 1 | (1 << 5) | (1 << 8)])
    dcb += pm4(0x2D, [3, 2])
    # 3: depth LEQUAL passes; ONE + ONE blending makes 0.75 + 0.75, which saturates to 1.0.
    dcb += pm4(0x69, [0x200, 2 | (LEQUAL << 4)])
    dcb += pm4(0x69, [0x1E0, (1 << 30) | 1 | (1 << 8)])
    dcb += pm4(0x2D, [3, 2])
    # 4: copy RT into RT2 with the texture shader (T# = RT, linear 64x64 k8_8_8_8UNorm; S# clamp,
    # point) and no depth or blending. RT2 then shows RT's colours only if a draw can sample
    # what earlier draws rendered.
    tsharp = [(rt >> 8) & 0xffffffff, ((rt >> 40) & 0xff) | (56 << 20) | (((SIZE - 1) & 3) << 30),
              ((SIZE - 1) >> 2) | ((SIZE - 1) << 14), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (9 << 28), 0, 0, 0, 0]
    ssharp = [2 | (2 << 3), 0, 0, 0]
    dcb += pm4(0x76, [0x8, (ps2 >> 8) & 0xffffffff, (ps2 >> 40) & 0xff])
    dcb += pm4(0x76, [0xC] + tsharp + ssharp)
    dcb += pm4(0x69, [0x200, 0])
    dcb += pm4(0x69, [0x1E0, 0])
    dcb += pm4(0x69, [0x318, (rt2 >> 8) & 0xffffffff])
    dcb += pm4(0x69, [0x390, (rt2 >> 40) & 0xff])
    dcb += pm4(0x2D, [3, 2])
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])      # RELEASE_MEM label

    # Submit the command buffer, then show the colour target with VideoOut: open,
    # RegisterBuffers2(handle, 0, 0, bufs, 1, attr, 0, 0), SubmitFlip(handle, 0, 1, 0).
    call = b"\xff\x15"
    a = Asm()
    a.emit(b"\x41\x54")                                                               # push r12
    a.rip(b"\x48\x8d\x3d", PACKET)                                                      # lea rdi, [packet]
    a.rip(call, GOT["UglJIZjGssM"])
    a.emit(b"\x31\xff\x31\xf6\x31\xd2\x31\xc9")                                        # zero edi, esi, edx, ecx
    a.rip(call, GOT["Up36PTk687E"])
    a.emit(b"\x49\x89\xc4")                                                           # mov r12, rax
    a.emit(b"\x44\x89\xe7\x31\xf6\x31\xd2")                                           # mov edi, r12d; xor esi; xor edx
    a.rip(b"\x48\x8d\x0d", BUFS)                                                        # lea rcx, [bufs]
    a.emit(b"\x41\xb8\x01\x00\x00\x00")                                               # mov r8d, 1
    a.rip(b"\x4c\x8d\x0d", ATTR)                                                        # lea r9, [attr]
    a.emit(b"\x6a\x00\x6a\x00")                                                       # push 0; push 0
    a.rip(call, GOT["rKBUtgRrtbk"])
    a.emit(b"\x48\x83\xc4\x10")                                                       # add rsp, 16
    a.emit(b"\x44\x89\xe7\x31\xf6\xba\x01\x00\x00\x00\x31\xc9")                         # edi = handle, esi = 0, edx = 1, ecx = 0
    a.rip(call, GOT["U46NwOiJpys"])
    a.emit(b"\x41\x5c\xc3")                                                           # pop r12; ret

    data = bytearray(RT - DATA)  # the targets only ever hold GPU data
    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    data[BUFS - DATA:BUFS - DATA + 8] = struct.pack("<Q", rt2)
    attr = struct.pack("<IIIIIIQQ", 0, 0, 0, SIZE, SIZE, SIZE, 0, 0x80002200)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    put(VS, VERTEX)
    put(PS, PIXEL)
    put(PS2, PIXEL_TEXTURE)
    put(CB, [f32(0.75)])
    letters = "AB"
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{letters[lib]}#{letters[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])

if __name__ == "__main__":
    main()
