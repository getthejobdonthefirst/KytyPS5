#!/usr/bin/env python3
"""Writes a fake game whose compute shaders write textures (storage images), then flips one.

Three DISPATCH_DIRECTs of one workgroup each (two thread id components), every shader given a
T# in user SGPRs s[0:7]:

  A: image_store of (x / 16, y / 16, 0, 1) to a linear 16x16 k8_8_8_8UNorm image, the buffer the
     program then flips to (sceVideoOutRegisterBuffers2 + SubmitFlip).
  B: image_store of (x + 0.5, 2 * y) to a linear 16x16 k16_16Float image, a format WebGPU stores
     only with texture-formats-tier1 (otherwise through a stand-in texture and a copy).
  C: image_load, + 1000 + x, image_store on a linear 16x4 k32UInt image (16x4 threads) that guest
     memory fills with 3 * (word index), so the shader reads what the CPU wrote and writes it
     back (KytyPS5 reads it through a sampled binding and writes it through a storage one).

A and B lie past the loaded image (the test ELF maps one page of data), so they start out zero.

tests/browser_draw_test.mjs checks the three textures and the flipped frame.

Usage: python3 make_storage_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, HALF, ONE, ZERO, f32, mimg, pm4, vop1, vop2  # noqa: E402

IMPORTS = [  # (nid, library id)
    ("UglJIZjGssM", 0),  # sceAgcDriverSubmitDcb
    ("Up36PTk687E", 1),  # sceVideoOutOpen
    ("rKBUtgRrtbk", 1),  # sceVideoOutRegisterBuffers2
    ("U46NwOiJpys", 1),  # sceVideoOutSubmitFlip
]
LIBS = ["libSceAgcDriver", "libSceVideoOut"]
GOT = {nid: DATA + 8 * i for i, (nid, _) in enumerate(IMPORTS)}
PACKET, BUFS, ATTR, DCB = DATA + 0x40, DATA + 0x60, DATA + 0x80, DATA + 0x100
CS_A, CS_B, CS_C = DATA + 0x300, DATA + 0x400, DATA + 0x500  # COMPUTE_PGM_LO counts 256 bytes
IMG_C = DATA + 0xC00  # inside the loaded page, which ends at DATA + 0x1000
IMG_A, IMG_B = DATA + 0x1000, DATA + 0x2000
SIZE, C_ROWS = 16, 4
PITCH = 64  # linear rows of 4-byte texels are 256 bytes (KytyPS5's TileGetTextureSize)
V = lambda n: 256 + n  # noqa: E731
LITERAL = 0xff
WAIT_VM = 0xbf8c3f70  # s_waitcnt vmcnt(0)

# 0.0625 = 1/16; v_cvt_f32_u32 (VOP1 6), v_mul_f32 (VOP2 8), v_add_f32 (VOP2 3),
# v_add_nc_u32 (VOP2 0x25), v_mov_b32 (VOP1 1); image_load (MIMG 0), image_store (MIMG 8).
SHADER_A = [vop1(6, 2, V(0)), vop2(8, 2, LITERAL, 2), f32(1 / 16), vop1(6, 3, V(1)), vop2(8, 3, LITERAL, 3), f32(1 / 16),
            vop1(1, 4, ZERO), vop1(1, 5, ONE), *mimg(8, 0xf, 2, 0, 0, 0), END]
SHADER_B = [vop1(6, 2, V(0)), vop2(3, 2, HALF, 2), vop1(6, 3, V(1)), vop2(3, 3, V(3), 3),
            *mimg(8, 0x3, 2, 0, 0, 0), END]
SHADER_C = [*mimg(0, 0x1, 2, 0, 0, 0), WAIT_VM, vop2(0x25, 2, LITERAL, 2), 1000, vop2(0x25, 2, V(0), 2),
            *mimg(8, 0x1, 2, 0, 0, 0), END]


def tsharp(address, fmt, height):
    """A linear 16-wide 2D T# (DST_SEL XYZW, one level)."""
    return [(address >> 8) & 0xffffffff, ((address >> 40) & 0xff) | (fmt << 20) | (((SIZE - 1) & 3) << 30),
            ((SIZE - 1) >> 2) | ((height - 1) << 14), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (9 << 28), 0, 0, 0, 0]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dcb = []
    # SH registers (pm4.h): COMPUTE_PGM_LO/HI 0x20C/0x20D, COMPUTE_PGM_RSRC2 0x213 (8 user
    # SGPRs, TIDIG_COMP_CNT 1: thread ids x and y), COMPUTE_NUM_THREAD_X/Y/Z 0x207..0x209,
    # COMPUTE_USER_DATA_0 0x240.
    dcb += pm4(0x76, [0x213, (8 << 1) | (1 << 11)])
    for shader, image, fmt, rows in ((CS_A, IMG_A, 56, SIZE), (CS_B, IMG_B, 29, SIZE), (CS_C, IMG_C, 20, C_ROWS)):
        cs = BASE + shader
        dcb += pm4(0x76, [0x207, SIZE, rows, 1])
        dcb += pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, (cs >> 40) & 0xff])
        dcb += pm4(0x76, [0x240] + tsharp(BASE + image, fmt, rows))
        dcb += pm4(0x15, [1, 1, 1, 1])  # DISPATCH_DIRECT 1x1x1, COMPUTE_SHADER_EN

    # Submit, then show image A with VideoOut: open, RegisterBuffers2(handle, 0, 0, bufs, 1,
    # attr, 0, 0), SubmitFlip(handle, 0, 1, 0).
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
    a.emit(b"\x31\xc0\x41\x5c\xc3")                                         # xor eax, eax; pop r12; ret

    data = bytearray(IMG_C - DATA + PITCH * C_ROWS * 4)

    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    data[BUFS - DATA:BUFS - DATA + 8] = struct.pack("<Q", BASE + IMG_A)
    attr = struct.pack("<IIIIIIQQ", 0, 0, 0, SIZE, SIZE, PITCH, 0, 0x80002200)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    put(CS_A, SHADER_A)
    put(CS_B, SHADER_B)
    put(CS_C, SHADER_C)
    assert DCB + 4 * len(dcb) <= CS_A and CS_C + 4 * len(SHADER_C) <= IMG_C
    put(IMG_C, [3 * i for i in range(PITCH * C_ROWS)])
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{'AB'[lib]}#{'AB'[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
