#!/usr/bin/env python3
"""Writes a fake game whose shaders use whole-wave operations, hand-assembled RDNA2.

KytyPS5 runs a guest wave as a host subgroup. WebGPU has subgroups only in compute and pixel
shaders, only on some devices and at the device's own size, so the page runs a wave either on
subgroups or as one lane per invocation (gpu_web.mjs waveMode). Each shader here only works if
its wave operations made it through to WGSL:

  1. A compute shader, one group of 64 threads in a wave64, stores per thread the number of
     lanes in EXEC (s_bcnt1_i32_b64), its lane number (v_mbcnt_lo/hi of all lanes) and the
     thread id of the first active lane (v_readfirstlane_b32) to OUT, OUT + 0x100 and
     OUT + 0x200. On waves of one lane that is 1, 0 and the thread's own id; on real 64-lane
     waves 64, the thread id and 0.
  2. A vertex shader that takes its vertex index through v_readfirstlane_b32 (on waves of one
     lane, its own) and counts EXEC (1), and places a triangle covering the whole 64x64 RGBA8
     target, so no quad of it is cut by an edge.
  3. A pixel shader that reads the x position of the pixel beside it in its quad with a DPP
     quad_perm move, as RDNA code computes derivatives, and writes (dx * dx) as grey: white
     when lanes of a quad see each other (subgroups), black on waves of one lane.
  4. A RELEASE_MEM label. The program flips to the target, spins on the label and exits with
     OUT[63] + OUT[0x100 / 4 + 63] + OUT[0x200 / 4 + 63]: 64 on waves of one lane, 127 on real
     64-lane waves.

tests/browser_draw_test.mjs checks OUT, the target and the exit code against the wave mode the
page picked.

Usage: python3 make_wave_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, ONE, ZERO, exp0, exp1, f32, pm4, vop1, vop2  # noqa: E402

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
VS, PS, CS = DATA + 0x600, DATA + 0x700, DATA + 0x800
OUT = DATA + 0x900   # three arrays of 64 dwords, 0x100 bytes apart
RT = DATA + 0x1000   # past the loaded page: only ever a GPU texture
SIZE = 64
V = lambda n: 256 + n  # noqa: E731
EXEC, INT1, INT2, NEG1, FOUR, NEG_ONE_F, DPP = 126, 0x81, 0x82, 0xc1, 0xf6, 0xf3, 0xfa
# VOP1: v_mov_b32 1, v_readfirstlane_b32 2 (SGPR destination), v_cvt_f32_u32 6.
# VOP2: v_add_f32 3, v_sub_f32 4, v_mul_f32 8, v_lshrrev_b32 0x16, v_lshlrev_b32 0x1a, v_and_b32 0x1b.
MOV, READFIRST, CVT, ADD_F, SUB_F, MUL_F, LSHR, LSHL, AND = 1, 2, 6, 3, 4, 8, 0x16, 0x1a, 0x1b


def sop1(op, sdst, ssrc0):
    return (0x17d << 23) | (sdst << 16) | (op << 8) | ssrc0


def vop3(op, vdst, src0, src1, src2=0):
    return [(0x35 << 26) | (op << 16) | vdst, src0 | (src1 << 9) | (src2 << 18)]


def store(vdata, vaddr, srsrc, offset):
    """buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3] offen offset:offset"""
    return [(0x38 << 26) | (0x1c << 18) | (1 << 12) | offset, vaddr | (vdata << 8) | ((srsrc // 4) << 16) | (0x80 << 24)]


# 1. v1 = id * 4; OUT[id] = popcount(EXEC); OUT[0x40 + id] = lane; OUT[0x80 + id] = first lane's id.
COMPUTE = [vop2(LSHL, 1, INT2, 0),
           sop1(0x10, 12, EXEC), vop1(MOV, 2, 12), *store(2, 1, 0, 0),           # s_bcnt1_i32_b64 s12, exec
           *vop3(0x365, 3, NEG1, ZERO), *vop3(0x366, 3, NEG1, V(3)),            # v_mbcnt_lo/hi_u32_b32 v3, -1
           *store(3, 1, 0, 0x100),
           vop1(READFIRST, 13, V(0)), vop1(MOV, 4, 13), *store(4, 1, 0, 0x200),  # v_readfirstlane_b32 s13, v0
           END]
# 2. id = readfirstlane(v5); x = (id & 1) * 4 - 1, y = (id >> 1) * 4 - 1: (-1, -1), (3, -1), (-1, 3).
# z = popcount(EXEC) - 1, which is 0 only on waves of one lane, the only kind vertex shaders get.
VERTEX = [vop1(READFIRST, 20, V(5)), vop1(MOV, 6, 20),
          vop2(AND, 1, INT1, 6), vop1(CVT, 1, V(1)), vop2(MUL_F, 1, FOUR, 1), vop2(ADD_F, 1, NEG_ONE_F, 1),
          vop2(LSHR, 2, INT1, 6), vop1(CVT, 2, V(2)), vop2(MUL_F, 2, FOUR, 2), vop2(ADD_F, 2, NEG_ONE_F, 2),
          sop1(0x10, 21, EXEC), vop1(MOV, 3, 21), vop1(CVT, 3, V(3)), vop2(ADD_F, 3, NEG_ONE_F, 3),
          vop1(MOV, 4, ONE),
          exp0(32, 0xf, False), exp1(1, 2, 3, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]
# 3. Inputs: PERSP_CENTER in v0-v1, POS_X_FLOAT in v2. v3 = v2 of the other lane of the quad's row
# (v_mov_b32_dpp quad_perm:[1,0,3,2], all rows and banks); colour = ((v3 - v2)^2, same, same, 1).
PIXEL = [vop1(MOV, 3, DPP), 2 | (0xb1 << 8) | (0xf << 24) | (0xf << 28),
         vop2(SUB_F, 3, V(3), 2), vop2(MUL_F, 3, V(3), 3), vop1(MOV, 4, ONE),
         exp0(0, 0xf), exp1(3, 3, 3, 4), END]


def vsharp(address, size):
    return [address & 0xffffffff, (address >> 32) & 0xffff, size, 0x30027fac]  # raw buffer (OOB_SELECT 3)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a_ = lambda off: BASE + off  # noqa: E731
    dcb = []
    # 1: COMPUTE_PGM_LO/HI, RSRC2 (4 user SGPRs), 64 threads, the V# of OUT, DISPATCH_DIRECT of one
    # group (initiator bit 15 clear: 64-lane waves).
    cs = a_(CS)
    dcb += pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, (cs >> 40) & 0xff])
    dcb += pm4(0x76, [0x213, 4 << 1])
    dcb += pm4(0x76, [0x207, 64, 1, 1])
    dcb += pm4(0x76, [0x240] + vsharp(a_(OUT), 0x300))
    dcb += pm4(0x15, [1, 1, 1, 1])
    # 2-3: the draw state of make_indirect_test.py, with POS_X_FLOAT (SPI_PS_INPUT_ENA/ADDR bit 8)
    # as well as PERSP_CENTER, and DRAW_INDEX_AUTO of 3 vertices.
    vs, ps, rt = a_(VS), a_(PS), a_(RT)
    dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, (vs >> 40) & 0xff])
    dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, (ps >> 40) & 0xff])
    dcb += pm4(0x69, [0x191, 0])
    dcb += pm4(0x69, [0x1B3, 0x102, 0x102])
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
    dcb += pm4(0x2D, [3, 2])
    label = a_(LABEL)
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1

    # Submit, flip to the target (VideoOut open, RegisterBuffers2, SubmitFlip), spin on the
    # label, exit with OUT[63] + OUT[0x40 + 63] + OUT[0x80 + 63].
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
    a.rip(b"\x8b\x05", OUT + 4 * 63)                                        # mov eax, [out + 63 * 4]
    a.rip(b"\x03\x05", OUT + 0x100 + 4 * 63)                                # add eax, [out + 0x100 + 63 * 4]
    a.rip(b"\x03\x05", OUT + 0x200 + 4 * 63)                                # add eax, [out + 0x200 + 63 * 4]
    a.emit(b"\x89\xc7\x41\x5c\xc3")                                         # mov edi, eax; pop r12; ret

    data = bytearray(OUT + 0x300 - DATA)

    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    data[BUFS - DATA:BUFS - DATA + 8] = struct.pack("<Q", rt)
    attr = struct.pack("<IIIIIIQQ", 0, 0, 0, SIZE, SIZE, SIZE, 0, 0x80002200)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    for where, code in ((VS, VERTEX), (PS, PIXEL), (CS, COMPUTE)):
        assert 4 * len(code) <= 0x100
        put(where, code)
    put(OUT, [0xdeadbeef] * 0xc0)  # every slot must be written
    assert DCB + 4 * len(dcb) <= VS
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{'AB'[lib]}#{'AB'[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
