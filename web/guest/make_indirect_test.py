#!/usr/bin/env python3
"""Writes a fake game whose GPU work takes its sizes from memory: indirect draws and dispatches.

One DCB, all hand-assembled RDNA2:

  1. A compute shader copies eight dwords from SRC to ARGS, so ARGS ends up holding what the
     GPU wrote (a draw record and dispatch arguments) while guest memory still has decoys.
  2. DISPATCH_INDIRECT (offset from SET_BASE) of a shader that writes 0x100 + its index to OUT,
     4 threads a group: 2 groups from ARGS, 1 if the decoy were read.
  3. DISPATCH_DIRECT counted in threads (DISPATCH_INITIATOR USE_THREAD_DIMENSIONS): 10 threads
     in groups of 8, each writing 1 to OUT2; the last 6 of the second group must stay off.
  4. Draws into a 128x128 RGBA8 target split in 4x4 cells. The vertex shader puts its triangle
     in cell s8 + s9 + s10 + instance (user data, s8 up), the corner from the vertex index, so
     the hardware's raw indices and the offsets the packets write into user data both show:
     A  DRAW_INDIRECT of ARGS' record (3 vertices, 2 instances, first vertex 1 into s8): red
        cells 1 and 2. Its decoy would draw cell 0 instead.
     B  DRAW_INDEX_INDIRECT_MULTI of four records at MULTI, the count (2) read from COUNT,
        vertex offset into s8, first instance into s9 and the draw number into s10: green
        cells 4, 7 and 8. Record 2 (green over cell 2) must not be drawn.
     C  DRAW_INDEX_OFFSET_2 with s8 = 9 and NUM_INSTANCES left as B's last record set it (2):
        blue cells 9 and 10.
     D  DRAW_INDEX_MULTI_INST of 2 instances with s8 = 12: blue cells 12 and 13.
  5. A RELEASE_MEM label. The program flips to the target, spins on the label and exits with
     OUT[7] (0x107 when both groups of step 2 ran).

tests/indirect_test.mjs checks the records and how the page reads them;
tests/browser_draw_test.mjs checks the cells, OUT and OUT2.

Usage: python3 make_indirect_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, HALF, INT1, ONE, ZERO, exp0, exp1, f32, pm4, smem, vop1, vop2  # noqa: E402
from make_compute_test import mubuf  # noqa: E402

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
VS, PS, CS_COPY, CS_MARK, CS_THREADS = DATA + 0x600, DATA + 0x700, DATA + 0x800, DATA + 0x900, DATA + 0xA00
CB_RED, CB_GREEN, CB_BLUE = DATA + 0xB00, DATA + 0xB10, DATA + 0xB20
SRC, INDEX, COUNT = DATA + 0xB40, DATA + 0xB80, DATA + 0xBA0
ARGS = DATA + 0xC00   # alone in its 256 bytes: the copy shader's buffer starts and ends there
MULTI = DATA + 0xC40  # after ARGS: draws count their offsets from SET_BASE (= ARGS)
OUT, OUT2 = DATA + 0xD00, DATA + 0xE00
RT = DATA + 0x1000    # past the loaded page: only ever a GPU texture
SIZE = 128
V = lambda n: 256 + n  # noqa: E731
LITERAL, INT2, INT3 = 0xff, 0x82, 0x83
WAIT_VM, WAIT_LGKM = 0xbf8c3f70, 0xbf8cc07f
# VOP1: v_mov_b32 1, v_cvt_f32_u32 6. VOP2: v_add_f32 3, v_mul_f32 8, v_lshrrev_b32 0x16,
# v_lshlrev_b32 0x1a, v_and_b32 0x1b, v_add_nc_u32 0x25. MUBUF: buffer_load_dword 0x0c,
# buffer_store_dword 0x1c. SMEM: s_buffer_load_dwordx4 10.
MOV, CVT, ADD_F, MUL_F, LSHR, LSHL, AND, ADD_U = 1, 6, 3, 8, 0x16, 0x1a, 0x1b, 0x25

# cell = s8 + s9 + s10 + v8 (instance); centre x = (cell & 3) / 2 - 0.75, y = (cell >> 2) / 2 - 0.75;
# corner from v5 (vertex index 0..2): x + id / 8 - 1/8, y + (id & 1) / 4 - 1/8.
VERTEX = [vop2(ADD_U, 9, 8, 8), vop2(ADD_U, 9, 9, 9), vop2(ADD_U, 9, 10, 9),
          vop2(AND, 10, INT3, 9), vop1(CVT, 10, V(10)), vop2(MUL_F, 10, HALF, 10), vop2(ADD_F, 10, LITERAL, 10), f32(-0.75),
          vop2(LSHR, 11, INT2, 9), vop1(CVT, 11, V(11)), vop2(MUL_F, 11, HALF, 11), vop2(ADD_F, 11, LITERAL, 11), f32(-0.75),
          vop1(CVT, 1, V(5)), vop2(MUL_F, 1, LITERAL, 1), f32(0.125), vop2(ADD_F, 1, LITERAL, 1), f32(-0.125),
          vop2(ADD_F, 1, V(10), 1),
          vop2(AND, 2, INT1, 5), vop1(CVT, 2, V(2)), vop2(MUL_F, 2, LITERAL, 2), f32(0.25), vop2(ADD_F, 2, LITERAL, 2), f32(-0.125),
          vop2(ADD_F, 2, V(11), 2),
          vop1(MOV, 3, ZERO), vop1(MOV, 4, ONE),
          exp0(32, 0xf, False), exp1(1, 2, 3, 4), exp0(12, 0xf), exp1(1, 2, 3, 4), END]
# Colour = the four floats of the constant buffer whose V# is in s[0:3].
PIXEL = [*smem(10, 4, 0, 0), WAIT_LGKM, vop1(MOV, 0, 4), vop1(MOV, 1, 5), vop1(MOV, 2, 6), vop1(MOV, 3, 7),
         exp0(0, 0xf), exp1(0, 1, 2, 3), END]
# ARGS[id] = SRC[id] (V#s in s[0:3] and s[4:7]).
COPY = [vop2(LSHL, 1, INT2, 0), *mubuf(0x0c, 2, 1, 0), WAIT_VM, *mubuf(0x1c, 2, 1, 4), END]
# OUT[group * 4 + id] = 0x100 + group * 4 + id (group id in s4).
MARK = [vop1(MOV, 1, 4), vop2(LSHL, 1, INT2, 1), vop2(ADD_U, 1, V(0), 1), vop2(ADD_U, 2, LITERAL, 1), 0x100,
        vop2(LSHL, 3, INT2, 1), *mubuf(0x1c, 2, 3, 0), END]
# OUT2[group * 8 + id] = 1.
THREADS = [vop1(MOV, 1, 4), vop2(LSHL, 1, INT3, 1), vop2(ADD_U, 1, V(0), 1), vop2(LSHL, 2, INT2, 1),
           vop1(MOV, 3, INT1), *mubuf(0x1c, 3, 2, 0), END]

DRAW_RECORD = [3, 2, 1, 0]       # vertex count, instance count, first vertex, first instance
DISPATCH_ARGS = [2, 1, 1]
DECOY = [3, 1, 0, 0, 1, 1, 1, 0]  # what guest memory holds at ARGS until the GPU writes it
# index count, instance count, first index, vertex offset, first instance
MULTI_RECORDS = [[3, 1, 3, 4, 0], [3, 2, 3, 5, 1], [3, 1, 3, 0, 0], [0, 0, 0, 0, 0]]
INDICES = [0, 0, 0, 0, 1, 2]       # a degenerate triangle, then the one every draw uses
EXPECTED = {1: "red", 2: "red", 4: "green", 7: "green", 8: "green", 9: "blue", 10: "blue", 12: "blue", 13: "blue"}


def vsharp(address, size):
    # OOB_SELECT 3 (bits 28-29): a raw buffer, bounds checked against the
    # byte size only. With 0 and a stride of 0, every offset is out of
    # bounds, and KytyPS5 folds the loads to 0 as the hardware would.
    return [address & 0xffffffff, (address >> 32) & 0xffff, size, 0x30027fac]


def lo_hi(address):
    return [address & 0xffffffff, address >> 32]


def set_base(address, compute):
    """SET_BASE of the indirect arguments base (index 1); header bit 1 picks dispatches."""
    packet = pm4(0x11, [1, *lo_hi(address)])
    packet[0] |= 2 if compute else 0
    return packet


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a_ = lambda off: BASE + off  # noqa: E731
    dcb = []

    def compute(shader, rsrc2, threads, user_data):
        nonlocal dcb
        cs = a_(shader)
        dcb += pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, (cs >> 40) & 0xff])  # COMPUTE_PGM_LO/HI
        dcb += pm4(0x76, [0x213, rsrc2])                                          # COMPUTE_PGM_RSRC2
        dcb += pm4(0x76, [0x207, threads, 1, 1])                                  # COMPUTE_NUM_THREAD_X/Y/Z
        dcb += pm4(0x76, [0x240] + user_data)                                     # COMPUTE_USER_DATA_0

    # 1: copy SRC to ARGS (8 user SGPRs: two V#s).
    compute(CS_COPY, 8 << 1, 8, vsharp(a_(SRC), 32) + vsharp(a_(ARGS), 32))
    dcb += pm4(0x15, [1, 1, 1, 1])
    # 2: SET_BASE for dispatches (header bit 1: compute), then DISPATCH_INDIRECT at offset 16.
    # RSRC2: 4 user SGPRs, TGID_X_EN (bit 7) puts the group id in s4.
    compute(CS_MARK, (4 << 1) | (1 << 7), 4, vsharp(a_(OUT), 32))
    dcb += set_base(a_(ARGS), compute=True)
    dcb += pm4(0x16, [16, 1])
    # 3: 10 threads in groups of 8 (DISPATCH_INITIATOR: COMPUTE_SHADER_EN | USE_THREAD_DIMENSIONS).
    compute(CS_THREADS, (4 << 1) | (1 << 7), 8, vsharp(a_(OUT2), 64))
    dcb += pm4(0x15, [10, 1, 1, 1 | (1 << 5)])

    # 4: the draw state of make_draw_test.py without depth: shaders (SPI_SHADER_PGM_LO_ES 0xC8,
    # _PS 0x8), user data (GS 0x8C, PS 0xC), one interpolated input, a linear 128x128 RGBA8
    # target, viewport, triangle lists, colour exported as 32-bit floats.
    vs, ps, rt = a_(VS), a_(PS), a_(RT)
    dcb += pm4(0x76, [0xC8, (vs >> 8) & 0xffffffff, (vs >> 40) & 0xff])
    dcb += pm4(0x76, [0x8, (ps >> 8) & 0xffffffff, (ps >> 40) & 0xff])
    dcb += pm4(0x76, [0x8C, 0, 0, 0])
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
    dcb += pm4(0x79, [0x242, 4])
    dcb += pm4(0x69, [0x8E, 0xF, 0xF])
    dcb += pm4(0x69, [0x1C5, 9])
    dcb += pm4(0x69, [0x202, 1 << 4])
    # A: SET_BASE for draws, DRAW_INDIRECT (offset 0; vertex offset into GS user data 0 = s8,
    # first instance into 1 = s9; initiator 2: auto-indexed).
    dcb += pm4(0x76, [0xC] + vsharp(a_(CB_RED), 16))
    dcb += set_base(a_(ARGS), compute=False)
    dcb += pm4(0x24, [0, 0x8C, 0x8D, 2])
    # B: 16-bit indices (INDEX_BASE, INDEX_BUFFER_SIZE, INDEX_TYPE), DRAW_INDEX_INDIRECT_MULTI:
    # draw number into s10 (word 3 bit 31), count from memory (bit 30), at most 4, stride 20.
    dcb += pm4(0x76, [0xC] + vsharp(a_(CB_GREEN), 16))
    dcb += pm4(0x26, lo_hi(a_(INDEX)))
    dcb += pm4(0x13, [len(INDICES)])
    dcb += pm4(0x2A, [0])
    dcb += pm4(0x38, [MULTI - ARGS, 0x8C, 0x8D, (1 << 31) | (1 << 30) | 0x8E, 4, *lo_hi(a_(COUNT)), 20, 0])
    # C: DRAW_INDEX_OFFSET_2 (max, offset 3, count 3, initiator); instances are B's last record's.
    dcb += pm4(0x76, [0xC] + vsharp(a_(CB_BLUE), 16))
    dcb += pm4(0x76, [0x8C, 9, 0, 0])
    dcb += pm4(0x35, [len(INDICES), 3, 3, 0])
    # D: DRAW_INDEX_MULTI_INST (instances, -, -, max, address, count, initiator).
    dcb += pm4(0x76, [0x8C, 12, 0, 0])
    dcb += pm4(0x3A, [2, 0, 0, 3, *lo_hi(a_(INDEX) + 6), 3, 0])
    label = a_(LABEL)
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1

    # Submit, flip to the target (VideoOut open, RegisterBuffers2, SubmitFlip), spin on the
    # label, exit with OUT[7].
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
    a.rip(b"\x8b\x05", OUT + 28)                                            # mov eax, [out + 28]
    a.emit(b"\x89\xc7\x41\x5c\xc3")                                         # mov edi, eax; pop r12; ret

    data = bytearray(OUT2 - DATA + 64)

    def put(off, words):
        raw = struct.pack(f"<{len(words)}I", *words)
        data[off - DATA:off - DATA + len(raw)] = raw
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    put(DCB, dcb)
    data[BUFS - DATA:BUFS - DATA + 8] = struct.pack("<Q", rt)
    attr = struct.pack("<IIIIIIQQ", 0, 0, 0, SIZE, SIZE, SIZE, 0, 0x80002200)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    for where, code in ((VS, VERTEX), (PS, PIXEL), (CS_COPY, COPY), (CS_MARK, MARK), (CS_THREADS, THREADS)):
        assert 4 * len(code) <= 0x100
        put(where, code)
    put(CB_RED, [f32(1.0), 0, 0, f32(1.0)])
    put(CB_GREEN, [0, f32(1.0), 0, f32(1.0)])
    put(CB_BLUE, [0, 0, f32(1.0), f32(1.0)])
    put(SRC, DRAW_RECORD + DISPATCH_ARGS + [0])
    data[INDEX - DATA:INDEX - DATA + 2 * len(INDICES)] = struct.pack(f"<{len(INDICES)}H", *INDICES)
    put(COUNT, [2])
    put(ARGS, DECOY)
    put(MULTI, [w for r in MULTI_RECORDS for w in r])
    assert DCB + 4 * len(dcb) <= VS
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{'AB'[lib]}#{'AB'[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
