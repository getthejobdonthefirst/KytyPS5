#!/usr/bin/env python3
"""Writes a fake game whose command buffer runs one compute dispatch.

The DCB sets the compute shader (COMPUTE_PGM_LO/HI), its user data (a V# for a 256-byte buffer at
OUT), COMPUTE_NUM_THREAD_X = 64 and COMPUTE_PGM_RSRC2 (2 user SGPRs, one thread id), then
DISPATCH_DIRECT 1x1x1. The hand-assembled RDNA2 shader stores thread_id + 100 at OUT + 4 * thread_id
with buffer_store_dword, followed by a RELEASE_MEM label, then a WAIT_REG_MEM for that label and a
WRITE_DATA of 0x600d to MARK. The program spins on the label, then exits with thread 5's value:
105 only if the fence waited for the GPU's results to reach guest memory. tests/compute_test.mjs
checks the recorded dispatch, that the shader translates and that the wait passes at once even
while the label is held for the browser GPU (WebGPU runs the work in order);
tests/browser_draw_test.mjs checks the values written back to guest memory.

Usage: python3 make_compute_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402
from make_draw_test import BASE, END, pm4, vop2  # noqa: E402

PACKET, LABEL, MARK, CS, DCB, OUT = DATA + 0x40, DATA + 0x60, DATA + 0x70, DATA + 0x100, DATA + 0x200, DATA + 0x400
THREADS = 64


def mubuf(op, vdata, vaddr, srsrc, offen=True, soffset=0x80):
    return [(0x38 << 26) | (op << 18) | ((1 << 12) if offen else 0),
            vaddr | (vdata << 8) | ((srsrc // 4) << 16) | (soffset << 24)]


# v0 = thread id x; v1 = v0 << 2 (v_lshlrev_b32); v2 = v0 + 100 (v_add_nc_u32, literal);
# buffer_store_dword v2, v1, s[0:3] offen.
COMPUTE = [vop2(0x1a, 1, 0x82, 0), vop2(0x25, 2, 0xff, 0), 100, *mubuf(0x1c, 2, 1, 0), END]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    cs, buf = BASE + CS, BASE + OUT
    vsharp = [buf & 0xffffffff, (buf >> 32) & 0xffff, 256, 0x00027fac]
    dcb = []
    # SH registers (pm4.h): COMPUTE_PGM_LO/HI 0x20C/0x20D, COMPUTE_PGM_RSRC2 0x213,
    # COMPUTE_NUM_THREAD_X/Y/Z 0x207..0x209, COMPUTE_USER_DATA_0 0x240.
    dcb += pm4(0x76, [0x20C, (cs >> 8) & 0xffffffff, (cs >> 40) & 0xff])
    dcb += pm4(0x76, [0x213, 4 << 1])  # USER_SGPR = 4, TIDIG_COMP_CNT = 0 (x only)
    dcb += pm4(0x76, [0x207, THREADS, 1, 1])
    dcb += pm4(0x76, [0x240] + vsharp)
    dcb += pm4(0x15, [1, 1, 1, 1])     # DISPATCH_DIRECT 1x1x1, COMPUTE_SHADER_EN
    label = BASE + LABEL
    dcb += pm4(0x49, [0x14, (2 << 29), label & 0xffffffff, label >> 32, 1, 0, 0])  # RELEASE_MEM label = 1
    dcb += pm4(0x3C, [0x13, label & 0xffffffff, label >> 32, 1, 0xffffffff, 0x10])  # WAIT_REG_MEM label == 1
    mark = BASE + MARK
    dcb += pm4(0x37, [0x500, mark & 0xffffffff, mark >> 32, 0x600d])  # WRITE_DATA MARK = 0x600d

    a = Asm()
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8d\x3d", PACKET)     # lea rdi, [packet]
    a.rip(b"\xff\x15", DATA)           # call [got]
    a.label("wait")                    # spin until the GPU signals the label
    a.rip(b"\x8b\x05", LABEL)          # mov eax, [label]
    a.emit(b"\x85\xc0")                # test eax, eax
    a.rip(b"\x0f\x84", "wait")         # jz wait
    a.rip(b"\x8b\x05", OUT + 20)       # mov eax, [out + 20]: thread 5's value
    a.emit(b"\x89\xc7")                # mov edi, eax: the exit code (the return goes to the exit stub)
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(OUT - DATA + 256)
    data[PACKET - DATA:PACKET - DATA + 16] = struct.pack("<QII", BASE + DCB, len(dcb), 0)
    data[DCB - DATA:DCB - DATA + 4 * len(dcb)] = struct.pack(f"<{len(dcb)}I", *dcb)
    data[CS - DATA:CS - DATA + 4 * len(COMPUTE)] = struct.pack(f"<{len(COMPUTE)}I", *COMPUTE)
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", 0, "libSceAgcDriver")], modules=[("NEEDED_MODULE", 0, "libSceAgcDriver")],
              symbols=[("UglJIZjGssM#A#A", 0, 2)], jmprel=[(DATA, 1)])


if __name__ == "__main__":
    main()
