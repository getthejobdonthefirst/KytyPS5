#!/usr/bin/env python3
"""Writes a fake game that draws frames with the CPU and shows them through VideoOut.

eboot.bin: sceUserServiceGetInitialUser, sceVideoOutOpen, two 320x180 linear A8R8G8B8 buffers in
flexible memory, sceVideoOutRegisterBuffers2, an event queue with a flip event, scePadInit and
scePadOpen. Then
120 frames: scePadReadState; fill the back buffer with blue = frame * 4, red = 0x40 and green = 255
while Cross is held; sceVideoOutSubmitFlip; sceKernelWaitEqueue for the flip.

Usage: python3 make_video_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

W, H = 320, 180
FRAME_BYTES = W * H * 4
IMPORTS = [  # (nid, library id)
    ("CdWp0oHWGr0", 3),  # sceUserServiceGetInitialUser
    ("Up36PTk687E", 1),  # sceVideoOutOpen
    ("mL8NDH86iQI", 0),  # sceKernelMapNamedFlexibleMemory
    ("rKBUtgRrtbk", 1),  # sceVideoOutRegisterBuffers2
    ("D0OdFMjp46I", 0),  # sceKernelCreateEqueue
    ("HXzjK9yI30k", 1),  # sceVideoOutAddFlipEvent
    ("hv1luiJrqQM", 2),  # scePadInit
    ("xk0AcarP3V4", 2),  # scePadOpen
    ("YndgXqQVV7c", 2),  # scePadReadState
    ("U46NwOiJpys", 1),  # sceVideoOutSubmitFlip
    ("fzyMKs9kim0", 0),  # sceKernelWaitEqueue
]
GOT = {nid: DATA + 8 * i for i, (nid, _) in enumerate(IMPORTS)}
UID, FB, EQ, OUT = DATA + 0x100, DATA + 0x108, DATA + 0x110, DATA + 0x118
BUFS, ATTR, PAD, EV, NAME = DATA + 0x140, DATA + 0x1C0, DATA + 0x240, DATA + 0x2C0, DATA + 0x300
LIBS = ["libkernel", "libSceVideoOut", "libScePad", "libSceUserService"]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a = Asm()
    call = b"\xff\x15"
    lea_rdi, lea_rsi, lea_rcx, lea_r8, lea_r9 = (b"\x48\x8d\x3d", b"\x48\x8d\x35", b"\x48\x8d\x0d",
                                                 b"\x4c\x8d\x05", b"\x4c\x8d\x0d")
    zero_args = b"\x31\xf6\x31\xd2\x31\xc9"                       # xor esi, edx, ecx
    a.emit(b"\x48\x83\xec\x08")                                  # sub rsp, 8
    a.rip(lea_rdi, UID)
    a.rip(call, GOT["CdWp0oHWGr0"])
    a.rip(b"\x8b\x3d", UID)                                      # mov edi, [uid]
    a.emit(zero_args)
    a.rip(call, GOT["Up36PTk687E"])
    a.emit(b"\x49\x89\xc4")                                      # mov r12, rax (video handle)
    a.rip(lea_rdi, FB)
    map_size = (2 * FRAME_BYTES + 0x3fff) & ~0x3fff              # whole 16 KiB pages, as the PS5 requires
    a.emit(b"\xbe" + struct.pack("<I", map_size))                # mov esi, size
    a.emit(b"\xba\x03\x00\x00\x00\x31\xc9")                      # mov edx, 3; xor ecx, ecx
    a.rip(lea_r8, NAME)
    a.rip(call, GOT["mL8NDH86iQI"])
    a.rip(b"\x48\x8b\x05", FB)                                   # mov rax, [fb]
    a.rip(b"\x48\x89\x05", BUFS)                                 # mov [bufs], rax
    a.emit(b"\x48\x05" + struct.pack("<I", FRAME_BYTES))         # add rax, FRAME_BYTES
    a.rip(b"\x48\x89\x05", BUFS + 32)                            # mov [bufs + 32], rax
    a.emit(b"\x44\x89\xe7\x31\xf6\x31\xd2")                      # mov edi, r12d; xor esi, edx
    a.rip(lea_rcx, BUFS)
    a.emit(b"\x41\xb8\x02\x00\x00\x00")                          # mov r8d, 2
    a.rip(lea_r9, ATTR)
    a.emit(b"\x6a\x00\x6a\x00")                                  # push 0 (option); push 0 (category)
    a.rip(call, GOT["rKBUtgRrtbk"])
    a.emit(b"\x48\x83\xc4\x10")                                  # add rsp, 16
    a.rip(lea_rdi, EQ)
    a.rip(lea_rsi, NAME)
    a.rip(call, GOT["D0OdFMjp46I"])
    a.rip(b"\x4c\x8b\x2d", EQ)                                   # mov r13, [eq]
    a.emit(b"\x4c\x89\xef\x44\x89\xe6\x31\xd2")                  # mov rdi, r13; mov esi, r12d; xor edx
    a.rip(call, GOT["HXzjK9yI30k"])
    a.rip(call, GOT["hv1luiJrqQM"])
    a.rip(b"\x8b\x3d", UID)
    a.emit(zero_args)
    a.rip(call, GOT["xk0AcarP3V4"])
    a.emit(b"\x49\x89\xc6")                                      # mov r14, rax (pad handle)
    a.emit(b"\x45\x31\xff")                                      # xor r15d, r15d (frame)
    a.label("frame")
    a.emit(b"\x44\x89\xf7")                                      # mov edi, r14d
    a.rip(lea_rsi, PAD)
    a.rip(call, GOT["YndgXqQVV7c"])
    a.emit(b"\x44\x89\xf8\xc1\xe0\x02\x0f\xb6\xc0")              # eax = (frame * 4) & 0xff
    a.emit(b"\x0d\x00\x00\x40\xff")                              # or eax, 0xff400000
    a.rip(b"\xf7\x05", PAD, struct.pack("<I", 0x4000))           # test dword [pad], CROSS
    a.emit(b"\x74\x05\x0d\x00\xff\x00\x00")                      # jz +5; or eax, 0xff00
    a.rip(b"\x48\x8b\x3d", FB)                                   # mov rdi, [fb]
    a.emit(b"\x44\x89\xfa\x83\xe2\x01")                          # mov edx, r15d; and edx, 1
    a.emit(b"\x69\xd2" + struct.pack("<I", FRAME_BYTES))         # imul edx, edx, FRAME_BYTES
    a.emit(b"\x48\x01\xd7")                                      # add rdi, rdx
    a.emit(b"\xb9" + struct.pack("<I", W * H) + b"\xf3\xab")     # mov ecx, W*H; rep stosd
    a.emit(b"\x44\x89\xe7\x44\x89\xfe\x83\xe6\x01")              # mov edi, r12d; esi = frame & 1
    a.emit(b"\xba\x01\x00\x00\x00\x44\x89\xf9")                  # mov edx, 1; mov ecx, r15d
    a.rip(call, GOT["U46NwOiJpys"])
    a.emit(b"\x4c\x89\xef")                                      # mov rdi, r13
    a.rip(lea_rsi, EV)
    a.emit(b"\xba\x01\x00\x00\x00")                              # mov edx, 1
    a.rip(lea_rcx, OUT)
    a.emit(b"\x45\x31\xc0")                                      # xor r8d, r8d
    a.rip(call, GOT["fzyMKs9kim0"])
    a.emit(b"\x41\xff\xc7\x41\x83\xff\x78")                      # inc r15d; cmp r15d, 120
    a.rip(b"\x0f\x82", "frame")                                  # jb frame
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(0x400)
    attr = struct.pack("<IIIIIIQQQII", 0, 1, 0, W, H, W, 0, 0x80000000, 0, 0, 0)
    data[ATTR - DATA:ATTR - DATA + len(attr)] = attr
    data[NAME - DATA:NAME - DATA + 5] = b"demo\0"
    letters = "ABCD"
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), data,
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#{letters[lib]}#{letters[lib]}", 0, 2) for nid, lib in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
