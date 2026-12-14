#!/usr/bin/env python3
"""Writes a fake game that plays a tone through sceAudioOut.

eboot.bin: sceAudioOutInit, then sceAudioOutOpen(255, MAIN, 0, 256 frames, 48000 Hz, S16 stereo).
It outputs the same buffer 188 times (one second): a 750 Hz sine (four periods in 256 frames), the
left channel at a quarter of full scale and the right at an eighth. Before output 9 it halves the
left channel with sceAudioOutSetVolume, and the last output goes through sceAudioOutOutputs. An
output to a port that isn't open stores its error at ERR. The exit code is the samples Outputs
returned (256) plus sceAudioOutClose's result (0) plus the port handle (1): 257.

tests/audio_test.mjs checks the samples, the pacing and the error; tests/browser_draw_test.mjs
plays it on run.html.

Usage: python3 make_audio_test.py <out dir>
"""

import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

FRAMES, RATE, OUTPUTS = 256, 48000, 188
IMPORTS = [  # (nid, library id)
    ("JfEPXVxhFqA", 0),  # sceAudioOutInit
    ("ekNvsT22rsY", 0),  # sceAudioOutOpen
    ("QOQtbeDqsT4", 0),  # sceAudioOutOutput
    ("b+uAV89IlxE", 0),  # sceAudioOutSetVolume
    ("w3PdaSTSwGE", 0),  # sceAudioOutOutputs
    ("s1--uE9mBFw", 0),  # sceAudioOutClose
]
LIBS = ["libSceAudioOut"]
GOT = {nid: DATA + 8 * i for i, (nid, _) in enumerate(IMPORTS)}
PARAMS, VOL, RESULT, ERR, SAMPLES = DATA + 0x80, DATA + 0xA0, DATA + 0xB0, DATA + 0xB4, DATA + 0x400


def samples():
    out = []
    for i in range(FRAMES):
        s = math.sin(2 * math.pi * i / 64)
        out += [round(8192 * s), round(4096 * s)]
    return out


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    call, lea_rsi = b"\xff\x15", b"\x48\x8d\x35"
    a = Asm()
    a.emit(b"\x53\x41\x54\x48\x83\xec\x08")            # push rbx; push r12; sub rsp, 8
    a.rip(call, GOT["JfEPXVxhFqA"])
    a.emit(b"\xbf\xff\x00\x00\x00")                    # mov edi, 255 (system user)
    a.emit(b"\x31\xf6\x31\xd2")                        # xor esi, esi (MAIN); xor edx, edx
    a.emit(b"\xb9" + struct.pack("<I", FRAMES))        # mov ecx, 256
    a.emit(b"\x41\xb8" + struct.pack("<I", RATE))      # mov r8d, 48000
    a.emit(b"\x41\xb9\x01\x00\x00\x00")                # mov r9d, 1 (S16 stereo)
    a.rip(call, GOT["ekNvsT22rsY"])
    a.emit(b"\x89\xc3")                                # mov ebx, eax: the handle
    a.emit(b"\xbf\x07\x00\x00\x00")                    # mov edi, 7: not open
    a.rip(lea_rsi, SAMPLES)
    a.rip(call, GOT["QOQtbeDqsT4"])
    a.rip(b"\x89\x05", ERR)                            # mov [err], eax
    a.emit(b"\x45\x31\xe4")                            # xor r12d, r12d: outputs so far
    a.label("loop")
    a.emit(b"\x41\x83\xfc\x08")                        # cmp r12d, 8
    a.rip(b"\x0f\x85", "output")                      # jne output
    a.emit(b"\x89\xdf")                                # mov edi, ebx
    a.emit(b"\xbe\x01\x00\x00\x00")                    # mov esi, 1: the left channel
    a.rip(b"\x48\x8d\x15", VOL)                        # lea rdx, [vol]
    a.rip(call, GOT["b+uAV89IlxE"])
    a.label("output")
    a.emit(b"\x89\xdf")                                # mov edi, ebx
    a.rip(lea_rsi, SAMPLES)
    a.rip(call, GOT["QOQtbeDqsT4"])
    a.emit(b"\x41\xff\xc4")                            # inc r12d
    a.emit(b"\x41\x81\xfc" + struct.pack("<I", OUTPUTS - 1))  # cmp r12d, OUTPUTS - 1
    a.rip(b"\x0f\x85", "loop")                        # jne loop
    a.rip(b"\x89\x1d", PARAMS)                         # mov [params], ebx
    a.rip(b"\x48\x8d\x05", SAMPLES)                    # lea rax, [samples]
    a.rip(b"\x48\x89\x05", PARAMS + 8)                 # mov [params + 8], rax
    a.rip(b"\x48\x8d\x3d", PARAMS)                     # lea rdi, [params]
    a.emit(b"\xbe\x01\x00\x00\x00")                    # mov esi, 1
    a.rip(call, GOT["w3PdaSTSwGE"])
    a.rip(b"\x89\x05", RESULT)                         # mov [result], eax
    a.emit(b"\x89\xdf")                                # mov edi, ebx
    a.rip(call, GOT["s1--uE9mBFw"])
    a.rip(b"\x03\x05", RESULT)                         # add eax, [result]
    a.emit(b"\x01\xd8")                                # add eax, ebx
    a.emit(b"\x89\xc7")                                # mov edi, eax: the exit code
    a.emit(b"\x48\x83\xc4\x08\x41\x5c\x5b\xc3")        # add rsp, 8; pop r12; pop rbx; ret

    data = bytearray(SAMPLES - DATA + 4 * FRAMES)
    data[VOL - DATA:VOL - DATA + 8] = struct.pack("<ii", 16384, 32768)
    pcm = samples()
    data[SAMPLES - DATA:] = struct.pack(f"<{len(pcm)}h", *pcm)
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(data),
              libs=[("IMPORT_LIB", i, name) for i, name in enumerate(LIBS)],
              modules=[("NEEDED_MODULE", i, name) for i, name in enumerate(LIBS)],
              symbols=[(f"{nid}#A#A", 0, 2) for nid, _ in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, (nid, _) in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
