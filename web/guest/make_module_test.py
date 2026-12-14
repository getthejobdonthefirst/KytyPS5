#!/usr/bin/env python3
"""Writes a fake game that uses a semaphore, an event flag and sceKernelLoadStartModule.

    <out>/eboot.bin                main program
    <out>/sce_module/libfoo.prx    a module whose initializer returns 5

main:    sceKernelCreateSema(&sem, "s", 0, 0, 1, 0); sceKernelCreateEventFlag(&ef, "e", 0, 0, 0)
         scePthreadCreate(&t, 0, worker, 0, 0)
         sceKernelWaitSema(sem, 1, 0)                      (waits for the worker)
         sceKernelWaitEventFlag(ef, 4, AND|CLEAR_PAT, &pat, 0) -> r14 = pat
         r12 = sceKernelLoadStartModule("/app0/sce_module/libfoo.prx", 0, 0, 0, 0, &res); ebx = res
worker:  sceKernelSetEventFlag(ef, 4); sceKernelSignalSema(sem, 1)

Usage: python3 make_module_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

CREATE_SEMA, WAIT_SEMA, SIGNAL_SEMA = "188x57JYp0g", "Zxa0VhQVTsk", "4czppHBiriw"
CREATE_EF, WAIT_EF, SET_EF = "BpFoboUJoZU", "JTvBflhYazQ", "IOnSvHzqu6A"
CREATE_THREAD, LOAD_MODULE = "6UgtwV+0zb4", "wzvqT4UqKX8"
IMPORTS = [CREATE_SEMA, WAIT_SEMA, SIGNAL_SEMA, CREATE_EF, WAIT_EF, SET_EF, CREATE_THREAD,
           LOAD_MODULE]
GOT = {nid: DATA + 8 * i for i, nid in enumerate(IMPORTS)}
SEM, EF, THREAD, PAT, RES = (DATA + 0x100 + 8 * i for i in range(5))
PATH = DATA + 0x140


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "sce_module"), exist_ok=True)

    # libfoo.prx: init returns 5.
    write_elf(os.path.join(out, "sce_module", "libfoo.prx"), 0xFE18, 0, b"\xb8\x05\x00\x00\x00\xc3",
              bytes(8), libs=[("EXPORT_LIB", 0, "libfoo")], modules=[("MODULE_INFO", 0, "libfoo")],
              symbols=[], jmprel=[], init=CODE)

    a = Asm()
    call = b"\xff\x15"
    lea_rdi, lea_rsi, lea_rdx, lea_rcx = (b"\x48\x8d\x3d", b"\x48\x8d\x35", b"\x48\x8d\x15",
                                          b"\x48\x8d\x0d")
    lea_r8, lea_r9 = b"\x4c\x8d\x05", b"\x4c\x8d\x0d"
    a.emit(b"\x48\x83\xec\x08")                                     # sub rsp, 8
    a.rip(lea_rdi, SEM)
    a.emit(b"\x31\xf6\x31\xd2\x31\xc9")                             # xor esi, edx, ecx
    a.emit(b"\x41\xb8\x01\x00\x00\x00\x45\x31\xc9")                 # mov r8d, 1; xor r9d, r9d
    a.rip(call, GOT[CREATE_SEMA])
    a.rip(lea_rdi, EF)
    a.emit(b"\x31\xf6\x31\xd2\x31\xc9\x45\x31\xc0")                 # xor esi, edx, ecx, r8d
    a.rip(call, GOT[CREATE_EF])
    a.rip(lea_rdi, THREAD)
    a.emit(b"\x31\xf6")
    a.rip(lea_rdx, "worker")
    a.emit(b"\x31\xc9\x45\x31\xc0")                                 # xor ecx, ecx; xor r8d, r8d
    a.rip(call, GOT[CREATE_THREAD])
    a.rip(b"\x48\x8b\x3d", SEM)                                     # mov rdi, [sem]
    a.emit(b"\xbe\x01\x00\x00\x00\x31\xd2")                         # mov esi, 1; xor edx, edx
    a.rip(call, GOT[WAIT_SEMA])
    a.rip(b"\x48\x8b\x3d", EF)                                      # mov rdi, [ef]
    a.emit(b"\xbe\x04\x00\x00\x00\xba\x21\x00\x00\x00")             # mov esi, 4; mov edx, 0x21
    a.rip(lea_rcx, PAT)
    a.emit(b"\x45\x31\xc0")                                         # xor r8d, r8d
    a.rip(call, GOT[WAIT_EF])
    a.rip(b"\x4c\x8b\x35", PAT)                                     # mov r14, [pat]
    a.rip(lea_rdi, PATH)
    a.emit(b"\x31\xf6\x31\xd2\x31\xc9\x45\x31\xc0")                 # args 0
    a.rip(lea_r9, RES)
    a.rip(call, GOT[LOAD_MODULE])
    a.emit(b"\x49\x89\xc4")                                         # mov r12, rax
    a.rip(b"\x8b\x1d", RES)                                         # mov ebx, [res]
    a.emit(b"\x48\x83\xc4\x08\xc3")

    a.label("worker")
    a.emit(b"\x48\x83\xec\x08")
    a.rip(b"\x48\x8b\x3d", EF)
    a.emit(b"\xbe\x04\x00\x00\x00")
    a.rip(call, GOT[SET_EF])
    a.rip(b"\x48\x8b\x3d", SEM)
    a.emit(b"\xbe\x01\x00\x00\x00")
    a.rip(call, GOT[SIGNAL_SEMA])
    a.emit(b"\x48\x83\xc4\x08\xc3")

    data = bytearray(0x200)
    path = b"/app0/sce_module/libfoo.prx\0"
    data[PATH - DATA:PATH - DATA + len(path)] = path
    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), data,
              libs=[("IMPORT_LIB", 0, "libkernel")], modules=[("NEEDED_MODULE", 0, "libkernel")],
              symbols=[(nid + "#A#A", 0, 2) for nid in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, nid in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
