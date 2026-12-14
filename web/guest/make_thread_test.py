#!/usr/bin/env python3
"""Writes a fake game whose eboot.bin starts two threads that share a mutex and a condition variable.

main:    scePthreadCreate(&t1, 0, worker, 1, 0), scePthreadCreate(&t2, 0, worker, 2, 0)
         lock m; while (ready < 2) scePthreadCondWait(c, m); unlock m
         scePthreadJoin(t1, &ret1), scePthreadJoin(t2, &ret2)
         rbx = counter, r12 = ret1, r13 = ret2, r14 = ready
worker:  100 times: lock m; tmp = counter; scePthreadYield(); counter = tmp + 1; unlock m
         lock m; ready++; scePthreadCondSignal(c); unlock m; return arg * 10

The yield inside the critical section makes the other thread run while the mutex is held, so a
lost update would show up as counter != 200. Usage: python3 make_thread_test.py <out dir>
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_hle_test import Asm  # noqa: E402
from make_link_test import CODE, DATA, write_elf  # noqa: E402

CREATE, JOIN, LOCK, UNLOCK, WAIT, SIGNAL, YIELD = ("6UgtwV+0zb4", "onNY9Byn-W8", "9UK1vLZQft4",
                                                   "tn3VlD0hG60", "WKAXJ4XBPQ4", "kDh-NfxgMtE",
                                                   "T72hz6ffq08")
IMPORTS = [CREATE, JOIN, LOCK, UNLOCK, WAIT, SIGNAL, YIELD]
GOT = {nid: DATA + 8 * i for i, nid in enumerate(IMPORTS)}
T1, T2, MUTEX, COND, COUNTER, READY, RET1, RET2 = (DATA + 0x100 + 8 * i for i in range(8))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a = Asm()
    call = b"\xff\x15"
    lea_rdi, lea_rsi, lea_rdx = b"\x48\x8d\x3d", b"\x48\x8d\x35", b"\x48\x8d\x15"

    a.emit(b"\x48\x83\xec\x08")                                  # sub rsp, 8
    for t, arg in ((T1, 1), (T2, 2)):
        a.rip(lea_rdi, t)
        a.emit(b"\x31\xf6")                                      # xor esi, esi
        a.rip(lea_rdx, "worker")
        a.emit(b"\xb9" + struct.pack("<I", arg))                 # mov ecx, arg
        a.emit(b"\x45\x31\xc0")                                  # xor r8d, r8d
        a.rip(call, GOT[CREATE])
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[LOCK])
    a.label("wait")
    a.rip(b"\x83\x3d", READY, b"\x02")                           # cmp dword [ready], 2
    a.rip(b"\x0f\x83", "ready")                                  # jae ready
    a.rip(lea_rdi, COND)
    a.rip(lea_rsi, MUTEX)
    a.rip(call, GOT[WAIT])
    a.rip(b"\xe9", "wait")                                       # jmp wait
    a.label("ready")
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[UNLOCK])
    for t, ret in ((T1, RET1), (T2, RET2)):
        a.rip(b"\x48\x8b\x3d", t)                                # mov rdi, [t]
        a.rip(lea_rsi, ret)
        a.rip(call, GOT[JOIN])
    a.rip(b"\x8b\x1d", COUNTER)                                  # mov ebx, [counter]
    a.rip(b"\x4c\x8b\x25", RET1)                                 # mov r12, [ret1]
    a.rip(b"\x4c\x8b\x2d", RET2)                                 # mov r13, [ret2]
    a.rip(b"\x44\x8b\x35", READY)                                # mov r14d, [ready]
    a.emit(b"\x48\x83\xc4\x08\xc3")                              # add rsp, 8; ret

    a.label("worker")
    a.emit(b"\x53\x41\x54\x48\x83\xec\x08")                      # push rbx; push r12; sub rsp, 8
    a.emit(b"\x89\xfb")                                          # mov ebx, edi
    a.emit(b"\x41\xbc" + struct.pack("<I", 100))                 # mov r12d, 100
    a.label("loop")
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[LOCK])
    a.rip(b"\x8b\x05", COUNTER)                                  # mov eax, [counter]
    a.emit(b"\x89\x04\x24")                                      # mov [rsp], eax
    a.rip(call, GOT[YIELD])
    a.emit(b"\x8b\x04\x24\xff\xc0")                              # mov eax, [rsp]; inc eax
    a.rip(b"\x89\x05", COUNTER)                                  # mov [counter], eax
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[UNLOCK])
    a.emit(b"\x41\xff\xcc")                                      # dec r12d
    a.rip(b"\x0f\x85", "loop")                                   # jnz loop
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[LOCK])
    a.rip(b"\xff\x05", READY)                                    # inc dword [ready]
    a.rip(lea_rdi, COND)
    a.rip(call, GOT[SIGNAL])
    a.rip(lea_rdi, MUTEX)
    a.rip(call, GOT[UNLOCK])
    a.emit(b"\x6b\xc3\x0a")                                      # imul eax, ebx, 10
    a.emit(b"\x48\x83\xc4\x08\x41\x5c\x5b\xc3")                  # add rsp, 8; pop r12; pop rbx; ret

    write_elf(os.path.join(out, "eboot.bin"), 0xFE10, CODE, a.build(), bytes(0x200),
              libs=[("IMPORT_LIB", 0, "libkernel")], modules=[("NEEDED_MODULE", 0, "libkernel")],
              symbols=[(nid + "#A#A", 0, 2) for nid in IMPORTS],
              jmprel=[(GOT[nid], i + 1) for i, nid in enumerate(IMPORTS)])


if __name__ == "__main__":
    main()
