"""Marks an ELF as a PS5-style executable: OS ABI FreeBSD (9) and e_type ET_DYNEXEC (0xfe10)."""

import struct
import sys

path = sys.argv[1]
with open(path, "r+b") as f:
    data = bytearray(f.read())
    if data[:4] != b"\x7fELF" or data[4] != 2:
        sys.exit(f"{path}: not a 64-bit ELF")
    data[7] = 9
    struct.pack_into("<H", data, 16, 0xFE10)
    f.seek(0)
    f.write(data)
