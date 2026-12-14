"""Lists the PS5 functions KytyPS5 implements, for the web build's import report.

Scans src/libs/*.cpp for LIB_NAME("library", "module") and LIB_FUNC/LIB_OBJECT/LIB_FUNC_IN/
LIB_FUNC_POSIX_KERNEL entries and writes a JSON object mapping each NID to [library, module, C++ function name].

Usage: python3 gen_nid_table.py <kyty src/libs dir> <output.json>
"""

import json
import pathlib
import re
import sys

LIB_NAME = re.compile(r'^\s*LIB_NAME\(\s*"([^"]*)"\s*,\s*"([^"]*)"\s*\)')
LIB_ENTRY = re.compile(r'\bLIB_(?:FUNC|OBJECT)\(\s*"([^"]+)"\s*,\s*([A-Za-z0-9_:<>]+)')
NS_OPEN = re.compile(r'^\s*namespace(?:\s+([A-Za-z0-9_:]+))?\s*\{')
NS_CLOSE = re.compile(r'^\s*\}\s*//\s*namespace\b')
LIB_FUNC_IN = re.compile(r'\bLIB_FUNC_IN\(\s*([A-Za-z0-9_:]+|"[^"]*")\s*,\s*"([^"]+)"\s*,\s*([A-Za-z0-9_:<>]+)')
# libKernel.cpp's LIB_FUNC_POSIX_KERNEL(nid, f) registers f in both Posix and libkernel.
LIB_FUNC_POSIX_KERNEL = re.compile(r'\bLIB_FUNC_POSIX_KERNEL\(\s*"([^"]+)"\s*,\s*([A-Za-z0-9_:<>]+)')


def main():
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    table = {}
    for path in sorted(src.rglob("*.cpp")):
        # LIB_NAME is scoped to the enclosing namespace, and a namespace can be reopened later in
        # the same file, so remember the library per namespace path.
        names, by_ns = [], {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = NS_OPEN.match(line)
            if m:
                names.append(m.group(1) or "<anon>")
                continue
            if NS_CLOSE.match(line) and names:
                names.pop()
                continue
            m = LIB_NAME.match(line)
            if m:
                by_ns["::".join(names)] = (m.group(1), m.group(2))
                continue
            library, module = "", ""
            for depth in range(len(names), -1, -1):
                key = "::".join(names[:depth])
                if key in by_ns:
                    library, module = by_ns[key]
                    break
            m = LIB_FUNC_POSIX_KERNEL.search(line)
            if m:
                table.setdefault(m.group(1), ["Posix", "libkernel", m.group(2)])
                continue
            m = LIB_FUNC_IN.search(line)
            if m:
                lib = m.group(1).strip('"')
                table.setdefault(m.group(2), [lib, module, m.group(3)])
                continue
            m = LIB_ENTRY.search(line)
            if m and library:
                table.setdefault(m.group(1), [library, module, m.group(2)])
    out.write_text(json.dumps(table, sort_keys=True, separators=(",", ":")))
    print(f"{len(table)} implemented NIDs -> {out}")


if __name__ == "__main__":
    main()
