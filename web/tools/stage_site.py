#!/usr/bin/env python3
"""Copies the built web pages into one folder that any static host can serve.

The run page becomes index.html (the ELF inspector moves to inspector.html). For hosts that serve
only common file types, .mjs modules are renamed .js with their imports updated, and the bundled
test programs (.elf) go into programs.js as base64, which the run page then reads them from.

Usage: python3 web/tools/stage_site.py <build dir, e.g. _Build/web> <out dir>
"""

import base64
import json
import os
import re
import shutil
import sys

PAGES = {"run.html": "index.html", "index.html": "inspector.html", "gpu.html": "gpu.html"}
MODULES = ["gpu_web.mjs", "draw_state.mjs", "audio_web.mjs", "spirv_to_wgsl.mjs"]
FILES = ["kyty_web.js", "kyty_web.wasm", "spirv_to_wgsl.wasm", "kyty_nids.json"]


def rewrite(text):
    for m in MODULES:
        text = text.replace(f"'./{m}'", f"'./{m[:-4]}.js'")
    # Links between the pages.
    text = re.sub(r'href="(run|index)\.html"', lambda g: f'href="{PAGES[g.group(1) + ".html"]}"', text)
    return text


def main():
    build, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for src, dst in PAGES.items():
        with open(os.path.join(build, src), encoding="utf-8") as f:
            text = rewrite(f.read())
        with open(os.path.join(out, dst), "w", encoding="utf-8") as f:
            f.write(text)
    for m in MODULES:
        with open(os.path.join(build, m), encoding="utf-8") as f:
            text = rewrite(f.read())
        with open(os.path.join(out, m[:-4] + ".js"), "w", encoding="utf-8") as f:
            f.write(text)
    for name in FILES:
        shutil.copyfile(os.path.join(build, name), os.path.join(out, name))
    programs = {}
    for name in sorted(n for n in os.listdir(build) if n.endswith(".elf")):
        with open(os.path.join(build, name), "rb") as f:
            programs[name] = base64.b64encode(f.read()).decode()
    with open(os.path.join(out, "programs.js"), "w", encoding="utf-8") as f:
        f.write("// The run page's test programs (.elf), base64. Written by web/tools/stage_site.py.\n")
        f.write("export default " + json.dumps(programs, indent=0) + ";\n")
    index = os.path.join(out, "index.html")
    with open(index, encoding="utf-8") as f:
        text = f.read()
    hook = "const PROGRAM_BUNDLE = null;"
    assert hook in text, "run.html has no PROGRAM_BUNDLE line"
    with open(index, "w", encoding="utf-8") as f:
        f.write(text.replace(hook, "const PROGRAM_BUNDLE = './programs.js';"))
    print(f"Staged {len(os.listdir(out))} files in {out}")


if __name__ == "__main__":
    main()
