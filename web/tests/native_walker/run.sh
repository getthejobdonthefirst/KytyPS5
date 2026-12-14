#!/bin/sh
# Builds KytyPS5's own SRT walker tests natively against the browser walker
# (web/src/srt_walker_web.cpp) instead of the x86 one, and runs them.
#
# Usage: web/tests/native_walker/run.sh [build-dir]
set -e
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:-/tmp/kyty_native_walker}
mkdir -p "$out/tests"
here="$root/web/tests/native_walker"
# The tests include "SrtWalkerTestMemory.h" from their own directory; build copies whose
# FakeGuestMemory uses the web walker's reader.
python3 - "$root/tests/SrtWalkerTestMemory.h" "$here/fake_guest_memory.h" "$out/tests/SrtWalkerTestMemory.h" <<'PY'
import re, sys
src, fake, dst = sys.argv[1:]
text = open(src).read()
start = text.index('class FakeGuestMemory {')
end = text.index('\n};\n', start) + 4
text = text[:start] + open(fake).read() + text[end:]
open(dst, 'w').write(text)
PY
R=$root/src/graphics/shader/recompiler
CXX=${CXX:-clang++}
FLAGS="-std=c++23 -O1 -g -w -DFMT_HEADER_ONLY -I$root/web/shims -I$root/web/src -I$root/src \
 -I$root/3rdparty/fmt/include -I$root/3rdparty/magic_enum/include -I$root/3rdparty/magic_enum/include/magic_enum \
 -I$root/3rdparty/SPIRV-Headers/include -I$root/3rdparty/xxHash -I$root/web/include"
common="$root/src/graphics/guest_gpu/gpu_format.cpp $root/web/src/srt_walker_web.cpp $here/stubs.cpp $R/ir/passes/ResourceMaterialization.cpp"
build() {
  name=$1; shift
  cp "$root/tests/$name.cpp" "$out/tests/$name.cpp"
  echo "building $name"
  $CXX $FLAGS -o "$out/$name" "$out/tests/$name.cpp" $common "$@"
}
build ResourceMaterializationTests
build ScalarProvenanceTests $R/ir/passes/ReadLaneElimination.cpp
build ResourceTrackingTests $root/src/graphics/shader/shaderPixelParameter.cpp \
  $R/ir/passes/ResourceTracking.cpp $R/ir/passes/ShaderInfoCollection.cpp
for t in ResourceMaterializationTests ScalarProvenanceTests ResourceTrackingTests; do
  echo "== $t"
  "$out/$t" | tail -3
done
