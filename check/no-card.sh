#!/bin/sh
# Checks the picture programs on the processor, without a graphics card: each alone against plain sums, with threads in both orders.
# With a picture part and a picture also the whole program (minutes, so take a small picture): check/no-card.sh [PICTURE_PART.gguf PICTURE]
set -eu
here=$(cd "$(dirname "$0")/.."; pwd); out=$here/build/no-card; mkdir -p "$out"; cd "$here/check/no-card"
printf '#include "card.h"\n#include "%s/cuda/picture.h"\n' "$here" > "$out/programs.cc"
flags="-std=c++20 -O3 -march=haswell -fopenmp -fno-strict-aliasing -I."
${CXX:-g++} $flags -ftls-model=initial-exec -fPIC -shared -Wl,-soname,libcuda.so.1 -o "$out/libcuda.so.1" card.cc "$out/programs.cc"
${CXX:-g++} $flags -o "$out/each" each.cc -L"$out" -l:libcuda.so.1
export LD_LIBRARY_PATH="$out" OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
for o in forth back; do echo "threads $o"; ORDER=$o "$out/each"; done
if [ $# = 2 ]; then cd "$here"; python3 check/pictures.py "$1" "$2"; fi
