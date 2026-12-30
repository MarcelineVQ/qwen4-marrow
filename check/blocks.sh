#!/bin/sh
# Builds check/blocks.cu without the number formats, which takes seconds, and runs it, unless the first argument is "build".
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
grep -v '^FORMAT(' cuda/kernels.cu > build/blocks-kernels.cu
"${NVCC:-/opt/cuda/bin/nvcc}" -ccbin g++-15 -O3 -arch="${ARCH:-sm_86}" -std=c++17 -Icuda -DKERNELS='"../build/blocks-kernels.cu"' check/blocks.cu -o build/blocks
[ "${1:-}" = build ] || build/blocks
