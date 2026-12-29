#!/bin/sh
# Builds check/bench.cu with only the number formats that it uses, which takes seconds, and runs it.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
grep -v '^FORMAT(' cuda/kernels.cu | sed '/^    PROGRAM pick_##name/a\
FORMAT(Q8_0, 8)\
FORMAT(Q5_K, 13)\
FORMAT(IQ2_XXS, 16)\
FORMAT(IQ2_S, 22)\
FORMAT(IQ4_XS, 23)' > build/bench-kernels.cu
"${NVCC:-/opt/cuda/bin/nvcc}" -ccbin g++-15 -O3 -arch="${ARCH:-sm_86}" -std=c++17 -Icuda -DKERNELS='"../build/bench-kernels.cu"' check/bench.cu -o build/bench
build/bench
