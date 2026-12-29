#!/bin/sh
# Builds build/qwen4-marrow and the programs for the card, build/kernels.fatbin and build/kernels-16.fatbin.
# Finds the tools and the kind of card by itself; NVCC, CXX_FOR_CUDA and ARCH (such as sm_89) choose others.
set -eu
cd "$(dirname "$0")"
stop() { echo "build.sh: $1" >&2; exit 1; }
command -v blood >/dev/null || stop "there is no 'blood' in PATH. See https://github.com/anomalyco/blood; this was made with version 0.0.26."
NVCC="${NVCC:-$(command -v nvcc || ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -1 || true)}"
[ -n "$NVCC" ] || stop "there is no 'nvcc'. Install CUDA, or say where it is with NVCC=/path/to/nvcc."
# nvcc refuses a g++ that is newer than it knows.
[ -n "${CXX_FOR_CUDA:-}" ] || CXX_FOR_CUDA=$(command -v g++-15 || command -v g++) || stop "there is no 'g++'."
if [ -z "${ARCH:-}" ]; then
    has=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ') || has=
    ARCH=sm_${has:-86}
fi
echo "for $ARCH, with $NVCC and $CXX_FOR_CUDA"
mkdir -p build
# The programs come twice: for conversations in 8 bits, and in 16.
set -- "$NVCC" -ccbin "$CXX_FOR_CUDA" -O3 -arch="$ARCH" -std=c++17 -fatbin cuda/kernels.cu
"$@" -DCELLS_16 -o build/kernels-16.fatbin & other=$!
"$@" -o build/kernels.fatbin
wait $other
blood build qwen4.main --release -o build/qwen4-marrow
[ -e models.toml ] || { cp models.example.toml models.toml; echo "models.toml is new: write the path of your model file into it"; }
