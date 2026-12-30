// Runs programs written for the card on the processor, to check them: all threads of a group in step, each with a stack of its own.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <immintrin.h>
using std::min; using std::max;
#define __device__
#define __global__
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct half { uint16_t v; };
struct alignas(4) half2 { half x, y; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline half __float2half(float f) { return {(uint16_t) _cvtss_sh(f, 0)}; }
static inline float __half2float(half h) { return _cvtsh_ss(h.v); }
static inline half2 __floats2half2_rn(float a, float b) { return {__float2half(a), __float2half(b)}; }
#define rsqrtf(x) (1 / sqrtf(x))
struct Place { int x, y, z; };
extern thread_local Place blockIdx, blockDim, threadIdx;
void turn();                                         // everybody else goes on until they wait too
#define __syncthreads() turn()
struct Warp { int came; long done; uint4 a[32]; uint2 b[32]; float * c[32]; float v[32]; };
extern thread_local Warp warps[64];
static inline float __shfl_xor_sync(unsigned, float v, int o) {
    int t = threadIdx.x; Warp & w = warps[t >> 5];
    w.v[t & 31] = v; turn(); v = w.v[(t & 31) ^ o]; turn(); return v;
}
void product(Warp & w);
// mma.sync m16n8k16: a has rows g and g + 8, b column g, c rows g and g + 8, with g = lane / 4, and f = lane % 4 says which two numbers.
static inline void tile_multiply(float * c, uint4 a, uint2 b) {
    int t = threadIdx.x, l = t & 31; Warp & w = warps[t >> 5]; long was = w.done;
    w.a[l] = a; w.b[l] = b; w.c[l] = c;
    if (++w.came == 32) { product(w); w.came = 0; w.done++; was = w.done - 1; }
    turn();
    if (w.done != was + 1) { fprintf(stderr, "threads of a warp are not in step\n"); abort(); }
}
struct Args { uint64_t a[16]; };
#define F(i) ((float *) p.a[i])
#define N(i) ((int) p.a[i])
#define PROGRAM extern "C" void
#define TID ((int) threadIdx.x)
static inline float bf16(uint16_t v) { uint32_t b = (uint32_t) v << 16; float f; memcpy(&f, &b, 4); return f; }
static inline float warp_sum(float v) { for (int o = 16; o; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); } return v; }
static inline float group_sum(float v, float * s) {
    v = warp_sum(v);
    if ((TID & 31) == 0) { s[TID >> 5] = v; }
    __syncthreads();
    v = 0;
    for (int i = 0; i < (int) blockDim.x / 32; i++) { v += s[i]; }
    __syncthreads();
    return v;
}
