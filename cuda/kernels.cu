// The programs that run on an NVIDIA card. Every one takes the same thing: up to 16 numbers of 64 bits, most of them addresses on the
// card. Vectors are F32, one token after the other.
#include <cstdint>
#include <type_traits>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml/ggml-common.h" // the tables and layouts of the GGUF number formats (llama.cpp, MIT)
#include "codes.h"

struct Args { uint64_t a[16]; };
#define F(i) ((float *) p.a[i])
#define N(i) ((int) p.a[i])
#define PROGRAM extern "C" __global__ void
#define TID ((int) threadIdx.x)

static __device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
static __device__ __forceinline__ float f16(const void * p) { return __half2float(*(const half *) p); }
static __device__ __forceinline__ float bf16(uint16_t v) { uint32_t b = (uint32_t) v << 16; float f; memcpy(&f, &b, 4); return f; }

// Sum over the 32 threads of a warp.
static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); }
    return v;
}
// Sum over all threads of a group; `s` is shared, one place per warp.
static __device__ __forceinline__ float group_sum(float v, float * s) {
    v = warp_sum(v);
    if ((TID & 31) == 0) { s[TID >> 5] = v; }
    __syncthreads();
    v = 0;
    for (int i = 0; i < (int) blockDim.x / 32; i++) { v += s[i]; }
    __syncthreads();
    return v;
}

// ---- Number formats: `at(b, i)` is weight `i` of block `b`. `eight(b, g, v)` gives weights 8g to 8g + 7 of 256 that start at block `b`;
// the formats that most of the model is in have a faster one of their own.

template <class T> struct Slow {
    static const bool is_whole = false;
    static __device__ __forceinline__ void eight(const uint8_t * b, int g, float * v) {
        b += g * 8 / T::size * T::bytes;
        #pragma unroll
        for (int i = 0; i < 8; i++) { v[i] = T::at(b, g * 8 % T::size + i); }
    }
};
// 4 bytes, of which only the first needs to be at an even address.
static __device__ __forceinline__ uint32_t word(const uint8_t * p) { return ((const uint16_t *) p)[0] | (uint32_t) ((const uint16_t *) p)[1] << 16; }
static __device__ __forceinline__ float signed_byte(uint32_t w, int i) { return (float) (int8_t) (w >> 8 * i); }
// The values of 4 codes of IQ4, one in each byte: both halves of the table are looked up, and bit 3 of the code picks one.
static __device__ __forceinline__ uint32_t iq4_values(uint32_t codes) {
    uint32_t c = codes & 0x07070707;
    c |= c >> 4; c = (c & 0xff) | (c >> 8 & 0xff00);
    uint32_t low = __byte_perm(0xbfad9881, 0xf6eaddcf, c), high = __byte_perm(0x26190d01, 0x71594535, c), pick = (codes >> 3 & 0x01010101) * 255;
    return (high & pick) | (low & ~pick);
}

struct F32 : Slow<F32> {
    static const int size = 32, bytes = 128;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) { return ((const float *) b)[i]; }
};
struct BF16 : Slow<BF16> {
    static const int size = 32, bytes = 64;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) { return bf16(((const uint16_t *) b)[i]); }
};
// Formats of whole numbers from -127 to 127 times a scale. `whole` gives 8 of them, their scale, and what comes off each weight after that.
// The scale is the same for 32 columns, or for 16 if there are 2 `parts`; `lows` says whether anything comes off.
// For a few tokens there are also `scales`, the scale of each half of the 32 weights of part `t`, and `tile`: weights 8f to 8f + 7 of them.
// If a format is `woven`, these are 4f, 4f + 16, 4f + 1, 4f + 17, 4f + 2, 4f + 18, 4f + 3, 4f + 19. With 2 `sums`, a weight is a sum. `few_cols` columns
// at a time in groups of `few_warps` are fastest, by measurement.
template <class T> struct Whole {
    static const bool is_whole = true, woven = false;
    static const int sums = 1, few_cols = 2048, few_warps = 8, ahead_cols = 0;
    static __device__ __forceinline__ void eight(const uint8_t * b, int g, float * v) {
        uint32_t q[2];
        float d, low = 0;
        T::whole(b, g, q, d, low);
        #pragma unroll
        for (int i = 0; i < 8; i++) { v[i] = d * signed_byte(q[i >> 2], i & 3) - low; }
    }
};
// Eight signs from the 7 that these formats keep: the number of minus signs is even. A calculation, as each look at a table in memory takes its turn.
static __device__ __forceinline__ uint32_t even_signs(uint32_t v) { v &= 127; return v | (__popc(v) & 1) << 7; }
// 8 numbers above 0, of which those with a bit in `signs` turn negative.
static __device__ __forceinline__ void with_signs(uint32_t * q, const uint32_t * v, uint32_t signs) {
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        uint32_t ones = (signs >> 4 * h & 15) * 0x00204081u & 0x01010101u;
        q[h] = (v[h] ^ ones * 255) + ones;
    }
}
// 4 numbers above 0, of which those with a bit in the lowest 4 of `signs` turn negative.
static __device__ __forceinline__ uint32_t signed_four(uint32_t v, uint32_t signs) {
    uint32_t ones = (signs & 15) * 0x00204081u & 0x01010101u;
    return (v ^ ones * 255) + ones;
}
struct Q8_0 : Whole<Q8_0> {
    static const int size = 32, bytes = 34;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) { return f16(b) * (float) ((const int8_t *) b)[2 + i]; }
    static const int parts = 1, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        b += (g >> 2) * bytes;
        d = f16(b);
        q[0] = word(b + 2 + (g & 3) * 8); q[1] = word(b + 6 + (g & 3) * 8);
    }
    static const int few_cols = 512, few_warps = 4, ahead_cols = 512;
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        d[0] = f16(b + t * bytes);
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        a[0][0] = word(b + t * bytes + 2 + f * 8); a[0][1] = word(b + t * bytes + 6 + f * 8);
    }
};
// The scale and minimum of sub-block `j` of 32 weights, for Q4_K and Q5_K.
static __device__ __forceinline__ void scale_min(const uint8_t * q, int j, int & s, int & m) {
    if (j < 4) { s = q[j] & 63; m = q[j + 4] & 63; }
    else { s = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
struct Q4_K : Whole<Q4_K> {
    static const int size = 256, bytes = 144;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int j = i >> 5, s, m;
        scale_min(b + 4, j, s, m);
        int q = (b[16 + (j >> 1) * 32 + (i & 31)] >> (4 * (j & 1))) & 15;
        return f16(b) * s * q - f16(b + 2) * m;
    }
    static const int parts = 1, lows = 1;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int j = g >> 2, s, m;
        scale_min(b + 4, j, s, m);
        d = f16(b) * s; low = f16(b + 2) * m;
        const uint32_t * four = (const uint32_t *) (b + 16 + (j >> 1) * 32 + (g & 3) * 8);
        #pragma unroll
        for (int h = 0; h < 2; h++) { q[h] = four[h] >> 4 * (j & 1) & 0x0f0f0f0f; }
    }
    static const int few_cols = 512, few_warps = 4;
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        int s, m;
        scale_min(b + 4, t, s, m);
        d[0] = f16(b) * s; low = f16(b + 2) * m;
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        const uint32_t * four = (const uint32_t *) (b + 16 + (t >> 1) * 32) + f * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) { a[0][h] = four[h] >> 4 * (t & 1) & 0x0f0f0f0f; }
    }
};
struct Q5_K : Whole<Q5_K> {
    static const int size = 256, bytes = 176;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int j = i >> 5, l = i & 31, s, m;
        scale_min(b + 4, j, s, m);
        int q = ((b[48 + (j >> 1) * 32 + l] >> (4 * (j & 1))) & 15) | (((b[16 + l] >> j) & 1) << 4);
        return f16(b) * s * q - f16(b + 2) * m;
    }
    static const int parts = 1, lows = 1;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int j = g >> 2, l = (g & 3) * 8, s, m;
        scale_min(b + 4, j, s, m);
        d = f16(b) * s; low = f16(b + 2) * m;
        const uint32_t * four = (const uint32_t *) (b + 48 + (j >> 1) * 32 + l), * high = (const uint32_t *) (b + 16 + l);
        #pragma unroll
        for (int h = 0; h < 2; h++) { q[h] = (four[h] >> 4 * (j & 1) & 0x0f0f0f0f) | (high[h] >> j & 0x01010101) << 4; }
    }
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        int s, m;
        scale_min(b + 4, t, s, m);
        d[0] = f16(b) * s; low = f16(b + 2) * m;
    }
    static const int few_cols = 512, few_warps = 4, ahead_cols = 256;
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        const uint32_t * four = (const uint32_t *) (b + 48 + (t >> 1) * 32) + f * 2, * high = (const uint32_t *) (b + 16) + f * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) { a[0][h] = (four[h] >> 4 * (t & 1) & 0x0f0f0f0f) | (high[h] >> t & 0x01010101) << 4; }
    }
};
struct Q6_K : Slow<Q6_K> {
    static const int size = 256, bytes = 210;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int half = i >> 7, r = i & 127, part = r >> 5, l = r & 31;
        int lo = (b[half * 64 + (part & 1) * 32 + l] >> (part & 2 ? 4 : 0)) & 15;
        int hi = (b[128 + half * 32 + l] >> (2 * part)) & 3;
        return f16(b + 208) * (float) ((const int8_t *) b)[192 + (i >> 4)] * (float) ((lo | hi << 4) - 32);
    }
};
static __device__ __forceinline__ float signed_if(int negative, float v) { return negative ? -v : v; }
struct IQ2_XXS : Whole<IQ2_XXS> {
    static const int size = 256, bytes = 66;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        const uint16_t * q = (const uint16_t *) (b + 2) + (i >> 5) * 4;
        int l = (i >> 3) & 3, j = i & 7;
        uint32_t rest = q[2] | (uint32_t) q[3] << 16;
        int grid = ((const uint8_t *) q)[l];
        return signed_if(ksigns_iq2xs[(rest >> 7 * l) & 127] >> j & 1, f16(b) * (0.5f + (rest >> 28)) * 0.25f * ((const uint8_t *) &iq2xxs_grid[grid])[j]);
    }
    static const int parts = 1, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        const uint16_t * n = (const uint16_t *) (b + 2) + (g >> 2) * 4;
        uint32_t rest = n[2] | (uint32_t) n[3] << 16;
        d = f16(b) * (0.5f + (rest >> 28)) * 0.25f;
        with_signs(q, (const uint32_t *) &iq2xxs_grid[((const uint8_t *) n)[g & 3]], even_signs(rest >> 7 * (g & 3)));
    }
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        d[0] = f16(b) * (0.5f + (b[2 + t * 8 + 7] >> 4)) * 0.25f;
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        const uint8_t * n = b + 2 + t * 8;
        uint32_t signs = even_signs(word(n + 4) >> 7 * f);
        uint2 v = *(const uint2 *) &iq2xxs_grid[n[f]];
        a[0][0] = signed_four(v.x, signs); a[0][1] = signed_four(v.y, signs >> 4);
    }
};
struct IQ2_XS : Whole<IQ2_XS> {
    static const int size = 256, bytes = 74;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int q = ((const uint16_t *) (b + 2))[i >> 3], j = i & 7;
        int s = (b[66 + (i >> 5)] >> ((i >> 4 & 1) * 4)) & 15;
        return signed_if(ksigns_iq2xs[q >> 9] >> j & 1, f16(b) * (0.5f + s) * 0.25f * ((const uint8_t *) &iq2xs_grid[q & 511])[j]);
    }
    static const int parts = 2, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int n = ((const uint16_t *) (b + 2))[g];
        d = f16(b) * (0.5f + (b[66 + (g >> 2)] >> (g >> 1 & 1) * 4 & 15)) * 0.25f;
        with_signs(q, (const uint32_t *) &iq2xs_grid[n & 511], even_signs(n >> 9));
    }
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        int s = b[66 + t];
        float by = f16(b) * 0.25f;
        d[0] = by * (0.5f + (s & 15)); d[1] = by * (0.5f + (s >> 4));
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        uint32_t n = ((const uint16_t *) (b + 2))[t * 4 + f], signs = even_signs(n >> 9);
        uint2 v = *(const uint2 *) &iq2xs_grid[n & 511];
        a[0][0] = signed_four(v.x, signs); a[0][1] = signed_four(v.y, signs >> 4);
    }
};
struct IQ2_S : Whole<IQ2_S> {
    static const int size = 256, bytes = 82;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int g = i >> 3, l = g & 3, j = i & 7, t = i >> 5;
        int s = (b[74 + t] >> ((i >> 4 & 1) * 4)) & 15;
        int grid = b[2 + g] | ((b[66 + t] >> 2 * l) & 3) << 8;
        return signed_if(b[34 + g] >> j & 1, f16(b) * (0.5f + s) * 0.25f * ((const uint8_t *) &iq2s_grid[grid])[j]);
    }
    static const int parts = 2, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int t = g >> 2;
        d = f16(b) * (0.5f + (b[74 + t] >> (g >> 1 & 1) * 4 & 15)) * 0.25f;
        with_signs(q, (const uint32_t *) &iq2s_grid[b[2 + g] | (b[66 + t] >> 2 * (g & 3) & 3) << 8], b[34 + g]);
    }
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        int s = b[74 + t];
        float by = f16(b) * 0.25f;
        d[0] = by * (0.5f + (s & 15)); d[1] = by * (0.5f + (s >> 4));
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        uint32_t signs = b[34 + t * 4 + f];
        uint2 v = *(const uint2 *) &iq2s_grid[b[2 + t * 4 + f] | (b[66 + t] >> 2 * f & 3) << 8];
        a[0][0] = signed_four(v.x, signs); a[0][1] = signed_four(v.y, signs >> 4);
    }
};
struct IQ3_S : Whole<IQ3_S> {
    static const int size = 256, bytes = 110, ahead_cols = 1024;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int g = i >> 2, t = i >> 5;
        int s = (b[106 + (t >> 1)] >> (4 * (t & 1))) & 15;
        int grid = b[2 + g] | ((b[66 + t] >> (g & 7)) & 1) << 8;
        return signed_if(b[74 + (i >> 3)] >> (i & 7) & 1, f16(b) * (1 + 2 * s) * ((const uint8_t *) &iq3s_grid[grid])[i & 3]);
    }
    static const int parts = 1, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int t = g >> 2, high = b[66 + t] >> 2 * (g & 3);
        d = f16(b) * (1 + 2 * (b[106 + (t >> 1)] >> 4 * (t & 1) & 15));
        uint32_t n[2] = {*(const uint32_t *) &iq3s_grid[b[2 + 2 * g] | (high & 1) << 8], *(const uint32_t *) &iq3s_grid[b[3 + 2 * g] | (high >> 1 & 1) << 8]};
        with_signs(q, n, b[74 + g]);
    }
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        d[0] = f16(b) * (1 + 2 * (b[106 + (t >> 1)] >> 4 * (t & 1) & 15));
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        uint32_t high = b[66 + t] >> 2 * f, signs = b[74 + t * 4 + f];
        a[0][0] = signed_four(((const uint32_t *) iq3s_grid)[b[2 + t * 8 + f * 2] | (high & 1) << 8], signs);
        a[0][1] = signed_four(((const uint32_t *) iq3s_grid)[b[3 + t * 8 + f * 2] | (high & 2) << 7], signs >> 4);
    }
};
struct IQ4_XS : Whole<IQ4_XS> {
    static const int size = 256, bytes = 136;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) {
        int t = i >> 5, l = i & 31;
        int high = *(const uint16_t *) (b + 2);
        int s = ((b[4 + (t >> 1)] >> (4 * (t & 1))) & 15) | ((high >> 2 * t) & 3) << 4;
        return f16(b) * (s - 32) * kvalues_iq4nl[(b[8 + t * 16 + (l & 15)] >> (l >> 4) * 4) & 15];
    }
    static const int parts = 1, lows = 0;
    static __device__ __forceinline__ void whole(const uint8_t * b, int g, uint32_t * q, float & d, float & low) {
        int t = g >> 2, high = *(const uint16_t *) (b + 2);
        d = f16(b) * ((((b[4 + (t >> 1)] >> 4 * (t & 1)) & 15) | (high >> 2 * t & 3) << 4) - 32);
        const uint32_t * n = (const uint32_t *) (b + 8 + t * 16 + (g & 1) * 8);
        #pragma unroll
        for (int h = 0; h < 2; h++) { q[h] = iq4_values(n[h] >> 4 * (g >> 1 & 1) & 0x0f0f0f0f); }
    }
    static const bool woven = true;
    static const int sums = 2, few_cols = 1024, few_warps = 8, ahead_cols = 1024;
    static __device__ __forceinline__ void scales(const uint8_t * b, int t, float * d, float & low) {
        d[0] = f16(b) * ((((b[4 + (t >> 1)] >> 4 * (t & 1)) & 15) | (*(const uint16_t *) (b + 2) >> 2 * t & 3) << 4) - 32);
    }
    static __device__ __forceinline__ void tile(const uint8_t * b, int t, int f, uint32_t (* a)[2]) {
        // `prmt` looks up 4 codes at once, but of 8 values. Where bit 3 of a code is set, it gives the sign of a value instead: -1 from the lower half of
        // the table, whose values are all below 0, and with that bit turned around 0 from the upper half. So the upper half has 1 more, and both are added.
        uint32_t w = ((const uint32_t *) (b + 8 + t * 16))[f];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint32_t c = w >> 16 * h;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[0][h]) : "r"(0xbfad9881), "r"(0xf6eaddcf), "r"(c));
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[1][h]) : "r"(0x271a0e02), "r"(0x725a4636), "r"(c ^ 0x8888));
        }
    }
};

struct IQ4_NL : Slow<IQ4_NL> {
    static const int size = 32, bytes = 18;
    static __device__ __forceinline__ float at(const uint8_t * b, int i) { return f16(b) * kvalues_iq4nl[(b[2 + (i & 15)] >> (i >> 4) * 4) & 15]; }
};

// ---- Matrices

// y = W x for COUNT tokens, 1 to 8: a warp works out WARP_ROWS rows, so that it has to read x only once for all of them; past the last row, that one again. The columns are a
// multiple of 256. Each sum is made in the same order whatever COUNT is. `block` is the number of the group.
template <class T, int COUNT, int WARP_ROWS>
static __device__ __forceinline__ void multiply_rows(float * y, const uint8_t * w, const float * x, int rows, int cols, int block) {
    int row = (block * 4 + (TID >> 5)) * WARP_ROWS, lane = TID & 31, some = min(rows - row, WARP_ROWS);
    if (some <= 0) { return; }
    int64_t line = (int64_t) (cols / T::size) * T::bytes;
    w += row * line;
    float sum[COUNT][WARP_ROWS] = {{0}};
    for (int c = 0; c < cols; c += 256) {
        float v[WARP_ROWS][8];
        #pragma unroll
        for (int r = 0; r < WARP_ROWS; r++) { T::eight(w + min(r, some - 1) * line + (c / T::size) * T::bytes, lane, v[r]); }
        #pragma unroll
        for (int t = 0; t < COUNT; t++) {
            int64_t at = (int64_t) t * cols + c + lane * 8;
            const float4 * from = (const float4 *) (x + at);
            float4 a = from[0], b = from[1];
            #pragma unroll
            for (int r = 0; r < WARP_ROWS; r++) {
                sum[t][r] += v[r][0] * a.x + v[r][1] * a.y + v[r][2] * a.z + v[r][3] * a.w + v[r][4] * b.x + v[r][5] * b.y + v[r][6] * b.z + v[r][7] * b.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < COUNT; t++) {
        #pragma unroll
        for (int r = 0; r < WARP_ROWS; r++) {
            float all = warp_sum(sum[t][r]);
            if (lane == 0 && r < some) { y[(int64_t) t * rows + row + r] = all; }
        }
    }
}

// Two rows for a warp are faster, but not if that leaves too few groups for the whole card. `rows_each` of `model.blood` chooses in the same way.
template <class T, int COUNT = 1>
static __device__ __forceinline__ void multiply(float * y, const uint8_t * w, const float * x, int rows, int cols, int block) {
    if (rows >= 1024) { multiply_rows<T, COUNT, 2>(y, w, x, rows, cols, block); } else { multiply_rows<T, COUNT, 1>(y, w, x, rows, cols, block); }
}
// Calls `f` with the number of tokens as a type, 1 to 8.
template <class F> static __device__ __forceinline__ void with_count(int n, F f) {
    switch (n) {
        case 1: f(std::integral_constant<int, 1>()); break; case 2: f(std::integral_constant<int, 2>()); break; case 3: f(std::integral_constant<int, 3>()); break;
        case 4: f(std::integral_constant<int, 4>()); break; case 5: f(std::integral_constant<int, 5>()); break; case 6: f(std::integral_constant<int, 6>()); break;
        case 7: f(std::integral_constant<int, 7>()); break; case 8: f(std::integral_constant<int, 8>()); break;
    }
}

// The same for up to 128 tokens at once, with the card's tensor cores: units that multiply a tile of 16 x 16 by one of 16 x 8. They take
// 16-bit numbers and add up in 32 bits. Rounding to 16 bits is off by 3e-4 a layer, which grows to 7e-2 over all layers, so each number is
// a rounded one and a rest: W x = round(W) round(x) + round(W) rest(x) + rest(W) round(x). NVIDIA's PTX manual, "Matrix Fragments for mma.m16n8k16", says which lane has which numbers.
#define TILE_ROWS 128
#define TILE_TOKENS 128
#define TILE_COLS 32
// Two numbers as 16-bit ones, and in `rest` what that rounds off, which are 16-bit numbers too.
static __device__ __forceinline__ uint32_t two_halves(float a, float b, uint32_t * rest) {
    half2 h = __floats2half2_rn(a, b), l = __floats2half2_rn(a - __low2float(h), b - __high2float(h));
    uint32_t u;
    memcpy(&u, &h, 4); memcpy(rest, &l, 4);
    return u;
}
static __device__ __forceinline__ void tile_multiply(float * c, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
// Token `t` is row `first + t` of y, and that of x too, or row `from[t]` of x.
template <class T> static __device__ __forceinline__ void multiply_tiles(float * y, const uint8_t * w, const float * x, int rows, int cols, const uint32_t * from_rows, int first, int count, int nth = blockIdx.x) {
    __shared__ uint4 ws[2][TILE_ROWS / 16][TILE_COLS / 16][32];
    __shared__ uint2 xs[2][TILE_TOKENS / 8][TILE_COLS / 16][32];
    int row0 = nth * TILE_ROWS, lane = TID & 31, warp = TID >> 5, tiles = (count + 7) / 8;
    float sum[TILE_TOKENS / 8][4] = {{0}};
    if (row0 + warp * 16 >= rows) { tiles = 0; }
    for (int c = 0; c < cols; c += TILE_COLS) {
        // Each thread unpacks 8 weights at a time, and lays them out for the lanes that will want them.
        for (int i = TID; i < TILE_ROWS * TILE_COLS / 8; i += 256) {
            int r = i / (TILE_COLS / 8), k = i % (TILE_COLS / 8), row = row0 + r;
            float v[8] = {0};
            if (row < rows) { T::eight(w + ((int64_t) row * cols + (c & ~255)) / T::size * T::bytes, (c & 255) / 8 + k, v); }
            uint4 * to = ws[0][r / 16][k / 2] + (r & 7) * 4, * rest = ws[1][r / 16][k / 2] + (r & 7) * 4;
            #pragma unroll
            for (int h = 0; h < 4; h++) { int at = (k & 1) * 2 + (r >> 3 & 1); ((uint32_t *) (to + h))[at] = two_halves(v[2 * h], v[2 * h + 1], (uint32_t *) (rest + h) + at); }
        }
        for (int i = TID; i < (count + 7) / 8 * TILE_COLS; i += 256) {
            int t = i / (TILE_COLS / 8), k = i % (TILE_COLS / 8);
            float v[8] = {0};
            if (t < count) {
                const float4 * from = (const float4 *) (x + (int64_t) (from_rows ? (int) from_rows[t] : first + t) * cols + c + k * 8);
                float4 p = from[0], q = from[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint2 * to = xs[0][t / 8][k / 2] + (t & 7) * 4, * rest = xs[1][t / 8][k / 2] + (t & 7) * 4;
            #pragma unroll
            for (int h = 0; h < 4; h++) { ((uint32_t *) (to + h))[k & 1] = two_halves(v[2 * h], v[2 * h + 1], (uint32_t *) (rest + h) + (k & 1)); }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE_COLS / 16; k++) {
            uint4 a = ws[0][warp][k][lane], a_rest = ws[1][warp][k][lane];
            #pragma unroll
            for (int t = 0; t < TILE_TOKENS / 8; t++) {
                if (t < tiles) {
                    uint2 b = xs[0][t][k][lane];
                    tile_multiply(sum[t], a_rest, b);
                    tile_multiply(sum[t], a, xs[1][t][k][lane]);
                    tile_multiply(sum[t], a, b);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < TILE_TOKENS / 8; t++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int token = t * 8 + (lane & 3) * 2 + (i & 1), row = row0 + warp * 16 + (lane >> 2) + (i >> 1) * 8;
            if (t < tiles && token < count && row < rows) { y[(int64_t) (first + token) * rows + row] = sum[t][i]; }
        }
    }
}
// Puts 8 numbers of a row of digits at `to`: those from 8k on of its block of 32. `most` and `all` are the biggest and the sum of the 8.
static __device__ __forceinline__ void put_digits(uint8_t * to, int cols, int block, int k, const float * v, float most, float all, int order) {
    #pragma unroll
    for (int o = 1; o < 4; o <<= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, o)); all += __shfl_xor_sync(~0u, all, o); }
    float by = most > 0 ? 32512 / most : 0;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        uint32_t high = 0, small = 0;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int number = __float2int_rn(v[h * 4 + n] * by), top = (number + 128) >> 8;
            if (order) {
                int at = k * 8 + h * 4 + n, l = at & 15;
                uint8_t * one = to + block * 64 + (order == 1 ? at : (l >> 2) * 8 + (l >> 1 & 1) * 4 + (l & 1) * 2 + (at >> 4));
                one[0] = top; one[32] = number;
                continue;
            }
            high |= (uint32_t) (top & 255) << 8 * n;
            small |= (uint32_t) (number & 255) << 8 * n;
        }
        if (order) { continue; }
        uint32_t * at = (uint32_t *) (to + block * 64) + ((2 * k + h) & 3) * 2 + (k >> 1);
        at[0] = high; at[8] = small;
    }
    if (k == 0) { ((float *) (to + cols * 2))[block] = most / 32512; ((float *) (to + cols * 2))[cols / 32 + block] = all; }
}
// The same for formats of whole numbers. The tensor cores multiply those of 8 bits twice as fast as 16-bit numbers. The weights are that
// already, and `digits` makes x that: each 32 numbers get a scale and become 16 bits, which are two digits of 8. For every row of x there are
// 64 bytes for each 32 numbers, first digits first, in the order in which lanes want them; then their scales, and then their sums.
#define DIGITS(cols) ((cols) / 32 * 72)
// 0 where to, 1 x, 2 columns, 3 rows, 4 what x is the gate for, or 0, 5 the order: 0 for many tokens, for a few 1, or 2 if the format is `woven`,
// 6 where to put them in another order too, or 0, 7 that order. Groups: columns * rows / 2048, 256 threads.
static __device__ __forceinline__ void digits_of(Args p, int block) {
    int64_t i = (int64_t) block * 256 + TID;
    int cols = N(2), row = i / (cols / 8), c = i % (cols / 8);
    if (row >= N(3)) { return; }
    const float * x = F(1) + i * 8;
    uint8_t * to = (uint8_t *) p.a[0] + (int64_t) row * DIGITS(cols);
    float v[8], most = 0, all = 0;
    #pragma unroll
    for (int n = 0; n < 8; n++) { v[n] = p.a[4] ? silu(x[n]) * F(4)[i * 8 + n] : x[n]; most = fmaxf(most, fabsf(v[n])); all += v[n]; }
    put_digits(to, cols, c >> 2, c & 3, v, most, all, p.a[5]);
    if (p.a[6]) { put_digits((uint8_t *) p.a[6] + (int64_t) row * DIGITS(cols), cols, c >> 2, c & 3, v, most, all, p.a[7]); }
}
PROGRAM digits(Args p) { digits_of(p, blockIdx.x); }
static __device__ __forceinline__ void tile_multiply_whole(int * c, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
// One of 4, without an array: a thread that chooses by its own number would put that into slow memory.
template <class V> static __device__ __forceinline__ V pick_of(int i, V a, V b, V c, V d) { return i < 2 ? (i ? b : a) : (i == 3 ? d : c); }
// Copies 16 bytes from the card's memory to that of the group while the thread goes on. They are there after `cp.async.wait_group 0` and a barrier.
static __device__ __forceinline__ void copy_later(uint4 * to, const uint4 * from) {
    uint32_t at; asm("{ .reg .u64 p; cvta.to.shared.u64 p, %1; cvt.u32.u64 %0, p; }" : "=r"(at) : "l"(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(at), "l"(from));
}
// The same for 1 to 8 tokens: two digits of 4 tokens are the 8 columns of a tile, so 4 cost no more than one, and 8 are two tiles with the same weights. `x` has the digits, and token t those of
// row `xs` of them, or none if that is negative; its results go to row `ys` of y. A group works out 16 rows, COLS columns at a time, of which each of
// its warps takes a part, or, if it is TALL, 16 rows for each warp, which then takes all of the columns. The weights come to shared memory first, as threads that want pieces of many rows would wait for memory much longer.
template <class T, int COLS, int WARPS, bool TALL, bool AHEAD> static __device__ __forceinline__ void few_columns(float * y, const uint8_t * w, const uint8_t * x, const int4 * ys, const int4 * xs, int sets, int rows, int cols, int block, int begin, int end) {
    const int WIDE = COLS / T::size * T::bytes, PIECES = WIDE / 16 + (WIDE % 16 != 0) * 2, STEPS = COLS / 32 / (TALL ? 1 : WARPS), ROWS = TALL ? 16 * WARPS : 16;
    __shared__ uint4 raws[AHEAD ? 2 : 1][ROWS][PIECES];
    __shared__ float scale[T::parts + T::lows][ROWS][COLS / 32], part[WARPS][32][4];
    int lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3, row = block * ROWS, first = TALL ? 0 : warp * STEPS, top = TALL ? warp * 16 + g : g;
    int64_t line = (int64_t) (cols / T::size) * T::bytes;
    // This lane has weights of rows g and g + 8, digits of token g / 2, and gets results of token f.
    int mine[2], his[2], to[2];
    const uint2 * digits[2];
    const float * by[2];
    float sum[2][2] = {{0, 0}, {0, 0}};
    #pragma unroll
    for (int e = 0; e < 2; e++) {
        mine[e] = his[e] = to[e] = -1;
        if (e < sets) {
            mine[e] = pick_of(g >> 1, xs[e].x, xs[e].y, xs[e].z, xs[e].w); his[e] = pick_of(f, xs[e].x, xs[e].y, xs[e].z, xs[e].w); to[e] = pick_of(f, ys[e].x, ys[e].y, ys[e].z, ys[e].w);
        }
        digits[e] = (const uint2 *) (x + (int64_t) max(mine[e], 0) * DIGITS(cols) + first * 64 + begin * 2) + (g & 1) * 4 + f;
        by[e] = (const float *) (x + (int64_t) max(his[e], 0) * DIGITS(cols) + cols * 2) + first + begin / 32;
    }
    // Rows of few columns don't start at a multiple of 16; what is in front of them comes along.
    #define ROW(c, r) (w + (c) / T::size * T::bytes + min(row + (r), rows - 1) * line)
    #define SKIP(c, r) (WIDE % 16 != 0 ? (int) ((uint64_t) ROW(c, r) & 15) : 0)
    auto fetch = [&](int c, int into) {
        #pragma unroll
        for (int n = 0; n < (ROWS * PIECES + WARPS * 32 - 1) / (WARPS * 32); n++) {
            unsigned i = n * WARPS * 32 + TID, r = i / PIECES, at = i % PIECES;
            if (r < ROWS && (int) at * 16 < WIDE + SKIP(c, r)) {
                const uint4 * from = (const uint4 *) (ROW(c, r) - SKIP(c, r)) + at;
                if constexpr (AHEAD) { copy_later(&raws[into][r][at], from); } else { raws[0][r][at] = *from; }
            }
        }
        if constexpr (AHEAD) { asm volatile("cp.async.commit_group;"); }
    };
    int now = 0;
    if constexpr (AHEAD) { fetch(begin, 0); }
    for (int c0 = begin; c0 < end; c0 += COLS) {
        if constexpr (AHEAD) { asm volatile("cp.async.wait_group 0;"); } else { fetch(c0, 0); }
        __syncthreads();
        const uint4 (* raw)[PIECES] = raws[now];
        if constexpr (AHEAD) { now ^= 1; if (c0 + COLS < end) { fetch(c0 + COLS, now); } }
        #pragma unroll
        for (int n = 0; n < (ROWS * COLS / 32 + WARPS * 32 - 1) / (WARPS * 32); n++) {
            unsigned i = n * WARPS * 32 + TID, r = i / (COLS / 32), t = i % (COLS / 32);
            float d[2], low = 0;
            if (r < ROWS) {
                T::scales((const uint8_t *) raw[r] + SKIP(c0, r) + t / (T::size / 32) * T::bytes, t % (T::size / 32), d, low);
                #pragma unroll
                for (int i = 0; i < T::parts; i++) { scale[i][r][t] = d[i]; }
                if (T::lows) { scale[T::parts][r][t] = low; }
            }
        }
        __syncthreads();
        const uint8_t * b[2] = {(const uint8_t *) raw[top] + SKIP(c0, top), (const uint8_t *) raw[top + 8] + SKIP(c0, top + 8)};
        #pragma unroll 4
        for (int s = 0; s < STEPS; s++) {
            int t = first + s;
            uint32_t a[2][T::sums][2];
            #pragma unroll
            for (int r = 0; r < 2; r++) { T::tile(b[r] + t / (T::size / 32) * T::bytes, t % (T::size / 32), f, a[r]); }
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                if (e == 1 && sets == 1) { break; }
                uint2 v = digits[e][s * 8];
                float x_scale = by[e][s], x_sum = T::lows ? by[e][cols / 32 + s] : 0;
                if (mine[e] < 0) { v.x = v.y = 0; }
                #pragma unroll
                for (int i = 0; i < T::parts; i++) {
                    int n[4] = {0, 0, 0, 0};
                    #pragma unroll
                    for (int j = 0; j < T::sums; j++) {
                        tile_multiply_whole(n, T::parts == 1 || f >> 1 == i ? make_uint4(a[0][j][0], a[1][j][0], a[0][j][1], a[1][j][1]) : make_uint4(0, 0, 0, 0), v);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; r++) { sum[e][r] += (float) (n[r * 2] * 256 + n[r * 2 + 1]) * (scale[i][top + r * 8][t] * x_scale); }
                }
                if (T::lows) {
                    #pragma unroll
                    for (int r = 0; r < 2; r++) { sum[e][r] -= scale[T::parts][top + r * 8][t] * x_sum; }
                }
            }
        }
        if constexpr (!AHEAD) { __syncthreads(); }
        #pragma unroll
        for (int e = 0; e < 2; e++) { digits[e] += COLS / 4; by[e] += COLS / 32; }
    }
    if constexpr (TALL) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = i >> 1, at = row + top + (i & 1) * 8;
            if (to[e] >= 0 && at < rows) { y[(int64_t) to[e] * rows + at] = sum[e][i & 1]; }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) { part[warp][lane][i] = sum[i >> 1][i & 1]; }
        __syncthreads();
        if (warp >= 4) { return; }
        int put = warp >> 1 ? to[1] : to[0], at = row + g + (warp & 1) * 8;
        if (put >= 0 && at < rows) {
            float all = 0;
            #pragma unroll
            for (int i = 0; i < WARPS; i++) { all += part[i][lane][warp]; }
            y[(int64_t) put * rows + at] = all;
        }
    }
}
// NARROW: 512 columns, 128 threads and rows / 64 groups. Otherwise a multiple of 2,048 columns, `few_warps` * 32 threads and rows / 16 groups. They are
// programs of their own, as a group takes the shared memory of all that is in its program, and the more groups fit, the faster it is.
template <class T, bool NARROW> static __device__ __forceinline__ void multiply_few(float * y, const uint8_t * w, const uint8_t * x, const int4 * ys, const int4 * xs, int sets, int rows, int cols, int block, int begin, int end) {
    if constexpr (NARROW) { few_columns<T, 512, 4, true, false>(y, w, x, ys, xs, sets, rows, cols, block, begin, end); } else { few_columns<T, T::few_cols, T::few_warps, false, false>(y, w, x, ys, xs, sets, rows, cols, block, begin, end); }
}
// ---- Experts in the order in which threads want them, for the formats that most of them are in. The file's order keeps codes, signs and scales of the same weights
// apart; this one takes no sorting, at the same size, or 6% more for IQ2_XXS. Of 16 rows and 32 columns, thread (g, f) has one number of 32 bits, with 8 weights of row g
// in its lower half and 8 of row g + 8 in its upper one. After all of these come the scales: for each 16 rows and 256 columns first those of the 8 parts, then the 16 of the blocks.
template <class T> struct Lanes { static const bool arranged = false; };
template <> struct Lanes<IQ2_XXS> { static const bool arranged = true; typedef uint8_t side; };
template <> struct Lanes<IQ2_XS> { static const bool arranged = true; typedef uint16_t side; };
template <> struct Lanes<IQ2_S> { static const bool arranged = true; typedef uint32_t side; };
template <class T> static __device__ __forceinline__ int side_bytes() { return 64 * sizeof(typename Lanes<T>::side) + 32; }
// Puts an expert's matrix from the order of the file into that of the threads. 0 to, 1 from, 2 rows, 3 columns. Groups: (rows / 16, columns / 256), 256 threads.
template <class T> static __device__ __forceinline__ void arrange(Args p) {
    typedef typename Lanes<T>::side Side;
    int t = TID >> 5, g = TID >> 2 & 7, f = TID & 3, blocks = N(3) / 256; int64_t at = (int64_t) blockIdx.x * blocks + blockIdx.y;
    uint8_t * o = (uint8_t *) p.a[0], * side = o + (int64_t) N(2) * N(3) / 512 * 128 + at * side_bytes<T>();
    uint32_t code = 0, all = 0;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const uint8_t * b = (const uint8_t *) p.a[1] + ((int64_t) (blockIdx.x * 16 + r * 8 + g) * blocks + blockIdx.y) * T::bytes; uint32_t v, s;
        if constexpr (sizeof(Side) == 1) { uint32_t rest = word(b + 6 + t * 8); v = b[2 + t * 8 + f] | (rest >> 7 * f & 127) << 8; s = rest >> 28 << 4 * r; }
        else if constexpr (sizeof(Side) == 2) { v = ((const uint16_t *) (b + 2))[t * 4 + f]; s = b[66 + t] << 8 * r; }
        else { v = b[2 + t * 4 + f] | b[34 + t * 4 + f] << 8; s = (b[66 + t] | b[74 + t] << 8) << 16 * r; }
        code |= v << 16 * r; all |= s;
        if (t == 0 && f == 0) { ((uint16_t *) (side + 64 * sizeof(Side)))[r * 8 + g] = *(const uint16_t *) b; }
    }
    ((uint32_t *) o)[(at * 8 + t) * 32 + (TID & 31)] = code;
    if (f == 0) { ((Side *) side)[t * 8 + g] = all; }
}
// Two times 4 weights from the 8 codes of a small table's entry and what turns some of them, from another table: `prmt` looks up 4 at once, of 8 values, of which the upper 4 are the lower ones below 0.
static __device__ __forceinline__ void coded(uint32_t codes, uint32_t * a) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[0]) : "r"(0x3c2b1908), "r"(0xc4d5e7f8), "r"(codes));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[1]) : "r"(0x3c2b1908), "r"(0xc4d5e7f8), "r"(codes >> 16));
}
// What `few_columns` does, with the same results. Groups and threads: as for `multiply_few`.
template <class T, bool TALL> static __device__ __forceinline__ void few_lanes(float * y, const uint8_t * w, const uint8_t * x, const int4 * ys, const int4 * xs, int sets, int rows, int cols, int block) {
    typedef typename Lanes<T>::side Side;
    // Which way is faster, by measurement, for IQ2_XXS, IQ2_XS and IQ2_S.
    const bool CODED = sizeof(Side) == 1 ? !TALL : sizeof(Side) == 2 || TALL;
    const int WARPS = TALL ? 4 : 8, STEPS = TALL ? 16 : 8;
    __shared__ float part[WARPS][32][4];
    int lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3, row = TALL ? (block * 4 + warp) * 16 : block * 16, first = TALL ? 0 : warp * 8;
    const uint32_t * codes = (const uint32_t *) w + (int64_t) (row / 16 * (cols / 32) + first) * 32 + lane;
    const uint8_t * sides = w + (int64_t) rows * cols / 512 * 128 + (int64_t) (row / 16 * (cols / 256) + first / 8) * side_bytes<T>();
    int mine[2], his[2], to[2];
    const uint2 * digits[2];
    const float * by[2];
    float sum[2][2] = {{0, 0}, {0, 0}};
    #pragma unroll
    for (int e = 0; e < 2; e++) {
        mine[e] = his[e] = to[e] = -1;
        if (e < sets) {
            mine[e] = pick_of(g >> 1, xs[e].x, xs[e].y, xs[e].z, xs[e].w); his[e] = pick_of(f, xs[e].x, xs[e].y, xs[e].z, xs[e].w); to[e] = pick_of(f, ys[e].x, ys[e].y, ys[e].z, ys[e].w);
        }
        digits[e] = (const uint2 *) (x + (int64_t) max(mine[e], 0) * DIGITS(cols) + first * 64) + (g & 1) * 4 + f;
        by[e] = (const float *) (x + (int64_t) max(his[e], 0) * DIGITS(cols) + cols * 2) + first;
    }
    for (int s0 = 0; s0 < STEPS; s0 += 8) {
        // All that is to come from memory is asked for at once.
        uint32_t code[8]; Side side[8]; float scale[2];
        #pragma unroll
        for (int s = 0; s < 8; s++) { code[s] = codes[(s0 + s) * 32]; }
        #pragma unroll
        for (int s = 0; s < 8; s++) { side[s] = ((const Side *) sides)[s * 8 + g]; }
        #pragma unroll
        for (int r = 0; r < 2; r++) { scale[r] = f16(sides + 64 * sizeof(Side) + (g + r * 8) * 2); }
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            uint32_t a[2][2]; float d[2][2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                uint32_t c = code[s] >> 16 * r & 0xffff, signs; uint2 v;
                if constexpr (sizeof(Side) == 1) {
                    if constexpr (CODED) { coded(iq2xxs_codes[c & 255] | even_codes[c >> 8 & 127], a[r]); } else { signs = even_signs(c >> 8); v = *(const uint2 *) &iq2xxs_grid[c & 255]; }
                    d[r][0] = d[r][1] = scale[r] * (0.5f + (side[s] >> 4 * r & 15)) * 0.25f;
                } else if constexpr (sizeof(Side) == 2) {
                    if constexpr (CODED) { coded(iq2xs_codes[c & 511] | even_codes[c >> 9], a[r]); } else { signs = even_signs(c >> 9); v = *(const uint2 *) &iq2xs_grid[c & 511]; }
                    uint32_t h = side[s] >> 8 * r; float b = scale[r] * 0.25f; d[r][0] = b * (0.5f + (h & 15)); d[r][1] = b * (0.5f + (h >> 4 & 15));
                } else {
                    uint32_t h = side[s] >> 16 * r, at = (c & 255) | (h >> 2 * f & 3) << 8;
                    if constexpr (CODED) { coded(iq2s_codes[at] | sign_codes[c >> 8], a[r]); } else { signs = c >> 8; v = *(const uint2 *) &iq2s_grid[at]; }
                    float b = scale[r] * 0.25f; d[r][0] = b * (0.5f + (h >> 8 & 15)); d[r][1] = b * (0.5f + (h >> 12 & 15));
                }
                if constexpr (!CODED) { a[r][0] = signed_four(v.x, signs); a[r][1] = signed_four(v.y, signs >> 4); }
            }
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                if (e == 1 && sets == 1) { break; }
                uint2 v = digits[e][(s0 + s) * 8];
                float x_scale = by[e][s0 + s];
                if (mine[e] < 0) { v.x = v.y = 0; }
                #pragma unroll
                for (int i = 0; i < T::parts; i++) {
                    int n[4] = {0, 0, 0, 0};
                    tile_multiply_whole(n, T::parts == 1 || f >> 1 == i ? make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]) : make_uint4(0, 0, 0, 0), v);
                    #pragma unroll
                    for (int r = 0; r < 2; r++) { sum[e][r] += (float) (n[r * 2] * 256 + n[r * 2 + 1]) * (d[r][i] * x_scale); }
                }
            }
        }
        sides += side_bytes<T>();
    }
    if constexpr (TALL) {
        #pragma unroll
        for (int i = 0; i < 4; i++) { int e = i >> 1, at = row + g + (i & 1) * 8; if (to[e] >= 0 && at < rows) { y[(int64_t) to[e] * rows + at] = sum[e][i & 1]; } }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) { part[warp][lane][i] = sum[i >> 1][i & 1]; }
        __syncthreads();
        if (warp >= 4) { return; }
        int put = warp >> 1 ? to[1] : to[0], at = row + g + (warp & 1) * 8;
        if (put >= 0 && at < rows) {
            float all = 0;
            #pragma unroll
            for (int i = 0; i < WARPS; i++) { all += part[i][lane][warp]; }
            y[(int64_t) put * rows + at] = all;
        }
    }
}
struct Piece { uint32_t c, s; float d; };
// What is needed of 8 weights of a row from column `at` on, from the order of the threads.
template <class T> static __device__ __forceinline__ Piece piece(const uint8_t * w, int rows, int cols, int row, int at) {
    typedef typename Lanes<T>::side Side;
    int g = row & 7, r = row >> 3 & 1, t = at >> 5 & 7, f = at >> 3 & 3; int64_t block = (int64_t) (row >> 4) * (cols / 256) + (at >> 8);
    const uint8_t * sides = w + (int64_t) rows * cols / 512 * 128 + block * side_bytes<T>();
    return {((const uint16_t *) w)[((block * 8 + t) * 32 + g * 4 + f) * 2 + r], ((const Side *) sides)[t * 8 + g], f16(sides + 64 * sizeof(Side) + (row & 15) * 2)};
}
static __device__ __forceinline__ void eight_of(Piece p, int row, int at, uint32_t * q, float & d) {
    d = p.d * (0.5f + (p.s >> 4 * (row >> 3 & 1) & 15)) * 0.25f;
    with_signs(q, (const uint32_t *) &iq2xxs_grid[p.c & 255], even_signs(p.c >> 8));
}
// ARRANGED: the weights are IQ2_XXS in the order of the threads.
template <class T, bool ARRANGED = false> static __device__ __forceinline__ void multiply_whole(float * y, const uint8_t * w, const uint8_t * x, int rows, int cols, const uint32_t * from_rows, int first, int count, int nth = blockIdx.x) {
    // Waiting for memory is what takes longest, so a step asks for all it needs at once, for 32 columns.
    __shared__ uint4 ws[TILE_ROWS / 16][32];
    __shared__ __align__(16) uint2 xs[2][TILE_TOKENS / 8][32];
    __shared__ float scale[T::parts][TILE_ROWS], low[TILE_ROWS], x_scale[TILE_TOKENS], x_sum[TILE_TOKENS];
    int row0 = nth * TILE_ROWS, lane = TID & 31, warp = TID >> 5, tiles = row0 + warp * 16 < rows ? (count + 7) / 8 : 0;
    float sum[TILE_TOKENS / 8][4] = {{0}};
    for (int c = 0; c < cols; c += 32) {
        // 8 weights each; past the last row, that one again.
        uint32_t q[2][2];
        float d[2], off[2];
        uint4 v[2];
        float by, all;
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            int i = TID + n * 256, r = i / (4), at = c + i % (4) * 8;
            off[n] = 0;
            if constexpr (ARRANGED) {
                int row = min(row0 + r, rows - 1);
                eight_of(piece<T>(w, rows, cols, row, at), row, at, q[n], d[n]);
            } else { T::whole(w + ((int64_t) min(row0 + r, rows - 1) * cols + (at & ~255)) / T::size * T::bytes, (at & 255) / 8, q[n], d[n], off[n]); }
        }
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            int i = TID + n * 256, t = min(i / (4), count - 1);
            v[n] = ((const uint4 *) (x + (int64_t) (from_rows ? (int) from_rows[t] : first + t) * DIGITS(cols) + c * 2))[i % (4)];
        }
        if (TID < TILE_TOKENS) {
            int t = min(TID, count - 1);
            const float * from = (const float *) (x + (int64_t) (from_rows ? (int) from_rows[t] : first + t) * DIGITS(cols) + cols * 2) + c / 32;
            by = from[0];
            if (T::lows) { all = from[cols / 32]; }
        }
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            int i = TID + n * 256, r = i / (4), k = i % 4;
            #pragma unroll
            for (int h = 0; h < 2; h++) { ((uint32_t *) &ws[r / 16][(r & 7) * 4 + ((2 * k + h) & 3)])[(k >> 1) * 2 + (r >> 3 & 1)] = q[n][h]; }
            if (T::parts == 2 ? !(k & 1) : k == 0) { scale[T::parts == 2 ? k >> 1 : 0][r] = d[n]; }
            if (T::lows && k == 0) { low[r] = off[n]; }
            ((uint4 *) &xs[k >> 1][r / 8][(r & 7) * 4])[k & 1] = v[n];
        }
        if (TID < TILE_TOKENS) {
            x_scale[TID] = by;
            if (T::lows) { x_sum[TID] = all; }
        }
        __syncthreads();
        uint4 a = ws[warp][lane];
        int r = warp * 16 + (lane >> 2);
        #pragma unroll
        for (int part = 0; part < T::parts; part++) {
            uint4 some = T::parts == 1 ? a : part ? make_uint4(0, 0, a.z, a.w) : make_uint4(a.x, a.y, 0, 0);
            float d[2] = {scale[part][r], scale[part][r + 8]};
            #pragma unroll
            for (int t = 0; t < TILE_TOKENS / 8; t++) {
                if (t < tiles) {
                    int high[4] = {0}, small[4] = {0};
                    tile_multiply_whole(high, some, xs[0][t][lane]);
                    tile_multiply_whole(small, some, xs[1][t][lane]);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int token = t * 8 + (lane & 3) * 2 + (i & 1);
                        sum[t][i] += (float) (high[i] * 256 + small[i]) * (d[i >> 1] * x_scale[token]);
                        if (T::lows) { sum[t][i] -= low[r + (i >> 1) * 8] * x_sum[token]; }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < TILE_TOKENS / 8; t++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int token = t * 8 + (lane & 3) * 2 + (i & 1), row = row0 + warp * 16 + (lane >> 2) + (i >> 1) * 8;
            if (t < tiles && token < count && row < rows) { y[(int64_t) (first + token) * rows + row] = sum[t][i]; }
        }
    }
}
// Two times 4 weights with their 4-bit scale s in them: value * (2s + 1) = 16 * hi + lo / 16.
static __device__ __forceinline__ void grow(uint32_t codes, uint32_t signs, uint4 t, uint32_t * hi, uint32_t * lo) {
    signs = (signs | signs << 12) & 0x000f000f; signs = (signs | signs << 6) & 0x03030303; signs = (signs | signs << 3) & 0x11111111;
    codes |= signs << 2;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi[h]) : "r"(t.x), "r"(t.y), "r"(codes >> 16 * h));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo[h]) : "r"(t.z), "r"(t.w), "r"(codes >> 16 * h));
    }
}
// What `multiply_whole` does for an expert in IQ2_XS or IQ2_S, 30% faster. Those have a scale for each 16 columns, and the tensor cores take 32, so that each product was made twice
// with half of it 0. Here the scale is in the weights, which takes two digits, and each result becomes a fraction once and not twice. Up to 64 jobs a group, half of
// one of `each`, as that leaves threads few enough registers for two groups a unit.
template <class T> static __device__ __forceinline__ void each_grown(float * y, const uint8_t * w, const uint8_t * x, int rows, int cols, const uint32_t * from_rows, int first, int count) {
    typedef typename Lanes<T>::side Side;
    const int TOKENS = 64;
    __shared__ uint4 ws[2][8][32];
    __shared__ __align__(16) uint2 xs[2][TOKENS / 8][32];
    __shared__ float scale[128], x_scale[TOKENS];
    int row0 = blockIdx.x * 128, lane = TID & 31, warp = TID >> 5, tiles = row0 + warp * 16 < rows ? (count + 7) / 8 : 0;
    float sum[TOKENS / 8][4] = {{0}};
    auto digits_of = [&](int t) { t = min(t, count - 1); return x + (int64_t) (from_rows ? (int) from_rows[t] : first + t) * DIGITS(cols); };
    // Weights are asked for a step ahead.
    Piece next[2], now[2];
    auto get = [&](int n, int c) { int i = TID + n * 256; return piece<T>(w, rows, cols, min(row0 + i / 4, rows - 1), c + i % 4 * 8); };
    next[0] = get(0, 0); next[1] = get(1, 0);
    for (int c = 0; c < cols; c += 32) {
        now[0] = next[0]; now[1] = next[1];
        if (c + 32 < cols) { next[0] = get(0, c + 32); next[1] = get(1, c + 32); }
        int k = TID % 4, at = TID / 4;
        uint4 v = ((const uint4 *) (digits_of(at) + c * 2))[k];
        float by = 0;
        if (TID < TOKENS) { by = ((const float *) (digits_of(TID) + cols * 2))[c / 32]; }
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            int r = at + n * 64;
            uint32_t q[2][2], code = now[n].c, s = now[n].s;
            if constexpr (sizeof(Side) == 2) { grow(iq2xs_codes[code & 511], even_signs(code >> 9) & 255, grown[s >> 8 * (r >> 3 & 1) >> (k >> 1) * 4 & 15], q[0], q[1]); }
            else { s >>= 16 * (r >> 3 & 1); grow(iq2s_codes[(code & 255) | (s >> 2 * k & 3) << 8], code >> 8 & 255, grown[s >> 8 >> (k >> 1) * 4 & 15], q[0], q[1]); }
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                #pragma unroll
                for (int h = 0; h < 2; h++) { ((uint32_t *) &ws[l][r / 16][(r & 7) * 4 + ((2 * k + h) & 3)])[(k >> 1) * 2 + (r >> 3 & 1)] = q[l][h]; }
            }
            if (k == 0) { scale[r] = now[n].d; }
        }
        ((uint4 *) &xs[k >> 1][at / 8][(at & 7) * 4])[k & 1] = v;
        if (TID < TOKENS) { x_scale[TID] = by; }
        __syncthreads();
        uint4 high = ws[0][warp][lane], low = ws[1][warp][lane];
        int r = warp * 16 + (lane >> 2);
        float d[2] = {scale[r] * 2, scale[r + 8] * 2};
        #pragma unroll
        for (int t = 0; t < TOKENS / 8; t++) {
            if (t < tiles) {
                int a[4] = {0}, b[4] = {0}, z[4] = {0};
                uint2 big = xs[0][t][lane], small = xs[1][t][lane];
                tile_multiply_whole(a, high, big); tile_multiply_whole(b, high, small); tile_multiply_whole(b, low, big); tile_multiply_whole(z, low, small);
                #pragma unroll
                for (int i = 0; i < 4; i++) { sum[t][i] += (float) (a[i] * 256 + b[i] + (z[i] + 128 >> 8)) * (d[i >> 1] * x_scale[t * 8 + (lane & 3) * 2 + (i & 1)]); }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < TOKENS / 8; t++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int token = t * 8 + (lane & 3) * 2 + (i & 1), row = row0 + warp * 16 + (lane >> 2) + (i >> 1) * 8;
            if (t < tiles && token < count && row < rows) { y[(int64_t) (first + token) * rows + row] = sum[t][i]; }
        }
    }
}
template <class T> static __device__ __forceinline__ void multiply_many(float * y, const uint8_t * w, const float * x, int rows, int cols, const uint32_t * from_rows, int first, int count, int nth = blockIdx.x) {
    if constexpr (T::is_whole) { multiply_whole<T>(y, w, (const uint8_t *) x, rows, cols, from_rows, first, count, nth); }
    else { multiply_tiles<T>(y, w, x, rows, cols, from_rows, first, count, nth); }
}
// 0 y, 1 W, 2 x, 3 rows, 4 columns, 5 tokens. For formats of whole numbers, `many` takes the digits of x. Groups: rows / 4, or half as many from 1,024 rows on, 128 threads, also for `few`; for `many`, 256 threads and
// (up to 4 times 128 tokens, rows / 128 for each 4 of those): groups that start together share the weights in the card's cache, 1 to 2% faster than all rows first.
template <class T> static __device__ __forceinline__ void mul(Args p) { multiply<T>(F(0), (const uint8_t *) p.a[1], F(2), N(3), N(4), blockIdx.x); }
// Formats for which `quick` is faster only have this for the bench.
template <class T> static __device__ __forceinline__ void few(Args p) {
#ifndef KERNELS
    if constexpr (T::is_whole && T::size == 256) { return; }
#endif
    with_count(N(5), [&](auto n) { multiply<T, decltype(n)::value>(F(0), (const uint8_t *) p.a[1], F(2), N(3), N(4), blockIdx.x); });
}
template <class T> static __device__ __forceinline__ void many(Args p) {
    int parts = (N(3) + 127) / 128, first = (blockIdx.y / parts * gridDim.x + blockIdx.x) * TILE_TOKENS;
    if (first < N(5)) { multiply_many<T>(F(0), (const uint8_t *) p.a[1], F(2), N(3), N(4), 0, first, min(N(5) - first, TILE_TOKENS), blockIdx.y % parts); }
}
// The same for experts: a job is one token at one expert, and up to 128 jobs of an expert are a group. 0 y (a row per job), 1 each group's
// matrix, 2 x, 3 rows, 4 columns, 5 the row of x for each job, or 0 if that is the job's own, 6 the first job of each group, and the end.
// Groups: (rows / 128, groups of jobs, or twice as many for IQ2_XS and IQ2_S, which do half of one each), 256 threads.
template <class T> static __device__ __forceinline__ void each(Args p) {
    const bool HALF = std::is_same<T, IQ2_XS>::value || std::is_same<T, IQ2_S>::value;
    int group = HALF ? blockIdx.y / 2 : blockIdx.y;
    const uint32_t * starts = (const uint32_t *) p.a[6] + group;
    int first = starts[0] + (HALF ? blockIdx.y % 2 * 64 : 0), count = (int) starts[1] - first;
    if (count <= 0) { return; }
    const uint8_t * w = (const uint8_t *) ((const uint64_t *) p.a[1])[group];
    const uint32_t * from_rows = p.a[5] ? (const uint32_t *) p.a[5] + first : 0;
    if constexpr (HALF) { each_grown<T>(F(0), w, (const uint8_t *) p.a[2], N(3), N(4), from_rows, first, min(count, 64)); }
    else if constexpr (Lanes<T>::arranged) { multiply_whole<T, true>(F(0), w, (const uint8_t *) p.a[2], N(3), N(4), from_rows, first, count); }
    else { multiply_many<T>(F(0), w, F(2), N(3), N(4), from_rows, first, count); }
}
// For formats of whole numbers, `few` and `mul` with digits: 0 y, 1 W, 2 digits of x, 3 rows, 4 columns, 5 tokens. Groups and threads: see `multiply_few`.
template <class T, bool NARROW> static __device__ __forceinline__ void quick(Args p) {
    if constexpr (T::is_whole) {
        int n = N(5), each = N(4) / gridDim.y;
        int4 tokens[2] = {make_int4(0, n > 1 ? 1 : -1, n > 2 ? 2 : -1, n > 3 ? 3 : -1), make_int4(n > 4 ? 4 : -1, n > 5 ? 5 : -1, n > 6 ? 6 : -1, n > 7 ? 7 : -1)};
        multiply_few<T, NARROW>(F(0) + (int64_t) blockIdx.y * N(3) * n, (const uint8_t *) p.a[1], (const uint8_t *) p.a[2], tokens, tokens, n > 4 ? 2 : 1, N(3), N(4), blockIdx.x, blockIdx.y * each, (blockIdx.y + 1) * each);
    }
}
// `quick` for at most 4 tokens, which copies the next columns while it works on these: up to 29% faster, but Q5_K and Q8_0 are slower that way for 5 to 8 tokens. For the formats with `ahead_cols`.
template <class T> static __device__ __forceinline__ void ahead(Args p) {
    if constexpr (T::is_whole) { if constexpr (T::ahead_cols > 0) {
        int n = N(5), each = N(4) / gridDim.y;
        int4 tokens = make_int4(0, n > 1 ? 1 : -1, n > 2 ? 2 : -1, n > 3 ? 3 : -1);
        few_columns<T, T::ahead_cols, T::few_warps, false, true>(F(0) + (int64_t) blockIdx.y * N(3) * n, (const uint8_t *) p.a[1], (const uint8_t *) p.a[2], &tokens, &tokens, 1, N(3), N(4), blockIdx.x, blockIdx.y * each, (blockIdx.y + 1) * each);
    } }
}
// The same for two matrices of the same size and the same x: 6 and 7 are W and y of the second. Small ones leave most of the card idle, so two take little longer than one. Groups: (as for `quick`, 2).
// Its own program, as `ahead` was up to 20% slower for matrices of 4,096 columns when it could do both.
template <class T> static __device__ __forceinline__ void both(Args p) {
    if constexpr (T::is_whole) { if constexpr (T::ahead_cols > 0) {
        int n = N(5), second = blockIdx.y;
        int4 tokens = make_int4(0, n > 1 ? 1 : -1, n > 2 ? 2 : -1, n > 3 ? 3 : -1);
        few_columns<T, T::ahead_cols, T::few_warps, false, true>(second ? F(7) : F(0), (const uint8_t *) (second ? p.a[6] : p.a[1]), (const uint8_t *) p.a[2], &tokens, &tokens, 1, N(3), N(4), blockIdx.x, 0, N(4));
    } }
}
// The same for the experts of up to 8 tokens, which the card looks up itself: a job is one of the 8 choices of a token. If tokens want the same
// expert, the first of these jobs does the work for all, and jobs whose expert is not on the card are left out. 0 y (a row per job), 1 the address of each
// expert of the layer, or 0, 2 digits of x, 3 rows, 4 columns, 5 tokens, 6 a bit for each job to do, 7 the list from `choose`, 8 where the matrix starts in an
// expert, 9 how many jobs share a row of x, 8 or 1, 10 and 11 the place in an expert and y of a second matrix for the same x, or 0. Groups: (as for `quick`, jobs to do, for each matrix).
template <class T, bool NARROW> static __device__ __forceinline__ void own(Args p) {
    if constexpr (T::is_whole) {
        int nth = blockIdx.y, count = p.a[11] ? gridDim.y / 2 : gridDim.y;
        bool second = nth >= count;
        uint64_t jobs = p.a[6], from = second ? p.a[10] : p.a[8];
        float * y = second ? F(11) : F(0);
        int job = second ? nth - count : nth;
        // Mostly every job is to do.
        if (jobs & (jobs + 1)) { for (int i = 0; i < job; i++) { jobs &= jobs - 1; } job = __ffsll(jobs) - 1; }
        uint4 mine = ((const uint4 *) p.a[7])[job];
        if ((int) mine.x < 0) { return; }
        uint64_t at = ((const uint64_t *) p.a[1])[mine.x];
        if (!at) { return; }
        int which[8];
        #pragma unroll
        for (int t = 0; t < 8; t++) { which[t] = (int8_t) ((t < 4 ? mine.y : mine.z) >> 8 * (t & 3)); }
        int4 ys[2] = {make_int4(which[0], which[1], which[2], which[3]), make_int4(which[4], which[5], which[6], which[7])}, xs[2] = {ys[0], ys[1]};
        // From 0 on they are shared by so many; -1 stays.
        #pragma unroll
        for (int e = 0; e < 2; e++) { if (N(9) == 8) { xs[e].x >>= 3; xs[e].y >>= 3; xs[e].z >>= 3; xs[e].w >>= 3; } }
        if constexpr (Lanes<T>::arranged) { few_lanes<T, NARROW>(y, (const uint8_t *) (at + from), (const uint8_t *) p.a[2], ys, xs, N(5) > 4 ? 2 : 1, N(3), N(4), blockIdx.x); }
        else { multiply_few<T, NARROW>(y, (const uint8_t *) (at + from), (const uint8_t *) p.a[2], ys, xs, N(5) > 4 ? 2 : 1, N(3), N(4), blockIdx.x, 0, N(4)); }
    }
}
// What a matrix and `mix` do, at once, for 1 to 8 tokens and formats of whole numbers: 0 x, 1 W, 2 digits of the short vectors from `low_few`, 3 streams, 4 norm, 5 tokens,
// 6 what each stream was multiplied by, 7 to 10 where to write x as digits too, in which order, and the same for a second order, or 0. Each warp has 16 rows of one stream,
// as tiles like those of `few_columns`, but reads them itself: they are short. Groups: 64, 256 threads.
// ponytail: 7 and 9 are chosen as values. Never index `p.a` with a number that isn't constant: all of it then goes to slow memory, which cost 8 us a start.
template <class T> static __device__ __forceinline__ void widen(Args p) {
    if constexpr (T::is_whole) {
        __shared__ float part[8][32][4], out[8][32];
        int lane = TID & 31, s = TID >> 5 & 3, half = TID >> 7, g = lane >> 2, f = lane & 3, tokens = N(5), row = blockIdx.x * 32 + half * 16 + g;
        const uint8_t * b[2], * x = (const uint8_t *) p.a[2];
        float sum[2][2] = {{0, 0}, {0, 0}};
        #pragma unroll
        for (int r = 0; r < 2; r++) { b[r] = (const uint8_t *) p.a[1] + (int64_t) (s * 2048 + row + r * 8) * (256 / T::size) * T::bytes; }
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            uint32_t a[2][T::sums][2];
            float by[2][2], low[2] = {0, 0};
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const uint8_t * at = b[r] + t / (T::size / 32) * T::bytes;
                T::tile(at, t % (T::size / 32), f, a[r]); T::scales(at, t % (T::size / 32), by[r], low[r]);
            }
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                // The digits of token `mine` go in, and the results of token `his` come out.
                int mine = e * 4 + (g >> 1), his = e * 4 + f;
                if (e * 4 >= tokens) { break; }
                uint2 v = make_uint2(0, 0);
                if (mine < tokens) { v = ((const uint2 *) (x + mine * DIGITS(256) + t * 64))[(g & 1) * 4 + f]; }
                const float * of = (const float *) (x + his * DIGITS(256) + 512);
                float x_scale = his < tokens ? of[t] : 0, x_sum = T::lows && his < tokens ? of[8 + t] : 0;
                #pragma unroll
                for (int i = 0; i < T::parts; i++) {
                    int n[4] = {0, 0, 0, 0};
                    #pragma unroll
                    for (int j = 0; j < T::sums; j++) {
                        tile_multiply_whole(n, T::parts == 1 || f >> 1 == i ? make_uint4(a[0][j][0], a[1][j][0], a[0][j][1], a[1][j][1]) : make_uint4(0, 0, 0, 0), v);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; r++) { sum[e][r] += (float) (n[r * 2] * 256 + n[r * 2 + 1]) * (by[r][i] * x_scale); }
                }
                #pragma unroll
                for (int r = 0; r < 2; r++) { if (T::lows) { sum[e][r] -= low[r] * x_sum; } }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = (i >> 1) * 4 + f, d = row + (i & 1) * 8;
            part[half * 4 + s][lane][i] = t < tokens ? F(3)[(t * 4 + s) * 2048 + d] * F(4)[s * 2048 + d] * F(6)[t * 4 + s] * sigmoid(sum[i >> 1][i & 1]) : 0;
        }
        __syncthreads();
        int t = (s >> 1) * 4 + f;
        const float (* of)[32][4] = part + half * 4;
        float v = (of[0][lane][s] + of[1][lane][s] + of[2][lane][s] + of[3][lane][s]) / 4;
        if (t < tokens) { F(0)[t * 2048 + row + (s & 1) * 8] = v; }
        if (!p.a[7]) { return; }
        out[t][half * 16 + (s & 1) * 8 + g] = v;
        __syncthreads();
        // The first warp has the digits of 8 tokens in one order, and the second in the other.
        int which = TID >> 5, token = lane >> 2, k = lane & 3;
        if (which > 1 || (which == 1 && !p.a[9])) { return; }
        float eight[8], most = 0, all = 0;
        #pragma unroll
        for (int n = 0; n < 8; n++) { eight[n] = token < tokens ? out[token][k * 8 + n] : 0; most = fmaxf(most, fabsf(eight[n])); all += eight[n]; }
        int order = which ? N(10) : N(8);
        if (token < tokens) { put_digits((uint8_t *) (which ? p.a[9] : p.a[7]) + token * DIGITS(2048), 2048, blockIdx.x, k, eight, most, all, order); }
    }
}
// Rows of a matrix. 0 y, 1 W, 2 the rows' numbers, 3 columns, 4 copies of each. Groups: rows, 256 threads.
template <class T> static __device__ __forceinline__ void pick(Args p) {
    int cols = N(3), copies = N(4), row = ((const uint32_t *) p.a[2])[blockIdx.x];
    const uint8_t * w = (const uint8_t *) p.a[1] + (int64_t) row * (cols / T::size) * T::bytes;
    for (int c = TID; c < cols; c += blockDim.x) {
        float v = T::at(w + (c / T::size) * T::bytes, c % T::size);
        for (int k = 0; k < copies; k++) { F(0)[((int64_t) blockIdx.x * copies + k) * cols + c] = v; }
    }
}
#define FORMAT(T, name) \
    PROGRAM mul_##name(Args p) { mul<T>(p); } \
    PROGRAM few_##name(Args p) { few<T>(p); } \
    PROGRAM many_##name(Args p) { many<T>(p); } \
    PROGRAM quick_##name(Args p) { quick<T, false>(p); } \
    PROGRAM quick_512_##name(Args p) { quick<T, true>(p); } \
    PROGRAM ahead_##name(Args p) { ahead<T>(p); } \
    PROGRAM both_##name(Args p) { both<T>(p); } \
    PROGRAM own_##name(Args p) { own<T, false>(p); } \
    PROGRAM own_512_##name(Args p) { own<T, true>(p); } \
    PROGRAM widen_##name(Args p) { widen<T>(p); } \
    PROGRAM each_##name(Args p) { each<T>(p); } \
    PROGRAM pick_##name(Args p) { pick<T>(p); }
FORMAT(F32, 0)
FORMAT(BF16, 30)
FORMAT(Q8_0, 8)
FORMAT(Q4_K, 12)
FORMAT(Q5_K, 13)
FORMAT(Q6_K, 14)
FORMAT(IQ2_XXS, 16)
FORMAT(IQ2_XS, 17)
FORMAT(IQ2_S, 22)
FORMAT(IQ3_S, 21)
FORMAT(IQ4_XS, 23)
FORMAT(IQ4_NL, 20)

// ---- Streams

// The router and, in one more group, how much the shared expert counts, which alone would keep the whole card waiting for one group: 0 y, 1 W (BF16), 2 x, 3 rows, 4 columns, 5 tokens,
// 6 y and 7 W (F32) of the other matrix, which has one row. Groups: (as for `few`, and 1), 128 threads.
PROGRAM route(Args p) {
    with_count(N(5), [&](auto n) {
        if (blockIdx.x + 1 < gridDim.x) { multiply<BF16, decltype(n)::value>(F(0), (const uint8_t *) p.a[1], F(2), N(3), N(4), blockIdx.x); }
        else { multiply<F32, decltype(n)::value>(F(6), (const uint8_t *) p.a[7], F(2), 1, N(4), 0); }
    });
}

// Every part of `dim` numbers is divided by its root mean square. 0 y, 1 x, 2 weights, 3 dim, 4 parts that have weights of their own.
// Groups: parts, 256 threads.
PROGRAM level(Args p) {
    __shared__ float s[8];
    int dim = N(3);
    const float * x = F(1) + (int64_t) blockIdx.x * dim, * w = F(2) + (blockIdx.x % N(4)) * dim;
    float * y = F(0) + (int64_t) blockIdx.x * dim, sum = 0;
    for (int i = TID; i < dim; i += blockDim.x) { sum += x[i] * x[i]; }
    float by = rsqrtf(group_sum(sum, s) / dim + 1e-6f);
    for (int i = TID; i < dim; i += blockDim.x) { y[i] = x[i] * by * w[i]; }
}
// What `level` and `digits` do, at once, for the 4 streams of each token, which are a row of 8,192 columns together. 0 digits, 1 streams, 2 norm, 3 what
// each stream was multiplied by, 4 order of the digits. Groups: tokens * 4, 256 threads.
PROGRAM pour(Args p) {
    __shared__ float s[8];
    int stream = blockIdx.x % 4, at = stream * 2048 + TID * 8;
    const float * x = F(1) + (int64_t) blockIdx.x * 2048 + TID * 8, * w = F(2) + at;
    float v[8], sum = 0, most = 0, all = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = x[i]; sum += v[i] * v[i]; }
    float by = rsqrtf(group_sum(sum, s) / 2048 + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; i++) { v[i] *= by * w[i]; most = fmaxf(most, fabsf(v[i])); all += v[i]; }
    put_digits((uint8_t *) p.a[0] + (int64_t) (blockIdx.x / 4) * DIGITS(8192), 8192, at / 32, TID & 3, v, most, all, p.a[4]);
    if (TID == 0) { F(3)[blockIdx.x] = by; }
}
// What the low-rank matrix made: a short vector, then how much each stream gets. 0 short, 1 shares, 2 both, 3 width of both. Groups: tokens, 256.
// 4 how far apart the 4 parts of a sum are, or 0 if it is one.
PROGRAM low(Args p) {
    const float * x = F(2) + (int64_t) blockIdx.x * N(3);
    int part = N(4);
    auto at = [&](int i) { return part ? x[i] + x[i + part] + x[i + 2 * part] + x[i + 3 * part] : x[i]; };
    F(0)[blockIdx.x * 256 + TID] = silu(at(TID) / 4);
    if (TID < 4 && N(3) > 256) { F(1)[blockIdx.x * 4 + TID] = 2 * sigmoid(at(256 + TID) / 4); }
}
// The same for `widen`, which wants the short vector as digits, in order 5. Groups: tokens, 32 threads.
PROGRAM low_few(Args p) {
    const float * x = F(2) + (int64_t) blockIdx.x * N(3);
    int part = N(4);
    auto at = [&](int i) { return x[i] + x[i + part] + x[i + 2 * part] + x[i + 3 * part]; };
    float v[8], most = 0, all = 0;
    #pragma unroll
    for (int n = 0; n < 8; n++) { v[n] = silu(at(TID * 8 + n) / 4); most = fmaxf(most, fabsf(v[n])); all += v[n]; }
    put_digits((uint8_t *) p.a[0] + blockIdx.x * DIGITS(256), 256, TID >> 2, TID & 3, v, most, all, p.a[5]);
    if (TID < 4 && N(3) > 256) { F(1)[blockIdx.x * 4 + TID] = 2 * sigmoid(at(256 + TID) / 4); }
}
// The mean of the 4 streams through their gates. 0 y, 1 streams, 2 gates, 3 norm and 4 what `pour` multiplied each stream by, or 0 if the streams come from `level`.
// Groups: tokens * 8, 256 threads.
PROGRAM mix(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID, token = i / 2048, d = i % 2048;
    float sum = 0;
    for (int s = 0; s < 4; s++) { int64_t at = (token * 4 + s) * 2048 + d; sum += F(1)[at] * (p.a[3] ? F(3)[s * 2048 + d] * F(4)[token * 4 + s] : 1.0f) * sigmoid(F(2)[at]); }
    F(0)[i] = sum / 4;
}
// Adds a block's result to the streams. 0 streams, 1 result, 2 shares. Groups: tokens * 32, 256 threads.
PROGRAM add_shares(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID, stream = i / 2048;
    F(0)[i] += F(1)[stream / 4 * 2048 + i % 2048] * F(2)[stream];
}

// ---- Linear attention (gated delta net)

// Each channel's convolution over the last 4 tokens. 0 x and y, 1 taps, 2 the 3 tokens before, 3 tokens, 4 width of x. Groups: 32, 256 threads.
PROGRAM conv(Args p) {
    const int MANY = 16;
    int c = blockIdx.x * 256 + TID, t = 0, n = N(3);
    const float * w = F(1) + c * 4;
    float * x = F(0) + c, * old = F(2), a = old[c], b = old[8192 + c], d = old[16384 + c];
    // Many tokens are asked for at once, as waiting for them is what takes longest: twice as fast.
    for (; t + MANY <= n; t += MANY, x += (int64_t) MANY * N(4)) {
        float v[MANY + 3] = {a, b, d};
        #pragma unroll
        for (int i = 0; i < MANY; i++) { v[i + 3] = x[(int64_t) i * N(4)]; }
        #pragma unroll
        for (int i = 0; i < MANY; i++) { x[(int64_t) i * N(4)] = silu(v[i] * w[0] + v[i + 1] * w[1] + v[i + 2] * w[2] + v[i + 3] * w[3]); }
        a = v[MANY]; b = v[MANY + 1]; d = v[MANY + 2];
    }
    for (; t < n; t++, x += N(4)) {
        float v = *x;
        *x = silu(a * w[0] + b * w[1] + d * w[2] + v * w[3]);
        a = b; b = d; d = v;
    }
    old[c] = a; old[8192 + c] = b; old[16384 + c] = d;
}
// Makes each query and key 1 long, and queries smaller by the root of 128. 0 q k v z of each token. Groups: (32: 16 q, 16 k; tokens), 128 threads.
PROGRAM one_long(Args p) {
    __shared__ float s[8];
    float * x = F(0) + (int64_t) blockIdx.y * 12288 + blockIdx.x * 128 + TID;
    *x *= rsqrtf(group_sum(*x * *x, s) + 1e-6f) * (blockIdx.x < 16 ? 0.08838834764831845f : 1.0f);
}
// A quarter of the 128 columns of a value head's 128 x 128 state, token after token. Columns don't need each other, so every thread can keep
// its 32 numbers in registers. A warp has 32 rows beside each other, so that it gets keys and queries for 4 of them with one load: loads from the
// group's memory were what took longest, and this made it twice as fast. 0 y, 1 q k v z of each token, 2 beta and alpha, 3 states, 4 decay, 5 bias, 6 tokens. Groups: 32 heads * 4, 128 threads.
PROGRAM delta(Args p) {
    __shared__ __align__(16) float q[128], k[128];
    __shared__ float part[4][32];
    int h = blockIdx.x / 4, j = TID, lane = TID & 31, warp = TID >> 5, c = blockIdx.x % 4 * 32 + lane, tokens = N(6);
    float * kept = F(3) + h * 128 * 128 + c, state[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) { state[i] = kept[(warp * 32 + i) * 128]; }
    const float * x = F(1) + (h % 16) * 128 + j, * xv = F(1) + 4096 + h * 128 + c, * ba = F(2) + h;
    float next[5] = {x[0], x[2048], xv[0], ba[0], ba[32]};
    for (int t = 0; t < tokens; t++) {
        q[j] = next[0]; k[j] = next[1];
        float v = next[2], beta = sigmoid(next[3]), decay = expf(F(4)[h] * log1pf(expf(next[4] + F(5)[h]))), known = 0, y = 0;
        // Memory is slow, so the next token's numbers are asked for now.
        if (t + 1 < tokens) {
            int64_t at = (int64_t) (t + 1) * 12288;
            next[0] = x[at]; next[1] = x[at + 2048]; next[2] = xv[at]; next[3] = ba[(t + 1) * 64]; next[4] = ba[(t + 1) * 64 + 32];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) { float4 z = ((const float4 *) k)[warp * 8 + i]; float * s = state + i * 4; known += s[0] * z.x; known += s[1] * z.y; known += s[2] * z.z; known += s[3] * z.w; }
        part[warp][lane] = known;
        __syncthreads();
        float change = (v - (part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]) * decay) * beta;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 z = ((const float4 *) k)[warp * 8 + i], o = ((const float4 *) q)[warp * 8 + i]; float * s = state + i * 4;
            s[0] = s[0] * decay + z.x * change; s[1] = s[1] * decay + z.y * change; s[2] = s[2] * decay + z.z * change; s[3] = s[3] * decay + z.w * change;
            y += s[0] * o.x; y += s[1] * o.y; y += s[2] * o.z; y += s[3] * o.w;
        }
        __syncthreads();
        part[warp][lane] = y;
        __syncthreads();
        if (warp == 0) { F(0)[(int64_t) t * 4096 + h * 128 + c] = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]; }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 32; i++) { kept[(warp * 32 + i) * 128] = state[i]; }
}
// Divides what each head made by its size, and lets it through its gate. 0 y, 1 q k v z, 2 norm. Groups: (32 heads, tokens), 128 threads.
PROGRAM settle(Args p) {
    __shared__ float s[8];
    float * y = F(0) + ((int64_t) blockIdx.y * 32 + blockIdx.x) * 128 + TID;
    float by = rsqrtf(group_sum(*y * *y, s) / 128 + 1e-6f), z = F(1)[(int64_t) blockIdx.y * 12288 + 8192 + blockIdx.x * 128 + TID];
    *y = *y * by * F(2)[TID] * sigmoid(z);
}

// ---- Attention

// The position that pair `f` of token `pos` is turned by. With a picture in the conversation there is a table with three for each token, its time, row and
// column, which the pairs take in turns. For text all three are the same.
static __device__ __forceinline__ int placed(uint64_t table, int pos, int f) { return table ? ((const int *) table)[pos * 3 + f % 3] : pos; }
// Turns the first 64 numbers of a vector by its position; pairs are 32 apart.
static __device__ __forceinline__ float turned(const float * x, int i, int pos, uint64_t table) {
    if (i >= 64) { return x[i]; }
    int f = i & 31;
    float angle = placed(table, pos, f) * powf(1e7f, -f / 32.0f), c = cosf(angle), s = sinf(angle);
    return i < 32 ? x[i] * c - x[i + 32] * s : x[i] * c + x[i - 32] * s;
}
// The keys, values and block keys of a layer lie in pieces of 4,096 tokens, each piece further down than the one before it, as the conversation
// grows into the memory of the experts from its end. Between two pieces of a layer are those of the other 10. `model.blood` has the same numbers.
#ifndef CELLS_16
// Each vector is kept in bytes, 128 more than whole numbers from -127 to 127, and has one scale; the scales of a piece come after its vectors.
#else /* CELLS_16 */
// Numbers are kept in 16 bits.
#endif /* CELLS_16 */
#define PIECE 4096
#ifndef CELLS_16
#define PIECE_BYTES ((int64_t) 11 * PIECE * (2 * (512 + 2 * 4) + 32 + 1))
static __device__ __forceinline__ uint8_t * cell_at(uint64_t base, int64_t cell, int kv) {
    return (uint8_t *) (base - (cell / PIECE) * PIECE_BYTES) + ((cell % PIECE) * 2 + kv) * 256;
#else /* CELLS_16 */
#define PIECE_BYTES ((int64_t) 11 * PIECE * (512 * 2 + 512 * 2 + 64))
static __device__ __forceinline__ half * cell_at(uint64_t base, int64_t cell, int kv) {
    return (half *) (base - (cell / PIECE) * PIECE_BYTES) + ((cell % PIECE) * 2 + kv) * 256;
#endif /* CELLS_16 */
}
#ifndef CELLS_16
static __device__ __forceinline__ float * cell_scale(uint64_t base, int64_t cell, int kv) {
    return (float *) (base - (cell / PIECE) * PIECE_BYTES + PIECE * 512) + (cell % PIECE) * 2 + kv;
}
static __device__ __forceinline__ uint8_t * block_at(uint64_t base, int64_t block) {
    return (uint8_t *) (base - (block / (PIECE / 4)) * PIECE_BYTES) + (block % (PIECE / 4)) * 128;
}
static __device__ __forceinline__ float * block_scale(uint64_t base, int64_t block) {
    return (float *) (base - (block / (PIECE / 4)) * PIECE_BYTES + PIECE / 4 * 128) + block % (PIECE / 4);
}
// The byte for this thread's number `x` of a vector that the whole group has, and in `by` the scale of that vector.
static __device__ __forceinline__ uint8_t packed(float x, float * by, float * s, int warps) {
    float most = fabsf(x);
    for (int o = 16; o; o >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, o)); }
    if ((TID & 31) == 0) { s[TID >> 5] = most; }
    __syncthreads();
    for (int i = 0; i < warps; i++) { most = fmaxf(most, s[i]); }
    __syncthreads();
    *by = most / 127;
    return (uint8_t) (128 + (most > 0 ? (int) rintf(x * (127 / most)) : 0));
}
// Two bytes as the two whole numbers they stand for, in 16 bits each: with 0x66 above it, byte b is 1536 + b.
static __device__ __forceinline__ uint32_t opened(uint32_t two) {
    uint32_t u = __byte_perm(two, 0x66, 0x4140);
    half2 h;
    memcpy(&h, &u, 4);
    h = __hsub2(h, __float2half2_rn(1664));
    memcpy(&u, &h, 4);
    return u;
#else /* CELLS_16 */
static __device__ __forceinline__ half * block_at(uint64_t base, int64_t block) {
    return (half *) (base - (block / (PIECE / 4)) * PIECE_BYTES) + (block % (PIECE / 4)) * 128;
#endif /* CELLS_16 */
}
// Keeps keys and values. 0 kept keys, 1 kept values, 2 keys, 3 values, 4 the first token, 5 table of positions or 0. Groups: tokens * 2, 256 threads.
PROGRAM keep(Args p) {
#ifndef CELLS_16
    __shared__ float k[256], s[8];
#else /* CELLS_16 */
    __shared__ float k[256];
#endif /* CELLS_16 */
    int64_t from = (int64_t) blockIdx.x * 256, cell = p.a[4] + blockIdx.x / 2;
    k[TID] = F(2)[from + TID];
    __syncthreads();
#ifndef CELLS_16
    float by;
    cell_at(p.a[0], cell, blockIdx.x % 2)[TID] = packed(turned(k, TID, N(4) + blockIdx.x / 2, p.a[5]), &by, s, 8);
    if (TID == 0) { *cell_scale(p.a[0], cell, blockIdx.x % 2) = by; }
    cell_at(p.a[1], cell, blockIdx.x % 2)[TID] = packed(F(3)[from + TID], &by, s, 8);
    if (TID == 0) { *cell_scale(p.a[1], cell, blockIdx.x % 2) = by; }
#else /* CELLS_16 */
    cell_at(p.a[0], cell, blockIdx.x % 2)[TID] = __float2half(turned(k, TID, N(4) + blockIdx.x / 2, p.a[5]));
    cell_at(p.a[1], cell, blockIdx.x % 2)[TID] = __float2half(F(3)[from + TID]);
#endif /* CELLS_16 */
}
#define MOST_CELLS 2051
// Chosen blocks of 4 cells, then those that are not a whole block yet.
#define CELL(c) (list && (c) < blocks * 4 ? (int64_t) list[(c) >> 2] * 4 + ((c) & 3) : (int64_t) (c) + (all - blocks) * 4)
// The 8 heads of a token that share keys and values look at everything before it, with the tensor cores: keys and values come only once for all of
// them. 0 y, 1 queries and gates, 2 query norm, 3 kept keys, 4 kept values, 5 the first token, 6 chosen blocks or 0, 7 how many, 8 table of positions or 0. Lanes of a warp
// are 8 groups `g` of 4 `f`, as `tile_multiply` wants them. Shares are 16-bit numbers.
// For a few tokens each group takes only 256 cells, so that more of the card has work, and `attend_join` puts the parts together.
static __device__ __forceinline__ uint32_t halves(half a, half b) { half2 h = __halves2half2(a, b); uint32_t u; memcpy(&u, &h, 4); return u; }
// What a part gives: for each of 8 heads 256 numbers, its highest score and the sum of its shares.
#define PART (8 * 258)
template <int CELL_TILES, bool PARTS> static __device__ __forceinline__ void attend_cells(Args p) {
    __shared__ uint2 q[2][16][32];
    __shared__ half share[CELL_TILES * 16][8];
    __shared__ float part[16][8];
    int kv = blockIdx.x % 2, skip = PARTS ? blockIdx.x / 2 * CELL_TILES * 16 : 0, t = blockIdx.y, lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3;
    int all = (N(5) + t + 1) / 4, blocks = p.a[6] ? min(all, N(7)) : all, cells = blocks * 4 + (N(5) + t + 1) % 4 - skip, tiles;
    if (PARTS) { cells = max(0, min(cells, CELL_TILES * 16)); }
    tiles = (cells + 15) / 16;
    const uint32_t * list = p.a[6] ? (const uint32_t *) p.a[6] + t * N(7) : 0;
    const float * x = F(1) + ((int64_t) t * 16 + kv * 8) * 512;
    // Queries: head g, and 4 numbers. Lane f has 64 f to 64 f + 63 of a key, which lie beside each other, so that it gets 16 bytes at a time; a sum may go in any order.
    float v[4], sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int d = f * 64 + warp * 4 + i;
        v[i] = x[g * 512 + d];
        sum += v[i] * v[i];
        v[i] *= F(2)[d];
        if (d < 64) {
            float other = x[g * 512 + (d ^ 32)] * F(2)[d ^ 32], angle = placed(p.a[8], N(5) + t, d & 31) * powf(1e7f, -(d & 31) / 32.0f);
            v[i] = v[i] * cosf(angle) + (d < 32 ? -other : other) * sinf(angle);
        }
    }
    sum += __shfl_xor_sync(~0u, sum, 1); sum += __shfl_xor_sync(~0u, sum, 2);
    if (f == 0) { part[warp][g] = sum; }
    __syncthreads();
    sum = 0;
    for (int w = 0; w < 16; w++) { sum += part[w][g]; }
    float by = rsqrtf(sum / 256 + 1e-6f) / 16;
    q[0][warp][lane].x = two_halves(v[0] * by, v[1] * by, &q[1][warp][lane].x);
    q[0][warp][lane].y = two_halves(v[2] * by, v[3] * by, &q[1][warp][lane].y);
    __syncthreads();
    // Scores: cells g and g + 8 of a tile, heads 2 f and 2 f + 1.
    float score[(CELL_TILES + 15) / 16][4], most[2] = {-INFINITY, -INFINITY}, total[2] = {0, 0};
    #pragma unroll
    for (int n = 0; n < (CELL_TILES + 15) / 16; n++) {
        int cell = (n * 16 + warp) * 16 + g;
        #pragma unroll
        for (int i = 0; i < 4; i++) { score[n][i] = 0; }
        if (n * 16 + warp < tiles) {
#ifndef CELLS_16
            const uint4 * k0 = (const uint4 *) cell_at(p.a[3], CELL(skip + min(cell, cells - 1)), kv) + f * 4;
            const uint4 * k1 = (const uint4 *) cell_at(p.a[3], CELL(skip + min(cell + 8, cells - 1)), kv) + f * 4;
            uint4 r[2][4] = {{k0[0], k0[1], k0[2], k0[3]}, {k1[0], k1[1], k1[2], k1[3]}};
#else /* CELLS_16 */
            const uint4 * k0 = (const uint4 *) cell_at(p.a[3], CELL(skip + min(cell, cells - 1)), kv) + f * 8;
            const uint4 * k1 = (const uint4 *) cell_at(p.a[3], CELL(skip + min(cell + 8, cells - 1)), kv) + f * 8;
            uint4 r[2][2];
#endif /* CELLS_16 */
            #pragma unroll
            for (int d = 0; d < 16; d++) {
#ifndef CELLS_16
                uint32_t x = ((const uint32_t *) &r[0][d >> 2])[d & 3], z = ((const uint32_t *) &r[1][d >> 2])[d & 3];
                uint4 a = make_uint4(opened(x & 0xffff), opened(z & 0xffff), opened(x >> 16), opened(z >> 16));
#else /* CELLS_16 */
                if (d % 4 == 0) { r[0][0] = k0[d / 2]; r[0][1] = k0[d / 2 + 1]; r[1][0] = k1[d / 2]; r[1][1] = k1[d / 2 + 1]; }
                const uint32_t * x = (const uint32_t *) r[0] + d % 4 * 2, * z = (const uint32_t *) r[1] + d % 4 * 2;
                uint4 a = make_uint4(x[0], z[0], x[1], z[1]);
#endif /* CELLS_16 */
                tile_multiply(score[n], a, q[1][d][lane]);
                tile_multiply(score[n], a, q[0][d][lane]);
            }
#ifndef CELLS_16
            float by[2] = {*cell_scale(p.a[3], CELL(skip + min(cell, cells - 1)), kv), *cell_scale(p.a[3], CELL(skip + min(cell + 8, cells - 1)), kv)};
            #pragma unroll
            for (int i = 0; i < 4; i++) { score[n][i] *= by[i >> 1]; }
#endif /* ! CELLS_16 */
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (cell + (i >> 1) * 8 >= cells) { score[n][i] = -INFINITY; }
            most[i & 1] = fmaxf(most[i & 1], score[n][i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        for (int o = 16; o > 2; o >>= 1) { most[i] = fmaxf(most[i], __shfl_xor_sync(~0u, most[i], o)); }
        if (g == 0) { part[warp][f * 2 + i] = most[i]; }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; i++) { for (int w = 0; w < 16; w++) { most[i] = fmaxf(most[i], part[w][f * 2 + i]); } }
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < (CELL_TILES + 15) / 16; n++) {
        if (n * 16 + warp < tiles) {
#ifndef CELLS_16
            // With the highest number of the cell's values, as those come without their scale. So a share stays far from the ends of 16 bits.
#endif /* ! CELLS_16 */
            int cell = (n * 16 + warp) * 16 + g;
#ifndef CELLS_16
            float high[2] = {127 * *cell_scale(p.a[4], CELL(skip + min(cell, cells - 1)), kv), 127 * *cell_scale(p.a[4], CELL(skip + min(cell + 8, cells - 1)), kv)};
#endif /* ! CELLS_16 */
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float e = expf(score[n][i] - most[i & 1]);
                total[i & 1] += e;
#ifndef CELLS_16
                share[cell + (i >> 1) * 8][f * 2 + (i & 1)] = __float2half(e * high[i >> 1]);
#else /* CELLS_16 */
                share[cell + (i >> 1) * 8][f * 2 + (i & 1)] = __float2half(e);
#endif /* CELLS_16 */
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        for (int o = 16; o > 2; o >>= 1) { total[i] += __shfl_xor_sync(~0u, total[i], o); }
        if (g == 0) { part[warp][f * 2 + i] = total[i]; }
    }
    __syncthreads();
    // Values: numbers g and g + 8 of this warp's 16, heads 2 f and 2 f + 1.
    float y[4] = {0};
    for (int n = 0; n < tiles; n++) {
        uint32_t a[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
#ifndef CELLS_16
            const uint8_t * one = cell_at(p.a[4], CELL(skip + min(n * 16 + f * 2 + i * 8, cells - 1)), kv) + warp * 16 + g;
            const uint8_t * two = cell_at(p.a[4], CELL(skip + min(n * 16 + f * 2 + 1 + i * 8, cells - 1)), kv) + warp * 16 + g;
            a[i][0] = opened(one[0] | two[0] << 8); a[i][1] = opened(one[8] | two[8] << 8);
#else /* CELLS_16 */
            const half * one = cell_at(p.a[4], CELL(skip + min(n * 16 + f * 2 + i * 8, cells - 1)), kv) + warp * 16 + g;
            const half * two = cell_at(p.a[4], CELL(skip + min(n * 16 + f * 2 + 1 + i * 8, cells - 1)), kv) + warp * 16 + g;
            a[i][0] = halves(one[0], two[0]); a[i][1] = halves(one[8], two[8]);
#endif /* CELLS_16 */
        }
        const half (* e)[8] = share + n * 16 + f * 2;
        tile_multiply(y, make_uint4(a[0][0], a[0][1], a[1][0], a[1][1]),
            make_uint2(halves(e[0][g], e[1][g]), halves(e[8][g], e[9][g])));
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) { total[i] = 0; for (int w = 0; w < 16; w++) { total[i] += part[w][f * 2 + i]; } }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
#ifndef CELLS_16
        y[i] /= 127;
#endif /* ! CELLS_16 */
        int head = f * 2 + (i & 1), d = warp * 16 + g + (i >> 1) * 8;
        if (PARTS) {
            float * out = F(9) + (int64_t) (blockIdx.y * gridDim.x + blockIdx.x) * PART + head * 258;
            out[d] = y[i];
            if (d == 0) { out[256] = most[i & 1]; out[257] = total[i & 1]; }
        } else { F(0)[((int64_t) t * 16 + kv * 8 + head) * 256 + d] = y[i] / total[i & 1] * sigmoid(x[head * 512 + 256 + d]); }
    }
}
// Groups: (2, tokens), 512 threads, with so few registers that a unit has room for two of them: 10 to 12% faster.
PROGRAM __launch_bounds__(512, 2) attend_many(Args p) { attend_cells<(MOST_CELLS + 15) / 16, false>(p); }
// 9 where the parts go. Groups: (2 * parts, tokens), 512 threads.
PROGRAM attend_part(Args p) { attend_cells<16, true>(p); }
// 0 y, 1 queries and gates, 2 parts, 3 how many. Groups: (16 heads, tokens), 256 threads.
PROGRAM attend_join(Args p) {
    int h = blockIdx.x, parts = N(3);
    const float * from = F(2) + (int64_t) (blockIdx.y * parts * 2 + h / 8) * PART + h % 8 * 258;
    float most = -INFINITY, y = 0, total = 0;
    for (int i = 0; i < parts; i++) { most = fmaxf(most, from[(int64_t) i * 2 * PART + 256]); }
    for (int i = 0; i < parts; i++) {
        const float * f = from + (int64_t) i * 2 * PART;
        // A part without cells has -infinity here, and a share of 0.
        float share = expf(f[256] - most);
        y += f[TID] * share; total += f[257] * share;
    }
    F(0)[((int64_t) blockIdx.y * 16 + h) * 256 + TID] = y / total * sigmoid(F(1)[((int64_t) blockIdx.y * 16 + h) * 512 + 256 + TID]);
}

// ---- The index: which blocks of 4 tokens full attention looks at when it can't look at all of them

// The key of each block that is now whole: the mean of its tokens' keys, normalized, at the position of its first token.
// 0 block keys, 1 the new tokens' keys, 2 the last 4 older ones, 3 weights, 4 older tokens, 5 table of positions or 0. Groups: new blocks, 128 threads.
PROGRAM pool(Args p) {
    __shared__ float s[8], k[128];
    int past = N(4), block = past / 4 + blockIdx.x;
    float sum = 0;
    for (int i = block * 4; i < block * 4 + 4; i++) { sum += i < past ? F(2)[(i & 3) * 128 + TID] : F(1)[(int64_t) (i - past) * 128 + TID]; }
    sum /= 4;
    k[TID] = sum * rsqrtf(group_sum(sum * sum, s) / 128 + 1e-6f) * F(3)[TID];
    __syncthreads();
#ifndef CELLS_16
    float by;
    block_at(p.a[0], block)[TID] = packed(turned(k, TID, block * 4, p.a[5]), &by, s, 4);
    if (TID == 0) { *block_scale(p.a[0], block) = by; }
#else /* CELLS_16 */
    block_at(p.a[0], block)[TID] = __float2half(turned(k, TID, block * 4, p.a[5]));
#endif /* CELLS_16 */
}
// Keeps the last 4 tokens' keys. 0 where, 1 the new tokens' keys, 2 older tokens, 3 new tokens. Groups: up to 4 new tokens, 128 threads.
PROGRAM tail(Args p) {
    int i = N(3) - 1 - blockIdx.x;
    F(0)[((N(2) + i) & 3) * 128 + TID] = F(1)[(int64_t) i * 128 + TID];
}
// How well blocks fit tokens: the sum of 4 heads' scores, without those below 0, with the tensor cores.
// `CONTEXT / 4` of `model.blood`. Up to `NEAR_BLOCKS`, programs with less shared memory choose among them, as more of their groups fit on the card at once.
#define MOST_BLOCKS 102400
#define NEAR_BLOCKS 49152
// Queries as the tensor cores want them, turned by their position, once for all groups. A tile has the 4 heads of 2 tokens; each number is a rounded one and a rest.
// 0 where to, 1 normalized queries, 2 older tokens, 3 tokens, 4 table of positions or 0. Groups: tokens / 2, 256 threads.
#define PAIR (2 * 8 * 32)
PROGRAM turn_pairs(Args p) {
    int lane = TID & 31, d = TID >> 5, g = lane >> 2, f = lane & 3, t = blockIdx.x * 2 + (g >> 2);
    const float * x = F(1) + (int64_t) min(t, N(3) - 1) * 512 + (g & 3) * 128;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = t < N(3) ? turned(x, f * 32 + d * 4 + i, N(2) + t, p.a[4]) : 0; }
    uint2 * to = (uint2 *) p.a[0] + (int64_t) blockIdx.x * PAIR + TID, high, low;
    high.x = two_halves(v[0], v[1], &low.x); high.y = two_halves(v[2], v[3], &low.y);
    to[0] = high; to[256] = low;
}
// 0 scores (MOST_BLOCKS for each token), 1 queries from `turn_pairs`, 2 block keys, 3 older tokens, 4 tokens. Groups: (blocks / 512, tokens / (2 PAIRS)), 256 threads.
template <int PAIRS> static __device__ __forceinline__ void score_tiles(Args p) {
    __shared__ uint2 q[PAIRS][2][8][32];
    int lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3, from = blockIdx.y * PAIRS, pairs = min(PAIRS, (N(4) + 1) / 2 - from), blocks = (N(3) + N(4)) / 4;
    #pragma unroll
    for (int n = 0; n < PAIRS * 2; n++) { if (n < pairs * 2) { q[n >> 1][n & 1][warp][lane] = ((const uint2 *) p.a[1])[(int64_t) (from + (n >> 1)) * PAIR + (n & 1) * 256 + TID]; } }
    __syncthreads();
    for (int s = 0; s < 4; s++) {
        int b = (blockIdx.x * 4 + s) * 128 + warp * 16 + g;
        if (b - g >= blocks) { break; }
        float sum[PAIRS][4] = {{0}};
        int one = min(b, blocks - 1), two = min(b + 8, blocks - 1);
#ifndef CELLS_16
        const uint4 * k0 = (const uint4 *) block_at(p.a[2], one) + f * 2, * k1 = (const uint4 *) block_at(p.a[2], two) + f * 2;
        uint4 r[2][2] = {{k0[0], k0[1]}, {k1[0], k1[1]}};
        float by[2] = {*block_scale(p.a[2], one), *block_scale(p.a[2], two)};
#else /* CELLS_16 */
        const uint4 * k0 = (const uint4 *) block_at(p.a[2], one) + f * 4, * k1 = (const uint4 *) block_at(p.a[2], two) + f * 4;
        uint4 r[2][4] = {{k0[0], k0[1], k0[2], k0[3]}, {k1[0], k1[1], k1[2], k1[3]}};
#endif /* CELLS_16 */
        #pragma unroll
        for (int d = 0; d < 8; d++) {
#ifndef CELLS_16
            uint32_t x = ((const uint32_t *) &r[0][d >> 2])[d & 3], y = ((const uint32_t *) &r[1][d >> 2])[d & 3];
            uint4 a = make_uint4(opened(x & 0xffff), opened(y & 0xffff), opened(x >> 16), opened(y >> 16));
#else /* CELLS_16 */
            const uint32_t * x = (const uint32_t *) &r[0][d >> 1] + d % 2 * 2, * y = (const uint32_t *) &r[1][d >> 1] + d % 2 * 2;
            uint4 a = make_uint4(x[0], y[0], x[1], y[1]);
#endif /* CELLS_16 */
            #pragma unroll
            for (int n = 0; n < PAIRS; n++) { if (n < pairs) { tile_multiply(sum[n], a, q[n][1][d][lane]); tile_multiply(sum[n], a, q[n][0][d][lane]); } }
        }
        #pragma unroll
        for (int n = 0; n < PAIRS; n++) {
            if (n >= pairs) { break; }
            int t = (from + n) * 2 + (f >> 1);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
#ifndef CELLS_16
                float all = (fmaxf(sum[n][i * 2], 0.0f) + fmaxf(sum[n][i * 2 + 1], 0.0f)) * by[i];
#else /* CELLS_16 */
                float all = (fmaxf(sum[n][i * 2], 0.0f) + fmaxf(sum[n][i * 2 + 1], 0.0f));
#endif /* CELLS_16 */
                all += __shfl_xor_sync(~0u, all, 1);
                if ((f & 1) == 0 && t < N(4) && b + i * 8 < (N(3) + t + 1) / 4) { F(0)[(int64_t) t * MOST_BLOCKS + b + i * 8] = all + 0.0f; }
            }
        }
    }
}
PROGRAM score_few(Args p) { score_tiles<1>(p); }
PROGRAM score_blocks(Args p) { score_tiles<4>(p); }
// The sum of `v` of the threads before this one in the group.
static __device__ __forceinline__ int sum_before(int v, int * s) {
    int lane = TID & 31, all = v;
    #pragma unroll
    for (int o = 1; o < 32; o *= 2) { int more = __shfl_up_sync(~0u, all, o); if (lane >= o) { all += more; } }
    __syncthreads();
    if (lane == 31) { s[TID >> 5] = all; }
    __syncthreads();
    int sum = all - v;
    for (int w = 0; w < TID >> 5; w++) { sum += s[w]; }
    __syncthreads();
    return sum;
}
// The blocks that fit a token best, in the order of the text; of equal ones, the first are taken. 0 their numbers, 1 scores, 2 older tokens,
// 3 how many. Groups: tokens, 512 threads. Many scores are asked for at once, as waiting for them is what takes longest.
static __device__ __forceinline__ void best_of(Args p, int * s, int * found, uint32_t * count, uint32_t * more, uint32_t * same) {
    const uint32_t * score = (const uint32_t *) p.a[1] + (int64_t) blockIdx.x * MOST_BLOCKS;
    int blocks = (N(2) + blockIdx.x + 1) / 4, budget = N(3), all = blockDim.x;
    uint32_t * out = (uint32_t *) p.a[0] + (int64_t) blockIdx.x * budget;
    if (blocks <= budget) { for (int b = TID; b < blocks; b += all) { out[b] = b; } return; }
    // The score of the last one that is taken, 11, 10 and 10 bits of it at a time. Numbers from 0 up are in the same order as their bits.
    uint32_t limit = 0;
    int above = 0;
    #pragma unroll
    for (int pass = 0; pass < 3; pass++) {
        const int shift = 20 - pass * 10, bins = pass ? 1024 : 2048;
        for (int i = TID; i < bins; i += all) { count[i] = 0; }
        __syncthreads();
        for (int b = TID; b < blocks; b += all * 4) {
            uint32_t v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) { v[i] = b + i * all < blocks ? score[b + i * all] : ~0u; }
            #pragma unroll
            for (int i = 0; i < 4; i++) { if (v[i] != ~0u && (pass == 0 || v[i] >> (shift + 10) == limit >> (shift + 10))) { atomicAdd(&count[v[i] >> shift & (bins - 1)], 1u); } }
        }
        __syncthreads();
        // Thread 0 has the highest bins.
        int each = max(bins / all, 1), first = bins - 1 - TID * each, sum = 0;
        for (int i = 0; i < each && first - i >= 0; i++) { sum += count[first - i]; }
        int over = above + sum_before(sum, s);
        for (int i = 0; i < each && first - i >= 0; i++) {
            int c = count[first - i];
            if (over < budget && over + c >= budget) { found[0] = first - i; found[1] = over; }
            over += c;
        }
        __syncthreads();
        limit |= (uint32_t) found[0] << shift; above = found[1];
        __syncthreads();
    }
    int words = (blocks + 31) / 32, warps = all / 32;
    for (int w = TID >> 5; w < words; w += warps * 4) {
        uint32_t v[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) { int b = (w + i * warps) * 32 + (TID & 31); v[i] = b < blocks ? score[b] : ~0u; }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t a = __ballot_sync(~0u, v[i] != ~0u && v[i] > limit), e = __ballot_sync(~0u, v[i] == limit);
            if ((TID & 31) == 0 && w + i * warps < words) { more[w + i * warps] = a; same[w + i * warps] = e; }
        }
    }
    __syncthreads();
    int each = (words + all - 1) / all, from = min(TID * each, words), to = min(from + each, words), a = 0, e = 0;
    for (int w = from; w < to; w++) { a += __popc(more[w]); e += __popc(same[w]); }
    int at = sum_before(a, s), ties = sum_before(e, s), left = budget - above;
    // `above` is how many are over the limit; of those equal to it, the first `left` are taken.
    at += min(ties, left);
    for (int w = from; w < to; w++) {
        uint32_t m = more[w], q = same[w];
        for (uint32_t b = m | q; b; b &= b - 1) {
            uint32_t bit = b & -b;
            if (m & bit) { out[at++] = w * 32 + __ffs(bit) - 1; } else if (ties++ < left) { out[at++] = w * 32 + __ffs(bit) - 1; }
        }
    }
}
template <int MOST> static __device__ __forceinline__ void best_among(Args p) {
    __shared__ int s[32], found[2];
    __shared__ uint32_t count[2048], more[MOST / 32], same[MOST / 32];
    best_of(p, s, found, count, more, same);
}
PROGRAM best_blocks(Args p) { best_among<NEAR_BLOCKS>(p); }
PROGRAM best_blocks_far(Args p) { best_among<MOST_BLOCKS>(p); }
// The same for a few tokens, 30% faster in long conversations: after the first 11 bits only those that can still be taken are looked at, mostly 500 to 3,000. If there are
// more than fit, all are gone through as in `best_blocks`. It needs twice the shared memory, so fewer groups fit on the card at once.
#define LISTED 4096
// Numbers of blocks are kept in 16 bits, as there is no room for more. They are in order, so all from `turn` on are those with 65,536 more.
#define BLOCK(i) (which[i] + (MOST > 65536 && (i) >= turn ? 65536 : 0))
template <int MOST> static __device__ __forceinline__ void best_listed(Args p) {
    static_assert(MOST <= 131072, "a block's number has 17 bits");
    __shared__ int s[32], found[2], listed, turn;
    __shared__ uint32_t count[2048], keep[MOST / 32], value[LISTED];
    __shared__ uint16_t which[LISTED];
    const uint32_t * score = (const uint32_t *) p.a[1] + (int64_t) blockIdx.x * MOST_BLOCKS;
    int blocks = (N(2) + blockIdx.x + 1) / 4, budget = N(3), all = blockDim.x;
    uint32_t * out = (uint32_t *) p.a[0] + (int64_t) blockIdx.x * budget;
    if (blocks <= budget) { for (int b = TID; b < blocks; b += all) { out[b] = b; } return; }
    uint32_t limit = 0;
    int above = 0, n = 0;
    #pragma unroll
    for (int pass = 0; pass < 3; pass++) {
        const int shift = 20 - pass * 10, bins = pass ? 1024 : 2048;
        for (int i = TID; i < bins; i += all) { count[i] = 0; }
        __syncthreads();
        if (pass == 0) {
            for (int b = TID; b < blocks; b += all * 4) {
                uint32_t v[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) { v[i] = b + i * all < blocks ? score[b + i * all] : ~0u; }
                #pragma unroll
                for (int i = 0; i < 4; i++) { if (v[i] != ~0u) { atomicAdd(&count[v[i] >> shift & (bins - 1)], 1u); } }
            }
        } else {
            for (int i = TID; i < n; i += all) { if (value[i] >> (shift + 10) == limit >> (shift + 10)) { atomicAdd(&count[value[i] >> shift & (bins - 1)], 1u); } }
        }
        __syncthreads();
        int each = max(bins / all, 1), first = bins - 1 - TID * each, sum = 0;
        for (int i = 0; i < each && first - i >= 0; i++) { sum += count[first - i]; }
        int over = above + sum_before(sum, s);
        for (int i = 0; i < each && first - i >= 0; i++) {
            int c = count[first - i];
            if (over < budget && over + c >= budget) { found[0] = first - i; found[1] = over; if (pass == 0) { listed = over + c; } }
            over += c;
        }
        __syncthreads();
        limit |= (uint32_t) found[0] << shift; above = found[1];
        __syncthreads();
        if (pass == 0) {
            // Those in the bin of the last one that is taken, or above it, in the order of the text.
            n = listed;
            if (n > LISTED) { best_of(p, s, found, count, keep, value); return; }
            int words = (blocks + 31) / 32, warps = all / 32;
            for (int w = TID >> 5; w < words; w += warps * 4) {
                uint32_t v[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) { int b = (w + i * warps) * 32 + (TID & 31); v[i] = b < blocks ? score[b] : ~0u; }
                #pragma unroll
                for (int i = 0; i < 4; i++) { uint32_t m = __ballot_sync(~0u, v[i] != ~0u && v[i] >= limit); if ((TID & 31) == 0 && w + i * warps < words) { keep[w + i * warps] = m; } }
            }
            if (TID == 0) { turn = n; }
            __syncthreads();
            int part = (words + all - 1) / all, from = min(TID * part, words), to = min(from + part, words), a = 0;
            for (int w = from; w < to; w++) { a += __popc(keep[w]); }
            int at = sum_before(a, s);
            for (int w = from; w < to; w++) {
                if (MOST > 65536 && w == 65536 / 32) { turn = at; }
                for (uint32_t m = keep[w]; m; m &= m - 1) { which[at++] = (uint16_t) (w * 32 + __ffs(m) - 1); }
            }
            __syncthreads();
            for (int i = TID; i < n; i += all) { value[i] = score[BLOCK(i)]; }
            __syncthreads();
        }
    }
    int part = (n + all - 1) / all, from = min(TID * part, n), to = min(from + part, n), a = 0, e = 0;
    for (int i = from; i < to; i++) { a += value[i] > limit; e += value[i] == limit; }
    int at = sum_before(a, s), ties = sum_before(e, s), left = budget - above;
    at += min(ties, left);
    for (int i = from; i < to; i++) { if (value[i] > limit) { out[at++] = BLOCK(i); } else if (value[i] == limit && ties++ < left) { out[at++] = BLOCK(i); } }
}
PROGRAM best_few(Args p) { best_listed<NEAR_BLOCKS>(p); }
PROGRAM best_few_far(Args p) { best_listed<MOST_BLOCKS>(p); }

// ---- Experts

// Tells the processor a number while programs run: it looks at that memory of its own until it finds the stamp there.
static __device__ __forceinline__ void tell(uint64_t there, int i, uint32_t v, uint64_t stamp) {
    if (there) { ((volatile uint64_t *) there)[i] = stamp << 32 | v; __threadfence_system(); }
}
// The 8 best experts of each token. 0 their numbers, 1 their shares, 2 scores, 3 how many, 4 where the processor looks, or 0, 5 stamp,
// 6 where to put a list for `own`, or 0: for each job, one choice of a token, its expert, or -1 if an earlier job has the same, and then for each of 8 tokens a byte with the job
// in which it chose that expert, or -1. The token that is done last makes it; behind the 64 jobs is a number that counts them, 0 before and after. Groups: tokens, 256 threads.
static __device__ __forceinline__ void choose_of(Args p, int tokens) {
    __shared__ float best[8];
    const int experts = N(3);
    const float * x = F(2) + (int64_t) blockIdx.x * experts;
    float v = x[TID];
    int rank = 0;
    for (int i = 0; i < experts; i++) { rank += x[i] > v || (x[i] == v && i < TID); }
    if (rank < 8) { best[rank] = v; ((uint32_t *) p.a[0])[blockIdx.x * 8 + rank] = TID; tell(p.a[4], blockIdx.x * 8 + rank, TID, p.a[5]); }
    __syncthreads();
    if (TID < 8) {
        float sum = 0;
        for (int i = 0; i < 8; i++) { sum += expf(best[i] - best[0]); }
        F(1)[blockIdx.x * 8 + TID] = expf(best[TID] - best[0]) / sum;
    }
    if (!p.a[6]) { return; }
    __shared__ int last;
    __syncthreads();
    uint4 * list = (uint4 *) p.a[6];
    if (TID == 0) { __threadfence(); last = atomicAdd((int *) (list + 64), 1) == tokens - 1; __threadfence(); }
    __syncthreads();
    if (!last) { return; }
    if (TID < tokens * 8) {
        const volatile uint32_t * chosen = (const volatile uint32_t *) p.a[0];
        // Not an array: one with a number that isn't constant can end up in slow memory.
        uint32_t expert = chosen[TID], early = ~0u, late = ~0u;
        bool again = false;
        for (int i = 0; i < tokens * 8; i++) {
            if (chosen[i] == expert) {
                int t = i >> 3, by = 8 * (t & 3);
                if (t < 4) { early = (early & ~(255u << by)) | i << by; } else { late = (late & ~(255u << by)) | i << by; }
                again |= i < TID;
            }
        }
        list[TID] = make_uint4(again ? ~0u : expert, early, late, 0);
    }
    if (TID == 0) { *(int *) (list + 64) = 0; }
}
PROGRAM choose(Args p) { choose_of(p, gridDim.x); }
// `choose` and, beside it, `digits` that don't need it: 0 to 6 as for `choose`, 7 tokens, 8 to 15 as for `digits`. Groups: tokens, and those of `digits`; 256 threads.
PROGRAM choose_digits(Args p) {
    int block = blockIdx.x, tokens = N(7);
    if (block < tokens) { choose_of(p, tokens); }
    else { digits_of(Args{{p.a[8], p.a[9], p.a[10], p.a[11], p.a[12], p.a[13], p.a[14], p.a[15]}}, block - tokens); }
}
// 0 y, 1 gate, 2 other factor, 3 how many. Groups: count / 256, 256 threads.
PROGRAM gated(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID;
    if (i < (int64_t) p.a[3]) { F(0)[i] = silu(F(1)[i]) * F(2)[i]; }
}
// What the shared expert adds. 0 y, 1 its results, 2 its gate. Groups: tokens * 8, 256 threads.
PROGRAM join_shared(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID;
    F(0)[i] = F(1)[i] * sigmoid(F(2)[i / 2048]);
}
// Adds experts' results to some tokens. 0 y, 1 results, 2 the shares of each token's 8 experts, 3 the tokens, 4 for each of their 8 experts its
// row in 1, from 1 on, or 0 if it is not in there. Groups: those tokens * 8, 256 threads.
PROGRAM join(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID, at = i / 2048, d = i % 2048, t = ((const uint32_t *) p.a[3])[at];
    float sum = F(0)[t * 2048 + d];
    for (int e = 0; e < 8; e++) {
        int64_t row = ((const uint32_t *) p.a[4])[at * 8 + e];
        if (row) { sum += F(1)[(row - 1) * 2048 + d] * F(2)[t * 8 + e]; }
    }
    F(0)[t * 2048 + d] = sum;
}

// The same for a few tokens, where every choice has its own row, with what `join_shared` and `add_shares` do. 0 streams, 1 results, 2 shares of the
// experts, 3 the shared expert's results, 4 its gate, 5 shares of the streams. Groups: tokens * 8, 256 threads.
PROGRAM join_few(Args p) {
    int64_t i = (int64_t) blockIdx.x * 256 + TID, t = i / 2048, d = i % 2048;
    float sum = F(3)[i] * sigmoid(F(4)[t]);
    #pragma unroll
    for (int e = 0; e < 8; e++) { sum += F(1)[(t * 8 + e) * 2048 + d] * F(2)[t * 8 + e]; }
    #pragma unroll
    for (int s = 0; s < 4; s++) { F(0)[(t * 4 + s) * 2048 + d] += sum * F(5)[t * 4 + s]; }
}
// An expert left the card, and another one has its place. 0 the addresses of all experts, 1 which one left, or -1, 2 which one came, 3 its address.
PROGRAM moved(Args p) {
    uint64_t * at = (uint64_t *) p.a[0];
    if ((int64_t) p.a[1] >= 0) { at[p.a[1]] = 0; }
    at[p.a[2]] = p.a[3];
}

// ---- The n-gram layer

// How much of what the table says each stream lets in. 0 y, 1 keys, 2 queries, 3 values. Groups: tokens * 4, 256 threads.
PROGRAM let_in(Args p) {
    __shared__ float s[8];
    int64_t at = (int64_t) blockIdx.x * 2048;
    const float * v = F(3) + (int64_t) (blockIdx.x / 4) * 2048;
    float sum = 0;
    for (int d = TID; d < 2048; d += 256) { sum += F(1)[at + d] * F(2)[at + d]; }
    float score = group_sum(sum, s) / sqrtf(2048.0f);
    float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
    for (int d = TID; d < 2048; d += 256) { F(0)[at + d] = v[d] * gate; }
}
// Adds it and its convolution over every third token to the streams. 0 streams, 1 let in, 2 the same normalized, 3 taps (BF16),
// 4 the 9 tokens before, 5 tokens. Groups: 32, 256 threads.
PROGRAM recall(Args p) {
    int c = blockIdx.x * 256 + TID, n = N(5);
    const uint16_t * w = (const uint16_t *) p.a[3] + c * 4;
    float * old = F(4), line[9];
    for (int i = 0; i < 9; i++) { line[i] = old[i * 8192 + c]; }
    for (int t = 0; t < n; t++) {
        float v = F(2)[(int64_t) t * 8192 + c];
        float y = line[0] * bf16(w[0]) + line[3] * bf16(w[1]) + line[6] * bf16(w[2]) + v * bf16(w[3]);
        F(0)[(int64_t) t * 8192 + c] += F(1)[(int64_t) t * 8192 + c] + silu(y);
        for (int i = 0; i < 8; i++) { line[i] = line[i + 1]; }
        line[8] = v;
    }
    for (int i = 0; i < 9; i++) { old[i * 8192 + c] = line[i]; }
}

// ---- Drafts

// Puts a token's vector beside each of its streams. 0 y, 1 a vector per token, 2 streams. Groups: tokens * 4, 256 threads.
PROGRAM beside(Args p) {
    int64_t b = blockIdx.x;
    for (int d = TID; d < 2048; d += 256) {
        F(0)[b * 4096 + d] = F(1)[b / 4 * 2048 + d];
        F(0)[b * 4096 + 2048 + d] = F(2)[b * 2048 + d];
    }
}
// The best token and its chance. 0 where the processor looks, 1 scores, 2 how many, 3 stamp. Groups: 1, 1024 threads.
PROGRAM surest(Args p) {
    __shared__ float s[32], top;
    __shared__ int who[32];
    const float * x = F(1);
    float best = -INFINITY, sum = 0;
    int at = 0;
    for (int i = TID; i < N(2); i += 1024) { if (x[i] > best) { best = x[i]; at = i; } }
    for (int o = 16; o; o >>= 1) {
        float v = __shfl_xor_sync(~0u, best, o);
        int i = __shfl_xor_sync(~0u, at, o);
        if (v > best || (v == best && i < at)) { best = v; at = i; }
    }
    if ((TID & 31) == 0) { s[TID >> 5] = best; who[TID >> 5] = at; }
    __syncthreads();
    if (TID == 0) {
        for (int i = 1; i < 32; i++) { if (s[i] > s[0] || (s[i] == s[0] && who[i] < who[0])) { s[0] = s[i]; who[0] = who[i]; } }
        top = s[0];
        tell(p.a[0], 0, who[0], p.a[3]);
    }
    __syncthreads();
    float most = top;
    __syncthreads();
    for (int i = TID; i < N(2); i += 1024) { sum += expf(x[i] - most); }
    sum = group_sum(sum, s);
    if (TID == 0) { float chance = 1 / sum; uint32_t u; memcpy(&u, &chance, 4); tell(p.a[0], 1, u, p.a[3]); }
}
// The 64 best words in each of 8 parts of the list of words, in the order of the list; of equal ones the first. The processor chooses among them, which is
// quicker than sending it all scores. 0 y, a score and a number for each; 1 scores. Groups: 8, tokens; 512 threads.
// A first number of -1 says that too many words of the part are about as good, so that all scores are needed.
#define WORDS 248320
#define BEST 64
#define CLOSE 1024
static __device__ __forceinline__ int score_bin(float v) { return v > -32 ? min((int) ((min(v, 32.0f) + 32) * 32), 2047) : 0; }
PROGRAM best_words(Args p) {
    __shared__ int s[32], least, close, listed;
    __shared__ uint32_t count[2048];
    __shared__ float value[CLOSE];
    __shared__ int which[CLOSE];
    __shared__ bool taken[CLOSE];
    const int part = WORDS / 8, from = blockIdx.x * part, all = blockDim.x;
    const float * x = F(1) + (int64_t) blockIdx.y * WORDS + from;
    float * y = F(0) + (blockIdx.y * 8 + blockIdx.x) * BEST * 2;
    for (int i = TID; i < 2048; i += all) { count[i] = 0; }
    if (TID == 0) { listed = 0; }
    __syncthreads();
    for (int i = TID; i < part; i += all) { atomicAdd(&count[score_bin(x[i])], 1u); }
    __syncthreads();
    int each = 2048 / all, first = 2047 - TID * each, sum = 0;
    for (int i = 0; i < each; i++) { sum += count[first - i]; }
    int over = sum_before(sum, s);
    for (int i = 0; i < each; i++) {
        int c = count[first - i];
        if (over < BEST && over + c >= BEST) { least = first - i; close = over + c; }
        over += c;
    }
    __syncthreads();
    int n = close, bin = least;
    if (n > CLOSE) { if (TID == 0) { y[1] = -1; } return; }
    for (int i = TID; i < part; i += all) {
        float v = x[i];
        if (score_bin(v) >= bin) { int at = atomicAdd(&listed, 1); value[at] = v; which[at] = i; }
    }
    __syncthreads();
    for (int i = TID; i < n; i += all) {
        int better = 0;
        for (int j = 0; j < n; j++) { better += value[j] > value[i] || (value[j] == value[i] && which[j] < which[i]); }
        taken[i] = better < BEST;
    }
    __syncthreads();
    for (int i = TID; i < n; i += all) {
        if (!taken[i]) { continue; }
        int at = 0;
        for (int j = 0; j < n; j++) { at += taken[j] && which[j] < which[i]; }
        y[at * 2] = value[i]; y[at * 2 + 1] = from + which[i];
    }
}
PROGRAM arrange_16(Args p) { arrange<IQ2_XXS>(p); }
PROGRAM arrange_17(Args p) { arrange<IQ2_XS>(p); }
PROGRAM arrange_22(Args p) { arrange<IQ2_S>(p); }
#include "picture.h"
