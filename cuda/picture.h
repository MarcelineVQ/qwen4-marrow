// ---- Pictures: the programs that turn the patches of one into vectors like those of words. Plain layers, with 16-bit numbers in the tensor cores.
#include <mma.h>
namespace wm = nvcuda::wmma;
typedef wm::fragment<wm::accumulator, 16, 16, 16, float> Sum16;

static __device__ __forceinline__ float bent(float x, int how) {
    if (how == 1) { return 0.5f * x * (1 + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
    return how == 2 ? 0.5f * x * (1 + erff(x * 0.7071067812f)) : x;
}
// 0 y, 1 matrix, 2 what to add to every vector, 3 x, 4 vectors, 5 columns (a multiple of 16), 6 rows, 7 format of the matrix (0 or 30), 8 how to bend y, 9 vectors to
// add or 0. Groups: (rows / 64, vectors / 64), 128 threads.
PROGRAM picture_multiply(Args p) {
    __shared__ half x[64][16], w[64][16];
    __shared__ float out[64][64];
    int cols = N(5), rows = N(6), row = blockIdx.x * 64, one = blockIdx.y * 64, warp = TID >> 5;
    Sum16 sum[4];
    for (int i = 0; i < 4; i++) { wm::fill_fragment(sum[i], 0); }
    for (int c = 0; c < cols; c += 16) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = TID + 128 * k, line = i >> 4, col = c + (i & 15);
            int64_t at = (int64_t) (row + line) * cols + col;
            x[line][i & 15] = one + line < N(4) ? __float2half(F(3)[(int64_t) (one + line) * cols + col]) : __float2half(0);
            w[line][i & 15] = __float2half(row + line >= rows ? 0 : N(7) == 30 ? bf16(((const uint16_t *) p.a[1])[at]) : F(1)[at]);
        }
        __syncthreads();
        wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
        wm::load_matrix_sync(a, x[warp * 16], 16);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
            wm::load_matrix_sync(b, w[i * 16], 16);
            wm::mma_sync(sum[i], a, b, sum[i]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) { wm::store_matrix_sync(&out[warp * 16][i * 16], sum[i], 64, wm::mem_row_major); }
    __syncthreads();
    for (int i = TID; i < 4096; i += 128) {
        int t = one + (i >> 6), r = row + (i & 63);
        if (t < N(4) && r < rows) {
            int64_t at = (int64_t) t * rows + r;
            F(0)[at] = bent(out[i >> 6][i & 63] + F(2)[r], N(8)) + (p.a[9] ? F(9)[at] : 0);
        }
    }
}
#define SEEN 1152
// Makes each vector's mean 0 and its deviation 1. 0 y, 1 x, 2 factors, 3 what to add. Groups: vectors, 128 threads.
PROGRAM picture_level(Args p) {
    __shared__ float s[4];
    const float * x = F(1) + (int64_t) blockIdx.x * SEEN;
    float sum = 0, more = 0;
    for (int i = TID; i < SEEN; i += 128) { sum += x[i]; }
    float mean = group_sum(sum, s) / SEEN;
    for (int i = TID; i < SEEN; i += 128) { more += (x[i] - mean) * (x[i] - mean); }
    float by = rsqrtf(group_sum(more, s) / SEEN + 1e-6f);
    for (int i = TID; i < SEEN; i += 128) { F(0)[(int64_t) blockIdx.x * SEEN + i] = (x[i] - mean) * by * F(2)[i] + F(3)[i]; }
}
// Adds what the model learned for each place, from a table of 48 x 48 that is stretched over the picture. 0 vectors, 1 table, 2 row and column of each, 3 rows,
// 4 columns. Groups: vectors, 128 threads.
PROGRAM picture_place(Args p) {
    const uint32_t * place = (const uint32_t *) p.a[2] + blockIdx.x * 2;
    float y = place[0] * 47.0f / (N(3) - 1), x = place[1] * 47.0f / (N(4) - 1);
    int y0 = min((int) y, 47), x0 = min((int) x, 47), y1 = min(y0 + 1, 47), x1 = min(x0 + 1, 47);
    y -= y0; x -= x0;
    for (int i = TID; i < SEEN; i += 128) {
        #define AT(r, c) F(1)[((r) * 48 + (c)) * SEEN + i]
        F(0)[(int64_t) blockIdx.x * SEEN + i] += (AT(y0, x0) * (1 - x) + AT(y0, x1) * x) * (1 - y) + (AT(y1, x0) * (1 - x) + AT(y1, x1) * x) * y;
        #undef AT
    }
}
// Queries, keys and values of 72 numbers for each of 16 heads, with 8 zeros after them. The first two are turned by row and column.
// 0 where to, 1 all three for some vectors, 2 row and column of each, 3 the first, 4 all vectors. Groups: vectors, 256 threads.
#define HEAD_AT(what, head, t) ((half *) p.a[0] + (((int64_t) (what) * 16 + (head)) * all + (t)) * 80)
PROGRAM picture_turn(Args p) {
    int t = N(3) + blockIdx.x, all = N(4);
    const uint32_t * place = (const uint32_t *) p.a[2] + t * 2;
    for (int i = TID; i < 3 * 16 * 80; i += 256) {
        int d = i % 80, head = i / 80 % 16, what = i / 1280, f = d % 36;
        float v = 0;
        if (d < 72) {
            const float * x = F(1) + (int64_t) blockIdx.x * 3 * SEEN + what * SEEN + head * 72;
            v = x[d];
            if (what < 2) {
                float angle = place[f / 18] * powf(1e4f, -(f % 18) / 18.0f);
                v = d < 36 ? v * cosf(angle) - x[d + 36] * sinf(angle) : v * cosf(angle) + x[d - 36] * sinf(angle);
            }
        }
        HEAD_AT(what, head, t)[d] = __float2half(v);
    }
}
// Every vector looks at all others: once for the highest score, and again for the shares. 0 y, 1 unused, 2 all vectors, 3 what `picture_turn` made.
// Groups: (16 heads, vectors / 64), 128 threads.
PROGRAM picture_look(Args q) {
    __shared__ half room[3][64][80];
    __shared__ float score[64][64], most[64][2];
    Args p; p.a[0] = q.a[3];
    int all = (int) q.a[2], head = blockIdx.x, from = blockIdx.y * 64, warp = TID >> 5, line = TID >> 1;
    float high = -INFINITY, total = 0;
    #define FETCH(slot, what, first) for (int i = TID; i < 5120; i += 128) { int t = (first) + i / 80; room[slot][i / 80][i % 80] = t < all ? HEAD_AT(what, head, t)[i % 80] : __float2half(0); }
    FETCH(0, 0, from)
    Sum16 y[5];
    for (int i = 0; i < 5; i++) { wm::fill_fragment(y[i], 0); }
    for (int round = 0; round < 2; round++) {
        for (int k = 0; k < all; k += 64) {
            FETCH(1, 1, k)
            if (round) { FETCH(2, 2, k) }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                Sum16 s;
                wm::fill_fragment(s, 0);
                #pragma unroll
                for (int d = 0; d < 80; d += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                    wm::load_matrix_sync(a, &room[0][warp * 16][d], 80);
                    wm::load_matrix_sync(b, &room[1][j * 16][d], 80);
                    wm::mma_sync(s, a, b, s);
                }
                wm::store_matrix_sync(&score[warp * 16][j * 16], s, 64, wm::mem_row_major);
            }
            __syncthreads();
            half (* share)[64] = (half (*)[64]) room[1];
            for (int j = TID & 1; j < 64; j += 2) {
                float s = k + j < all ? score[line][j] * 0.1178511302f : -INFINITY;
                if (round) { s = expf(s - high); total += s; share[line][j] = __float2half(s); } else { high = fmaxf(high, s); }
            }
            __syncthreads();
            if (round) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                    wm::load_matrix_sync(a, &share[warp * 16][j * 16], 64);
                    #pragma unroll
                    for (int d = 0; d < 5; d++) {
                        wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                        wm::load_matrix_sync(b, &room[2][j * 16][d * 16], 80);
                        wm::mma_sync(y[d], a, b, y[d]);
                    }
                }
                __syncthreads();
            }
        }
        most[line][TID & 1] = round ? total : high;
        __syncthreads();
        high = fmaxf(most[line][0], most[line][1]); total = round ? most[line][0] + most[line][1] : 0;
        __syncthreads();
        if (round) { most[line][0] = total; }
        __syncthreads();
    }
    float (* out)[80] = (float (*)[80]) room;
    for (int d = 0; d < 5; d++) { wm::store_matrix_sync(&out[warp * 16][d * 16], y[d], 80, wm::mem_row_major); }
    __syncthreads();
    for (int i = TID; i < 5120; i += 128) {
        int t = from + i / 80, d = i % 80;
        if (t < all && d < 72) { ((float *) q.a[0])[(int64_t) t * SEEN + head * 72 + d] = out[i / 80][d] / most[i / 80][0]; }
    }
}
