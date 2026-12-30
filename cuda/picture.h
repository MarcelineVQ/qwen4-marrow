// ---- Pictures: the programs that turn the patches of one into vectors like those of words. Plain layers, with 16-bit numbers in the tensor cores.

static __device__ __forceinline__ float bent(float x, int how) {
    if (how == 1) { return 0.5f * x * (1 + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
    return how == 2 ? 0.5f * x * (1 + erff(x * 0.7071067812f)) : x;
}
// 0 y, 1 matrix, 2 what to add to every vector, 3 x, 4 vectors, 5 columns (a multiple of 16), 6 rows, 7 format of the matrix (0 or 30), 8 how to bend y, and 4 more if y
// is in 16 bits, 8 more if x is in 32 (else it is in 16), 9 vectors to add or 0. Groups: (vectors / 128, rows / 128), 256 threads: those that share weights start together.
PROGRAM picture_multiply(Args p) {
    const int SIDE = 128, WIDE = 32;
    __shared__ __align__(16) half x[SIDE][WIDE], w[SIDE][WIDE];
    int count = N(4), cols = N(5), rows = N(6), how = N(8), one = blockIdx.x * SIDE, row = blockIdx.y * SIDE, lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3;
    float sum[SIDE / 8][4] = {{0}};
    for (int c = 0; c < cols; c += WIDE) {
        // 8 numbers beside each other at a time.
        #pragma unroll
        for (int k = 0; k < SIDE * WIDE / 8; k += 256) {
            int i = k + TID, line = i >> 2, col = (i & 3) * 8;
            uint4 a = make_uint4(0, 0, 0, 0), b = a;
            half2 h[4];
            if (c + col < cols) {
                int64_t at = (int64_t) (one + line) * cols + c + col, to = (int64_t) (row + line) * cols + c + col;
                if (one + line < count) {
                    if (how & 8) {
                        const float * v = F(3) + at;
                        for (int j = 0; j < 4; j++) { h[j] = __floats2half2_rn(v[j * 2], v[j * 2 + 1]); }
                        memcpy(&a, h, 16);
                    } else { a = *(const uint4 *) ((const half *) p.a[3] + at); }
                }
                if (row + line < rows) {
                    if (N(7) == 30) {
                        uint4 v = *(const uint4 *) ((const uint16_t *) p.a[1] + to);
                        const uint32_t * u = (const uint32_t *) &v;
                        #pragma unroll
                        for (int j = 0; j < 4; j++) { h[j] = __floats2half2_rn(bf16(u[j] & 0xffff), bf16(u[j] >> 16)); }
                    } else { for (int j = 0; j < 4; j++) { h[j] = __floats2half2_rn(F(1)[to + j * 2], F(1)[to + j * 2 + 1]); } }
                    memcpy(&b, h, 16);
                }
            }
            *(uint4 *) &x[line][col] = a;
            *(uint4 *) &w[line][col] = b;
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < WIDE; d += 16) {
            #define TWO_AT(m, r, k) (*(const uint32_t *) &m[r][k])
            int r = warp * 16 + g, k = d + f * 2;
            uint4 a = make_uint4(TWO_AT(x, r, k), TWO_AT(x, r + 8, k), TWO_AT(x, r, k + 8), TWO_AT(x, r + 8, k + 8));
            #pragma unroll
            for (int j = 0; j < SIDE / 8; j++) { tile_multiply(sum[j], a, make_uint2(TWO_AT(w, j * 8 + g, k), TWO_AT(w, j * 8 + g, k + 8))); }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < SIDE / 8; j++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = one + warp * 16 + g + (i >> 1) * 8, r = row + j * 8 + f * 2 + (i & 1);
            if (t < count && r < rows) {
                int64_t at = (int64_t) t * rows + r;
                float y = bent(sum[j][i] + F(2)[r], how & 3) + (p.a[9] ? F(9)[at] : 0);
                if (how & 4) { ((half *) p.a[0])[at] = __float2half(y); } else { F(0)[at] = y; }
            }
        }
    }
}
#define SEEN 1152
// Makes each vector's mean 0 and its deviation 1. 0 y, in 16 bits, 1 x, 2 factors, 3 what to add. Groups: vectors, 128 threads.
PROGRAM picture_level(Args p) {
    __shared__ float s[4];
    const float * x = F(1) + (int64_t) blockIdx.x * SEEN;
    float sum = 0, more = 0;
    for (int i = TID; i < SEEN; i += 128) { sum += x[i]; }
    float mean = group_sum(sum, s) / SEEN;
    for (int i = TID; i < SEEN; i += 128) { more += (x[i] - mean) * (x[i] - mean); }
    float by = rsqrtf(group_sum(more, s) / SEEN + 1e-6f);
    for (int i = TID; i < SEEN; i += 128) { ((half *) p.a[0])[(int64_t) blockIdx.x * SEEN + i] = __float2half((x[i] - mean) * by * F(2)[i] + F(3)[i]); }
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
// Every vector looks at all others, 64 at a time and only once: when a higher score comes, what was added up so far gets smaller by as much. The shares never leave
// the registers, as the tensor cores want them where they gave the scores. 0 y in 16 bits, 1 unused, 2 all vectors, 3 what `picture_turn` made.
// Groups: (vectors / 128, 16 heads), 256 threads: those that share keys and values start together.
PROGRAM __launch_bounds__(256, 2) picture_look(Args q) {
    // Queries first, then keys, and values with their columns as rows.
    __shared__ __align__(16) half room[128][80];
    half (* keys)[80] = room, (* values)[64] = (half (*)[64]) room[64];
    Args p; p.a[0] = q.a[3];
    int all = (int) q.a[2], head = blockIdx.y, from = blockIdx.x * 128, lane = TID & 31, warp = TID >> 5, g = lane >> 2, f = lane & 3;
    #define EIGHT(what, i, first) ((first) + (i) / 10 < all ? *(const uint4 *) (HEAD_AT(what, head, (first) + (i) / 10) + (i) % 10 * 8) : make_uint4(0, 0, 0, 0))
    for (int i = TID; i < 1280; i += 256) { *(uint4 *) &room[i / 10][i % 10 * 8] = EIGHT(0, i, from); }
    __syncthreads();
    uint4 a[5];
    #pragma unroll
    for (int d = 0; d < 5; d++) {
        int r = warp * 16 + g, k = d * 16 + f * 2;
        a[d] = make_uint4(TWO_AT(room, r, k), TWO_AT(room, r + 8, k), TWO_AT(room, r, k + 8), TWO_AT(room, r + 8, k + 8));
    }
    __syncthreads();
    // Of the vectors g and g + 8 of this warp's 16: numbers 8 j + 2 f and the one after.
    float y[9][4] = {{0}}, high[2] = {-INFINITY, -INFINITY}, total[2] = {0, 0};
    for (int k = 0; k < all; k += 64) {
        for (int i = TID; i < 640; i += 256) {
            *(uint4 *) &keys[i / 10][i % 10 * 8] = EIGHT(1, i, k);
            if (i % 10 < 9) {
                uint4 v = EIGHT(2, i, k);
                #pragma unroll
                for (int j = 0; j < 8; j++) { values[i % 10 * 8 + j][i / 10] = ((const half *) &v)[j]; }
            }
        }
        __syncthreads();
        float s[8][4], now[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) { s[j][i] = 0; }
            #pragma unroll
            for (int d = 0; d < 5; d++) { tile_multiply(s[j], a[d], make_uint2(TWO_AT(keys, j * 8 + g, d * 16 + f * 2), TWO_AT(keys, j * 8 + g, d * 16 + f * 2 + 8))); }
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                s[j][i] = k + j * 8 + f * 2 + (i & 1) < all ? s[j][i] * 0.1178511302f : -INFINITY;
                now[i >> 1] = fmaxf(now[i >> 1], s[j][i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            now[i] = fmaxf(now[i], __shfl_xor_sync(~0u, now[i], 1));
            now[i] = fmaxf(now[i], __shfl_xor_sync(~0u, now[i], 2));
            now[i] = fmaxf(now[i], high[i]);
            float by = expf(high[i] - now[i]);
            high[i] = now[i];
            total[i] *= by;
            #pragma unroll
            for (int c = 0; c < 9; c++) { y[c][i * 2] *= by; y[c][i * 2 + 1] *= by; }
        }
        uint32_t share[8][2];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float u = expf(s[j][i * 2] - high[i]), v = expf(s[j][i * 2 + 1] - high[i]);
                total[i] += u + v;
                half2 h = __floats2half2_rn(u, v);
                memcpy(&share[j][i], &h, 4);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            uint4 b = make_uint4(share[m * 2][0], share[m * 2][1], share[m * 2 + 1][0], share[m * 2 + 1][1]);
            #pragma unroll
            for (int c = 0; c < 9; c++) { tile_multiply(y[c], b, make_uint2(TWO_AT(values, c * 8 + g, m * 16 + f * 2), TWO_AT(values, c * 8 + g, m * 16 + f * 2 + 8))); }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        total[i] += __shfl_xor_sync(~0u, total[i], 1);
        total[i] += __shfl_xor_sync(~0u, total[i], 2);
        int t = from + warp * 16 + g + i * 8;
        if (t < all) {
            #pragma unroll
            for (int c = 0; c < 9; c++) {
                half2 h = __floats2half2_rn(y[c][i * 2] / total[i], y[c][i * 2 + 1] / total[i]);
                *(half2 *) ((half *) q.a[0] + (int64_t) t * SEEN + head * 72 + c * 8 + f * 2) = h;
            }
        }
    }
}
