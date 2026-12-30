// Whether the card chooses the same blocks as plain sorting, at each length of a conversation, and how long it takes. check/blocks.sh runs it. Needs ~250 MB of the card, no model.
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
#include KERNELS
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
enum { BUDGET = 512 };
template <class K> static double run(K k, int tokens, Args a) {
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e); float ms, best = 1e9;
    for (int i = 0; i < 8; i++) { cudaEventRecord(s); k<<<tokens, 512>>>(a); cudaEventRecord(e); CK(cudaDeviceSynchronize()); cudaEventElapsedTime(&ms, s, e); best = fminf(best, ms * 1000); }
    return best;
}
int main() {
    const int TOKENS = 64; int wrong = 0; std::mt19937 rng(1);
    float * score; uint32_t * out; CK(cudaMalloc(&score, (size_t) TOKENS * MOST_BLOCKS * 4)); CK(cudaMalloc(&out, TOKENS * BUDGET * 4));
    // kind 0: all different; 1: few different ones, so that many tie; 2: most are 0, as below the limit of the index; 3: nearly the same, more than the list holds.
    for (int past : {1000, 4000, 196000, 196600, 196608, 262000, 262143, 262144, 300000, 393216, 409536}) for (int kind = 0; kind < 4; kind++) {
        std::vector<float> h((size_t) TOKENS * MOST_BLOCKS); std::normal_distribution<float> nd;
        for (auto & v : h) { float x = fabsf(nd(rng)); v = kind == 0 ? x : kind == 1 ? floorf(x * 8) : kind == 2 ? (x > 2.6f ? x : 0) : 1 + x * 1e-3f; }
        CK(cudaMemcpy(score, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        double us[2][2] = {{0}};
        for (int few = 0; few < 2; few++) for (int far = past + TOKENS > NEAR_BLOCKS * 4; far < 2; far++) {
            int n = few ? 8 : TOKENS; Args a = {{(uint64_t) out, (uint64_t) score, (uint64_t) past, BUDGET}};
            CK(cudaMemset(out, 0xff, TOKENS * BUDGET * 4));
            us[few][far] = few ? (far ? run(best_few_far, n, a) : run(best_few, n, a)) : (far ? run(best_blocks_far, n, a) : run(best_blocks, n, a));
            std::vector<uint32_t> got(TOKENS * BUDGET); CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < n; t++) {
                int blocks = (past + t + 1) / 4, most = std::min(blocks, (int) BUDGET); const float * s = &h[(size_t) t * MOST_BLOCKS];
                std::vector<uint32_t> want(blocks); for (int i = 0; i < blocks; i++) want[i] = i;
                std::partial_sort(want.begin(), want.begin() + most, want.end(), [&](uint32_t x, uint32_t y) { return s[x] != s[y] ? s[x] > s[y] : x < y; });
                std::sort(want.begin(), want.begin() + most);
                if (!std::equal(want.begin(), want.begin() + most, got.begin() + t * BUDGET)) { wrong++; if (wrong < 9) printf("WRONG: %d tokens, kind %d, few %d, far %d, token %d\n", past, kind, few, far, t); }
            }
        }
        printf("%6d tokens, kind %d: 8 at once %6.1f us, far %6.1f; 64 at once %6.1f, far %6.1f\n", past, kind, us[1][0], us[1][1], us[0][0], us[0][1]);
    }
    printf(wrong ? "%d WRONG\n" : "all the same\n", wrong); return wrong != 0;
}
