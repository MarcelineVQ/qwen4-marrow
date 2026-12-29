// Old and new programs for one matrix, on random weights: how long they take and how far apart their results are. check/bench.sh runs it.
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <initializer_list>
#include KERNELS
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class K> static double timed(K k, int gx, int gy, int threads, Args a) {
    double best = 1e9; cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    for (int i = 0; i < 12; i++) { cudaEventRecord(s); k<<<dim3(gx, gy), threads>>>(a); cudaEventRecord(e); CK(cudaDeviceSynchronize()); float ms; cudaEventElapsedTime(&ms, s, e); best = fmin(best, ms * 1000); }
    return best;
}
#define MATRIX(name, T, rows, cols, each) { \
    int64_t bytes = (int64_t) rows * cols / T::size * T::bytes; uint8_t * w; float * x, * y0, * y1; uint8_t * dg; int R = rows, C = cols; \
    CK(cudaMalloc(&w, bytes + 4096)); CK(cudaMalloc(&x, C * 32)); CK(cudaMalloc(&dg, C * 32)); CK(cudaMalloc(&y0, (int64_t) R * 32)); CK(cudaMalloc(&y1, (int64_t) R * 32)); \
    std::vector<uint8_t> hw(bytes); std::mt19937 rng(1); for (auto & b : hw) b = rng(); \
    for (int64_t i = 0; i < bytes; i += T::bytes) { uint16_t one = 0x2c00; for (int o : {0, T::lows ? 2 : 0}) memcpy(&hw[i + o], &one, 2); } \
    CK(cudaMemcpy(w, hw.data(), bytes, cudaMemcpyHostToDevice)); \
    std::vector<float> hx(C * 8); std::normal_distribution<float> nd; for (auto & v : hx) v = nd(rng); CK(cudaMemcpy(x, hx.data(), C * 32, cudaMemcpyHostToDevice)); \
    Args d = {{(uint64_t) dg, (uint64_t) x, (uint64_t) C, 8, 0, T::woven ? 2 : 1}}; double td = timed(digits, (C * 8 + 2047) / 2048, 1, 256, d); \
    for (int n : {1, 4, 8}) { Args a = {{(uint64_t) y0, (uint64_t) w, (uint64_t) x, (uint64_t) R, (uint64_t) C, (uint64_t) n}}, b = a; b.a[0] = (uint64_t) y1; b.a[2] = (uint64_t) dg; \
        double t0 = n == 1 ? timed(mul_##name, (R + each - 1) / each, 1, 128, a) : timed(few_##name, (R + each - 1) / each, 1, 128, a), t1 = timed(C == 512 ? quick_512_##name : quick_##name, C == 512 ? (R + 63) / 64 : (R + 15) / 16, 1, (C == 512 ? 4 : T::few_warps) * 32, b); \
        std::vector<float> h0(R * n), h1(R * n); CK(cudaMemcpy(h0.data(), y0, R * n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), y1, R * n * 4, cudaMemcpyDeviceToHost)); \
        double diff = 0, size = 0; for (int i = 0; i < R * n; i++) { diff = fmax(diff, fabs(h0[i] - h1[i])); size = fmax(size, fabs(h0[i])); } \
        printf("%-3s %6d x %4d, %d tokens: old %7.1f us (%3.0f GB/s), quick %7.1f us (%3.0f GB/s), digits %.1f, off by %.1e\n", #name, R, C, n, t0, bytes / t0 / 1e3, t1, bytes / t1 / 1e3, td, diff / size); } \
    cudaFree(w); cudaFree(x); cudaFree(dg); cudaFree(y0); cudaFree(y1); }
int main() {
    MATRIX(23, IQ4_XS, 12288, 2048, 8)
    MATRIX(23, IQ4_XS, 2048, 4096, 8)
    MATRIX(23, IQ4_XS, 2048, 512, 8)
    MATRIX(13, Q5_K, 65536, 2048, 8)
    // As many rows as the 8 experts of a token have.
    MATRIX(8, Q8_0, 260, 8192, 4)
    MATRIX(16, IQ2_XXS, 4096, 2048, 8)
    MATRIX(22, IQ2_S, 4096, 2048, 8)
    MATRIX(22, IQ2_S, 16384, 512, 8)
}
