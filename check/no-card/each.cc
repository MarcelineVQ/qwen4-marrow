// Each picture program alone, with random numbers and awkward sizes, against the plain sums in 64 bits.
#include "card.h"
#include <vector>
#include <random>
#include <chrono>
extern "C" int cuLaunchKernel(uint64_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, uint64_t, void **, void **);
extern "C" { void picture_multiply(Args); void picture_look(Args); void picture_level(Args); }
std::mt19937 rng(5); std::normal_distribution<float> d;
template <class T> T * room(size_t n) { T * p = (T *) aligned_alloc(256, (n * sizeof(T) + 255) / 256 * 256); memset((void *) p, 0x7e, n * sizeof(T)); return p; }
double run(void (*f)(Args), unsigned x, unsigned y, unsigned threads, Args a) { void * v = &a; auto t = std::chrono::steady_clock::now(); cuLaunchKernel((uint64_t) f, x, y, 1, threads, 1, 1, 0, 0, &v, 0); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
int bad = 0;
void say(const char * what, double off, double limit, double s) { bool ok = off < limit; bad += !ok; printf("%s %-60s off by %.1e, %.2f s\n", ok ? "ok " : "BAD", what, off, s); fflush(stdout); }
void multiply(int n, int cols, int rows, int how, bool f32, bool more) {
    float * x32 = room<float>((size_t) n * cols), * w32 = room<float>((size_t) rows * cols), * bias = room<float>(rows), * add = room<float>((size_t) n * rows), * y = room<float>((size_t) n * rows + 64);
    half * x16 = room<half>((size_t) n * cols); uint16_t * w16 = room<uint16_t>((size_t) rows * cols);
    for (long i = 0; i < (long) n * cols; i++) { x32[i] = d(rng); x16[i] = __float2half(x32[i]); }
    for (long i = 0; i < (long) rows * cols; i++) { float v = d(rng) * 0.03f; uint32_t u; memcpy(&u, &v, 4); w16[i] = u >> 16; w32[i] = v; }
    for (int i = 0; i < rows; i++) { bias[i] = d(rng); }
    for (long i = 0; i < (long) n * rows; i++) { add[i] = d(rng); }
    Args a = {{(uint64_t) y, f32 ? (uint64_t) w32 : (uint64_t) w16, (uint64_t) bias, (how & 8) ? (uint64_t) x32 : (uint64_t) x16, (uint64_t) n, (uint64_t) cols, (uint64_t) rows, f32 ? 0ull : 30ull, (uint64_t) how, more ? (uint64_t) add : 0}};
    double s = run(picture_multiply, (n + 127) / 128, (rows + 127) / 128, 256, a), most = 0;
    for (int t = 0; t < n; t++) { for (int r = 0; r < rows; r += 1 + (t % 7)) {
        double v = bias[r]; for (int c = 0; c < cols; c++) { v += (double) __half2float(__float2half(x32[(long) t * cols + c])) * (f32 ? w32[(long) r * cols + c] : bf16(w16[(long) r * cols + c])); }
        if ((how & 3) == 1) { v = 0.5 * v * (1 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))); } if ((how & 3) == 2) { v = 0.5 * v * (1 + erf(v * 0.7071067812)); }
        if (more) { v += add[(long) t * rows + r]; }
        double got = (how & 4) ? __half2float(((half *) y)[(long) t * rows + r]) : y[(long) t * rows + r]; most = std::max(most, std::isfinite(got) ? fabs(got - v) : 1e9);
    } }
    uint32_t after; memcpy(&after, (char *) y + (size_t) n * rows * ((how & 4) ? 2 : 4), 4); if (after != 0x7e7e7e7e) { most = 1e9; }
    char what[90]; snprintf(what, 90, "multiply: %d vectors, %d x %d, how %d, %s%s", n, cols, rows, how, f32 ? "F32" : "BF16", more ? ", added" : ""); say(what, most, 0.02, s);
}
void look(int n, float steep) {
    half * h = room<half>((size_t) 3 * 16 * n * 80), * y = room<half>((size_t) n * 1152 + 64);
    for (long i = 0; i < 3l * 16 * n * 80; i++) { h[i] = __float2half(i % 80 < 72 ? d(rng) * (i < 2l * 16 * n * 80 ? steep : 1) : 0); }
    Args a = {{(uint64_t) y, 0, (uint64_t) n, (uint64_t) h}};
    double s = run(picture_look, (n + 127) / 128, 16, 256, a), most = 0;
    for (int e = 0; e < 16; e += 5) { for (int t = 0; t < n; t += 1 + n / 40) {
        std::vector<double> u(n), v(72); double high = -1e300, sum = 0; auto at = [&](int w, int t, int c) { return (double) __half2float(h[(((long) w * 16 + e) * n + t) * 80 + c]); };
        for (int k = 0; k < n; k++) { for (int c = 0; c < 72; c++) { u[k] += at(0, t, c) * at(1, k, c); } u[k] /= sqrt(72.); high = std::max(high, u[k]); }
        for (int k = 0; k < n; k++) { double z = exp(u[k] - high); sum += z; for (int c = 0; c < 72; c++) { v[c] += z * at(2, k, c); } }
        for (int c = 0; c < 72; c++) { double got = __half2float(y[(long) t * 1152 + e * 72 + c]); most = std::max(most, std::isfinite(got) ? fabs(got - v[c] / sum) : 1e9); }
    } }
    if (y[(size_t) n * 1152].v != 0x7e7e) { most = 1e9; }
    char what[90]; snprintf(what, 90, "look: %d vectors, steepness %.1f", n, steep); say(what, most, 0.02, s);
}
void level(int n) {
    float * x = room<float>((size_t) n * 1152), * f = room<float>(1152), * b = room<float>(1152); half * y = room<half>((size_t) n * 1152);
    for (int i = 0; i < n * 1152; i++) { x[i] = d(rng) * 3 + 1; } for (int i = 0; i < 1152; i++) { f[i] = d(rng); b[i] = d(rng); }
    double s = run(picture_level, n, 1, 128, {{(uint64_t) y, (uint64_t) x, (uint64_t) f, (uint64_t) b}}), most = 0;
    for (int t = 0; t < n; t++) { double m = 0, v = 0; for (int i = 0; i < 1152; i++) { m += x[t * 1152 + i]; } m /= 1152; for (int i = 0; i < 1152; i++) { v += (x[t * 1152 + i] - m) * (x[t * 1152 + i] - m); } v = 1 / sqrt(v / 1152 + 1e-6);
        for (int i = 0; i < 1152; i++) { double g = __half2float(y[t * 1152 + i]); most = std::max(most, std::isfinite(g) ? fabs(g - ((x[t * 1152 + i] - m) * v * f[i] + b[i])) : 1e9); } }
    say("level", most, 0.01, s);
}
int main() {
    level(5);
    look(64, 1); look(1, 1); look(65, 1); look(129, 3); look(300, 1); look(300, 0.3);
    multiply(1, 64, 128, 0, false, false); multiply(130, 1152, 200, 0, false, true); multiply(70, 4304, 130, 0, false, true); multiply(100, 1152, 260, 1 + 4, false, false);
    multiply(33, 768, 129, 8, true, false); multiply(40, 4608, 128, 2 + 4, false, false);
    return bad != 0;
}
