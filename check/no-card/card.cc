// The few functions of NVIDIA's library that the engine uses, without a card. ORDER=back has the threads run from the last to the first.
#include "card.h"
#include <map>
#include <string>
#include <chrono>
#include <dlfcn.h>
thread_local Place blockIdx, blockDim, threadIdx;
thread_local Warp warps[64];
const int STACK = 65536, MOST = 1024;
static thread_local char * stacks; static thread_local void * at[MOST], * home; static thread_local bool over[MOST];
static thread_local int count, left; static thread_local void (*program)(Args); static thread_local const Args * args;
static const bool back = getenv("ORDER") && !strcmp(getenv("ORDER"), "back");
extern "C" void hop(void ** from, void * to);
asm(R"(
.globl hop
hop: push %rbp; push %rbx; push %r12; push %r13; push %r14; push %r15
 mov %rsp,(%rdi); mov %rsi,%rsp
 pop %r15; pop %r14; pop %r13; pop %r12; pop %rbx; pop %rbp; ret
)");
static int next(int t) { do { t = back ? (t ? t - 1 : count - 1) : (t + 1 < count ? t + 1 : 0); } while (over[t]); return t; }
__attribute__((noinline)) void turn() {
    int me = threadIdx.x, to = next(me);
    if (to == me) { return; }
    threadIdx.x = to; hop(&at[me], at[to]); threadIdx.x = me;
}
static void live() {
    program(*args);
    int me = threadIdx.x; over[me] = true; void * none;
    if (--left == 0) { hop(&none, home); }
    int to = next(me); threadIdx.x = to; hop(&none, at[to]); abort();
}
void product(Warp & w) {
    alignas(32) uint16_t a[16][16], b[8][16]; alignas(32) float c[8][16], r[16];
    for (int l = 0; l < 32; l++) {
        int g = l >> 2, f = l & 3;
        memcpy(&a[g][f * 2], &w.a[l].x, 4); memcpy(&a[g + 8][f * 2], &w.a[l].y, 4); memcpy(&a[g][f * 2 + 8], &w.a[l].z, 4); memcpy(&a[g + 8][f * 2 + 8], &w.a[l].w, 4);
        memcpy(&b[g][f * 2], &w.b[l].x, 4); memcpy(&b[g][f * 2 + 8], &w.b[l].y, 4);
    }
    for (int n = 0; n < 8; n++) { for (int h = 0; h < 2; h++) { _mm256_store_ps(&c[n][h * 8], _mm256_cvtph_ps(_mm_load_si128((__m128i *) &b[n][h * 8]))); } }
    for (int m = 0; m < 16; m++) {
        __m256 x = _mm256_cvtph_ps(_mm_load_si128((__m128i *) &a[m][0])), y = _mm256_cvtph_ps(_mm_load_si128((__m128i *) &a[m][8]));
        for (int n = 0; n < 8; n++) {
            _mm256_store_ps(r, _mm256_fmadd_ps(x, _mm256_load_ps(&c[n][0]), _mm256_mul_ps(y, _mm256_load_ps(&c[n][8]))));
            float s = 0; for (int i = 0; i < 8; i++) { s += r[i]; }
            w.c[(m & 7) * 4 + n / 2][(m >> 3) * 2 + (n & 1)] += s;
        }
    }
}
static std::map<std::string, std::pair<long, double>> spent;
#define API extern "C" int
API cuInit(unsigned) { return 0; }
API cuDeviceGet(int * d, int) { *d = 0; return 0; }
API cuDevicePrimaryCtxRetain(uint64_t * c, int) { *c = 1; return 0; }
API cuDevicePrimaryCtxRelease_v2(int) { return 0; }
API cuCtxSetCurrent(uint64_t) { return 0; }
API cuCtxSynchronize() { return 0; }
API cuMemGetInfo_v2(uint64_t * f, uint64_t * a) { *f = *a = 4ull << 30; return 0; }
API cuMemAlloc_v2(uint64_t * o, uint64_t n) { *o = (uint64_t) aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *o ? 0 : 2; }
API cuMemAllocHost_v2(uint64_t * o, uint64_t n) { return cuMemAlloc_v2(o, n); }
API cuMemsetD8_v2(uint64_t a, uint8_t, uint64_t n) { memset((void *) a, 0x7e, n); return 0; }   // not zeros: 0x7e7e is no number in 16 bits, so that what was never written shows
API cuMemcpyDtoD_v2(uint64_t t, uint64_t f, uint64_t n) { memmove((void *) t, (void *) f, n); return 0; }
API cuMemcpyHtoD_v2(uint64_t t, const void * f, uint64_t n) { memcpy((void *) t, f, n); return 0; }
API cuMemcpyHtoDAsync_v2(uint64_t t, const void * f, uint64_t n, uint64_t) { memcpy((void *) t, f, n); return 0; }
API cuMemcpyDtoH_v2(void * t, uint64_t f, uint64_t n) { memcpy(t, (void *) f, n); return 0; }
API cuModuleLoadData(uint64_t * m, const void *) { *m = 1; return 0; }
API cuModuleGetFunction(uint64_t * f, uint64_t, const char * name) { *f = (uint64_t) dlsym(RTLD_DEFAULT, name); return *f ? 0 : 500; }
API cuStreamCreate(uint64_t * s, unsigned) { *s = 1; return 0; }
API cuStreamQuery(uint64_t) { return 0; }
API cuStreamWaitEvent(uint64_t, uint64_t, unsigned) { return 0; }
API cuEventCreate(uint64_t * e, unsigned) { *e = 1; return 0; }
API cuEventRecord(uint64_t, uint64_t) { return 0; }
API cuLaunchKernel(uint64_t f, unsigned x, unsigned y, unsigned, unsigned threads, unsigned, unsigned, unsigned, uint64_t, void ** given, void **) {
    static const bool skip = getenv("SKIP"); if (skip) { return 0; }   // to time what the processor does
    Args a; memcpy(&a, *given, sizeof a);
    #pragma omp parallel for schedule(dynamic)
    for (long i = 0; i < (long) x * y; i++) {
        if (!stacks) { stacks = (char *) aligned_alloc(4096, (size_t) STACK * MOST); }
        count = left = threads; program = (void (*)(Args)) f; args = &a;
        blockIdx = {(int) (i % x), (int) (i / x), 0}; blockDim = {(int) threads, 1, 1};
        memset(warps, 0, sizeof warps);
        for (int t = 0; t < count; t++) {
            void ** top = (void **) (stacks + (size_t) STACK * (t + 1)) - 2;
            top[0] = (void *) live; for (int k = 1; k <= 6; k++) { top[-k] = 0; }
            at[t] = top - 6; over[t] = false;
        }
        int first = back ? count - 1 : 0; threadIdx = {first, 0, 0};
        hop(&home, at[first]);
    }
    return 0;
}
