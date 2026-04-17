/*
 * mem_bandwidth_bench.cpp — 内存带宽与延迟基准测试
 *
 * 测量不同工作集大小下的:
 *   - 顺序读带宽 (NEON vld1q 流水)
 *   - 顺序写带宽 (NEON vst1q 流水)
 *   - 顺序 copy 带宽 (read + write)
 *   - 随机 load 延迟 (pointer chasing)
 *
 * 编译:
 *   g++ -O2 -march=armv8.2-a -o mem_bench mem_bandwidth_bench.cpp
 * 运行:
 *   taskset -c 0 ./mem_bench
 *   CPU_MHZ=2200 taskset -c 0 ./mem_bench   # 带频率校准
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <arm_neon.h>

static inline uint64_t rdtsc() {
    uint64_t val;
    asm volatile("mrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline uint64_t rdfreq() {
    uint64_t val;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static double g_ns_per_tick = 1.0;

static void calibrate() {
    uint64_t freq = rdfreq();
    const char* mhz_env = getenv("CPU_MHZ");
    if (mhz_env) {
        double cpu_hz = atof(mhz_env) * 1e6;
        g_ns_per_tick = 1e9 / cpu_hz;
        printf("Timer freq: %lu Hz, CPU freq: %.0f MHz\n", freq, cpu_hz / 1e6);
    } else {
        g_ns_per_tick = 1e9 / (double)freq;
        printf("Timer freq: %lu Hz (%.2f MHz)\n", freq, freq / 1e6);
        printf("提示: 设置 CPU_MHZ=<主频> 可获得更精确的结果\n");
    }
    printf("\n");
}

static double ticks_to_ns(uint64_t ticks) {
    return (double)ticks * g_ns_per_tick;
}

static double ticks_to_sec(uint64_t ticks) {
    return ticks_to_ns(ticks) / 1e9;
}

static float* alloc_buf(size_t bytes) {
    float* p = (float*)aligned_alloc(64, bytes);
    if (!p) { fprintf(stderr, "alloc failed: %zu bytes\n", bytes); exit(1); }
    memset(p, 0, bytes);
    return p;
}

/* ================================================================
 * 顺序读带宽: NEON vld1q × 8 路展开
 * ================================================================ */
static double bench_seq_read(size_t bytes, int reps) {
    float* buf = alloc_buf(bytes);
    size_t n = bytes / sizeof(float);
    for (size_t i = 0; i < n; ++i) buf[i] = 1.0f;

    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t s4 = s0, s5 = s0, s6 = s0, s7 = s0;

    uint64_t t0 = rdtsc();
    for (int r = 0; r < reps; ++r) {
        const float* p = buf;
        const float* end = buf + n;
        while (p + 32 <= end) {
            s0 = vaddq_f32(s0, vld1q_f32(p));
            s1 = vaddq_f32(s1, vld1q_f32(p + 4));
            s2 = vaddq_f32(s2, vld1q_f32(p + 8));
            s3 = vaddq_f32(s3, vld1q_f32(p + 12));
            s4 = vaddq_f32(s4, vld1q_f32(p + 16));
            s5 = vaddq_f32(s5, vld1q_f32(p + 20));
            s6 = vaddq_f32(s6, vld1q_f32(p + 24));
            s7 = vaddq_f32(s7, vld1q_f32(p + 28));
            p += 32;
        }
    }
    uint64_t t1 = rdtsc();

    volatile float sink = vgetq_lane_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)), 0);
    (void)sink;

    double sec = ticks_to_sec(t1 - t0);
    double gb = (double)bytes * reps / 1e9;
    free(buf);
    return gb / sec;
}

/* ================================================================
 * 顺序写带宽: NEON vst1q × 8 路展开
 * ================================================================ */
static double bench_seq_write(size_t bytes, int reps) {
    float* buf = alloc_buf(bytes);
    size_t n = bytes / sizeof(float);
    float32x4_t val = vdupq_n_f32(1.0f);

    uint64_t t0 = rdtsc();
    for (int r = 0; r < reps; ++r) {
        float* p = buf;
        float* end = buf + n;
        while (p + 32 <= end) {
            vst1q_f32(p, val);
            vst1q_f32(p + 4, val);
            vst1q_f32(p + 8, val);
            vst1q_f32(p + 12, val);
            vst1q_f32(p + 16, val);
            vst1q_f32(p + 20, val);
            vst1q_f32(p + 24, val);
            vst1q_f32(p + 28, val);
            p += 32;
        }
    }
    uint64_t t1 = rdtsc();

    double sec = ticks_to_sec(t1 - t0);
    double gb = (double)bytes * reps / 1e9;
    free(buf);
    return gb / sec;
}

/* ================================================================
 * 顺序 copy 带宽: read + write
 * ================================================================ */
static double bench_seq_copy(size_t bytes, int reps) {
    float* src = alloc_buf(bytes);
    float* dst = alloc_buf(bytes);
    size_t n = bytes / sizeof(float);
    for (size_t i = 0; i < n; ++i) src[i] = 1.0f;

    uint64_t t0 = rdtsc();
    for (int r = 0; r < reps; ++r) {
        const float* sp = src;
        float* dp = dst;
        const float* end = src + n;
        while (sp + 16 <= end) {
            vst1q_f32(dp, vld1q_f32(sp));
            vst1q_f32(dp + 4, vld1q_f32(sp + 4));
            vst1q_f32(dp + 8, vld1q_f32(sp + 8));
            vst1q_f32(dp + 12, vld1q_f32(sp + 12));
            sp += 16;
            dp += 16;
        }
    }
    uint64_t t1 = rdtsc();

    double sec = ticks_to_sec(t1 - t0);
    double gb = (double)bytes * 2 * reps / 1e9;
    free(src);
    free(dst);
    return gb / sec;
}

/* ================================================================
 * 随机 load 延迟: pointer chasing
 * ================================================================ */
static double bench_random_latency(size_t bytes) {
    size_t num_ptrs = bytes / sizeof(void*);
    if (num_ptrs < 64) num_ptrs = 64;
    void** arena = (void**)aligned_alloc(64, num_ptrs * sizeof(void*));
    if (!arena) return -1;

    size_t stride = 64 / sizeof(void*);
    for (size_t i = 0; i < num_ptrs; ++i)
        arena[i] = &arena[(i + stride) % num_ptrs];

    volatile void** ptr = (volatile void**)&arena[0];
    int iters = (bytes <= 64 * 1024) ? 2000000 : 500000;
    for (int w = 0; w < 10000; ++w) ptr = (volatile void**)*ptr;

    uint64_t t0 = rdtsc();
    for (int i = 0; i < iters; ++i)
        ptr = (volatile void**)*ptr;
    uint64_t t1 = rdtsc();

    volatile void* sink = (void*)ptr; (void)sink;
    free(arena);
    return ticks_to_ns(t1 - t0) / iters;
}

/* ================================================================ */
int main() {
    calibrate();

    struct Level { const char* name; size_t bytes; };
    Level levels[] = {
        {"4 KB",     4UL * 1024},
        {"16 KB",   16UL * 1024},
        {"32 KB",   32UL * 1024},
        {"64 KB",   64UL * 1024},
        {"128 KB", 128UL * 1024},
        {"256 KB", 256UL * 1024},
        {"512 KB", 512UL * 1024},
        {"1 MB",     1UL * 1024 * 1024},
        {"2 MB",     2UL * 1024 * 1024},
        {"4 MB",     4UL * 1024 * 1024},
        {"8 MB",     8UL * 1024 * 1024},
        {"16 MB",   16UL * 1024 * 1024},
        {"32 MB",   32UL * 1024 * 1024},
        {"64 MB",   64UL * 1024 * 1024},
    };
    int nlev = sizeof(levels) / sizeof(levels[0]);

    printf("%-12s %12s %12s %12s %12s\n",
           "WorkingSet", "SeqRead", "SeqWrite", "SeqCopy", "RandLat");
    printf("%-12s %12s %12s %12s %12s\n",
           "", "(GB/s)", "(GB/s)", "(GB/s)", "(ns)");
    printf("%-12s %12s %12s %12s %12s\n",
           "------------", "------------", "------------", "------------", "------------");

    for (int i = 0; i < nlev; ++i) {
        int reps = std::max(1, (int)(256UL * 1024 * 1024 / levels[i].bytes));
        reps = std::min(reps, 1000);

        double rd = bench_seq_read(levels[i].bytes, reps);
        double wr = bench_seq_write(levels[i].bytes, reps);
        double cp = bench_seq_copy(levels[i].bytes, reps);
        double lat = bench_random_latency(levels[i].bytes);

        printf("%-12s %12.2f %12.2f %12.2f %12.2f\n",
               levels[i].name, rd, wr, cp, lat);
    }

    printf("\n--- 说明 ---\n");
    printf("SeqRead/Write/Copy: 带宽越大越好 (GB/s)\n");
    printf("RandLat: 随机访问延迟越小越好 (ns)\n");
    printf("带宽/延迟的阶梯变化对应 L1 → L2 → L3 → 主存的边界\n");
    return 0;
}
