/*
 * inst_latency_bench.cpp — AArch64 NEON 指令延迟/吞吐微基准
 *
 * 测量 GEMM kernel 相关指令的延迟和吞吐，用于获取目标微架构参数，
 * 指导 kernel 流水编排和 tile shape 选择。
 *
 * 覆盖指令:
 *   计算: fmla (vec/lane), fadd, fmul
 *   访存: ldr q/d (L1/L2/L3/主存), str q/d
 *   搬运: ins (element insert), dup (broadcast), ext (byte extract)
 *
 * 高级测试:
 *   - load-to-use 安全间距实测 (ldr → N条nop → fmla)
 *   - fmla + ldr 混合指令吞吐 (模拟真实 kernel 指令 mix)
 *   - 多 cache 层级 load 延迟 (pointer chasing, 不同工作集大小)
 *
 * 编译:
 *   g++ -O2 -march=armv8.2-a -o inst_bench inst_latency_bench.cpp
 * 运行:
 *   taskset -c 5 ./inst_bench
 *
 * 原理:
 *   - 吞吐测试: N 条独立指令（无数据依赖），测总 cycle → 吞吐 = N / cycles
 *   - 延迟测试: N 条串行依赖指令（后一条依赖前一条结果），测总 cycle → 延迟 = cycles / N
 *   - cntvct_el0 的频率可能远低于 CPU 主频，输出会标注换算系数
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <arm_neon.h>

#ifdef __aarch64__
static inline uint64_t read_cycle_counter() {
    uint64_t val;
    asm volatile("mrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline uint64_t read_cycle_freq() {
    uint64_t val;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}
#else
#error "This benchmark is AArch64-only"
#endif

#define WARMUP_ITERS  100
#define BENCH_ITERS   10000

/* ================================================================
 * 频率校准: 估算 cntvct 到 CPU cycle 的换算系数
 * ================================================================ */
static double g_timer_to_cpu_ratio = 1.0;

static void calibrate_timer() {
    uint64_t cntfrq = read_cycle_freq();
    const char* mhz_env = getenv("CPU_MHZ");
    if (mhz_env) {
        double cpu_freq = atof(mhz_env) * 1e6;
        g_timer_to_cpu_ratio = cpu_freq / (double)cntfrq;
        printf("Timer freq: %lu Hz, CPU freq (from env): %.0f Hz, ratio: %.2f\n\n",
               cntfrq, cpu_freq, g_timer_to_cpu_ratio);
    } else {
        printf("Timer freq: %lu Hz (%.2f MHz)\n", cntfrq, cntfrq / 1e6);
        printf("提示: 设置 CPU_MHZ=2200 环境变量可自动换算为真实 CPU cycle\n\n");
        g_timer_to_cpu_ratio = 1.0;
    }
}

static inline double ticks_to_cycles(double ticks) {
    return ticks * g_timer_to_cpu_ratio;
}

/* ================================================================
 * 吞吐测试: 独立指令，无数据依赖
 * ================================================================ */

#define DEF_THROUGHPUT_BENCH(NAME, INIT, BODY_x10)                      \
static double throughput_##NAME() {                                     \
    INIT;                                                               \
    for (int w = 0; w < WARMUP_ITERS; ++w) { BODY_x10; }              \
    uint64_t t0 = read_cycle_counter();                                 \
    for (int i = 0; i < BENCH_ITERS; ++i) { BODY_x10; }               \
    uint64_t t1 = read_cycle_counter();                                 \
    double ticks = (double)(t1 - t0);                                   \
    double cycles = ticks_to_cycles(ticks);                             \
    double ops = (double)BENCH_ITERS * 10;                              \
    return ops / cycles;                                                \
}

/* fmla 吞吐: 用不同的累加器寄存器避免依赖 */
DEF_THROUGHPUT_BENCH(fmla,
    float32x4_t a0 = vdupq_n_f32(1.0f);
    float32x4_t a1 = vdupq_n_f32(1.0f);
    float32x4_t b  = vdupq_n_f32(1.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f);
    float32x4_t c1 = vdupq_n_f32(0.0f);
    float32x4_t c2 = vdupq_n_f32(0.0f);
    float32x4_t c3 = vdupq_n_f32(0.0f);
    float32x4_t c4 = vdupq_n_f32(0.0f);
    float32x4_t c5 = vdupq_n_f32(0.0f);
    float32x4_t c6 = vdupq_n_f32(0.0f);
    float32x4_t c7 = vdupq_n_f32(0.0f);
    float32x4_t c8 = vdupq_n_f32(0.0f);
    float32x4_t c9 = vdupq_n_f32(0.0f),
    c0 = vfmaq_f32(c0, a0, b);
    c1 = vfmaq_f32(c1, a1, b);
    c2 = vfmaq_f32(c2, a0, b);
    c3 = vfmaq_f32(c3, a1, b);
    c4 = vfmaq_f32(c4, a0, b);
    c5 = vfmaq_f32(c5, a1, b);
    c6 = vfmaq_f32(c6, a0, b);
    c7 = vfmaq_f32(c7, a1, b);
    c8 = vfmaq_f32(c8, a0, b);
    c9 = vfmaq_f32(c9, a1, b)
)

/* fadd 吞吐 */
DEF_THROUGHPUT_BENCH(fadd,
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f);
    float32x4_t c1 = vdupq_n_f32(0.0f);
    float32x4_t c2 = vdupq_n_f32(0.0f);
    float32x4_t c3 = vdupq_n_f32(0.0f);
    float32x4_t c4 = vdupq_n_f32(0.0f);
    float32x4_t c5 = vdupq_n_f32(0.0f);
    float32x4_t c6 = vdupq_n_f32(0.0f);
    float32x4_t c7 = vdupq_n_f32(0.0f);
    float32x4_t c8 = vdupq_n_f32(0.0f);
    float32x4_t c9 = vdupq_n_f32(0.0f),
    c0 = vaddq_f32(c0, a);
    c1 = vaddq_f32(c1, a);
    c2 = vaddq_f32(c2, a);
    c3 = vaddq_f32(c3, a);
    c4 = vaddq_f32(c4, a);
    c5 = vaddq_f32(c5, a);
    c6 = vaddq_f32(c6, a);
    c7 = vaddq_f32(c7, a);
    c8 = vaddq_f32(c8, a);
    c9 = vaddq_f32(c9, a)
)

/* fmul 吞吐 */
DEF_THROUGHPUT_BENCH(fmul,
    float32x4_t a = vdupq_n_f32(1.000001f);
    float32x4_t c0 = vdupq_n_f32(1.0f);
    float32x4_t c1 = vdupq_n_f32(1.0f);
    float32x4_t c2 = vdupq_n_f32(1.0f);
    float32x4_t c3 = vdupq_n_f32(1.0f);
    float32x4_t c4 = vdupq_n_f32(1.0f);
    float32x4_t c5 = vdupq_n_f32(1.0f);
    float32x4_t c6 = vdupq_n_f32(1.0f);
    float32x4_t c7 = vdupq_n_f32(1.0f);
    float32x4_t c8 = vdupq_n_f32(1.0f);
    float32x4_t c9 = vdupq_n_f32(1.0f),
    c0 = vmulq_f32(c0, a);
    c1 = vmulq_f32(c1, a);
    c2 = vmulq_f32(c2, a);
    c3 = vmulq_f32(c3, a);
    c4 = vmulq_f32(c4, a);
    c5 = vmulq_f32(c5, a);
    c6 = vmulq_f32(c6, a);
    c7 = vmulq_f32(c7, a);
    c8 = vmulq_f32(c8, a);
    c9 = vmulq_f32(c9, a)
)

/* ================================================================
 * 延迟测试: 串行依赖链
 * ================================================================ */

#define DEF_LATENCY_BENCH(NAME, INIT, BODY_x10)                         \
static double latency_##NAME() {                                        \
    INIT;                                                               \
    for (int w = 0; w < WARMUP_ITERS; ++w) { BODY_x10; }              \
    uint64_t t0 = read_cycle_counter();                                 \
    for (int i = 0; i < BENCH_ITERS; ++i) { BODY_x10; }               \
    uint64_t t1 = read_cycle_counter();                                 \
    double ticks = (double)(t1 - t0);                                   \
    double cycles = ticks_to_cycles(ticks);                             \
    double ops = (double)BENCH_ITERS * 10;                              \
    return cycles / ops;                                                \
}

/* fmla 延迟: 同一个累加器串行依赖 */
DEF_LATENCY_BENCH(fmla,
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t b = vdupq_n_f32(1.000001f);
    float32x4_t c = vdupq_n_f32(0.0f),
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b);
    c = vfmaq_f32(c, a, b)
)

/* fadd 延迟 */
DEF_LATENCY_BENCH(fadd,
    float32x4_t a = vdupq_n_f32(0.000001f);
    float32x4_t c = vdupq_n_f32(0.0f),
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a);
    c = vaddq_f32(c, a)
)

/* fmul 延迟 */
DEF_LATENCY_BENCH(fmul,
    float32x4_t a = vdupq_n_f32(1.000001f);
    float32x4_t c = vdupq_n_f32(1.0f),
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a);
    c = vmulq_f32(c, a)
)

/* fmla by-lane 延迟: 同一累加器串行 */
DEF_LATENCY_BENCH(fmla_lane,
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t b = vdupq_n_f32(1.000001f);
    float32x4_t c = vdupq_n_f32(0.0f),
    c = vfmaq_laneq_f32(c, a, b, 0);
    c = vfmaq_laneq_f32(c, a, b, 1);
    c = vfmaq_laneq_f32(c, a, b, 2);
    c = vfmaq_laneq_f32(c, a, b, 3);
    c = vfmaq_laneq_f32(c, a, b, 0);
    c = vfmaq_laneq_f32(c, a, b, 1);
    c = vfmaq_laneq_f32(c, a, b, 2);
    c = vfmaq_laneq_f32(c, a, b, 3);
    c = vfmaq_laneq_f32(c, a, b, 0);
    c = vfmaq_laneq_f32(c, a, b, 1)
)

/* ================================================================
 * 访存指令: ldr q/d 吞吐, str q 吞吐
 * ================================================================ */
static float s_bench_buf[4096] __attribute__((aligned(64)));

/* ldr q 吞吐: 独立 load 到不同寄存器 */
DEF_THROUGHPUT_BENCH(ldr_q,
    const float* p = s_bench_buf;
    float32x4_t r0; float32x4_t r1; float32x4_t r2; float32x4_t r3;
    float32x4_t r4; float32x4_t r5; float32x4_t r6; float32x4_t r7;
    float32x4_t r8; float32x4_t r9;
    (void)r0;(void)r1;(void)r2;(void)r3;(void)r4;
    (void)r5;(void)r6;(void)r7;(void)r8;(void)r9,
    r0 = vld1q_f32(p);
    r1 = vld1q_f32(p + 4);
    r2 = vld1q_f32(p + 8);
    r3 = vld1q_f32(p + 12);
    r4 = vld1q_f32(p + 16);
    r5 = vld1q_f32(p + 20);
    r6 = vld1q_f32(p + 24);
    r7 = vld1q_f32(p + 28);
    r8 = vld1q_f32(p + 32);
    r9 = vld1q_f32(p + 36)
)

/* ldr d (64-bit) 吞吐 */
DEF_THROUGHPUT_BENCH(ldr_d,
    const float* p = s_bench_buf;
    float32x2_t r0; float32x2_t r1; float32x2_t r2; float32x2_t r3;
    float32x2_t r4; float32x2_t r5; float32x2_t r6; float32x2_t r7;
    float32x2_t r8; float32x2_t r9;
    (void)r0;(void)r1;(void)r2;(void)r3;(void)r4;
    (void)r5;(void)r6;(void)r7;(void)r8;(void)r9,
    r0 = vld1_f32(p);
    r1 = vld1_f32(p + 2);
    r2 = vld1_f32(p + 4);
    r3 = vld1_f32(p + 6);
    r4 = vld1_f32(p + 8);
    r5 = vld1_f32(p + 10);
    r6 = vld1_f32(p + 12);
    r7 = vld1_f32(p + 14);
    r8 = vld1_f32(p + 16);
    r9 = vld1_f32(p + 18)
)

/* ldr d 延迟: load → use 依赖链 */
static double latency_ldr_d() {
    float32x2_t sum = vdup_n_f32(0.0f);
    const float* ptr = s_bench_buf;
    for (int w = 0; w < WARMUP_ITERS; ++w)
        sum = vadd_f32(sum, vld1_f32(ptr));
    uint64_t t0 = read_cycle_counter();
    for (int i = 0; i < BENCH_ITERS * 10; ++i) {
        float32x2_t v = vld1_f32(ptr);
        sum = vadd_f32(sum, v);
    }
    uint64_t t1 = read_cycle_counter();
    volatile float sink = vget_lane_f32(sum, 0); (void)sink;
    return ticks_to_cycles((double)(t1 - t0)) / (BENCH_ITERS * 10.0);
}

/* str q 吞吐: 独立 store 到不同地址 */
DEF_THROUGHPUT_BENCH(str_q,
    float* p = s_bench_buf;
    float32x4_t v = vdupq_n_f32(1.0f),
    vst1q_f32(p, v);
    vst1q_f32(p + 4, v);
    vst1q_f32(p + 8, v);
    vst1q_f32(p + 12, v);
    vst1q_f32(p + 16, v);
    vst1q_f32(p + 20, v);
    vst1q_f32(p + 24, v);
    vst1q_f32(p + 28, v);
    vst1q_f32(p + 32, v);
    vst1q_f32(p + 36, v)
)

/* str d 吞吐 */
DEF_THROUGHPUT_BENCH(str_d,
    float* p = s_bench_buf;
    float32x2_t v = vdup_n_f32(1.0f),
    vst1_f32(p, v);
    vst1_f32(p + 2, v);
    vst1_f32(p + 4, v);
    vst1_f32(p + 6, v);
    vst1_f32(p + 8, v);
    vst1_f32(p + 10, v);
    vst1_f32(p + 12, v);
    vst1_f32(p + 14, v);
    vst1_f32(p + 16, v);
    vst1_f32(p + 18, v)
)

/* ================================================================
 * 数据搬运指令: ins, dup, ext
 * ================================================================ */

/* ins (vsetq_lane) 吞吐: 将标量插入向量的不同 lane */
DEF_THROUGHPUT_BENCH(ins_element,
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f);
    float32x4_t v3 = vdupq_n_f32(0.0f);
    float32x4_t v4 = vdupq_n_f32(0.0f);
    float32x4_t v5 = vdupq_n_f32(0.0f);
    float32x4_t v6 = vdupq_n_f32(0.0f);
    float32x4_t v7 = vdupq_n_f32(0.0f);
    float32x4_t v8 = vdupq_n_f32(0.0f);
    float32x4_t v9 = vdupq_n_f32(0.0f);
    float scalar = 1.0f,
    v0 = vsetq_lane_f32(scalar, v0, 0);
    v1 = vsetq_lane_f32(scalar, v1, 1);
    v2 = vsetq_lane_f32(scalar, v2, 2);
    v3 = vsetq_lane_f32(scalar, v3, 3);
    v4 = vsetq_lane_f32(scalar, v4, 0);
    v5 = vsetq_lane_f32(scalar, v5, 1);
    v6 = vsetq_lane_f32(scalar, v6, 2);
    v7 = vsetq_lane_f32(scalar, v7, 3);
    v8 = vsetq_lane_f32(scalar, v8, 0);
    v9 = vsetq_lane_f32(scalar, v9, 1)
)

/* ins 延迟: 串行插入同一向量 */
DEF_LATENCY_BENCH(ins_element,
    float32x4_t v = vdupq_n_f32(0.0f);
    float scalar = 1.0f,
    v = vsetq_lane_f32(scalar, v, 0);
    v = vsetq_lane_f32(scalar + vgetq_lane_f32(v, 0), v, 1);
    v = vsetq_lane_f32(scalar, v, 2);
    v = vsetq_lane_f32(scalar + vgetq_lane_f32(v, 2), v, 3);
    v = vsetq_lane_f32(scalar, v, 0);
    v = vsetq_lane_f32(scalar + vgetq_lane_f32(v, 0), v, 1);
    v = vsetq_lane_f32(scalar, v, 2);
    v = vsetq_lane_f32(scalar + vgetq_lane_f32(v, 2), v, 3);
    v = vsetq_lane_f32(scalar, v, 0);
    v = vsetq_lane_f32(scalar + vgetq_lane_f32(v, 0), v, 1)
)

/* dup (broadcast) 吞吐 */
DEF_THROUGHPUT_BENCH(dup,
    float s0=1.0f; float s1=2.0f; float s2=3.0f; float s3=4.0f; float s4=5.0f;
    float32x4_t r0; float32x4_t r1; float32x4_t r2; float32x4_t r3; float32x4_t r4;
    float32x4_t r5; float32x4_t r6; float32x4_t r7; float32x4_t r8; float32x4_t r9;
    (void)r0;(void)r1;(void)r2;(void)r3;(void)r4;
    (void)r5;(void)r6;(void)r7;(void)r8;(void)r9,
    r0 = vdupq_n_f32(s0);
    r1 = vdupq_n_f32(s1);
    r2 = vdupq_n_f32(s2);
    r3 = vdupq_n_f32(s3);
    r4 = vdupq_n_f32(s4);
    r5 = vdupq_n_f32(s0);
    r6 = vdupq_n_f32(s1);
    r7 = vdupq_n_f32(s2);
    r8 = vdupq_n_f32(s3);
    r9 = vdupq_n_f32(s4)
)

/* ext (vextq) 吞吐 */
DEF_THROUGHPUT_BENCH(ext,
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t b = vdupq_n_f32(2.0f);
    float32x4_t r0; float32x4_t r1; float32x4_t r2; float32x4_t r3; float32x4_t r4;
    float32x4_t r5; float32x4_t r6; float32x4_t r7; float32x4_t r8; float32x4_t r9;
    (void)r0;(void)r1;(void)r2;(void)r3;(void)r4;
    (void)r5;(void)r6;(void)r7;(void)r8;(void)r9,
    r0 = vextq_f32(a, b, 1);
    r1 = vextq_f32(a, b, 2);
    r2 = vextq_f32(a, b, 3);
    r3 = vextq_f32(b, a, 1);
    r4 = vextq_f32(b, a, 2);
    r5 = vextq_f32(a, b, 1);
    r6 = vextq_f32(a, b, 2);
    r7 = vextq_f32(a, b, 3);
    r8 = vextq_f32(b, a, 1);
    r9 = vextq_f32(b, a, 2)
)

/* ================================================================
 * ldr (load) 延迟: 通过 load → use 依赖链
 * ================================================================ */
static double latency_ldr_q() {
    float32x4_t sum = vdupq_n_f32(0.0f);
    const float* ptr = s_bench_buf;

    for (int w = 0; w < WARMUP_ITERS; ++w) {
        sum = vaddq_f32(sum, vld1q_f32(ptr));
    }

    uint64_t t0 = read_cycle_counter();
    for (int i = 0; i < BENCH_ITERS * 10; ++i) {
        float32x4_t v = vld1q_f32(ptr);
        sum = vaddq_f32(sum, v);
    }
    uint64_t t1 = read_cycle_counter();

    volatile float sink = vgetq_lane_f32(sum, 0);
    (void)sink;

    return ticks_to_cycles((double)(t1 - t0)) / (BENCH_ITERS * 10.0);
}

/* ================================================================
 * fmla by-lane 吞吐: fmla v.4s, v.4s, v.s[i]
 * ================================================================ */
DEF_THROUGHPUT_BENCH(fmla_lane,
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t b = vdupq_n_f32(1.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f);
    float32x4_t c1 = vdupq_n_f32(0.0f);
    float32x4_t c2 = vdupq_n_f32(0.0f);
    float32x4_t c3 = vdupq_n_f32(0.0f);
    float32x4_t c4 = vdupq_n_f32(0.0f);
    float32x4_t c5 = vdupq_n_f32(0.0f);
    float32x4_t c6 = vdupq_n_f32(0.0f);
    float32x4_t c7 = vdupq_n_f32(0.0f);
    float32x4_t c8 = vdupq_n_f32(0.0f);
    float32x4_t c9 = vdupq_n_f32(0.0f),
    c0 = vfmaq_laneq_f32(c0, a, b, 0);
    c1 = vfmaq_laneq_f32(c1, a, b, 1);
    c2 = vfmaq_laneq_f32(c2, a, b, 2);
    c3 = vfmaq_laneq_f32(c3, a, b, 3);
    c4 = vfmaq_laneq_f32(c4, a, b, 0);
    c5 = vfmaq_laneq_f32(c5, a, b, 1);
    c6 = vfmaq_laneq_f32(c6, a, b, 2);
    c7 = vfmaq_laneq_f32(c7, a, b, 3);
    c8 = vfmaq_laneq_f32(c8, a, b, 0);
    c9 = vfmaq_laneq_f32(c9, a, b, 1)
)

/* ================================================================
 * 高级测试 1: load-to-use 安全间距实测
 * 在 ldr 和 fmla 之间插入 0~12 条无关 fmla，测量每种间距下的耗时
 * ================================================================ */

#define LOAD_USE_ITERS 100000

static double load_use_gap_test(int gap) {
    float32x4_t acc[13];
    for (int i = 0; i < 13; ++i) acc[i] = vdupq_n_f32(0.0f);
    float32x4_t dummy_a = vdupq_n_f32(1.0f);
    float32x4_t dummy_b = vdupq_n_f32(1.000001f);
    const float* ptr = s_bench_buf;

    for (int w = 0; w < WARMUP_ITERS; ++w) {
        float32x4_t loaded = vld1q_f32(ptr);
        for (int g = 0; g < gap; ++g)
            acc[g] = vfmaq_f32(acc[g], dummy_a, dummy_b);
        acc[12] = vfmaq_f32(acc[12], loaded, dummy_b);
    }

    uint64_t t0 = read_cycle_counter();
    for (int i = 0; i < LOAD_USE_ITERS; ++i) {
        float32x4_t loaded = vld1q_f32(ptr);
        switch (gap) {
            case 12: acc[11] = vfmaq_f32(acc[11], dummy_a, dummy_b); // fallthrough
            case 11: acc[10] = vfmaq_f32(acc[10], dummy_a, dummy_b);
            case 10: acc[9]  = vfmaq_f32(acc[9],  dummy_a, dummy_b);
            case 9:  acc[8]  = vfmaq_f32(acc[8],  dummy_a, dummy_b);
            case 8:  acc[7]  = vfmaq_f32(acc[7],  dummy_a, dummy_b);
            case 7:  acc[6]  = vfmaq_f32(acc[6],  dummy_a, dummy_b);
            case 6:  acc[5]  = vfmaq_f32(acc[5],  dummy_a, dummy_b);
            case 5:  acc[4]  = vfmaq_f32(acc[4],  dummy_a, dummy_b);
            case 4:  acc[3]  = vfmaq_f32(acc[3],  dummy_a, dummy_b);
            case 3:  acc[2]  = vfmaq_f32(acc[2],  dummy_a, dummy_b);
            case 2:  acc[1]  = vfmaq_f32(acc[1],  dummy_a, dummy_b);
            case 1:  acc[0]  = vfmaq_f32(acc[0],  dummy_a, dummy_b);
            case 0:  break;
        }
        acc[12] = vfmaq_f32(acc[12], loaded, dummy_b);
    }
    uint64_t t1 = read_cycle_counter();

    volatile float sink = vgetq_lane_f32(acc[12], 0); (void)sink;
    return ticks_to_cycles((double)(t1 - t0)) / LOAD_USE_ITERS;
}

/* ================================================================
 * 高级测试 2: fmla + ldr 混合指令吞吐
 * 模拟真实 kernel: 每 N 条 fmla 穿插 1 条 ldr
 * ================================================================ */

static double mixed_fmla_ldr(int fmla_per_ldr) {
    float32x4_t acc[10];
    for (int i = 0; i < 10; ++i) acc[i] = vdupq_n_f32(0.0f);
    float32x4_t a_reg = vdupq_n_f32(1.0f);
    float32x4_t b_reg = vdupq_n_f32(1.000001f);
    const float* ptr = s_bench_buf;
    float32x4_t loaded = vdupq_n_f32(0.0f);

    uint64_t t0 = read_cycle_counter();
    for (int i = 0; i < BENCH_ITERS; ++i) {
        for (int rep = 0; rep < 10; ++rep) {
            loaded = vld1q_f32(ptr + (rep & 0xF) * 4);
            for (int f = 0; f < fmla_per_ldr; ++f)
                acc[f % 10] = vfmaq_f32(acc[f % 10], a_reg, b_reg);
        }
    }
    uint64_t t1 = read_cycle_counter();

    volatile float sink = vgetq_lane_f32(acc[0], 0); (void)sink;
    (void)loaded;

    double total_ops = (double)BENCH_ITERS * 10 * (1 + fmla_per_ldr);
    double cycles = ticks_to_cycles((double)(t1 - t0));
    return total_ops / cycles;
}

/* ================================================================
 * 高级测试 3: 多 cache 层级 load 延迟 (pointer chasing)
 * 不同工作集大小 → 命中不同 cache 层级
 * ================================================================ */

static double cache_load_latency(size_t working_set_bytes) {
    size_t num_ptrs = working_set_bytes / sizeof(void*);
    if (num_ptrs < 64) num_ptrs = 64;

    void** arena = (void**)aligned_alloc(64, num_ptrs * sizeof(void*));
    if (!arena) return -1.0;

    for (size_t i = 0; i < num_ptrs; ++i)
        arena[i] = &arena[(i + 64 / sizeof(void*)) % num_ptrs];

    size_t stride = 64 / sizeof(void*);
    for (size_t i = 0; i < num_ptrs; i += stride) {
        size_t next = (i + stride) % num_ptrs;
        arena[i] = &arena[next];
    }

    volatile void** ptr = (volatile void**)&arena[0];
    for (int w = 0; w < 10000; ++w)
        ptr = (volatile void**)*ptr;

    int iters = (working_set_bytes <= 64 * 1024) ? 1000000 : 200000;
    uint64_t t0 = read_cycle_counter();
    for (int i = 0; i < iters; ++i)
        ptr = (volatile void**)*ptr;
    uint64_t t1 = read_cycle_counter();

    volatile void* sink = (void*)ptr; (void)sink;
    free(arena);

    return ticks_to_cycles((double)(t1 - t0)) / iters;
}

/* ================================================================
 * 输出汇总
 * ================================================================ */
static void print_header(const char* section) {
    printf("\n=== %s ===\n", section);
    printf("%-24s %16s %16s\n", "Instruction", "Throughput(/cyc)", "Latency(cyc)");
    printf("%-24s %16s %16s\n", "------------------------",
           "----------------", "----------------");
}

int main() {
    for (int i = 0; i < 4096; ++i) s_bench_buf[i] = 1.0f;
    calibrate_timer();

    print_header("计算指令");
    printf("%-24s %16.2f %16.2f\n", "fmla v.4s (vec)",    throughput_fmla(),      latency_fmla());
    printf("%-24s %16.2f %16.2f\n", "fmla v.4s[i] (lane)",throughput_fmla_lane(),  latency_fmla_lane());
    printf("%-24s %16.2f %16.2f\n", "fadd v.4s",          throughput_fadd(),       latency_fadd());
    printf("%-24s %16.2f %16.2f\n", "fmul v.4s",          throughput_fmul(),       latency_fmul());

    print_header("访存指令");
    printf("%-24s %16.2f %16.2f\n", "ldr q (128-bit)",    throughput_ldr_q(),      latency_ldr_q());
    printf("%-24s %16.2f %16.2f\n", "ldr d (64-bit)",     throughput_ldr_d(),      latency_ldr_d());
    printf("%-24s %16.2f %16s\n",   "str q (128-bit)",    throughput_str_q(),      "-");
    printf("%-24s %16.2f %16s\n",   "str d (64-bit)",     throughput_str_d(),      "-");

    print_header("搬运指令");
    printf("%-24s %16.2f %16.2f\n", "ins (set_lane)",     throughput_ins_element(), latency_ins_element());
    printf("%-24s %16.2f %16s\n",   "dup (broadcast)",    throughput_dup(),         "-");
    printf("%-24s %16.2f %16s\n",   "ext (vextq)",        throughput_ext(),         "-");

    printf("\n=== load-to-use 安全间距测试 ===\n");
    printf("(ldr q → N 条无关 fmla → 使用 loaded 值的 fmla)\n");
    printf("%-8s %16s\n", "间距N", "cycles/iter");
    printf("%-8s %16s\n", "--------", "----------------");
    for (int gap = 0; gap <= 10; ++gap)
        printf("%-8d %16.2f\n", gap, load_use_gap_test(gap));

    printf("\n=== fmla + ldr 混合吞吐测试 ===\n");
    printf("(每 N 条 fmla 穿插 1 条 ldr，测总指令吞吐)\n");
    printf("%-12s %16s\n", "fmla/ldr", "insts/cycle");
    printf("%-12s %16s\n", "------------", "----------------");
    for (int ratio : {2, 4, 6, 8, 10, 12})
        printf("%-12d %16.2f\n", ratio, mixed_fmla_ldr(ratio));

    printf("\n=== 多 cache 层级 load 延迟 (pointer chasing) ===\n");
    printf("%-20s %16s\n", "工作集大小", "cycles/load");
    printf("%-20s %16s\n", "--------------------", "----------------");
    struct { const char* name; size_t bytes; } levels[] = {
        {"4 KB  (L1)",          4UL * 1024},
        {"32 KB (L1)",         32UL * 1024},
        {"64 KB (L1/L2边界)",   64UL * 1024},
        {"256 KB (L2)",       256UL * 1024},
        {"512 KB (L2)",       512UL * 1024},
        {"2 MB  (L2/L3边界)",   2UL * 1024 * 1024},
        {"8 MB  (L3)",         8UL * 1024 * 1024},
        {"32 MB (L3/主存)",    32UL * 1024 * 1024},
    };
    for (auto& lv : levels)
        printf("%-20s %16.2f\n", lv.name, cache_load_latency(lv.bytes));

    printf("\n--- 说明 ---\n");
    printf("吞吐 = 每 cycle 可发射的该指令条数 (越大越好)\n");
    printf("延迟 = 结果可用的 cycle 数 (越小越好)\n");
    printf("load-to-use: cycles/iter 稳定时的最小间距即为安全间距\n");
    printf("混合吞吐: 模拟 kernel 指令 mix，观察 fmla/ldr 比例对吞吐的影响\n");
    if (g_timer_to_cpu_ratio == 1.0)
        printf("提示: 当前结果为 timer tick 单位，设置 CPU_MHZ=<主频> 可换算为 CPU cycle\n");

    return 0;
}
