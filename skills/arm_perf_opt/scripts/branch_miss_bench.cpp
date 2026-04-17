/*
 * branch_miss_bench.cpp — 分支预测压力测试
 *
 * 测量不同分支模式下的 IPC 和性能:
 *   1. 可预测分支 (always taken / never taken)
 *   2. 随机分支 (50/50, 不可预测)
 *   3. 偏斜分支 (90/10, 部分可预测)
 *   4. Branchless 替代方案 (条件选择)
 *
 * 用于量化分支优化的收益空间。
 *
 * 编译:
 *   g++ -O2 -march=armv8.2-a -o branch_bench branch_miss_bench.cpp
 * 运行:
 *   taskset -c 0 ./branch_bench
 *   # 配合 perf 查看 branch-miss:
 *   perf stat -e cycles,instructions,branches,branch-misses taskset -c 0 ./branch_bench
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static const int N = 1024 * 1024;
static const int REPS = 10;

static int data[N];
static int output[N];

static void fill_predictable() {
    for (int i = 0; i < N; ++i) data[i] = 100;
}

static void fill_random_50() {
    srand(42);
    for (int i = 0; i < N; ++i) data[i] = rand() % 200;
}

static void fill_biased_90() {
    srand(42);
    for (int i = 0; i < N; ++i)
        data[i] = (rand() % 100 < 90) ? 100 + (rand() % 50) : rand() % 50;
}

static void fill_sorted() {
    fill_random_50();
    for (int i = 0; i < N - 1; ++i)
        for (int j = i + 1; j < N && j < i + 32; ++j)
            if (data[j] < data[i]) { int t = data[i]; data[i] = data[j]; data[j] = t; }
    /* 简单的局部排序让分支模式有规律 */
}

/* ================================================================
 * 测试 1: 有分支版本 — if (data[i] >= threshold)
 * ================================================================ */
__attribute__((noinline))
static int bench_branchy(int threshold) {
    int sum = 0;
    for (int r = 0; r < REPS; ++r) {
        for (int i = 0; i < N; ++i) {
            if (data[i] >= threshold)
                sum += data[i];
            else
                sum -= data[i];
        }
    }
    return sum;
}

/* ================================================================
 * 测试 2: 无分支版本 — 条件选择
 * ================================================================ */
__attribute__((noinline))
static int bench_branchless(int threshold) {
    int sum = 0;
    for (int r = 0; r < REPS; ++r) {
        for (int i = 0; i < N; ++i) {
            int val = data[i];
            int mask = -(val >= threshold);
            sum += (val & mask) - (val & ~mask);
        }
    }
    return sum;
}

/* ================================================================
 * 测试 3: NEON 向量化无分支版本
 * ================================================================ */
__attribute__((noinline))
static int bench_neon_branchless(int threshold) {
    int32x4_t vthresh = vdupq_n_s32(threshold);
    int32x4_t vsum = vdupq_n_s32(0);

    for (int r = 0; r < REPS; ++r) {
        vsum = vdupq_n_s32(0);
        for (int i = 0; i < N; i += 4) {
            int32x4_t val = vld1q_s32(&data[i]);
            uint32x4_t mask = vcgeq_s32(val, vthresh);
            int32x4_t pos = vandq_s32(val, vreinterpretq_s32_u32(mask));
            int32x4_t neg = vandq_s32(val, vreinterpretq_s32_u32(vmvnq_u32(mask)));
            vsum = vaddq_s32(vsum, vsubq_s32(pos, neg));
        }
    }
    return vgetq_lane_s32(vsum, 0) + vgetq_lane_s32(vsum, 1) +
           vgetq_lane_s32(vsum, 2) + vgetq_lane_s32(vsum, 3);
}

static double measure(int (*func)(int), int threshold, const char* name) {
    volatile int sink = func(threshold);
    (void)sink;

    uint64_t t0 = rdtsc();
    sink = func(threshold);
    uint64_t t1 = rdtsc();

    double ns_per_elem = (double)(t1 - t0) * (1e9 / rdfreq()) / (N * REPS);
    printf("  %-30s %8.2f ns/elem\n", name, ns_per_elem);
    return ns_per_elem;
}

int main() {
    printf("Branch prediction benchmark (N=%dK, REPS=%d)\n\n", N/1024, REPS);
    int threshold = 100;

    printf("=== 可预测分支 (all >= threshold) ===\n");
    fill_predictable();
    double t_pred_branch = measure(bench_branchy, threshold, "branchy");
    double t_pred_less = measure(bench_branchless, threshold, "branchless (scalar)");
    double t_pred_neon = measure(bench_neon_branchless, threshold, "branchless (NEON)");

    printf("\n=== 随机分支 (50/50) ===\n");
    fill_random_50();
    double t_rand_branch = measure(bench_branchy, threshold, "branchy");
    double t_rand_less = measure(bench_branchless, threshold, "branchless (scalar)");
    double t_rand_neon = measure(bench_neon_branchless, threshold, "branchless (NEON)");

    printf("\n=== 偏斜分支 (90/10) ===\n");
    fill_biased_90();
    double t_bias_branch = measure(bench_branchy, threshold, "branchy");
    double t_bias_less = measure(bench_branchless, threshold, "branchless (scalar)");
    double t_bias_neon = measure(bench_neon_branchless, threshold, "branchless (NEON)");

    printf("\n=== 排序后数据 (分支可学习) ===\n");
    fill_sorted();
    double t_sort_branch = measure(bench_branchy, threshold, "branchy");
    double t_sort_less = measure(bench_branchless, threshold, "branchless (scalar)");
    double t_sort_neon = measure(bench_neon_branchless, threshold, "branchless (NEON)");

    printf("\n--- 结论 ---\n");
    printf("随机分支 vs 可预测分支 (branchy):   %.1fx 慢\n", t_rand_branch / t_pred_branch);
    printf("随机分支: branchless 加速比 (标量): %.1fx\n", t_rand_branch / t_rand_less);
    printf("随机分支: branchless 加速比 (NEON): %.1fx\n", t_rand_branch / t_rand_neon);
    printf("\n提示: 配合 perf stat 运行可查看实际 branch-miss 数\n");

    return 0;
}
