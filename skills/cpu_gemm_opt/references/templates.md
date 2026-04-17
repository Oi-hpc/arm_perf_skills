# 代码模板

可直接复制修改的代码骨架。以 AArch64 NEON float32、16×6 tile shape 为示例。

---

## 1. Micro-kernel 骨架（C intrinsics 版）

16×6 kernel：16 行 LHS × 6 列 RHS，每次处理 1 个 k 步。
累加器 24 个 (4 planes × 6 cols)，LHS 寄存器 4 个，RHS 寄存器按需加载。

```cpp
#include <arm_neon.h>

// mr=16, nr=6, 处理 C(16×6) += A_packed(16×kc) * B_packed(kc×6)
// A_packed: 按 plane 排列，每 k 步 16 floats (4 planes × 4 floats)
// B_packed: 每 k 步 6 floats 连续存储
void gebp_kernel_16x6(
    float* __restrict__ C, int ldc,
    const float* __restrict__ A_packed,
    const float* __restrict__ B_packed,
    int kc,
    float alpha, float beta)
{
    // 24 个累加器: acc[plane][col], plane=0..3, col=0..5
    float32x4_t acc00 = vdupq_n_f32(0), acc01 = vdupq_n_f32(0);
    float32x4_t acc02 = vdupq_n_f32(0), acc03 = vdupq_n_f32(0);
    float32x4_t acc04 = vdupq_n_f32(0), acc05 = vdupq_n_f32(0);
    float32x4_t acc10 = vdupq_n_f32(0), acc11 = vdupq_n_f32(0);
    float32x4_t acc12 = vdupq_n_f32(0), acc13 = vdupq_n_f32(0);
    float32x4_t acc14 = vdupq_n_f32(0), acc15 = vdupq_n_f32(0);
    float32x4_t acc20 = vdupq_n_f32(0), acc21 = vdupq_n_f32(0);
    float32x4_t acc22 = vdupq_n_f32(0), acc23 = vdupq_n_f32(0);
    float32x4_t acc24 = vdupq_n_f32(0), acc25 = vdupq_n_f32(0);
    float32x4_t acc30 = vdupq_n_f32(0), acc31 = vdupq_n_f32(0);
    float32x4_t acc32 = vdupq_n_f32(0), acc33 = vdupq_n_f32(0);
    float32x4_t acc34 = vdupq_n_f32(0), acc35 = vdupq_n_f32(0);

    const float* a_ptr = A_packed;
    const float* b_ptr = B_packed;

    for (int k = 0; k < kc; ++k) {
        // 加载 4 个 LHS planes (16 floats)
        float32x4_t a0 = vld1q_f32(a_ptr +  0);
        float32x4_t a1 = vld1q_f32(a_ptr +  4);
        float32x4_t a2 = vld1q_f32(a_ptr +  8);
        float32x4_t a3 = vld1q_f32(a_ptr + 12);

        // 加载 RHS 6 个值
        // 方式 1: ldr q + ldr d (4+2)
        float32x4_t b_lo = vld1q_f32(b_ptr);       // b[0..3]
        float b4 = b_ptr[4], b5 = b_ptr[5];

        // --- 流水编排: 先用 a0 做 6 次 FMA，再 a1, a2, a3 ---
        // plane 0
        acc00 = vfmaq_laneq_f32(acc00, a0, b_lo, 0);
        acc01 = vfmaq_laneq_f32(acc01, a0, b_lo, 1);
        acc02 = vfmaq_laneq_f32(acc02, a0, b_lo, 2);
        acc03 = vfmaq_laneq_f32(acc03, a0, b_lo, 3);
        acc04 = vfmaq_n_f32(acc04, a0, b4);
        acc05 = vfmaq_n_f32(acc05, a0, b5);

        // plane 1
        acc10 = vfmaq_laneq_f32(acc10, a1, b_lo, 0);
        acc11 = vfmaq_laneq_f32(acc11, a1, b_lo, 1);
        acc12 = vfmaq_laneq_f32(acc12, a1, b_lo, 2);
        acc13 = vfmaq_laneq_f32(acc13, a1, b_lo, 3);
        acc14 = vfmaq_n_f32(acc14, a1, b4);
        acc15 = vfmaq_n_f32(acc15, a1, b5);

        // plane 2
        acc20 = vfmaq_laneq_f32(acc20, a2, b_lo, 0);
        acc21 = vfmaq_laneq_f32(acc21, a2, b_lo, 1);
        acc22 = vfmaq_laneq_f32(acc22, a2, b_lo, 2);
        acc23 = vfmaq_laneq_f32(acc23, a2, b_lo, 3);
        acc24 = vfmaq_n_f32(acc24, a2, b4);
        acc25 = vfmaq_n_f32(acc25, a2, b5);

        // plane 3
        acc30 = vfmaq_laneq_f32(acc30, a3, b_lo, 0);
        acc31 = vfmaq_laneq_f32(acc31, a3, b_lo, 1);
        acc32 = vfmaq_laneq_f32(acc32, a3, b_lo, 2);
        acc33 = vfmaq_laneq_f32(acc33, a3, b_lo, 3);
        acc34 = vfmaq_n_f32(acc34, a3, b4);
        acc35 = vfmaq_n_f32(acc35, a3, b5);

        a_ptr += 16;  // mr floats per k step
        b_ptr += 6;   // nr floats per k step
    }

    // --- Store 回写 (beta=1 路径示例) ---
    // 每列写 4 个 plane (4 × vst1q = 16 floats)，共 6 列
    // 宏简化: STORE_COL(col_offset, acc_p0, acc_p1, acc_p2, acc_p3)
    #define STORE_COL(j, a0_, a1_, a2_, a3_) do { \
        float* col = C + (j) * ldc;               \
        vst1q_f32(col +  0, vaddq_f32(vld1q_f32(col +  0), a0_)); \
        vst1q_f32(col +  4, vaddq_f32(vld1q_f32(col +  4), a1_)); \
        vst1q_f32(col +  8, vaddq_f32(vld1q_f32(col +  8), a2_)); \
        vst1q_f32(col + 12, vaddq_f32(vld1q_f32(col + 12), a3_)); \
    } while(0)

    STORE_COL(0, acc00, acc10, acc20, acc30);
    STORE_COL(1, acc01, acc11, acc21, acc31);
    STORE_COL(2, acc02, acc12, acc22, acc32);
    STORE_COL(3, acc03, acc13, acc23, acc33);
    STORE_COL(4, acc04, acc14, acc24, acc34);
    STORE_COL(5, acc05, acc15, acc25, acc35);

    #undef STORE_COL
}
```

> **注意**: 上面的 intrinsic 版本是功能正确的骨架。实际优化时需要通过 objdump 确认编译器是否按预期排布指令顺序；如果编译器重排导致 load-use stall，需要改用 inline asm 精确控制。

---

## 2. PackA 函数骨架

将 RowMajor 源矩阵按 mr=16 分组、每组按 plane 连续排列。

```cpp
#include <arm_neon.h>
#include <cstring>

// 将 RowMajor 矩阵 A(rows × depth) 按 mr=16 pack
// 输出布局: 每 k 步 16 个 float (4 planes × 4)，共 depth 个 k 步
// rows 不足 mr 时补零
void pack_a_16(float* __restrict__ packed,
               const float* __restrict__ A, int lda,
               int rows, int depth)
{
    const int mr = 16;
    int m = 0;
    for (; m + mr <= rows; m += mr) {
        const float* src[4] = {
            A + (m + 0) * lda,
            A + (m + 4) * lda,
            A + (m + 8) * lda,
            A + (m + 12) * lda,
        };
        for (int k = 0; k < depth; ++k) {
            // plane 0: rows m..m+3 at column k
            for (int r = 0; r < 4; ++r)
                packed[r] = A[(m + r) * lda + k];
            // plane 1: rows m+4..m+7
            for (int r = 0; r < 4; ++r)
                packed[4 + r] = A[(m + 4 + r) * lda + k];
            // plane 2: rows m+8..m+11
            for (int r = 0; r < 4; ++r)
                packed[8 + r] = A[(m + 8 + r) * lda + k];
            // plane 3: rows m+12..m+15
            for (int r = 0; r < 4; ++r)
                packed[12 + r] = A[(m + 12 + r) * lda + k];
            packed += mr;
        }
    }
    // 尾部 rows 不足 mr: 补零 pack（省略，实际实现需处理）
}

// PackB: 将 RowMajor B(depth × cols) 按 nr=6 连续拷贝
// 如果 B 本身是 RowMajor 且 cols=6，pack 退化为 memcpy
void pack_b_6(float* __restrict__ packed,
              const float* __restrict__ B, int ldb,
              int depth, int cols)
{
    const int nr = 6;
    int n = 0;
    for (; n + nr <= cols; n += nr) {
        for (int k = 0; k < depth; ++k) {
            for (int j = 0; j < nr; ++j)
                packed[j] = B[k * ldb + (n + j)];
            packed += nr;
        }
    }
    // 尾部 cols 不足 nr: 补零 pack（省略）
}
```

---

## 3. GEBP 三层循环骨架

```cpp
// C(M×N) += alpha * A(M×K) * B(K×N), RowMajor
void gemm_gebp(float* C, int ldc,
               const float* A, int lda,
               const float* B, int ldb,
               int M, int N, int K,
               float alpha, float beta,
               int mc, int kc, int nc)
{
    // 分配 pack buffer（实际应预分配复用）
    float* packA = (float*)aligned_alloc(64, mc * kc * sizeof(float));
    float* packB = (float*)aligned_alloc(64, kc * nc * sizeof(float));

    for (int k0 = 0; k0 < K; k0 += kc) {
        int kb = std::min(kc, K - k0);

        for (int n0 = 0; n0 < N; n0 += nc) {
            int nb = std::min(nc, N - n0);
            pack_b_6(packB, B + k0 * ldb + n0, ldb, kb, nb);

            for (int m0 = 0; m0 < M; m0 += mc) {
                int mb = std::min(mc, M - m0);
                pack_a_16(packA, A + m0 * lda + k0, lda, mb, kb);

                // 调用 micro-kernel 处理 mc×nc 块
                // 内部再按 mr×nr 分 tile
                for (int mi = 0; mi < mb; mi += 16) {
                    for (int ni = 0; ni < nb; ni += 6) {
                        gebp_kernel_16x6(
                            C + (m0 + mi) * ldc + (n0 + ni), ldc,
                            packA + mi * kb,
                            packB + ni * kb,
                            kb, alpha, beta);
                    }
                }
            }
        }
    }

    free(packA);
    free(packB);
}
```

---

## 4. Benchmark Harness 骨架

```cpp
#include <chrono>
#include <cstdio>
#include <cstdlib>

void gemm_gebp(float*, int, const float*, int,
               const float*, int, int, int, int,
               float, float, int, int, int);

double bench_gemm(int M, int N, int K, int repeats) {
    float* A = (float*)aligned_alloc(64, M * K * sizeof(float));
    float* B = (float*)aligned_alloc(64, K * N * sizeof(float));
    float* C = (float*)aligned_alloc(64, M * N * sizeof(float));

    // 随机初始化
    for (int i = 0; i < M * K; ++i) A[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < K * N; ++i) B[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < M * N; ++i) C[i] = 0.0f;

    // 分块参数（按目标平台 cache 调整）
    int mc = 160, kc = 256, nc = 1024;

    // warmup
    gemm_gebp(C, N, A, K, B, N, M, N, K, 1.0f, 0.0f, mc, kc, nc);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < repeats; ++r)
        gemm_gebp(C, N, A, K, B, N, M, N, K, 1.0f, 1.0f, mc, kc, nc);
    auto t1 = std::chrono::high_resolution_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double flops = 2.0 * M * N * K * repeats;
    double gflops = flops / sec / 1e9;

    printf("M=%4d N=%4d K=%4d : %.2f Gflops (%.3f ms/iter)\n",
           M, N, K, gflops, sec / repeats * 1000);

    free(A); free(B); free(C);
    return gflops;
}

int main() {
    int sizes[] = {64, 128, 256, 512, 1024, 2048};
    for (int s : sizes)
        bench_gemm(s, s, s, s <= 256 ? 200 : 20);
    return 0;
}
```

---

## 5. Cycle 手算表格模板

用于估算 kernel 理论吞吐，与实测对比找出 stall。

```
=== Cycle 估算: 16x6 kernel, 1 k-step ===

指令类型      | 条数 | 端口    | 吞吐(条/cycle) | 理论 cycle
-------------|------|---------|---------------|----------
fmla (FMA)   | 24   | FMA×4   | 4             | 6
ldr q (LHS)  | 4    | LD ×2   | 2             | 2
ldr q (RHS)  | 1    | LD ×2   | 2             | 0.5
ldr d (RHS)  | 1    | LD ×2   | 2             | 0.5
-------------|------|---------|---------------|----------
合计          | 30   |         |               | max(6, 3) = 6 cycles

每 k 步 24 FMA = 48 Flops
理论吞吐 = 48 Flops / 6 cycles = 8 Flops/cycle
峰值 = 4 FMA × 2 Flops × 4 floats = 32 Flops/cycle (fmla 计)

实测 cycles/k-step: ___
差距原因: ___
```
