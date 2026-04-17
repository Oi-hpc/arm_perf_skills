# 内存优化

在大多数实际程序中，性能瓶颈不在计算而在访存。本文档覆盖 AArch64 平台上的内存优化手法，从数据布局到预取策略。

---

## 1. 数据布局优化

### 1.1 AoS → SoA 变换

这是访存优化中收益最高、风险最低的变换。

```cpp
// AoS: 每次处理 x 字段时，y 和 z 白白占据 cache line
struct Particle { float x, y, z, w; };  // 16 bytes
Particle p[1024];
for (int i = 0; i < 1024; ++i) sum += p[i].x;  // 每 64B cache line 只用 4B (x)

// SoA: x 连续存储，cache line 利用率 100%
float px[1024], py[1024], pz[1024], pw[1024];
for (int i = 0; i < 1024; ++i) sum += px[i];
```

**收益量化**: 对于只访问部分字段的场景，SoA 的有效带宽是 AoS 的 `sizeof(struct)/sizeof(field)` 倍。上例为 4x。

### 1.2 Padding 消除 Bank Conflict

某些 cache 实现中，相距 2^N 字节（如 4096）的地址映射到同一 cache set，导致自驱逐 (self-eviction)：

```cpp
// 可能有 bank conflict: 矩阵列间距恰好是 2 的幂
float A[256][256];  // 列 stride = 256 × 4 = 1024 字节

// 修复: padding 破坏对齐
float A[256][256 + 4];  // 列 stride = 260 × 4 = 1040 字节
```

**诊断方法**: 如果特定矩阵尺寸（如 256, 512, 1024）性能异常下降，很可能是 bank conflict。

### 1.3 热/冷数据分离

将频繁访问的字段和偶尔访问的字段拆到不同结构中：

```cpp
// 热数据 (每帧访问)
struct ParticleHot { float x, y, z; float vx, vy, vz; };

// 冷数据 (偶尔访问)
struct ParticleCold { int id; char name[32]; float creation_time; };

ParticleHot  hot[N];   // 紧凑，cache 友好
ParticleCold cold[N];  // 不污染热数据的 cache line
```

---

## 2. Cache 优化

### 2.1 Loop Tiling (分块)

当工作集超出 cache 容量时，将循环分块使每块恰好驻留在 cache 中：

```cpp
// 未分块: 矩阵遍历反复驱逐 cache
for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
        C[i][j] += A[i][k] * B[k][j];

// 分块: 每次处理 TILE×TILE 的块
for (int ii = 0; ii < N; ii += TILE)
  for (int jj = 0; jj < N; jj += TILE)
    for (int kk = 0; kk < N; kk += TILE)
      for (int i = ii; i < ii+TILE; ++i)
        for (int j = jj; j < jj+TILE; ++j)
          for (int k = kk; k < kk+TILE; ++k)
            C[i][j] += A[i][k] * B[k][j];
```

TILE 大小选择：`TILE² × sizeof(element) × 3 ≤ L1D 容量`

### 2.2 Loop Interchange (循环交换)

确保最内层循环访问连续内存：

```cpp
// 差: 最内层遍历行 (RowMajor 下列方向不连续)
for (int j = 0; j < N; ++j)    // 外层
    for (int i = 0; i < N; ++i)  // 内层 → A[i][j] 每步跳 N×4 字节
        sum += A[i][j];

// 好: 最内层遍历列 (RowMajor 下行方向连续)
for (int i = 0; i < N; ++i)    // 外层
    for (int j = 0; j < N; ++j)  // 内层 → A[i][j] 连续访问
        sum += A[i][j];
```

### 2.3 Cache Line 感知的数据结构

- 对齐到 cache line: `alignas(64) float buffer[1024];`
- 确保相关数据在同一 cache line 内
- 避免结构体跨 cache line 边界

---

## 3. 预取 (Prefetch)

### 3.1 ARM 预取指令

```cpp
// C/C++ 内建
__builtin_prefetch(ptr, 0, 3);  // 参数: 地址, 0=读/1=写, 0-3=时间局部性

// NEON/SVE intrinsic
#include <arm_neon.h>
__asm__ volatile("prfm pldl1keep, [%0]" : : "r"(ptr));  // 预取到 L1, 保持
__asm__ volatile("prfm pldl2keep, [%0]" : : "r"(ptr));  // 预取到 L2
__asm__ volatile("prfm pstl1keep, [%0]" : : "r"(ptr));  // 预取 for write

// SVE 预取
svprfb(pg, ptr, SV_PLDL1KEEP);
```

### 3.2 预取时机

预取指令需要在数据被使用前足够远的地方发出：

```
预取提前量 = 预取延迟 × 每 cycle 处理的数据量

示例:
  L2 → L1 延迟 ≈ 10 cycles
  每 cycle 处理 4 floats (16B)
  提前量 = 10 × 16 = 160 字节 = 2.5 个 cache line

  → 在处理地址 p 时，预取 p + 192 (3 个 cache line ahead)
```

### 3.3 预取策略决策

| 访问模式 | 硬件预取器 | 软件预取 | 建议 |
|---------|----------|---------|------|
| 连续顺序 | 很有效 | 通常无额外收益 | 不加 |
| 固定 stride | 部分有效 | 可能有收益 | 先不加，miss 高再试 |
| 随机/间接 | 无效 | 有收益 | 在 gather/scatter 前预取 |
| 链表遍历 | 无效 | 有收益 | 尽早预取下一个节点 |

**经验**: 现代 ARM 大核的硬件预取器对顺序和小 stride 访问已经很好。80% 的场景不需要软件预取。先跑 perf 看 miss 率再决定。

---

## 4. 对齐 (Alignment)

### 4.1 对齐的性能影响

| 情况 | 性能 | 说明 |
|------|------|------|
| 16B 对齐的 `vld1q` | 最优 | 单次 cache line 访问 |
| 未对齐的 `vld1q` | 通常无惩罚 | AArch64 硬件支持未对齐访问 |
| 跨 cache line 的 `vld1q` | 轻微惩罚 | 需要两次 cache line 访问 |
| 跨页边界的访问 | 较大惩罚 | 可能触发两次 TLB 查找 |

**AArch64 特点**: 与 x86 不同，AArch64 的未对齐访问惩罚通常很小。但对齐到 cache line (64B) 仍有好处，特别是在高吞吐场景下。

### 4.2 确保对齐

```cpp
// 栈分配
alignas(64) float buf[256];

// 堆分配
float* p = (float*)aligned_alloc(64, N * sizeof(float));

// C++ 容器
#include <memory>
std::unique_ptr<float[], decltype(&free)> p(
    (float*)aligned_alloc(64, N * sizeof(float)), free);
```

---

## 5. NUMA 优化

### 5.1 NUMA 拓扑

多路服务器（如鲲鹏 920 双路/四路）中，每个 CPU 有本地内存，访问远端内存延迟更高：

```
本地内存访问: ~100 ns
远端内存访问: ~200-300 ns (1.5-3x 慢)
```

### 5.2 NUMA 感知策略

```bash
# 查看 NUMA 拓扑
numactl --hardware

# 绑定到 NUMA 节点 0 的 CPU 和内存
numactl --cpunodebind=0 --membind=0 ./program

# 查看进程的内存分布
numastat -p <pid>
```

### 5.3 编程层面

```cpp
// 使用 libnuma 分配本地内存
#include <numa.h>
void* p = numa_alloc_onnode(size, node_id);

// first-touch 策略: 在使用数据的线程上初始化
// (Linux 默认在首次写入时分配到当前线程所在节点)
#pragma omp parallel for
for (int i = 0; i < N; ++i) a[i] = 0;  // 每个线程初始化自己的部分
```

---

## 6. False Sharing

### 6.1 问题

多线程写同一 cache line 的不同变量时，cache line 在核间反复失效和传输：

```cpp
// 严重 false sharing: 两个线程的计数器在同一 cache line
struct Counters {
    int count_thread0;  // offset 0
    int count_thread1;  // offset 4 — 同一 64B cache line!
};
```

### 6.2 解决

```cpp
// padding 隔离到不同 cache line
struct alignas(64) PaddedCounter {
    int count;
};
PaddedCounter counters[NUM_THREADS];

// 或使用 C++17 hardware_destructive_interference_size
#include <new>
struct alignas(std::hardware_destructive_interference_size) PaddedCounter {
    int count;
};
```

### 6.3 诊断

```bash
# perf c2c (cache-to-cache) 可以检测 false sharing
perf c2c record -- taskset -c 0-3 ./program
perf c2c report
```

---

## 7. 内存带宽优化

### 7.1 带宽上限

```
单通道 DDR4-3200: ~25.6 GB/s
双通道 DDR4-3200: ~51.2 GB/s
鲲鹏 920 (8 通道 DDR4-2933): ~188 GB/s (理论，单路)
```

### 7.2 带宽密集型代码优化

当代码受限于内存带宽（而非计算）时：

1. **减少数据搬运量**: 使用更小的数据类型（float16/int8 替代 float32）
2. **提高计算/访存比**: 每次 load 做更多计算（tiling、fusion）
3. **流式 store**: 对不会再读的数据用 non-temporal store 避免 cache 污染
4. **压缩**: 对稀疏数据使用压缩存储格式

```cpp
// Non-temporal store hint (ARM)
__asm__ volatile("stnp q0, q1, [%0]" : : "r"(ptr) : "memory");
// 注: AArch64 的 STNP 是 hint，不保证 non-temporal 行为

// SVE non-temporal store
svstnt1_f32(pg, ptr, vec);  // SVE 的 NT store 更可靠
```
