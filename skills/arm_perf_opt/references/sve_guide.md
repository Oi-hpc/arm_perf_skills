# SVE / SVE2 编程指南

SVE (Scalable Vector Extension) 是 ARMv8.2+ 引入的可变长向量指令集。与 NEON 固定 128-bit 不同，SVE 向量长度 (VL) 由硬件实现决定（128-2048 bit，以 128 为步长）。SVE2 (ARMv9) 在 SVE 基础上增加了定点、位操作、加密等能力。

---

## 1. 核心概念

### 1.1 Vector Length Agnostic (VLA)

SVE 代码不假设具体向量长度——同一份二进制在 VL=128 和 VL=256 的硬件上都能正确运行：

```cpp
#include <arm_sve.h>

void vec_add(float* dst, const float* a, const float* b, int n) {
    for (int i = 0; i < n; i += svcntw()) {         // svcntw(): 当前 VL 能放多少个 float
        svbool_t pg = svwhilelt_b32(i, n);           // 谓词: 处理有效元素
        svfloat32_t va = svld1_f32(pg, &a[i]);       // 只加载 pg 为 true 的 lane
        svfloat32_t vb = svld1_f32(pg, &b[i]);
        svst1_f32(pg, &dst[i], svadd_f32_m(pg, va, vb));
    }
}
```

### 1.2 向量长度与硬件对应

| 平台 | VL (bits) | VL (floats) | 说明 |
|------|-----------|-------------|------|
| 鲲鹏 920 | 256 | 8 | 最早的 SVE 商用实现之一 |
| Fujitsu A64FX | 512 | 16 | 富岳超算 |
| Cortex-A510 | 128 | 4 | ARMv9, SVE2, VL 与 NEON 相同 |
| Neoverse V1/V2 | 256 | 8 | 云服务器 |
| Cortex-X2/X3 | 256 | 8 | 手机大核 |

运行时获取：
```cpp
int vl_bytes = svcntb();  // 向量长度（字节数）
int vl_floats = svcntw(); // 向量长度（float 个数）
```

### 1.3 寄存器

```
z0-z31:  32 个向量寄存器，每个 VL bits 宽
p0-p15:  16 个谓词寄存器，每个 VL/8 bits (每 byte 1 bit)
FFR:     首次故障寄存器 (First Fault Register)，用于投机 load
```

---

## 2. 谓词 (Predication)

谓词是 SVE 与 NEON 最大的区别，也是 VLA 编程的基础。

### 2.1 生成谓词

```cpp
// 循环尾部处理: 生成 [i, n) 范围内有效 lane 的 mask
svbool_t pg = svwhilelt_b32(i, n);

// 全 true 谓词 (用于非尾部迭代)
svbool_t ptrue = svptrue_b32();

// 前 k 个 lane 为 true
svbool_t pk = svwhilelt_b32(0, k);

// 基于条件的谓词
svbool_t pg_gt = svcmpgt_f32(ptrue, va, vb);  // va > vb 的 lane
```

### 2.2 谓词操作模式

SVE 指令有三种谓词模式：

| 后缀 | 含义 | 行为 |
|------|------|------|
| `_m` (merge) | 保持 false lane 的旧值 | `result[i] = pg[i] ? op(a[i],b[i]) : a[i]` |
| `_z` (zero) | false lane 置零 | `result[i] = pg[i] ? op(a[i],b[i]) : 0` |
| `_x` (don't care) | false lane 值不确定 | 编译器可选择最优实现 |

```cpp
// 谓词模式示例
svfloat32_t r_m = svadd_f32_m(pg, va, vb);  // false lane 保持 va 的值
svfloat32_t r_z = svadd_f32_z(pg, va, vb);  // false lane 为 0
svfloat32_t r_x = svadd_f32_x(pg, va, vb);  // false lane 随意
```

**经验**：非尾部迭代用 `_x` (性能最好)，尾部处理用 `_m` 或 `_z`。

### 2.3 用谓词替代分支

```cpp
// 标量 (有分支):
// if (a[i] > 0) dst[i] = a[i] * scale; else dst[i] = 0;

// SVE (无分支):
svbool_t pg_pos = svcmpgt_f32(ptrue, va, svdup_f32(0));
svfloat32_t result = svmul_f32_z(pg_pos, va, svdup_f32(scale));
svst1_f32(ptrue, dst, result);
```

---

## 3. 关键指令模式

### 3.1 循环控制: whilelt + incp

```cpp
// SVE 惯用循环结构
int i = 0;
svbool_t pg = svwhilelt_b32(i, n);
while (svptest_any(svptrue_b32(), pg)) {
    // ... 处理 ...
    i += svcntw();
    pg = svwhilelt_b32(i, n);
}

// 或用 do-while + 计数器递增:
int i = 0;
do {
    svbool_t pg = svwhilelt_b32(i, n);
    svfloat32_t v = svld1_f32(pg, &a[i]);
    // ... 处理 ...
    svst1_f32(pg, &dst[i], v);
    i += svcntw();
} while (i < n);
```

### 3.2 Gather / Scatter (非连续访存)

```cpp
// 按索引数组加载 (gather)
svuint32_t indices = svld1_u32(pg, idx_array);
svfloat32_t gathered = svld1_gather_u32index_f32(pg, base_ptr, indices);

// 按索引数组存储 (scatter)
svst1_scatter_u32index_f32(pg, base_ptr, indices, values);
```

Gather/scatter 吞吐远低于连续 load/store（通常 4-8x 慢），仅在无法重排数据布局时使用。

### 3.3 Reduction

```cpp
// 向量内求和
float sum = svaddv_f32(pg, vec);

// 向量内最大值
float max_val = svmaxv_f32(pg, vec);

// 向量内最小值
float min_val = svminv_f32(pg, vec);
```

### 3.4 首次故障 Load (First-Fault)

安全地投机加载——在可能越界时不触发异常：

```cpp
svfloat32_t v = svldff1_f32(pg, ptr);  // 首个故障之后的 lane 自动置为 inactive
svbool_t active = svrdffr();            // 读取实际成功的 lane mask
```

适用于：字符串处理、搜索等不确定长度的操作。

---

## 4. SVE vs NEON 选型决策

### 4.1 决策表

| 因素 | 选 NEON | 选 SVE |
|------|---------|--------|
| 向量长度 | VL=128 足够 | 需要利用更宽的 VL (256/512) |
| 循环尾部 | 手动处理可接受 | whilelt 自动处理更方便 |
| 代码可移植性 | 只跑特定平台 | 需要跨不同 VL 硬件 |
| Gather/scatter | 不需要 | 有非连续访存模式 |
| 编译器成熟度 | NEON auto-vec 成熟 | SVE auto-vec 持续改进中 |
| 已有代码库 | NEON 代码丰富 | 新项目或重写 |
| FMA 单元对等性 | 已知 NEON FMA 吞吐 | 需验证 SVE FMA 是否对等 |

### 4.2 同一平台的 NEON vs SVE 性能

在 VL=256 的硬件上（如鲲鹏 920）：

```
NEON: 每个寄存器 4 float，一条 fmla = 8 Flops
SVE:  每个寄存器 8 float，一条 fmla = 16 Flops

理论上 SVE 吞吐翻倍，但前提是:
  1. SVE FMA 端口数与 NEON 相同（不一定！需实测）
  2. 更宽的向量不引入额外寄存器压力
  3. 谓词管理开销可忽略
```

**关键警告**: 不能假设 SVE FMA 吞吐 = NEON FMA 吞吐。某些实现中 SVE 和 NEON 共享相同的 128-bit 执行端口，256-bit SVE 操作实际需要 2 个 cycle。必须用微基准实测。

### 4.3 混用策略

NEON 和 SVE 可以在同一程序中混用（不同函数），但：
- 避免在同一个 hot loop 中交替使用两种指令集
- NEON 寄存器 (v0-v31) 和 SVE 寄存器 (z0-z31) 共享物理存储（z0 的低 128-bit 就是 v0）
- 函数边界切换是安全的

---

## 5. SVE2 新增能力

SVE2 (ARMv9 标配) 在 SVE 基础上增加：

| 类别 | 关键指令/能力 | 用途 |
|------|-------------|------|
| 定点算术 | `sqrdmulh`, `sqadd`, `sqsub` | 音频/信号处理 |
| 位操作 | `bdep`, `bext`, `bgrp` | 位域操作、压缩 |
| 多项式 | `pmul`, `pmullb/pmullt` | CRC、加密 |
| 复数 | `cmla`, `cadd` | DSP |
| 直方图 | `histcnt`, `histseg` | 图像处理 |
| 匹配 | `match`, `nmatch` | 字符串搜索 |
| 加宽/缩窄 | `saddlbt`, `subhnt` 等 | 混合精度 |

**实用建议**: 对于浮点计算密集型代码（如线性代数），SVE2 相比 SVE 没有额外收益；SVE2 的价值主要在整数/定点领域。

---

## 6. 编译器 SVE 支持

### 6.1 编译选项

```bash
# GCC: 启用 SVE
g++ -O3 -march=armv8.2-a+sve -o prog prog.cpp

# GCC: SVE2
g++ -O3 -march=armv9-a -o prog prog.cpp

# Clang: 指定具体 CPU
clang++ -O3 -mcpu=neoverse-v1 -o prog prog.cpp
```

### 6.2 Auto-Vectorization 状态

| 编译器 | SVE Auto-vec | 质量 |
|--------|-------------|------|
| GCC 12+ | 支持 | 基本循环可以，复杂模式有缺陷 |
| Clang 15+ | 支持 | 进步快，某些场景优于 GCC |
| ARM Compiler (armclang) | 支持 | ARM 官方维护，SVE 支持最成熟 |

### 6.3 检查向量化结果

```bash
# GCC: 查看是否用了 SVE 指令
objdump -d prog | grep -cE 'ld1w|st1w|fmla.*z[0-9]'

# GCC: 向量化报告
g++ -O3 -march=armv8.2-a+sve -fopt-info-vec-all 2>&1 | grep -i 'sve\|vectorized'
```

---

## 7. 常见陷阱

### 7.1 VL 硬编码

```cpp
// 错误: 假设 VL=256
float buf[8];  // 假设一个向量寄存器放 8 个 float
svst1_f32(svptrue_b32(), buf, vec);  // VL=128 时越界，VL=512 时丢数据

// 正确: 运行时获取 VL
int vl = svcntw();
float* buf = (float*)malloc(vl * sizeof(float));
svst1_f32(svptrue_b32(), buf, vec);
```

### 7.2 谓词遗漏导致越界

```cpp
// 错误: 最后一次迭代可能越界
for (int i = 0; i < n; i += svcntw()) {
    svfloat32_t v = svld1_f32(svptrue_b32(), &a[i]);  // i + svcntw() > n 时越界!
}

// 正确: 用 whilelt 生成尾部谓词
for (int i = 0; i < n; i += svcntw()) {
    svbool_t pg = svwhilelt_b32(i, n);
    svfloat32_t v = svld1_f32(pg, &a[i]);  // 安全
}
```

### 7.3 性能假设不可移植

在 VL=256 平台上调优的 unroll 因子，在 VL=128 或 VL=512 上可能不是最优：
- VL=128: 寄存器有效容量减半，可能需要更多 unroll
- VL=512: 单条指令处理更多数据，可能需要更少 unroll

**建议**: unroll 因子用 `svcntw()` 的倍数表达，而非硬编码。
