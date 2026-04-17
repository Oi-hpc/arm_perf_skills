# NEON 128-bit 编程指南

ARM NEON 是 AArch64 的标准 SIMD 指令集，32 个 128-bit 向量寄存器 (v0-v31)，支持 8/16/32/64-bit 整数和 32/64-bit 浮点。本文档覆盖 NEON intrinsic 编程的核心模式和优化手法。

---

## 1. 寄存器与数据类型

### 1.1 寄存器模型

```
v0-v31: 32 个 128-bit SIMD 寄存器
每个寄存器可视为:
  16 × int8    (int8x16_t)
   8 × int16   (int16x8_t)
   4 × int32   (int32x4_t)  /  4 × float32 (float32x4_t)
   2 × int64   (int64x2_t)  /  2 × float64 (float64x2_t)

也可使用 64-bit 半宽视图 (d0-d31):
   8 × int8    (int8x8_t)
   4 × int16   (int16x4_t)
   2 × int32   (int32x2_t)  /  2 × float32 (float32x2_t)
```

### 1.2 Intrinsic 命名规则

```
v<op>q_<type>        — 128-bit 操作 (q = quad-word)
v<op>_<type>         — 64-bit 操作
v<op>l_<type>        — 加宽操作 (long): 输入窄，输出宽
v<op>n_<type>        — 缩窄操作 (narrow): 输入宽，输出窄
v<op>h_<type>        — 取高半 (high half)

示例:
  vaddq_f32()        — 4×float32 加法
  vmull_s16()        — 4×int16 → 4×int32 加宽乘法
  vaddhn_s32()       — 4×int32 → 4×int16 缩窄加法取高半
```

---

## 2. 常用 Intrinsic 分类速查

### 2.1 算术运算

| 操作 | float32 intrinsic | 说明 |
|------|------------------|------|
| 加法 | `vaddq_f32(a, b)` | a + b |
| 减法 | `vsubq_f32(a, b)` | a - b |
| 乘法 | `vmulq_f32(a, b)` | a × b |
| FMA | `vfmaq_f32(acc, a, b)` | acc + a × b |
| FMS | `vfmsq_f32(acc, a, b)` | acc - a × b |
| 取负 | `vnegq_f32(a)` | -a |
| 绝对值 | `vabsq_f32(a)` | \|a\| |
| 最大/最小 | `vmaxq_f32(a, b)` / `vminq_f32(a, b)` | |
| FMA by lane | `vfmaq_laneq_f32(acc, a, b, lane)` | acc + a × b[lane] |

### 2.2 Load / Store

| 操作 | intrinsic | 说明 |
|------|----------|------|
| 连续 load 128-bit | `vld1q_f32(ptr)` | 加载 4 个 float |
| 连续 load 64-bit | `vld1_f32(ptr)` | 加载 2 个 float |
| 交错 load (SoA) | `vld2q_f32(ptr)` | 加载 8 float，按 2 路 deinterleave |
| 交错 load (SoA) | `vld3q_f32(ptr)` / `vld4q_f32(ptr)` | 3/4 路 |
| 连续 store | `vst1q_f32(ptr, val)` | 存储 4 个 float |
| 交错 store | `vst2q_f32(ptr, val)` | 2 路 interleave 存储 |
| 单 lane load | `vld1q_lane_f32(ptr, vec, lane)` | 加载 1 float 到指定 lane |

### 2.3 Shuffle / 重排

| 操作 | intrinsic | 说明 |
|------|----------|------|
| 提取 lane | `vgetq_lane_f32(v, lane)` | 向量 → 标量 |
| 设置 lane | `vsetq_lane_f32(s, v, lane)` | 标量 → 向量指定 lane |
| 广播标量 | `vdupq_n_f32(s)` | 标量 → 全 lane |
| 广播 lane | `vdupq_laneq_f32(v, lane)` | 某 lane → 全 lane |
| 字节级旋转 | `vextq_f32(a, b, n)` | 拼接 a 和 b 后取 n 偏移的 4 元素 |
| 查表 | `vqtbl1q_u8(tbl, idx)` | 16 字节查表 |
| 转置 | `vtrnq_f32(a, b)` | 2×2 转置 |
| 拉链 | `vzipq_f32(a, b)` | 交错合并 |
| 解拉链 | `vuzpq_f32(a, b)` | 反交错拆分 |

### 2.4 比较与选择

| 操作 | intrinsic | 说明 |
|------|----------|------|
| 大于 | `vcgtq_f32(a, b)` | 返回全 1 / 全 0 mask |
| 大于等于 | `vcgeq_f32(a, b)` | |
| 等于 | `vceqq_f32(a, b)` | |
| 按位选择 | `vbslq_f32(mask, a, b)` | mask ? a : b (按位) |

### 2.5 类型转换

| 操作 | intrinsic | 说明 |
|------|----------|------|
| float → int (截断) | `vcvtq_s32_f32(v)` | |
| float → int (就近) | `vcvtnq_s32_f32(v)` | |
| int → float | `vcvtq_f32_s32(v)` | |
| 位级重解释 | `vreinterpretq_u32_f32(v)` | 不改变位模式 |

---

## 3. 高效编程模式

### 3.1 SoA vs AoS

**AoS (Array of Structures)** — 每个元素的各字段连续存储：
```
// AoS: x0 y0 z0 x1 y1 z1 x2 y2 z2 ...
struct Point { float x, y, z; };
Point points[N];
```

**SoA (Structure of Arrays)** — 同一字段的所有值连续存储：
```
// SoA: x0 x1 x2 x3 | y0 y1 y2 y3 | z0 z1 z2 z3 ...
float x[N], y[N], z[N];
```

**SoA 几乎总是更好**：
- 向量化时每条 `vld1q` 就能取到 4 个同类数据
- 无需 deinterleave 开销
- Cache line 利用率更高（不加载无用字段）

**妥协方案**：用 `vld3q` / `vld4q` 加载 AoS 数据并自动 deinterleave，但吞吐通常比 SoA 低 30-50%。

### 3.2 多路累加消除依赖链

单路累加是串行依赖：
```cpp
float32x4_t sum = vdupq_n_f32(0);
for (int i = 0; i < N; i += 4)
    sum = vaddq_f32(sum, vld1q_f32(&a[i]));  // 延迟链: 每步 3-4 cycle
```

多路累加打破依赖：
```cpp
float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
for (int i = 0; i < N; i += 16) {
    s0 = vaddq_f32(s0, vld1q_f32(&a[i]));
    s1 = vaddq_f32(s1, vld1q_f32(&a[i+4]));
    s2 = vaddq_f32(s2, vld1q_f32(&a[i+8]));
    s3 = vaddq_f32(s3, vld1q_f32(&a[i+12]));
}
float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
```

累加路数 = `延迟 / 吞吐` 时恰好填满流水线。fadd 延迟 4、吞吐 4 → 需要 4 路。

### 3.3 Horizontal Reduction

将向量内 4 个 lane 归约为标量：

```cpp
float horizontal_sum(float32x4_t v) {
    float32x2_t lo = vget_low_f32(v);
    float32x2_t hi = vget_high_f32(v);
    float32x2_t sum2 = vadd_f32(lo, hi);       // [a+c, b+d]
    float32x2_t sum1 = vpadd_f32(sum2, sum2);   // [a+b+c+d, ...]
    return vget_lane_f32(sum1, 0);
}

// AArch64 也可用:
float horizontal_sum_v2(float32x4_t v) {
    return vaddvq_f32(v);  // 单条指令，但延迟较高
}
```

### 3.4 Branchless 条件操作

用 mask + bitwise select 替代 if-else：

```cpp
// 标量版 (有分支):
// for each i: result[i] = a[i] > 0 ? a[i] : 0;  (ReLU)

// NEON branchless:
float32x4_t a = vld1q_f32(ptr);
float32x4_t zero = vdupq_n_f32(0);
float32x4_t result = vmaxq_f32(a, zero);  // ReLU 直接用 max

// 更复杂的条件:
uint32x4_t mask = vcgtq_f32(a, threshold);
float32x4_t result = vbslq_f32(mask, val_true, val_false);
```

---

## 4. 常见陷阱

### 4.1 跨 Lane 操作代价高

Lane 内操作（按元素加减乘）很快，跨 lane 操作（shuffle、transpose）通常需要额外指令：

```
低代价: vaddq, vmulq, vfmaq, vbslq         — 按元素/按 lane
中代价: vextq, vtrnq, vzipq                 — 固定模式 shuffle
高代价: vqtbl1q (查表)                       — 任意 permute
```

**建议**：在数据布局层面避免需要跨 lane shuffle，而非在 kernel 里硬做 shuffle。

### 4.2 Narrowing/Widening 注意吞吐

加宽操作（如 `vmull_s16`：int16 → int32）可能只用部分执行端口，吞吐低于同类型操作。缩窄操作类似。混合宽窄操作时需要实测吞吐。

### 4.3 vld2/vld3/vld4 吞吐限制

交错 load 指令的实际吞吐远低于简单 `vld1q`：

| 指令 | 加载字节数 | 典型吞吐 |
|------|----------|---------|
| vld1q | 16 B | 2/cycle |
| vld2q | 32 B | ~1/cycle |
| vld3q | 48 B | ~0.5/cycle |
| vld4q | 64 B | ~0.5/cycle |

优先通过 SoA 布局避免交错 load，而非依赖硬件 deinterleave。

### 4.4 编译器与 Intrinsic 的关系

- 编译器在 `-O2` 以上会重排 intrinsic 对应的指令
- 这通常是好事（编译器做寄存器分配和调度），但偶尔会打破手动设计的流水编排
- 确认方法：`objdump -d` 查看实际指令顺序
- 如果编译器重排导致性能下降 → 用 inline assembly 精确控制

---

## 5. 手动向量化 vs 编译器 Auto-Vectorization 决策

| 场景 | 推荐 | 原因 |
|------|------|------|
| 简单循环（逐元素操作） | 编译器 auto-vec | 编译器做得很好，手写无收益 |
| 带 reduction 的循环 | 手写 intrinsic | 编译器可能不做多路累加 |
| 复杂数据布局转换 | 手写 intrinsic | 编译器无法推断最优 shuffle |
| 性能关键 kernel（如 GEMM） | 手写 intrinsic / inline asm | 需要精确控制流水 |
| 分支密集的循环 | 手写 intrinsic (branchless) | 编译器可能保留分支 |
| 临时/非热点代码 | 编译器 auto-vec | 维护成本不值得手写 |

**经验法则**：先让编译器 auto-vec (`-O3 -ffast-math`)，用 `-fopt-info-vec-missed` (GCC) 或 `-Rpass-missed=loop-vectorize` (Clang) 检查结果。只在编译器做不好且确认是热点时才手写。
