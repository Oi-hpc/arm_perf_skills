# 分支与控制流优化

分支预测失败 (branch misprediction) 在现代深流水线处理器上惩罚巨大（10-20 cycle flush）。当 perf 显示 branch-miss 率 > 3% 时，优先查本文档。

---

## 1. 分支预测基础

### 1.1 预测器工作原理（简化）

现代 ARM 大核使用 TAGE (TAgged GEometric) 或类似的混合预测器：

- **条件分支**: 基于历史模式预测 taken/not-taken，准确率通常 > 95%
- **间接分支**: 预测目标地址（如虚函数调用），准确率依赖调用模式
- **函数返回**: 使用 Return Address Stack (RAS)，几乎 100% 准确

### 1.2 预测失败的代价

```
鲲鹏 TSV110: misprediction penalty ≈ 11-13 cycles
Cortex-A76:  misprediction penalty ≈ 11 cycles
Cortex-X1:   misprediction penalty ≈ 13 cycles
```

如果一个循环每次迭代有 1 次 mispredict，迭代体只有 5 条指令：
→ 有效 IPC 从 4.0 降到 `5/(5/4 + 12)` ≈ 0.36

### 1.3 什么样的分支容易 mispredict

| 模式 | 预测准确率 | 说明 |
|------|----------|------|
| 固定走向 (always taken / never taken) | ~100% | 循环回跳 |
| 规律交替 (TNTNTNT...) | ~100% | 预测器能学习 |
| 数据依赖且分布均匀 (50/50) | ~50% | 最差情况 |
| 数据依赖但偏斜 (90/10) | ~90% | 可接受 |
| 随机 (hash 值比较等) | ~50% | 需要消除 |

---

## 2. Branchless 模式

### 2.1 条件选择指令 (CSEL)

ARM 的 CSEL 是消除分支的利器——根据条件码选择两个寄存器之一，无分支：

```cpp
// 有分支:
int result = (a > b) ? a : b;
// 编译为: cmp + b.le + mov (有分支)

// 强制 branchless (编译器通常自动做):
int result = (a > b) ? a : b;
// 编译为: cmp + csel (无分支)
```

编译器在 `-O2` 以上通常会为简单三目运算生成 CSEL，但复杂的 if-else 可能不会。

### 2.2 手动引导 branchless

当编译器未自动消除分支时：

```cpp
// 方法 1: 用位运算
// if (x < 0) x = 0;  (clamp to non-negative)
x &= ~(x >> 31);  // 算术右移产生全 0 或全 1 mask

// 方法 2: 用 SIMD mask + select (处理向量数据)
uint32x4_t mask = vcgtq_f32(a, threshold);
float32x4_t result = vbslq_f32(mask, val_if_true, val_if_false);

// 方法 3: 用 SVE 谓词 (天然 branchless)
svbool_t pg = svcmpgt_f32(svptrue_b32(), va, vthreshold);
svfloat32_t result = svsel_f32(pg, val_true, val_false);
```

### 2.3 查表替代分支

当分支选择有限个离散值时：

```cpp
// 有分支 (N 路 switch):
switch (type) {
    case 0: return func0(x);
    case 1: return func1(x);
    case 2: return func2(x);
}

// 查表 (无分支):
using FuncPtr = float(*)(float);
static const FuncPtr table[] = {func0, func1, func2};
return table[type](x);  // 注意: 间接调用仍有 BTB miss 风险
```

### 2.4 Branchless min/max/clamp

```cpp
// ARM NEON 内建 (无分支):
float32x4_t clamped = vmaxq_f32(vminq_f32(val, upper), lower);

// 标量版 (编译器通常生成 FCSEL):
float clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
```

---

## 3. 循环变换

### 3.1 Loop Unrolling

减少分支次数和循环控制开销：

```cpp
// 未展开: 每次迭代 1 条分支
for (int i = 0; i < N; ++i)
    a[i] = b[i] + c[i];

// 展开 4x: 每 4 次迭代 1 条分支
int i = 0;
for (; i + 4 <= N; i += 4) {
    a[i]   = b[i]   + c[i];
    a[i+1] = b[i+1] + c[i+1];
    a[i+2] = b[i+2] + c[i+2];
    a[i+3] = b[i+3] + c[i+3];
}
for (; i < N; ++i)  // 尾部
    a[i] = b[i] + c[i];
```

**权衡**：
- 收益：减少分支、增加 ILP、给编译器更多调度空间
- 代价：代码膨胀 → I-cache 压力
- 经验：2-8x unroll 通常最优，超过 8x 很少有额外收益

### 3.2 Loop Fusion (合并)

将多个遍历同一数据的循环合并为一个：

```cpp
// 分离: 两次遍历 → 两次 cache miss
for (int i = 0; i < N; ++i) b[i] = a[i] * 2;
for (int i = 0; i < N; ++i) c[i] = b[i] + 1;

// 合并: 一次遍历 → b[i] 可能留在寄存器中
for (int i = 0; i < N; ++i) {
    b[i] = a[i] * 2;
    c[i] = b[i] + 1;
}
```

### 3.3 Loop Fission (拆分)

当循环体过大导致寄存器溢出时，拆分为多个简单循环：

```cpp
// 循环体太大: 寄存器不够 → spill to stack
for (int i = 0; i < N; ++i) {
    // 大量独立计算 A
    // 大量独立计算 B
}

// 拆分后: 每个循环体更简单，向量化更容易
for (int i = 0; i < N; ++i) { /* 计算 A */ }
for (int i = 0; i < N; ++i) { /* 计算 B */ }
```

### 3.4 Loop Peeling (剥离)

将不规则的首尾迭代剥离，让主循环更简洁：

```cpp
// 剥离: 对齐到 SIMD 宽度的边界
int i = 0;
// 标量处理到对齐地址
while (i < N && ((uintptr_t)&a[i] & 0x3F)) {
    a[i] = b[i] + c[i];
    ++i;
}
// 对齐后的 SIMD 主循环
for (; i + 16 <= N; i += 16) { /* NEON 处理 */ }
// 标量处理尾部
for (; i < N; ++i) { a[i] = b[i] + c[i]; }
```

---

## 4. 函数调用优化

### 4.1 Inline 决策

| 函数特征 | 建议 | 原因 |
|---------|------|------|
| 热点小函数 (< 20 行) | inline | 消除 call/ret 开销 + 启用跨函数优化 |
| 热点大函数 (> 50 行) | 不 inline | 代码膨胀超过收益 |
| 只有 1 个调用点 | inline | 无膨胀代价 |
| 虚函数调用 | 考虑 devirtualize | 消除间接调用 |

```cpp
// 强制内联 (GCC/Clang)
__attribute__((always_inline)) inline float fast_func(float x) { ... }

// 禁止内联 (调试/分析用)
__attribute__((noinline)) float debug_func(float x) { ... }
```

### 4.2 间接调用优化

虚函数调用和函数指针调用需要 BTB (Branch Target Buffer) 预测目标地址。

```cpp
// 间接调用 (BTB miss 风险):
for (auto& obj : objects)
    obj->process();  // 每个对象可能是不同子类

// 优化方案 1: 按类型分组
sort(objects.begin(), objects.end(),
     [](auto& a, auto& b) { return typeid(*a).hash_code() < typeid(*b).hash_code(); });

// 优化方案 2: type-switch 替代虚函数 (牺牲可扩展性)
for (auto& obj : objects) {
    switch (obj->type) {
        case TYPE_A: process_a(obj); break;
        case TYPE_B: process_b(obj); break;
    }
}
```

---

## 5. 条件 Store 优化

避免写入未变化的数据：

```cpp
// 差: 无条件写入 → 每次都 dirty cache line
for (int i = 0; i < N; ++i)
    a[i] = std::max(a[i], threshold);

// 好: 条件写入 → 未变化的 cache line 保持 clean
for (int i = 0; i < N; ++i)
    if (a[i] < threshold) a[i] = threshold;
```

**权衡**: 条件 store 引入了分支（可能 mispredict），但避免了无用的 cache line 写回。适用于稀疏更新场景（大部分元素不变）。

---

## 6. 诊断分支瓶颈

```bash
# 查看分支 miss 率
perf stat -e branches,branch-misses taskset -c 0 ./program

# 定位哪个分支在 miss
perf record -e branch-misses taskset -c 0 ./program
perf report  # 找到 miss 最多的函数
perf annotate <function>  # 找到具体的分支指令

# 目标: branch miss rate < 2%
# 如果 > 5%: 优先消除
```
