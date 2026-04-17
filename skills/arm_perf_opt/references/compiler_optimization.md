# 编译器优化

在手动优化之前，先把编译器能给的性能拿到手。正确的编译选项和代码写法可以让编译器产出质量大幅不同的代码。

---

## 1. 关键编译选项 (GCC/Clang, AArch64)

### 1.1 目标架构

```bash
# 通用 ARMv8.0 (最大兼容性)
-march=armv8-a

# 支持 FP16 + atomics (ARMv8.2)
-march=armv8.2-a+fp16

# 启用 SVE
-march=armv8.2-a+sve

# ARMv9 (SVE2 + 所有 v8 扩展)
-march=armv9-a

# 指定具体 CPU (编译器同时设置 -march 和 -mtune)
-mcpu=tsv110       # 鲲鹏 920
-mcpu=neoverse-n1  # AWS Graviton2
-mcpu=neoverse-v1  # AWS Graviton3
-mcpu=cortex-a76
```

**建议**: 如果只在特定平台运行，用 `-mcpu=xxx` 而非 `-march=xxx`，可以获得微架构特定的调度优化。

### 1.2 优化级别

| 选项 | 效果 | 适用场景 |
|------|------|---------|
| `-O0` | 无优化 | 调试 |
| `-O1` | 基础优化，快速编译 | 开发阶段 |
| `-O2` | 标准优化 | 生产代码默认 |
| `-O3` | 激进优化 (含 auto-vec, unroll) | 计算密集型 |
| `-Ofast` | `-O3` + `-ffast-math` | 对浮点精度不敏感时 |
| `-Os` | 优化代码大小 | I-cache 敏感场景 |

**`-O2` vs `-O3`**: `-O3` 增加自动向量化和更激进的循环展开，对数值计算通常有 10-30% 收益，但可能增加代码大小。

### 1.3 浮点优化

```bash
# 允许浮点重排序（打破 IEEE 严格语义）
-ffast-math
# 等价于: -fno-math-errno -funsafe-math-optimizations
#         -ffinite-math-only -fno-rounding-math
#         -fno-signaling-nans -fcx-limited-range

# 更精细的控制:
-fno-math-errno            # 不设置 errno (几乎总是安全的)
-funsafe-math-optimizations # 允许结合律/分配律重排
-ffinite-math-only          # 假设无 NaN/Inf
-ffp-contract=fast          # 允许 FMA 合成 (a*b+c → fmla)
```

**关键**: `-ffp-contract=fast` 对 GEMM 类代码极其重要——没有它，编译器不会将 `a*b+c` 合成为 `fmla` 指令，性能可能腰斩。

### 1.4 其他有用选项

```bash
-funroll-loops        # 更激进的循环展开 (在 -O3 基础上)
-fno-exceptions       # 禁用 C++ 异常 (减少代码膨胀)
-fno-rtti             # 禁用 RTTI (减少二进制大小)
-DNDEBUG              # 禁用 assert
-fomit-frame-pointer  # 释放一个通用寄存器 (AArch64 默认)
-flto                 # 链接时优化 (见 § 4)
-fprofile-generate/-fprofile-use  # PGO (见 § 3)
```

---

## 2. Auto-Vectorization 引导

### 2.1 检查向量化结果

```bash
# GCC: 报告成功和失败的向量化
g++ -O3 -march=armv8.2-a -fopt-info-vec-all 2>&1 | head -50

# GCC: 只看失败的
g++ -O3 -march=armv8.2-a -fopt-info-vec-missed 2>&1

# Clang: 向量化报告
clang++ -O3 -march=armv8.2-a \
    -Rpass=loop-vectorize \
    -Rpass-missed=loop-vectorize \
    -Rpass-analysis=loop-vectorize 2>&1
```

### 2.2 向量化常见阻碍及修复

| 阻碍 | 编译器提示 (GCC) | 修复方法 |
|------|-----------------|---------|
| 指针别名 | "can't determine dependence" | 加 `__restrict__` |
| 非连续访存 | "not vectorized: unsupported data-ref" | 改为 SoA 布局 |
| 循环体含函数调用 | "not vectorized: call in loop" | 内联函数或用 intrinsic 替代 |
| 数据依赖 (reduction) | "not vectorized: reduction" | 编译器通常能处理简单 reduction，复杂的需手写 |
| 条件分支 | "not vectorized: control flow" | 改为 branchless |
| 非固定步长 | "not vectorized: gather/scatter" | 重排数据为连续访问 |
| 循环次数太少 | "not vectorized: low trip count" | 合并外层循环或手动向量化 |

### 2.3 `__restrict__` 的关键作用

```cpp
// 没有 restrict: 编译器假设 dst 和 src 可能重叠 → 无法向量化
void add(float* dst, float* src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += src[i];
}

// 有 restrict: 保证无重叠 → 可向量化
void add(float* __restrict__ dst, const float* __restrict__ src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += src[i];
}
```

### 2.4 向量化 Pragma

```cpp
// GCC/Clang: 提示向量化
#pragma GCC ivdep           // 告诉编译器无循环依赖
#pragma clang loop vectorize(enable)
#pragma clang loop vectorize_width(4)

// OpenMP SIMD (跨编译器兼容)
#pragma omp simd
for (int i = 0; i < n; ++i)
    a[i] = b[i] + c[i];

// OpenMP SIMD with reduction
#pragma omp simd reduction(+:sum)
for (int i = 0; i < n; ++i)
    sum += a[i];
```

---

## 3. PGO (Profile-Guided Optimization)

### 3.1 流程

```bash
# Step 1: 插桩编译
g++ -O3 -fprofile-generate -o prog_instrumented prog.cpp

# Step 2: 运行收集 profile (用代表性输入)
./prog_instrumented < typical_input.txt
# 生成 .gcda 文件

# Step 3: 用 profile 重新编译
g++ -O3 -fprofile-use -o prog_optimized prog.cpp
```

### 3.2 PGO 的典型收益

| 优化类型 | 收益 | 说明 |
|---------|------|------|
| 分支预测 hint | 5-15% | 编译器将冷路径移远，热路径 fall-through |
| 函数内联 | 5-10% | 只内联实际热调用的函数 |
| 基本块排列 | 3-8% | 减少 taken branch |
| 循环展开 | 2-5% | 根据实际迭代次数选择展开因子 |
| **总计** | **10-30%** | |

### 3.3 注意事项

- 训练数据必须有代表性——如果 profile 与实际使用模式不同，PGO 可能负优化
- Clang 支持 LLVM IR 级 PGO (`-fprofile-instr-generate/-fprofile-instr-use`)，精度更高
- PGO 与 LTO 联用效果最好

---

## 4. LTO (Link-Time Optimization)

### 4.1 使用方法

```bash
# GCC LTO
g++ -O3 -flto -c a.cpp -o a.o
g++ -O3 -flto -c b.cpp -o b.o
g++ -O3 -flto a.o b.o -o prog

# 简写 (编译+链接一步)
g++ -O3 -flto a.cpp b.cpp -o prog
```

### 4.2 LTO 的收益

- **跨编译单元内联**: 不同 .cpp 文件中的函数也能内联
- **跨编译单元常量传播**: 消除运行时判断
- **死代码消除**: 删除从未调用的函数
- **典型收益**: 5-15%，对多文件项目效果更明显

### 4.3 代价

- 编译时间增加 50-200%（所有优化推迟到链接阶段）
- 调试信息可能不完整
- 某些链接器可能不完全支持

---

## 5. 编译器 Hint 与 Attribute

### 5.1 分支预测 Hint

```cpp
// 告诉编译器哪个分支更可能
if (__builtin_expect(error_code != 0, 0)) {  // 0 = 不太可能
    handle_error();  // 编译器将此路径移远
}

// C++20 更简洁:
if (error_code != 0) [[unlikely]] {
    handle_error();
}
```

### 5.2 函数属性

```cpp
// 标记热点函数 (放到 .text.hot 段，优化更激进)
__attribute__((hot)) void critical_path() { ... }

// 标记冷函数 (减少优化力度，节省 I-cache)
__attribute__((cold)) void error_handler() { ... }

// 强制不内联 (防止关键循环被膨胀)
__attribute__((noinline)) void helper() { ... }

// 目标特定: 为单个函数启用不同的 ISA 扩展
__attribute__((target("arch=armv8.2-a+sve")))
void sve_function() { ... }
```

### 5.3 循环属性 (Clang)

```cpp
// 强制不展开
#pragma clang loop unroll(disable)

// 指定展开因子
#pragma clang loop unroll_count(4)

// 允许向量化并指定宽度
#pragma clang loop vectorize(enable) vectorize_width(4)
```

---

## 6. 验证编译器输出

### 6.1 检查是否向量化

```bash
# 统计 NEON/SVE 指令条数
objdump -d prog | grep -cE 'fmla|fadd|fmul|ld1|st1'  # NEON
objdump -d prog | grep -cE 'fmla.*z[0-9]|ld1w|st1w'  # SVE

# 查看热点函数的指令 mix
objdump -d prog | sed -n '/<hot_function>:/,/^$/p' | \
    awk '{print $3}' | sort | uniq -c | sort -rn | head -20
```

### 6.2 检查内联是否生效

```bash
# 查看函数是否被内联 (在调用者中搜索被调用者的指令)
objdump -d prog | grep -c '<callee_function>'
# 如果只有 1 处 (定义处)，说明已内联
# 如果有多处 bl/blr 调用，说明未内联
```

### 6.3 对比不同编译选项

```bash
# 快速对比两种编译的性能
for opt in "-O2" "-O3" "-O3 -ffast-math" "-O3 -flto"; do
    echo "=== $opt ==="
    g++ $opt -march=armv8.2-a -o bench bench.cpp
    taskset -c 0 ./bench 2>&1 | grep -i 'time\|gflops\|throughput'
done
```
