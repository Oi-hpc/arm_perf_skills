---
name: arm-perf-optimization
description: ARM CPU general performance optimization covering NEON/SVE vectorization, memory hierarchy, branch optimization, and compiler tuning. Use this skill when the user mentions ARM performance, NEON optimization, SVE vectorization, cache miss analysis, branch prediction, IPC improvement, perf profiling on ARM, memory bandwidth, prefetch strategy, auto-vectorization, loop optimization, or any general compute performance work targeting AArch64/ARMv8/ARMv9 platforms.
---

# ARM 通用性能优化 Skill

在 AArch64 平台上进行通用性能分析与优化的知识库。覆盖 NEON (128-bit) 和 SVE/SVE2 (可变长) 两套 SIMD 指令集，适用于任意计算密集型代码的调优。

## 文件索引

| 文件 | 内容 | 什么时候查 |
|------|------|-----------|
| **references/microarch_fundamentals.md** | ARM 微架构基础：流水线、执行端口、cache 层次、TLB、乱序窗口 | 需要理解"为什么慢"的底层原因时 |
| **references/neon_guide.md** | NEON 128-bit 编程：intrinsic 分类、优化模式、常见陷阱 | 手动向量化或优化已有 NEON 代码时 |
| **references/sve_guide.md** | SVE/SVE2 编程：VLA 模型、谓词、与 NEON 的选型决策 | 考虑使用 SVE 或在 SVE 硬件上调优时 |
| **references/memory_optimization.md** | 内存优化：cache 友好布局、预取、对齐、NUMA、TLB、false sharing | perf 显示 cache miss 或带宽受限时 |
| **references/branch_and_control.md** | 分支与控制流：branchless 模式、循环变换、函数内联 | perf 显示 branch miss 高或前端瓶颈时 |
| **references/compiler_optimization.md** | 编译器调优：关键 flag、auto-vec 引导、PGO、LTO | 想让编译器多干活或排查编译选项问题时 |
| **references/diagnosis.md** | 通用瓶颈诊断决策树：IPC 分类 → 定位根因 → 指向修复方案 | 任何"程序慢但不确定原因"的场景 |
| **references/commands.md** | ARM 专用命令速查：PMU 事件、perf 组合、大页配置、向量化检查 | 需要命令时直接复制 |
| **scripts/mem_bandwidth_bench.cpp** | 内存带宽基准：各 cache 层级顺序/随机读写带宽 | 评估平台内存子系统能力时 |
| **scripts/branch_miss_bench.cpp** | 分支预测压力测试：可预测 vs 随机分支的 IPC 对比 | 量化分支优化收益时 |
| **scripts/vectorization_check.sh** | 自动检查编译产物的 NEON/SVE 指令占比 | 验证编译器是否成功向量化时 |

## 适用场景

- AArch64 (ARMv8/ARMv9) 平台上的通用性能调优
- NEON 或 SVE/SVE2 向量化优化
- 内存密集型、计算密集型、分支密集型代码的瓶颈分析
- 编译器优化选项调优
- 单核性能优化为主（多线程 false sharing 等有涉及，但不深入并行调度）

## 优化工作流

### Step 1: Profile — 拿数据，不猜测

```bash
# 快速概览: IPC + 三大类 miss
perf stat -e cycles,instructions,cache-misses,branch-misses,L1-dcache-load-misses \
    taskset -c 0 ./your_program
```

根据 IPC 值初步分类瓶颈方向 → 查 `references/diagnosis.md`。

### Step 2: 定位热点

```bash
perf record -g taskset -c 0 ./your_program
perf report --sort=dso,symbol
perf annotate <hot_function>
```

找到占 cycle 最多的函数和指令区间。

### Step 3: 分类瓶颈并查对应文档

| 瓶颈类型 | 典型 perf 信号 | 去哪里查 |
|---------|---------------|---------|
| 访存瓶颈 | IPC < 1, cache miss 高 | `memory_optimization.md` |
| 计算瓶颈 | IPC 高但非 SIMD 指令多 | `neon_guide.md` / `sve_guide.md` |
| 分支瓶颈 | branch miss > 3% | `branch_and_control.md` |
| 前端瓶颈 | I-cache miss 或 IPC 受限 | `compiler_optimization.md` |
| 编译器未优化 | 未向量化、内联不足 | `compiler_optimization.md` |

### Step 4: 实施优化

按对应 reference 文档中的方法实施。一次只改一个方向，每次改完跑 perf 验证。

### Step 5: 验证与回归

- 功能正确性验证
- 性能数据记录（含多种输入规模）
- 与基线 A/B 对比

## 与其他 Skill 的关系

本 skill 负责 **广度** — 定位瓶颈方向，提供通用优化手法。
当确定瓶颈在特定领域时，切换到专项 skill 深入：

- 矩阵乘/GEMM 优化 → `cpu_gemm_opt` skill
- （未来可扩展: 图像处理优化、信号处理优化等）

## 黄金规则

1. **先 profile 再优化** — 数据驱动，不凭直觉
2. **一次改一个方向** — 隔离变量，明确归因
3. **记录每一步** — 改了什么、效果如何、为什么
4. **负优化也是结论** — 记录并回退，避免重复尝试
5. **编译器能做的让编译器做** — 手动优化是最后手段
