---
name: cpu-gemm-optimization
description: CPU GEMM/Tensor Contraction optimization for ARM NEON and SIMD platforms. Use this skill whenever the user mentions GEMM optimization, matrix multiplication kernel tuning, NEON/SVE/AVX performance, tile shape selection, pack function design, Roofline analysis, GEBP framework, micro-kernel pipeline scheduling, load-use stall, cache blocking parameters, or any CPU-side dense linear algebra performance work. Covers methodology from first-principles modeling to hands-on kernel tuning.
---

# CPU 类矩阵乘 (GEMM/Tensor Contraction) 优化 Skill

在 CPU 上优化 GEMM 或类 GEMM 计算时可复用的通用知识库。以 AArch64 NEON 为主要示例平台，核心方法论对 x86 AVX/SVE 等同样适用。

## 文件索引

| 文件 | 内容 | 什么时候查 |
|------|------|-----------|
| **references/optimization_guide.md** | 核心知识体系：Roofline 建模、GEBP 分层框架、micro-kernel 流水编排、pack 设计、系统优化、调优方法论 | 开始优化前通读；每轮优化前回顾对应章节 |
| **references/diagnosis.md** | 性能问题诊断决策树：从"不达标"到定位根因的分层排查路径 | 性能不符合预期时按图索骥 |
| **references/commands.md** | 调优常用命令速查：perf、objdump、绑核、编译选项、A/B 对比脚本 | 忘了某个命令的参数时直接复制 |
| **references/templates.md** | 代码模板：kernel 骨架、pack 骨架、GEBP 外层循环、bench harness、cycle 手算公式 | 写新 tile shape 或新 bench 时抄模板改 |
| **scripts/inst_latency_bench.cpp** | AArch64 NEON 指令延迟/吞吐微基准测试工具 | 换新平台时先跑一遍，获取微架构参数 |
| **scripts/mem_bandwidth_bench.cpp** | 各级 cache 顺序读/写/copy 带宽 + 随机访问延迟基准 | 选择分块参数 (mc/kc/nc) 时量化 cache 带宽 |
| **scripts/vectorization_check.sh** | 自动检查编译产物的 NEON/SVE 指令占比和向量化率 | 改完 kernel/pack 后快速确认编译器产出 |

## 适用场景

- 在 ARM (AArch64 NEON) 或类似 SIMD 平台上优化 GEBP 风格的 GEMM
- 基于 Eigen、OpenBLAS、或自研框架进行 kernel 级调优
- 单核性能调优（多核/多线程调度不在本 skill 范围内）

## 优化工作流

### Step 1: 建立基线

1. 先阅读 `references/optimization_guide.md` 建立整体认知
2. 用 `scripts/inst_latency_bench.cpp` 实测目标平台的微架构参数（指令延迟/吞吐）
3. 用 `scripts/mem_bandwidth_bench.cpp` 实测各级 cache 的带宽和延迟
4. 计算 Roofline 理论峰值，设定目标（通常峰值的 85%-90%）

### Step 2: 框架层面优化

按 `references/optimization_guide.md § 6.2` 推荐顺序：

1. **循环顺序调整** — `kc → nc → mc` 通常比 `mc → kc → nc` 更优
2. **分块参数调优** — 让 packA/packB/C 块恰好填满对应 cache 层级（参考 `scripts/mem_bandwidth_bench.cpp` 的带宽数据）

### Step 3: Kernel 层面优化

这是性能差距的主要来源：

1. **流水重排** — 最大化 load-to-use 间距，避免 load-use stall（关键！）
2. **RHS 指针预计算** — 减少地址计算指令

### Step 4: 精细调优

边际收益递减区：

1. 预取指令（需谨慎，可能负优化）
2. Pack 函数优化
3. k-loop unroll by 2（增大代码体积换更好的流水）
4. 替代 tile shape 探索

### Step 5: 验收与回归

性能达标后按 `references/optimization_guide.md § 6.3` 测试分层策略验收。

## 遇到问题时

- **性能不达标** → 打开 `references/diagnosis.md`，按决策树逐层排查
- **命令忘了** → 打开 `references/commands.md`，直接复制
- **写代码** → 打开 `references/templates.md`，抄骨架改细节

## 黄金规则

1. **一次只改一个方向** — 改完先验证功能，再验证性能
2. **先 profile 再优化** — 不猜测瓶颈，用数据说话
3. **记录每一步** — 每次修改记录改动内容、性能变化、原因分析
4. **保持功能正确性** — 每次修改前确认功能测试通过
