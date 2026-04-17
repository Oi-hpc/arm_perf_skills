# 通用瓶颈诊断决策树

当程序性能不达标时，按以下决策树逐层排查。每个节点给出判断条件、测量命令和修复方向。

> 引用格式 `→ xxx.md` 指向本 skill 的 `references/` 目录下对应文件。

---

## 入口：程序比预期慢

### Step 0: 排除环境干扰

```bash
# 绑核 + 固定频率 + NUMA 绑定
taskset -c 0 numactl --membind=0 ./program
# 确认频率锁定
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor  # 应为 performance
```

如果多次运行波动 > 5%，先解决环境问题再诊断。

### Step 1: 获取 IPC 和关键计数器

```bash
perf stat -e cycles,instructions,\
L1-dcache-load-misses,L1-dcache-loads,\
branch-misses,branches,\
l2d_cache_refill,l2d_cache \
    taskset -c 0 ./program
```

计算：
- `IPC = instructions / cycles`
- `L1D miss rate = L1-dcache-load-misses / L1-dcache-loads`
- `Branch miss rate = branch-misses / branches`
- `L2 miss rate = l2d_cache_refill / l2d_cache`

---

## 按 IPC 分类

```
IPC 值
├── IPC < 1.0 ────────────→ 【分支 A: 访存瓶颈】
├── IPC 1.0 - 2.0 ────────→ 【分支 B: 混合瓶颈】
├── IPC 2.0 - 3.5 ────────→ 【分支 C: 计算/前端瓶颈】
└── IPC > 3.5 ─────────────→ 【分支 D: 接近极限】
```

> IPC 阈值以 4 宽度解码核为基准 (鲲鹏/A76)。5 宽度核 (X1/X2) 按比例上调。

---

## 分支 A: 访存瓶颈 (IPC < 1.0)

处理器大部分时间在等数据。

```
访存瓶颈
├── L1D miss rate > 5%?
│   ├── 是 + L2 miss rate 低 → 数据在 L2 但不在 L1
│   │   ├── 工作集 > L1D (64KB)?
│   │   │   └── 是 → 分块/tiling 使热数据驻留 L1 → memory_optimization.md § 2.1
│   │   └── 访问模式不连续?
│   │       └── 是 → 改为顺序访问 / SoA 布局 → memory_optimization.md § 1.1
│   │
│   ├── 是 + L2 miss rate 也高 → 数据在 L3 或主存
│   │   ├── 工作集 > L2 (512KB)?
│   │   │   └── 是 → 多层 tiling / 减少工作集 → memory_optimization.md § 2.1
│   │   ├── 随机访问模式?
│   │   │   └── 是 → 软件预取 / 改变算法 → memory_optimization.md § 3
│   │   └── 跨 NUMA 访存?
│   │       └── numactl --membind 绑定 → memory_optimization.md § 5
│   │
│   └── 是 + TLB miss 高?
│       └── 使用 2MB 大页 → memory_optimization.md § 4
│
└── L1D miss rate < 5% 但 IPC 仍低?
    ├── store 密集? → 可能是 store buffer 满
    │   └── 减少 store 频率 / 合并写入
    └── 长延迟依赖链?
        └── 分析关键路径依赖 → microarch_fundamentals.md § 5.3
```

---

## 分支 B: 混合瓶颈 (IPC 1.0-2.0)

多种因素同时制约。需要进一步细分。

```
混合瓶颈
├── Branch miss rate > 3%?
│   └── 是 → 分支瓶颈为主
│       ├── 数据依赖的条件分支?
│       │   └── 改 branchless → branch_and_control.md § 2
│       ├── 间接调用 (虚函数)?
│       │   └── devirtualize / 按类型分组 → branch_and_control.md § 4.2
│       └── 循环控制分支?
│           └── 展开循环 → branch_and_control.md § 3.1
│
├── 非 SIMD 指令占比 > 70%?
│   └── 是 → 向量化不足
│       ├── 编译器未自动向量化?
│       │   └── 检查 -fopt-info-vec-missed → compiler_optimization.md § 2
│       ├── 已用 intrinsic 但效率低?
│       │   └── 检查 shuffle/跨 lane 操作 → neon_guide.md § 4.1
│       └── 数据布局阻碍向量化?
│           └── AoS → SoA → memory_optimization.md § 1.1
│
└── L1D miss + branch miss 都不算高?
    └── 可能是依赖链 + 计算不足的组合
        ├── 增加 ILP: 多路累加 / 循环展开 → neon_guide.md § 3.2
        └── 检查是否有不必要的串行化 (false dependency)
```

---

## 分支 C: 计算/前端瓶颈 (IPC 2.0-3.5)

IPC 还不错但未打满。

```
计算/前端瓶颈
├── I-cache miss 高?
│   └── 是 → 代码膨胀
│       ├── 过度 unroll? → 减小展开因子
│       ├── 模板膨胀? → 减少模板实例化
│       └── 编译选项: 考虑 -Os 或减少 -funroll-loops
│
├── SIMD 利用率低? (非 SIMD 指令占比 > 40%)
│   └── 部分循环未向量化
│       ├── 检查编译器报告 → compiler_optimization.md § 2
│       └── 热点循环手动向量化 → neon_guide.md / sve_guide.md
│
├── SIMD 利用率高但 Gflops 未达峰值?
│   └── 端口竞争或流水线 stall
│       ├── load 指令过多? → 提高计算/访存比 (更大 tile)
│       ├── load-use stall? → 增大 load-to-use 间距
│       └── 执行端口争用? → 分析指令 mix → microarch_fundamentals.md § 2.3
│
└── 函数调用开销大?
    ├── 小函数未内联? → compiler_optimization.md § 5
    └── 启用 LTO → compiler_optimization.md § 4
```

---

## 分支 D: 接近极限 (IPC > 3.5)

已经很高效，进一步优化的空间有限。

```
接近极限
├── 确认理论上限
│   └── 计算 Roofline: 峰值 = FMA 端口 × 向量宽度 × 频率 × 2
│       当前效率 = 实测 Gflops / 理论峰值
│
├── 效率 < 85%? → 仍有微优化空间
│   ├── 精细流水编排 → cpu_gemm_opt skill (如适用)
│   ├── 替代 tile shape 探索
│   └── 编译器 vs 手写 asm 对比
│
└── 效率 ≥ 85%? → 已接近极限
    ├── 考虑算法层面优化 (降低复杂度)
    ├── 考虑数据精度降低 (fp32 → fp16/bf16/int8)
    └── 记录最终性能，进入回归测试
```

---

## 快速排查流程 (3 分钟版)

```bash
# 1. 基础计数器
perf stat -e cycles,instructions,cache-misses,branch-misses \
    taskset -c 0 ./program

# 2. 算 IPC → 确定分支 A/B/C/D

# 3. 找热点函数
perf record -g taskset -c 0 ./program && perf report --sort=symbol | head -20

# 4. 看热点汇编
perf annotate <hottest_symbol>
# 关注: SIMD 指令占比、分支密度、load 密度

# 5. 按分支查对应文档实施优化
```
