# 性能诊断决策树

当端到端 GEMM 性能不达标时，按以下决策树逐层排查。每个节点给出判断条件、测量方法和修复方向。

> 引用格式 `§ X.Y` 指向 `optimization_guide.md` 中的对应章节。

---

## 入口：端到端 Gflops < 目标值

先做一次分离测试，确定瓶颈在 kernel 还是 kernel 之外。

```
测量方式：
  A) 纯 kernel bench（跳过 pack，预先准备好 packed 数据）
  B) 端到端 bench（含 pack + 循环控制）

  pack 开销占比 = (B耗时 - A耗时) / B耗时
```

```
端到端 < 目标
├── pack 开销占比 > 10% ──────────────→ 【分支 1: Pack 瓶颈】
├── 纯 kernel 效率 < 75% 峰值 ────────→ 【分支 2: Kernel 瓶颈】
├── 纯 kernel 效率 ≥ 85% 且端到端接近 → 【分支 3: 接近极限】
└── 以上都不明显 ─────────────────────→ 【分支 4: 框架/循环控制开销】
```

---

## 分支 1: Pack 瓶颈

**症状**: pack 开销占比超过 10%（正常应 ≤ 5%）。

```
Pack 开销过高
├── pack 内有标量逐元素搬运？
│   └── 是 → 用 SIMD (vld1q/vst1q) 向量化 pack ─── § 4.4
├── pack 内存访问模式不规律？（perf 看 L1/L2 miss 高）
│   └── 是 → 检查指针策略，改用多指针小步长 ─── § 4.4, § 7.3
├── packB 被重复调用？（循环顺序导致）
│   └── 是 → 调整循环顺序为 kc→nc→mc ─── § 2.1
├── depth 不对齐导致 k-padding 浪费？
│   └── 是 → 检查 k_padded 计算逻辑 ─── § 4.4
└── pack 函数本身已优化，但调用次数太多？
    └── 检查分块参数是否合理，mc/kc 太小会导致 pack 调用次数暴增 ─── § 2.2
```

---

## 分支 2: Kernel 瓶颈

**症状**: 纯 kernel 效率 < 75% 理论峰值。

先用 `perf stat` 获取 IPC 和 cache miss：

```
纯 kernel 效率低
├── IPC < 2.0（鲲鹏 920 理论发射宽度 4）？
│   ├── L1D cache miss 率高？
│   │   └── 是 → 数据未驻留 L1，检查分块参数 ─── § 2.2
│   │       - C 块 (mc×nc×4B) 是否超出 L1？
│   │       - packA/packB 是否在对应 cache 层级？
│   ├── L1D miss 正常但 IPC 仍低？
│   │   └── load-use stall → 检查 load-to-use 间距 ─── § 3.3
│   │       测量方法: objdump 查看 ldr 和后续 fmla 之间的指令条数
│   │       目标: 间距 ≥ 6 条指令
│   ├── branch miss 率高？
│   │   └── k-loop 未充分展开，分支预测失败 ─── § 3.5
│   └── I-cache miss？
│       └── kernel 代码体积过大（过度 unroll）─── § 3.5
│           缩减 unroll 因子或检查编译选项
│
├── IPC ≥ 2.0 但 Gflops 仍低？
│   ├── 非 FMA 指令占比过高？
│   │   └── objdump 统计 kernel 内 fmla 占总指令比例
│   │       目标: fmla 占比 ≥ 60%
│   │       修复: 减少地址计算指令（预计算偏移）─── § 6.2 第 4 步
│   └── FMA 吞吐未打满？
│       └── 检查是否存在寄存器依赖链（WAR/RAW hazard）
│           用 cycle 估算法验证 ─── § 1.3
│
└── perf annotate 显示 kernel 外热点？
    └── 不是 kernel 问题，转分支 4
```

---

## 分支 3: 接近极限

**症状**: 纯 kernel 效率 ≥ 85%，端到端 ≥ 80%。

```
已接近极限
├── 想继续压榨 2-5%？
│   ├── 尝试 k-loop unroll by 2（跨 k 步交织）─── § 3.5
│   ├── 尝试替代 tile shape（如 12×8 vs 16×6）─── § 3.1
│   ├── 微调分块参数（±10% 扫描 mc/kc/nc）─── § 2.2
│   └── 检查 store 回写是否有优化空间 ─── § 3.7
└── 已满足目标？
    └── 记录最终性能数据，进入回归测试 ─── § 6.3
```

---

## 分支 4: 框架/循环控制开销

**症状**: kernel 本身效率不错，但端到端掉得多，且 pack 开销正常。

```
框架开销
├── perf record 看热点在哪？
│   ├── 热点在循环控制 / 分支判断？
│   │   └── 简化循环结构，减少条件分支
│   │       检查 mc/nc 边界处理是否引入过多判断
│   ├── 热点在 alpha/beta 处理？
│   │   └── 为 alpha=1, beta=0/1 增加快速路径 ─── § 3.7
│   ├── 热点在内存分配？
│   │   └── pack buffer 是否每次 malloc？改为预分配复用
│   └── 热点在函数调用开销？
│       └── 确认 kernel 已 inline，检查 -O3 和 LTO
│
├── 不同矩阵规模表现差异大？
│   ├── 小矩阵（≤128）性能差？
│   │   └── pack 开销占比高是正常的 ─── § 7.4
│   │       考虑小矩阵走免 pack 路径
│   └── 特定规模突然变差？
│       └── 分块边界效应：m/n/k 刚好不整除 mr/nr/kc
│           导致尾部处理 kernel 效率低
│
└── 多次运行波动大（>5%）？
    ├── 未绑核？─── § 5.1
    ├── 频率未锁定？─── § 5.1
    ├── NUMA 跨节点访存？─── § 5.2
    └── 后台进程干扰？用 isolcpus 隔离
```

---

## 快速排查流程（5 分钟版）

遇到性能问题时的最快排查路径：

```bash
# 1. 锁环境
taskset -c 5 numactl --membind=0 ./bench

# 2. 看 IPC 和 cache
perf stat -e cycles,instructions,cache-misses,cache-references taskset -c 5 ./bench

# 3. 看热点
perf record -g taskset -c 5 ./bench && perf report

# 4. 看 kernel 汇编
objdump -d ./bench | grep -A 200 '<kernel_function>'
# 检查: fmla 占比、ldr-fmla 间距、是否有 spill (str/ldr [sp,...])
```

根据以上结果对号入座到分支 1-4。
