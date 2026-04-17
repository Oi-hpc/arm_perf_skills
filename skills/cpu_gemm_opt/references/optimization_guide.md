# CPU 类矩阵乘 (GEMM/Tensor Contraction) 优化指南

> 本文档是 cpu-gemm-optimization skill 的核心参考内容，涵盖从理论建模到实践调优的完整知识体系。

## 1. 问题定义与性能建模

### 1.1 Roofline 分析

优化前必须先建立性能上界：

```
单核理论峰值 = FMA指令数/cycle × 向量宽度(floats) × 主频(GHz) × 2(乘加各算一次)
```

示例（鲲鹏920C @2.2GHz, 4 FMA units, 128-bit NEON）：
```
4 × 4 × 2.2 × 2 = 70.4 Gflops
```

实际 GEMM 可达峰值的 75%-90%，取决于 kernel 效率和 packing 开销。设定目标时建议以峰值的 85%-90% 为上限。

### 1.2 关键指标

| 指标 | 含义 | 测量方法 |
|------|------|---------|
| 纯 kernel Gflops | kernel 循环本身的算力 | 去掉 pack 后单独 bench |
| 端到端 Gflops | 含 pack + 循环控制的整体性能 | 标准 bench |
| kernel 效率 | 纯 kernel Gflops / 理论峰值 | 上两项相除 |
| pack 开销占比 | (端到端 - 纯 kernel) / 端到端 | 对比有无 pack 的耗时 |

### 1.3 瓶颈定位手段

1. **perf stat**: 获取 IPC、cache miss、branch miss 等硬件计数器
2. **perf record + perf annotate**: 定位热点函数和热点指令
3. **cycle 估算法**: 手动统计 kernel 内指令条数，按流水线宽度估算理论 cycle，与实测对比找出 stall 来源
4. **逐步剥离法**: 分别 bench 纯 kernel、kernel + packA、kernel + packA + packB，定位开销分布

---

## 2. GEBP (General Block Panel) 分层框架

GEMM 的标准分块策略为三层循环 + 两次 pack：

```
for kc-blocks along K:          ← L3 层
  PackB: B(kc×N) → B̃           ← B̃ 驻留 L3
  for mc-blocks along M:        ← L2 层
    PackA: A(mc×kc) → Ã        ← Ã 驻留 L2
    for nc-blocks along N:      ← L1 层
      micro-kernel: Ã(mc×kc) × B̃(kc×nc) → C(mc×nc)
```

### 2.1 循环顺序

标准 Eigen 循环为 `mc → kc → nc`，但 `kc → nc → mc` 或 `kc → mc → nc` 可能更优：

| 循环顺序 | packB 调用次数 | packA 调用次数 | 适用场景 |
|---------|---------------|---------------|---------|
| mc→kc→nc | K/kc × M/mc | K/kc × M/mc × N/nc | Eigen 默认 |
| kc→nc→mc | K/kc × N/nc | K/kc × M/mc | packB 开销大时优选 |
| kc→mc→nc | K/kc × M/mc | K/kc × M/mc | packA 常驻 L2 时优选 |

**经验**: 在鲲鹏 920 上，从 mc→kc→nc 改为 kc→nc→mc 带来了约 5% 的性能提升，主要减少了 packRhs 的冗余调用。

### 2.2 分块大小选择

目标：让 packed 数据恰好填满对应层级的 cache。

```
PackA 大小 = mc × kc × sizeof(float)    → 应 ≤ L2 容量
PackB 大小 = kc × nc × sizeof(float)    → 应 ≤ L3 容量（或 L2 剩余）
C 块大小   = mc × nc × sizeof(float)    → 应 ≤ L1 容量
```

**启发式公式**（供自动选择参考）：

```
kc = min(K, floor(L1 / (mr + nr) / sizeof(float)))    // micro-panel 驻留 L1
mc = min(M, floor(L2 / kc / sizeof(float)))            // packA 驻留 L2
nc = min(N, floor(L3 / kc / sizeof(float)))            // packB 驻留 L3
```

然后将 mc 向下对齐到 mr 的倍数，nc 向下对齐到 nr 的倍数，kc 向下对齐到 4 的倍数（NEON k-unroll 步长）。

**实践要点**:
- 分块参数在接近最优区间时性能敏感度较低（920 上扫描 mc/kc/nc 多种组合只有 ±3% 波动）
- L2 利用率建议控制在 50%-80%，留余量给 TLB 和其他数据
- 不同矩阵规模的最优分块可能不同，启发式公式需要 clamp 到合理范围

---

## 3. Micro-kernel 设计与优化

### 3.1 Tile Shape 选择

Tile shape (mr × nr) 决定了寄存器利用率和计算访存比：

```
累加器寄存器数 = (mr/向量宽度) × nr
LHS 加载寄存器 = mr/向量宽度
RHS 加载寄存器 = nr (标量广播) 或 nr/向量宽度 (向量加载)
```

ARM NEON 有 32 个 128-bit 寄存器。示例（float, 向量宽度=4）：

| Shape | 累加器 | LHS | RHS | 总计 | 计算/访存比 |
|-------|--------|-----|-----|------|-----------|
| 12×4 | 12 | 3 | 4 | 19 | 12:7 |
| 16×6 | 24 | 4 | 6 | 34* | 24:10 |
| 8×12 | 24 | 2 | 12 | 38* | 24:14 |
| 16×4 | 16 | 4 | 4 | 24 | 16:8 |

*超出 32 个寄存器时需要 spill 或分组流水。

**16×6 的权衡**: 累加器 24 个 + 操作数 10 个 = 34，超出 2 个寄存器。需要通过流水编排让 load 和 FMA 交错，用时间换寄存器空间（某一时刻不需要同时持有所有值）。

### 3.2 NEON vs SVE 的选择

鲲鹏 920/920C 支持 SVE/SVE2 指令集，但本优化仍选择 NEON (128-bit)，原因如下：

| 维度 | NEON | SVE |
|------|------|-----|
| 向量宽度 | 固定 128-bit | 鲲鹏实现为 256-bit |
| 寄存器数量 | 32 × 128-bit | 32 × 256-bit |
| FMA 吞吐 | 4 units/cycle（已验证） | 需实测，不确定是否有等量 SVE FMA 单元 |
| 代码可控性 | intrinsic 映射确定，流水可精确控制 | 谓词寄存器和 VL-agnostic 编程增加复杂度 |
| Eigen 生态 | NEON 后端成熟 | SVE 后端不完整，适配成本高 |

**若考虑 SVE 的潜在收益**：
- 256-bit SVE 理论上可将 kernel 的 mr 从 16 翻倍到 32（每个向量寄存器放 8 个 float），但 32×6 需要 24 个累加器 + 操作数 = 远超 32 个寄存器
- 更实际的方案是 SVE 8×6（与 NEON 16×6 算力相当但寄存器压力更低），但需要重写 kernel 和 pack
- 鲲鹏平台上 SVE 的 FMA 吞吐是否与 NEON 对等需要通过 micro-benchmark 验证，不能假设

**结论**：在鲲鹏 920C 上优先使用 NEON 128-bit 路径，在 NEON kernel 充分优化后，可探索 SVE 作为对比实验。

### 3.3 Kernel 流水编排（关键优化）

**核心原则**: 最大化 load-to-use 间距，避免 load-use stall。

反面示例（load 紧跟 FMA）：
```asm
ldr  q0, [A]        // load A row0
fmla v16.4s, v0.4s, v6.s[0]   // 立即使用 → stall 4-6 cycles
```

正面示例（load 与 FMA 交错）：
```asm
// Phase 0: 用 A_row0 做 6 次 FMA（对 B 的 6 列）
fmla v16.4s, v0.4s, v6.s[0]
fmla v17.4s, v0.4s, v6.s[1]
fmla v18.4s, v0.4s, v6.s[2]
fmla v19.4s, v0.4s, v6.s[3]
fmla v20.4s, v0.4s, v7.s[0]
fmla v21.4s, v0.4s, v7.s[1]

// 此处 load 下一个 A_row1 → 距离上次 load 已有 6 条 FMA
ldr  q1, [A, #16]

// Phase 1: 用 A_row1 做 6 次 FMA ...
```

**鲲鹏 920 实测**: load-to-use 间距从 1 条增加到 7 条指令后，kernel 性能提升 16%（25.3 → 29.4 Gflops）。

### 3.4 流水编排设计方法

对于 16×6 kernel，每个 k 迭代处理 4 行 LHS（row0-row3）× 6 列 RHS：

```
推荐模式（四阶段流水）:
  Phase0: FMA(row0, B_cols) → load row1
  Phase1: FMA(row2, B_cols) → load row3
  Phase2: FMA(row1, B_cols) → load next_row0
  Phase3: FMA(row3, B_cols) → load next_row2
```

要点:
- 每个 Phase 做 `nr` 次 FMA（此处 6 次），产生足够的指令间距
- load 放在 Phase 之间或末尾
- RHS 数据（B 列值）通过 `ldr` + `ins` 或 `ld1r` 加载，开销相对小
- 总指令数：每 k 步 = `(mr/4) × nr` 次 FMA + `mr/4` 次 LHS load + RHS load

### 3.5 k-loop Unroll 策略

k-loop unroll 是指在 kernel 的最内层 k 循环中，一次处理多个 k 步（通常 unroll by 2 或 4），从而实现跨 k 步的 load-FMA 重叠。

**Unroll by 1（基线）**：每个 k 步内完成所有 FMA 和 load，下一个 k 步的 load 必须等当前步结束：
```
k=0: load_A0 → FMA(A0,B0) → load_A1 → FMA(A1,B0) → ...
k=1: load_A0 → FMA(A0,B1) → load_A1 → FMA(A1,B1) → ...
```

**Unroll by 2（推荐）**：将 k=0 和 k=1 的指令交织，在 k=0 的 FMA 序列中插入 k=1 的 load，反之亦然：
```
k=0,1 交织:
  FMA(A0, B_k0) → load A0_k1
  FMA(A1, B_k0) → load A1_k1
  FMA(A0_k1, B_k1) → load A0_k2  // k2 的 load 提前到 k1 的 FMA 中
  FMA(A1_k1, B_k1) → load A1_k2
```

**权衡**：
- 收益：跨 k 步交织后 load-to-use 间距更大，流水更满
- 代价：代码体积翻倍，可能增加 I-cache 压力；寄存器需同时持有两个 k 步的操作数
- 对 16×6 kernel：unroll by 2 已经需要精心安排寄存器分配，unroll by 4 通常得不偿失
- 实现时需处理 kc 为奇数的尾部（remainder loop 回退到 unroll by 1）

### 3.6 预取指令

**经验**: 在现代处理器上，硬件预取器对规律的顺序访问模式已经很有效。

| 预取目标 | 920 实测效果 | 分析 |
|---------|-------------|------|
| Kernel 内 A 预取 | 下降 | 硬件预取器已处理，额外 prfm 占发射槽 |
| Store 前 C 预取 | 无变化 | C 块在 L1 中 |
| RHS 软件流水 | 略降 | RHS 访问本身已够规律 |

**建议**: 先不加预取，如果 perf 显示 L2/L3 miss 率高，再针对性地添加。预取更可能在 pack 阶段或不规则访问模式中有效。

### 3.7 Store 回写优化

kernel 完成 kc 步累加后，需要将 mr×nr 个累加器写回 C 矩阵。对于 16×6 kernel 共 24 个向量寄存器（96 个 float）。

**关键路径分析**：

1. **alpha 处理**：`C += alpha * A * B`，当 `alpha != 1` 时需要对每个累加器做 `vmul`。若 `alpha == 1` 可跳过此步，减少 24 条乘法指令。
2. **beta 处理**：当 `beta == 1` 时为 `C += acc`（load-add-store），当 `beta == 0` 时为 `C = acc`（直接 store），后者省去 load 和 add。

**回写模式**：
```
if beta == 0:
  C[i][j] = alpha * acc[i][j]              // 直接 store，无需读 C
elif beta == 1:
  C[i][j] += alpha * acc[i][j]             // load C → add → store
else:
  C[i][j] = beta * C[i][j] + alpha * acc[i][j]  // load → mul → add → store
```

**优化要点**：
- 将 alpha/beta 的特殊值（0 和 1）作为编译期或运行时分支，避免通用路径的冗余运算
- store 阶段 C 的访问是按列跳跃的（stride = ldc），不像 packed 数据那样连续。如果 mr 较大（如 16），每列写 4 条 `vst1q`，共 6 列 = 24 条 store 指令
- 当 C 的目标行不在 L1 中时（首次写入），store 会触发 cache line fill。可考虑在 kernel 主循环开始前对 C 块做一次 prefetch-for-write（`prfm pstl1keep`），但需实测验证

---

## 4. Pack 函数设计

### 4.1 Pack 的作用

将不连续的矩阵数据重排为 kernel 友好的连续布局，消除 kernel 内的地址计算开销。

### 4.2 PackA (LHS) 布局

16×6 kernel 的 PackA 按 `mr=16` 行一组、每组内 4 行为一个 plane：
```
原始矩阵 A (RowMajor, 16行 × kc列):        PackA 内存布局:

  row0:  [a00 a01 a02 ...]                   k=0:
  row1:  [a10 a11 a12 ...]                   ┌──────────────────────────────────────────────────────────────────┐
  row2:  [a20 a21 a22 ...]                   │ plane0         │ plane1         │ plane2         │ plane3       │
  row3:  [a30 a31 a32 ...]                   │ a00 a10 a20 a30│ a40 a50 a60 a70│ a80 a90 aA0 aB0│ aC0 aD0 aE0 aF0│
  row4:  [a40 a41 a42 ...]                   └──────────────────────────────────────────────────────────────────┘
  ...                                         k=1:
  row15: [aF0 aF1 aF2 ...]                  ┌──────────────────────────────────────────────────────────────────┐
                                             │ a01 a11 a21 a31│ a41 a51 a61 a71│ a81 a91 aA1 aB1│ aC1 aD1 aE1 aF1│
  (aXY = row X, col Y,                      └──────────────────────────────────────────────────────────────────┘
   X 用十六进制 0-F)                           ... 重复 kc 次

每个 plane 对应 4 个连续行在同一 k 位置的值，恰好填满一个 128-bit NEON 寄存器。
kernel 每个 k 步连续读取 4 个 plane = 4 次 ldr q = 16 个 float。
```

### 4.3 PackB (RHS) 布局

按 `nr=6` 列一组，每个 k 步存 6 个 float：
```
原始矩阵 B (RowMajor, kc行 × 6列):         PackB 内存布局:

  row0: [b00 b01 b02 b03 b04 b05]           k=0: [b00 b01 b02 b03 b04 b05]
  row1: [b10 b11 b12 b13 b14 b15]           k=1: [b10 b11 b12 b13 b14 b15]
  row2: [b20 b21 b22 b23 b24 b25]           k=2: [b20 b21 b22 b23 b24 b25]
  ...                                        ... 重复 kc 次

对于 RowMajor B，如果已经是 6 列连续的，PackB 本质上是直接拷贝。
kernel 每个 k 步从 PackB 读取 6 个 float，通常用 ldr q (4 floats) + ldr d (2 floats)，
或 ldr q + ldr s + ldr s，取决于对齐和指令调度需求。
```

### 4.4 Pack 优化注意事项

1. **k-Padding**: 如果 depth 不是 k-unroll 步长的倍数，pack 时补零到对齐。注意所有使用 packed 数据的代码路径都要用 `k_padded` 计算偏移
2. **指针策略**: 多指针小步长（如 4 个指针各走 64B）通常比单指针大步长（256B）对硬件预取器更友好。（920 实测验证）
3. **Pack 开销占比**: 通常 ≤ 5%，不必过度优化，但布局选择会极大影响 kernel 效率
4. **SIMD pack**: 用 `vld1q_f32` + `vst1q_f32` 向量化 pack 过程，避免标量逐元素搬运

### 4.5 兼容性陷阱

如果修改了 GEBP 的 `gebp_traits`（如全局改 mr/nr），会影响所有调用 GEBP 的路径，包括：
- 对称矩阵乘法 (symm)
- 三角矩阵乘法 (trmm)
- 秩更新 (syrk)
- 三角求解 (trsm)

这些路径有独立的 pack 函数（如 `symm_pack_lhs`）和特殊的 panel mode，可能与自定义 kernel 的 pack 格式不兼容。

**推荐方案**: 将自定义 kernel 隔离到特定调用路径（如 tensor contraction），而非全局替换 `gebp_traits`。

---

## 5. 系统级优化

### 5.1 测试环境控制

```bash
# 绑核，避免调度干扰
taskset -c 5 ./bench

# 固定频率（需 root）
echo performance > /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor

# 关闭 turbo boost（如果有）
echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo  # x86
# 鲲鹏平台无 turbo，但需确认 frequency boost: disabled
```

### 5.2 NUMA 感知

多 NUMA 节点系统中，确保测试进程绑定到单个 NUMA 节点：
```bash
numactl --cpunodebind=0 --membind=0 ./bench
```

### 5.3 编译选项

```bash
# 基本优化
-O3 -DNDEBUG -march=armv8.2-a+crypto

# 对 GEMM 关键的选项
-ffast-math          # 允许浮点重排序（GEMM 场景通常可接受）
-funroll-loops       # 有时帮助，有时增加 icache 压力，需实测
-fno-exceptions      # 减少代码膨胀
```

---

## 6. 优化流程方法论

### 6.1 黄金规则

1. **一次只改一个方向**：改完先验证功能，再验证性能
2. **先 profile 再优化**：不猜测瓶颈，用数据说话
3. **记录每一步**：每次修改记录改动内容、性能变化、原因分析
4. **保持功能正确性**：每次修改前确认功能测试通过，防止在 bug 上叠加优化
5. **负优化也是结论**：尝试后性能下降的方向同样有记录价值，避免后续重复尝试

### 6.2 推荐优化顺序

```
第一阶段: 框架层面（收益大，风险低）
  1. 循环顺序调整
  2. 分块参数调优（mc/kc/nc）

第二阶段: Kernel 层面（收益大，需细致调试）
  3. Kernel 流水重排（load-use 间距优化）
  4. RHS 指针预计算 / 地址计算简化

第三阶段: 精细调优（边际收益递减）
  5. 预取指令（需谨慎，可能负优化）
  6. Pack 函数优化
  7. k-loop unroll by 2（增大代码体积换更好的流水）
  8. 替代 tile shape 探索
```

### 6.3 测试分层策略

| 层级 | 耗时 | 时机 | 覆盖范围 |
|------|------|------|---------|
| 快速验证 | ~1s | 每次改动 | kernel 正确性基本用例 |
| 标准验证 | ~10s | 阶段完成 | + core GEMM + BLAS 工具 |
| 边界覆盖 | ~30s | 改 pack/kernel 接口 | 4096 种 m/n/k 组合 |
| 性能回归 | ~15s | 最终验收 | 多规模 benchmark |
| 全量测试 | ~90s | 提交前 | 以上所有 |

### 6.4 性能分析模板

每轮优化后，填写以下信息：

```markdown
## Round N: <优化方向名称>
改动: <具体改了什么>
结果: X.X -> Y.Y Gflops (±Z%)
分析: <性能变化的原因>
```

---

## 7. 常见陷阱与经验

### 7.1 Pack 布局变更引发的连锁反应

改 pack 布局后，必须同步检查：
- kernel 的读取方式是否匹配
- 所有调用 pack 的路径是否都更新了
- k-padding / stride 计算是否一致
- panel mode（offset ≠ 0）路径是否兼容

### 7.2 寄存器溢出

当 tile shape 需要的寄存器超过架构限制（ARM NEON 32 个）时：
- 编译器会自动 spill 到栈，造成额外 load/store
- 检查方法：`objdump -d` 查看 kernel 是否有 `str/ldr [sp, #...]`
- 解决：通过流水编排减少同时活跃的寄存器数量

### 7.3 单指针大步长 vs 多指针小步长

920 实测：PackA 从 4 指针 × 64B 步长改为 1 指针 × 256B 步长后性能下降 3%。
原因：硬件预取器对多条小步长流的跟踪优于单条大步长流。

### 7.4 不同规模的行为差异

- 小矩阵（≤128）：pack 开销占比高，可能需要跳过 pack 或用更小的 tile
- 中矩阵（128-1024）：分块参数最敏感区间
- 大矩阵（≥1024）：kernel 效率主导，cache miss 惩罚大

### 7.5 RowMajor vs ColMajor

- PackA 对 RowMajor 源矩阵需要转置，可能引入额外开销
- 某些 kernel 对两种 layout 性能差异明显，需分别测试
- 建议两种 layout 都 bench，取较差的一个作为优化目标

---

## 8. 调优检查清单

开始优化前，依次确认：

- [ ] 已测量基线性能，记录在优化日志中
- [ ] 已计算理论峰值和目标 Gflops
- [ ] 已确认测试环境稳定（绑核、固定频率、关闭干扰）
- [ ] 功能测试全部通过
- [ ] 已选定本轮优化方向

每轮优化后，依次确认：

- [ ] 功能测试通过（快速验证 + 边界覆盖）
- [ ] 性能数据已记录（含多规模、多 layout）
- [ ] 性能变化原因已分析
- [ ] 如为负优化，已回退并记录原因
