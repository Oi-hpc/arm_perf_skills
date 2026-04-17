# ARM 微架构基础

理解微架构是性能优化的根基。本文档覆盖 AArch64 大核的典型结构，以鲲鹏 920 (TSV110) 和 Cortex-A76/X1 为主要参考。

---

## 1. 流水线概览

现代 ARM 大核采用深度乱序 (Out-of-Order) 流水线：

```
取指 (Fetch) → 解码 (Decode) → 重命名 (Rename) → 发射 (Issue) → 执行 (Execute) → 提交 (Commit)
```

### 1.1 关键参数对比

| 参数 | 鲲鹏 TSV110 | Cortex-A76 | Cortex-X1 | 含义 |
|------|------------|------------|-----------|------|
| 解码宽度 | 4 | 4 | 5 | 每 cycle 解码指令数 |
| 发射宽度 | 6 | 8 | 8 | 每 cycle 最多发射到执行端口的指令数 |
| ROB 大小 | ~128 | 128 | 224 | 乱序窗口，越大越能隐藏延迟 |
| 整数 ALU | 4 | 3 | 4 | 整数运算端口数 |
| FP/NEON 单元 | 4 | 2 | 4 | 浮点/SIMD 执行端口数 |
| Load 端口 | 2 | 2 | 2 | 每 cycle 最多 load 次数 |
| Store 端口 | 1-2 | 1 | 2 | 每 cycle 最多 store 次数 |

### 1.2 优化启示

- **解码宽度 = 理论 IPC 上限**：4 宽度的核 IPC 不可能超过 4
- **ROB 大小决定延迟容忍度**：128 条乱序窗口能覆盖约 128/4 = 32 cycle 的延迟
- **FP/NEON 端口数 = SIMD 吞吐上限**：4 个 FMA 端口意味着每 cycle 4 条 fmla
- **Load 端口是常见瓶颈**：只有 2 个 load 端口，kernel 中 load 指令不能超过总指令的 2/发射宽度

---

## 2. 执行端口与指令映射

不同指令类型映射到不同执行端口，端口竞争是吞吐瓶颈的常见原因。

### 2.1 鲲鹏 TSV110 端口模型（简化）

```
Port 0: Integer ALU / Branch
Port 1: Integer ALU / Multiply
Port 2: Integer ALU / Divide
Port 3: Integer ALU
Port 4: FP/NEON ALU (fadd/fmul/fmla)
Port 5: FP/NEON ALU (fadd/fmul/fmla)
Port 6: FP/NEON ALU (fadd/fmul/fmla)
Port 7: FP/NEON ALU (fadd/fmul/fmla)
Port 8: Load
Port 9: Load
Port 10: Store data + Store address
```

> 注：以上为推测模型，基于微基准实测和公开文档推断。实际端口分配可能更复杂。

### 2.2 典型指令端口映射

| 指令类型 | 可用端口 | 吞吐(条/cycle) | 延迟(cycles) |
|---------|---------|---------------|-------------|
| fmla (NEON FMA) | FP ×4 | 4 | 4-6 |
| fadd / fmul | FP ×4 | 4 | 3-4 |
| ldr q (128-bit) | LD ×2 | 2 | 4 (L1 hit) |
| ldr d (64-bit) | LD ×2 | 2 | 4 (L1 hit) |
| str q | ST ×1-2 | 1-2 | N/A |
| add/sub (integer) | ALU ×4 | 4 | 1 |
| branch | Port 0 | 1 | N/A |

### 2.3 端口竞争分析方法

当 kernel 吞吐低于预期时：

1. 统计 kernel 内各类指令条数
2. 按端口分组，计算每组的理论 cycle 数 = 条数 / 该端口吞吐
3. 取 max → 即为理论瓶颈端口和理论 cycle 下界
4. 与实测 cycle 对比 → 差距来自 stall、依赖、分支等

---

## 3. Cache 层次结构

### 3.1 典型配置

| 层级 | 鲲鹏 920 | Cortex-A76 | 延迟 (cycles) | 说明 |
|------|---------|------------|-------------|------|
| L1I | 64 KB | 64 KB | 1-4 | 指令缓存 |
| L1D | 64 KB | 64 KB | 4-5 | 数据缓存，4-way 或 16-way |
| L2 | 512 KB | 256 KB | 10-15 | 每核私有 |
| L3 | 32 MB (共享) | 2-4 MB | 30-50 | 多核共享，NUMA 节点内 |
| 主存 | — | — | 100-200+ | DDR4/DDR5 |

### 3.2 Cache Line

- ARM 统一使用 **64 字节** cache line
- 一条 `ldr q` (16B) 触发的 cache line fill 会加载 64B
- 顺序访问天然对硬件预取器友好（一次 miss 后后续 3-4 条 line 会被预取）

### 3.3 Cache 容量与分块

优化时需要确保工作集驻留在目标 cache 层级：

```
L1D (64 KB):  热点数据，如 kernel 累加器、小数组
L2 (512 KB):  中间数据块，如 packed matrix panel
L3 (32 MB):   大数据块，如 packed matrix buffer
```

计算方法：`数据量 = 元素数 × sizeof(元素)`, 与对应 cache 容量比较。
建议利用率控制在 50%-80%，留余量给 TLB 和其他共存数据。

---

## 4. TLB (Translation Lookaside Buffer)

### 4.1 TLB 层次

| 层级 | 条目数(典型) | 覆盖范围 (4KB 页) | 覆盖范围 (2MB 大页) |
|------|------------|------------------|-------------------|
| L1 DTLB | 32-48 | 128-192 KB | 64-96 MB |
| L2 TLB | 1024-2048 | 4-8 MB | 2-4 GB |

### 4.2 TLB miss 的性能影响

- L1 TLB miss → L2 TLB hit: ~5 cycle 惩罚
- L2 TLB miss → page table walk: 20-100+ cycle 惩罚
- 工作集超过 L2 TLB 覆盖范围时性能会急剧下降

### 4.3 大页 (Huge Pages) 使用场景

当工作集 > 8 MB 且 perf 显示 TLB miss 显著时考虑使用 2MB 大页：

```bash
# 查看当前 TLB miss
perf stat -e dTLB-load-misses,dTLB-loads ./your_program

# 分配大页
echo 1024 | sudo tee /proc/sys/vm/nr_hugepages

# 使用 mmap 分配
mmap(NULL, size, PROT_READ|PROT_WRITE,
     MAP_PRIVATE|MAP_ANONYMOUS|MAP_HUGETLB, -1, 0);
```

---

## 5. 乱序执行与延迟隐藏

### 5.1 乱序窗口的作用

处理器可以在等待慢操作（如 cache miss）的同时执行后续无依赖的指令：

```
cycle 1: ldr x0, [ptr]     // L1 miss, 需要 15 cycles (L2)
cycle 2: add x1, x2, x3    // 无依赖，立即执行
cycle 3: mul x4, x5, x6    // 无依赖，立即执行
...
cycle 15: 使用 x0           // 此时 load 已完成，无 stall
```

### 5.2 ROB 大小的限制

如果乱序窗口内没有足够的独立指令，处理器无法充分隐藏延迟：

- ROB = 128, L2 延迟 = 15 cycle → 窗口可覆盖 128 条指令
- 如果每条 load 后只有 2-3 条独立指令 → 大量 stall
- 解决方法：交错排列独立操作，增加 ILP (指令级并行度)

### 5.3 依赖链分析

性能关键路径上的最长依赖链决定了理论延迟下界：

```
示例: 累加求和
  sum += a[0]  → 延迟 4 cycle (fadd)
  sum += a[1]  → 必须等上一步完成 → 又 4 cycle
  ...
  N 次累加 → 4N cycles（完全串行）

修复: 多路累加
  sum0 += a[0]; sum1 += a[1]; sum2 += a[2]; sum3 += a[3]
  → 4 条 fadd 独立，吞吐 4/cycle → 1N cycles
  最后 sum = sum0 + sum1 + sum2 + sum3
```

---

## 6. 内存一致性与 Barrier

ARM 使用弱内存模型 (Weakly Ordered)，多线程场景下需要注意：

| 指令 | 作用 | 使用场景 |
|------|------|---------|
| `dmb` | Data Memory Barrier | 确保 barrier 前的内存访问在 barrier 后的之前完成 |
| `dsb` | Data Synchronization Barrier | 更强的 dmb，确保所有内存访问完成 |
| `isb` | Instruction Synchronization Barrier | 刷新流水线，确保后续指令看到前面的修改 |
| `ldar/stlr` | Load-Acquire / Store-Release | C++ memory_order_acquire/release 的硬件对应 |

**性能影响**：barrier 会阻止乱序执行，过度使用会严重降低 IPC。单线程优化中通常不需要。

---

## 7. 快速参考：如何查微架构参数

当面对一个新的 ARM 平台时：

1. `lscpu` → 获取 CPU 型号、cache 大小、核心数
2. `cat /proc/cpuinfo` → 获取 implementer/part number
3. 查 ARM 官方文档 (Cortex-A TRM) 或 WikiChip 获取微架构细节
4. 用 `cpu_gemm_opt/scripts/inst_latency_bench.cpp` 实测指令延迟/吞吐
5. 用 `arm_perf_opt/scripts/mem_bandwidth_bench.cpp` 实测内存带宽
