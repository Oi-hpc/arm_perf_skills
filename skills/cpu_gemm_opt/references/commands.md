# 调优命令速查

所有命令均以 AArch64 Linux 为主，x86 差异处单独标注。直接复制使用。

---

## 1. 环境控制

### 绑核运行

```bash
# 绑定到 CPU 5
taskset -c 5 ./bench

# 绑定到 CPU 5 并限定 NUMA 节点 0
numactl --cpunodebind=0 --membind=0 taskset -c 5 ./bench
```

### 锁定 CPU 频率（需 root）

```bash
# 查看当前频率和调速器
cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor
cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq

# 锁定为 performance 模式
echo performance | sudo tee /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor

# 恢复
echo schedutil | sudo tee /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor
```

### 查看 CPU 拓扑

```bash
lscpu
numactl --hardware
# 查看 cache 大小
lscpu | grep -i cache
# 或逐级查看
cat /sys/devices/system/cpu/cpu5/cache/index*/size
```

---

## 2. 编译

### 基础编译选项（AArch64）

```bash
g++ -O3 -DNDEBUG -march=armv8.2-a -ffast-math -fno-exceptions \
    -I/path/to/eigen -o bench bench.cpp
```

### 带调试符号（不影响优化）

```bash
g++ -O3 -DNDEBUG -march=armv8.2-a -ffast-math -g -o bench bench.cpp
```

### 查看编译器自动向量化报告

```bash
# GCC
g++ -O3 -march=armv8.2-a -fopt-info-vec-missed -c kernel.cpp

# Clang
clang++ -O3 -march=armv8.2-a -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -c kernel.cpp
```

---

## 3. 性能分析 (perf)

### 基础计数器

```bash
perf stat -e cycles,instructions,cache-misses,cache-references,branch-misses \
    taskset -c 5 ./bench
```

### 详细 cache 层级（鲲鹏）

```bash
perf stat -e cycles,instructions,\
L1-dcache-load-misses,L1-dcache-loads,\
l2d_cache_refill,l2d_cache,\
ll_cache_miss_rd,ll_cache_rd \
    taskset -c 5 ./bench
```

### 采样 + 热点报告

```bash
# 采样
perf record -g -e cycles taskset -c 5 ./bench

# 查看热点函数
perf report --sort=dso,symbol

# 查看热点指令（汇编级）
perf annotate -s <symbol_name>
```

### 统计特定函数的 cycle 占比

```bash
perf report --stdio --sort=symbol | head -30
```

---

## 4. 反汇编分析

### objdump 查看 kernel 汇编

```bash
# 导出全部反汇编
objdump -d ./bench > bench.asm

# 只看特定函数（按函数名 grep）
objdump -d ./bench | grep -A 300 '<.*gebp_kernel.*>:'

# 查看是否有寄存器 spill（栈操作）
objdump -d ./bench | grep -E 'str|ldr' | grep '\[sp'
```

### 统计 kernel 内指令分布

```bash
# 提取 kernel 函数的汇编，统计指令类型
objdump -d ./bench | sed -n '/<kernel_func>/,/^$/p' | \
    awk '{print $3}' | sort | uniq -c | sort -rn | head -20
```

### 检查 fmla 占比

```bash
# kernel 区间内 fmla 条数 vs 总指令条数
TOTAL=$(objdump -d ./bench | sed -n '/<kernel_func>/,/^$/p' | wc -l)
FMLA=$(objdump -d ./bench | sed -n '/<kernel_func>/,/^$/p' | grep -c 'fmla')
echo "fmla: $FMLA / $TOTAL = $(echo "scale=2; $FMLA*100/$TOTAL" | bc)%"
```

---

## 5. A/B 性能对比

### 快速对比脚本

```bash
#!/bin/bash
# usage: ./ab_compare.sh ./bench_baseline ./bench_optimized
A=${1:?usage: $0 <baseline> <optimized>}
B=${2:?}
RUNS=5
CORE=5

echo "=== Baseline: $A ==="
for i in $(seq 1 $RUNS); do
    taskset -c $CORE "$A" 2>&1 | grep -i gflops
done

echo ""
echo "=== Optimized: $B ==="
for i in $(seq 1 $RUNS); do
    taskset -c $CORE "$B" 2>&1 | grep -i gflops
done
```

### 带 perf stat 的对比

```bash
echo "=== Baseline ===" && \
perf stat -e cycles,instructions,L1-dcache-load-misses taskset -c 5 ./bench_baseline 2>&1 && \
echo "" && \
echo "=== Optimized ===" && \
perf stat -e cycles,instructions,L1-dcache-load-misses taskset -c 5 ./bench_optimized 2>&1
```

---

## 6. 杂项工具

### 查看进程是否绑核

```bash
taskset -p <pid>
```

### 监控 CPU 频率变化

```bash
watch -n 0.5 "cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq"
```

### 清除 cache（冷启动测试）

```bash
# 需要 root；通过写大块数据冲刷 cache
sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
```

### x86 专用：关闭 turbo boost

```bash
# Intel
echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
# AMD
echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost
```
