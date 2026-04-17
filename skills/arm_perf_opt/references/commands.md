# ARM 调优命令速查

AArch64 Linux 平台调优常用命令，按场景分类，直接复制使用。

---

## 1. 系统信息

### CPU 信息

```bash
# CPU 型号、核心数、特性
lscpu

# 详细 CPU 特性 (implementer, part, features)
cat /proc/cpuinfo | head -30

# 检查 SVE 支持及向量长度
grep -o 'sve[^ ]*' /proc/cpuinfo | sort -u
# SVE VL (如果支持):
python3 -c "import struct; print(struct.calcsize('P')*8, 'bit')"  # 不可靠
# 准确方法: 编译一个小程序调用 svcntb()
```

### Cache 信息

```bash
# 各级 cache 大小
lscpu | grep -i cache

# 逐级详细信息
for i in /sys/devices/system/cpu/cpu0/cache/index*; do
    echo "$(cat $i/level) $(cat $i/type): $(cat $i/size), $(cat $i/ways_of_associativity)-way, line $(cat $i/coherency_line_size)B"
done

# NUMA 拓扑
numactl --hardware
```

---

## 2. 环境控制

### 绑核

```bash
# 绑定到 CPU 0
taskset -c 0 ./program

# 绑定到 CPU 0 + NUMA 节点 0
numactl --cpunodebind=0 --membind=0 taskset -c 0 ./program

# 查看进程绑核状态
taskset -p <pid>
```

### 锁频

```bash
# 查看当前调速器
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

# 锁定 performance 模式
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# 恢复
echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# 监控实时频率
watch -n 0.5 "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
```

### 大页

```bash
# 查看当前大页配置
cat /proc/meminfo | grep Huge

# 分配 1024 个 2MB 大页
echo 1024 | sudo tee /proc/sys/vm/nr_hugepages

# 查看分配结果
cat /proc/meminfo | grep Huge
```

---

## 3. Perf 性能分析

### 3.1 基础计数器

```bash
# 通用概览 (IPC + 三大类 miss)
perf stat -e cycles,instructions,\
cache-misses,cache-references,\
branch-misses,branches \
    taskset -c 0 ./program
```

### 3.2 按瓶颈类型的 PMU 事件组合

```bash
# === 访存瓶颈诊断 ===
perf stat -e cycles,instructions,\
L1-dcache-load-misses,L1-dcache-loads,\
L1-dcache-store-misses,\
l2d_cache_refill,l2d_cache,\
ll_cache_miss_rd,ll_cache_rd \
    taskset -c 0 ./program

# === 分支瓶颈诊断 ===
perf stat -e cycles,instructions,\
branches,branch-misses,\
br_mis_pred,br_pred \
    taskset -c 0 ./program

# === TLB 诊断 ===
perf stat -e cycles,instructions,\
dTLB-load-misses,dTLB-loads,\
dTLB-store-misses,\
l1d_tlb_refill,l2d_tlb_refill \
    taskset -c 0 ./program

# === 前端/I-cache 诊断 ===
perf stat -e cycles,instructions,\
L1-icache-load-misses,\
iTLB-load-misses,\
stalled-cycles-frontend \
    taskset -c 0 ./program

# === SIMD 利用率 (鲲鹏 PMU) ===
perf stat -e cycles,instructions,\
armv8_pmuv3_0/inst_retired/,\
armv8_pmuv3_0/ase_inst_spec/ \
    taskset -c 0 ./program
```

### 3.3 采样与热点定位

```bash
# 采样 (带调用栈)
perf record -g -e cycles taskset -c 0 ./program

# 查看热点函数 (排序)
perf report --sort=dso,symbol --stdio | head -30

# 交互式查看
perf report

# 查看热点指令 (汇编级)
perf annotate -s <symbol_name>

# 查看调用关系
perf report --call-graph=graph
```

### 3.4 perf 高级用法

```bash
# 对比两次运行 (A/B test)
perf stat -r 5 taskset -c 0 ./baseline    # 运行 5 次取平均
perf stat -r 5 taskset -c 0 ./optimized

# 按时间线采样 (FlameGraph 用)
perf record -F 99 -g taskset -c 0 ./program
perf script | stackcollapse-perf.pl | flamegraph.pl > flame.svg

# 只看特定进程/线程
perf stat -p <pid>
perf record -t <tid>
```

---

## 4. 反汇编分析

### 查看函数汇编

```bash
# 全部反汇编
objdump -d ./program > program.asm

# 查看特定函数
objdump -d ./program | grep -A 500 '<function_name>:'

# 带源码交错
objdump -dS ./program | grep -A 500 '<function_name>:'
```

### 指令统计

```bash
# 统计函数内指令类型分布
objdump -d ./program | sed -n '/<function_name>:/,/^$/p' | \
    awk '{print $3}' | sort | uniq -c | sort -rn | head -20

# NEON 指令占比
TOTAL=$(objdump -d ./program | sed -n '/<func>/,/^$/p' | grep -c '^\s')
SIMD=$(objdump -d ./program | sed -n '/<func>/,/^$/p' | grep -cE 'fmla|fadd|fmul|ld1|st1|mla|mls')
echo "SIMD: $SIMD / $TOTAL = $(echo "scale=1; $SIMD*100/$TOTAL" | bc)%"

# 检查寄存器 spill
objdump -d ./program | sed -n '/<func>/,/^$/p' | grep -E 'str|ldr' | grep '\[sp'
```

### 检查向量化

```bash
# 检查是否有 SVE 指令
objdump -d ./program | grep -cE 'ld1[whdb]|st1[whdb]|fmla.*z[0-9]|whilel'

# 检查 NEON 指令
objdump -d ./program | grep -cE 'ld1\s|st1\s|fmla\s.*v[0-9]'
```

---

## 5. 编译器诊断

### 向量化报告

```bash
# GCC: 查看所有向量化决策
g++ -O3 -march=armv8.2-a -fopt-info-vec-all -c file.cpp 2>&1

# GCC: 只看失败的 (更实用)
g++ -O3 -march=armv8.2-a -fopt-info-vec-missed -c file.cpp 2>&1

# Clang: 向量化报告
clang++ -O3 -march=armv8.2-a \
    -Rpass=loop-vectorize \
    -Rpass-missed=loop-vectorize \
    -Rpass-analysis=loop-vectorize \
    -c file.cpp 2>&1
```

### 内联报告

```bash
# GCC: 查看内联决策
g++ -O3 -fopt-info-inline-all -c file.cpp 2>&1

# Clang:
clang++ -O3 -Rpass=inline -c file.cpp 2>&1
```

### 对比编译选项

```bash
# 快速对比不同优化级别
for opt in "-O2" "-O3" "-O3 -ffast-math" "-Ofast" "-O3 -flto"; do
    echo "=== $opt ==="
    g++ $opt -march=armv8.2-a -DNDEBUG -o bench bench.cpp 2>&1
    taskset -c 0 ./bench | tail -1
done
```

---

## 6. 鲲鹏 920 专用 PMU 事件

```bash
# 列出所有可用 PMU 事件
perf list | grep -i arm

# 常用鲲鹏 PMU 事件
perf stat -e \
armv8_pmuv3_0/l1d_cache_refill/,\
armv8_pmuv3_0/l2d_cache_refill/,\
armv8_pmuv3_0/l1d_cache/,\
armv8_pmuv3_0/l2d_cache/,\
armv8_pmuv3_0/br_mis_pred/,\
armv8_pmuv3_0/inst_retired/,\
armv8_pmuv3_0/cpu_cycles/ \
    taskset -c 0 ./program
```

---

## 7. 内存分析

```bash
# 内存带宽监控 (需要 pcm 或 perf)
perf stat -e \
armv8_pmuv3_0/bus_access/,\
armv8_pmuv3_0/bus_cycles/ \
    taskset -c 0 ./program

# 查看进程内存布局
cat /proc/<pid>/maps

# NUMA 内存分布
numastat -p <pid>

# 检测 false sharing
perf c2c record -- taskset -c 0-3 ./program
perf c2c report --stdio
```
