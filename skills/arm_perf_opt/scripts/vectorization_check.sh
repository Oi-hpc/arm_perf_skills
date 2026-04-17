#!/bin/bash
# vectorization_check.sh — 检查编译产物的 NEON/SVE 向量化情况
#
# 用法:
#   ./vectorization_check.sh <binary>                    # 分析已编译的二进制
#   ./vectorization_check.sh <source.cpp> [compile_flags] # 编译后分析
#
# 示例:
#   ./vectorization_check.sh ./my_program
#   ./vectorization_check.sh kernel.cpp -O3 -march=armv8.2-a -ffast-math
#   ./vectorization_check.sh kernel.cpp -O3 -march=armv8.2-a+sve

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BOLD='\033[1m'
RESET='\033[0m'

usage() {
    echo "用法: $0 <binary_or_source> [compile_flags...]"
    echo ""
    echo "  如果输入是 .cpp/.c 文件，会先编译再分析"
    echo "  如果输入是二进制文件，直接分析"
    exit 1
}

[ $# -lt 1 ] && usage

INPUT="$1"
shift
BINARY=""
TMPBIN=""

# 判断是源文件还是二进制
if [[ "$INPUT" == *.cpp || "$INPUT" == *.c || "$INPUT" == *.cc ]]; then
    TMPBIN=$(mktemp /tmp/vec_check_XXXXXX)
    COMPILE_FLAGS="$@"
    [ -z "$COMPILE_FLAGS" ] && COMPILE_FLAGS="-O3 -march=armv8.2-a"

    echo -e "${BOLD}编译:${RESET} g++ $COMPILE_FLAGS -o $TMPBIN $INPUT"

    # 同时生成向量化报告
    VEC_REPORT=$(mktemp /tmp/vec_report_XXXXXX)
    g++ $COMPILE_FLAGS -fopt-info-vec-all -o "$TMPBIN" "$INPUT" 2>"$VEC_REPORT" || {
        echo -e "${RED}编译失败${RESET}"
        rm -f "$TMPBIN" "$VEC_REPORT"
        exit 1
    }
    BINARY="$TMPBIN"

    echo ""
    echo -e "${BOLD}=== 编译器向量化报告 ===${RESET}"
    VECTORIZED=$(grep -c 'vectorized' "$VEC_REPORT" 2>/dev/null || echo 0)
    MISSED=$(grep -c 'not vectorized\|missed' "$VEC_REPORT" 2>/dev/null || echo 0)
    echo -e "  向量化成功的循环: ${GREEN}$VECTORIZED${RESET}"
    echo -e "  未向量化的循环:   ${YELLOW}$MISSED${RESET}"

    if [ "$MISSED" -gt 0 ]; then
        echo ""
        echo -e "  ${YELLOW}未向量化原因 (前 10 条):${RESET}"
        grep -i 'not vectorized\|missed' "$VEC_REPORT" | head -10 | sed 's/^/    /'
    fi
    rm -f "$VEC_REPORT"
    echo ""
else
    if [ ! -f "$INPUT" ]; then
        echo -e "${RED}文件不存在: $INPUT${RESET}"
        exit 1
    fi
    BINARY="$INPUT"
fi

# 反汇编
ASM=$(objdump -d "$BINARY")

echo -e "${BOLD}=== 指令统计 ===${RESET}"

# 总指令数
TOTAL=$(echo "$ASM" | grep -cE '^\s+[0-9a-f]+:' || echo 0)
echo -e "  总指令数: $TOTAL"

# NEON 指令
NEON_FMA=$(echo "$ASM" | grep -cE '\bfmla\b.*v[0-9]' || echo 0)
NEON_ARITH=$(echo "$ASM" | grep -cE '\b(fadd|fsub|fmul|fmla|fmls|fabs|fneg)\b.*v[0-9]' || echo 0)
NEON_LOAD=$(echo "$ASM" | grep -cE '\b(ld1|ld2|ld3|ld4|ldp)\b.*\{.*v[0-9]' || echo 0)
NEON_STORE=$(echo "$ASM" | grep -cE '\b(st1|st2|st3|st4|stp)\b.*\{.*v[0-9]' || echo 0)
NEON_OTHER=$(echo "$ASM" | grep -cE '\b(dup|ins|ext|trn|zip|uzp|tbl|tbx|bsl|bif|bit)\b' || echo 0)
NEON_TOTAL=$((NEON_ARITH + NEON_LOAD + NEON_STORE + NEON_OTHER))

# SVE 指令
SVE_FMA=$(echo "$ASM" | grep -cE '\bfmla\b.*z[0-9]' || echo 0)
SVE_ARITH=$(echo "$ASM" | grep -cE '\b(fadd|fsub|fmul|fmla|fmls)\b.*z[0-9]' || echo 0)
SVE_LOAD=$(echo "$ASM" | grep -cE '\b(ld1[whdb]|ldnt1)\b' || echo 0)
SVE_STORE=$(echo "$ASM" | grep -cE '\b(st1[whdb]|stnt1)\b' || echo 0)
SVE_PRED=$(echo "$ASM" | grep -cE '\b(whilel|ptrue|pfalse|cmp.*p[0-9])\b' || echo 0)
SVE_TOTAL=$((SVE_ARITH + SVE_LOAD + SVE_STORE + SVE_PRED))

# 标量浮点
SCALAR_FP=$(echo "$ASM" | grep -cE '\b(fadd|fsub|fmul|fmadd|fdiv)\b.*s[0-9]+,\s*s[0-9]' || echo 0)

echo ""
echo -e "  ${BOLD}NEON 指令:${RESET}"
echo "    算术 (fadd/fmul/fmla...): $NEON_ARITH (其中 fmla: $NEON_FMA)"
echo "    Load  (ld1/ld2/ldp...):   $NEON_LOAD"
echo "    Store (st1/st2/stp...):   $NEON_STORE"
echo "    其他 (shuffle/select):     $NEON_OTHER"
echo "    合计:                      $NEON_TOTAL"

echo ""
echo -e "  ${BOLD}SVE 指令:${RESET}"
echo "    算术:    $SVE_ARITH (其中 fmla: $SVE_FMA)"
echo "    Load:    $SVE_LOAD"
echo "    Store:   $SVE_STORE"
echo "    谓词:    $SVE_PRED"
echo "    合计:    $SVE_TOTAL"

echo ""
echo -e "  ${BOLD}标量浮点: $SCALAR_FP${RESET}"

# 向量化率
SIMD_TOTAL=$((NEON_TOTAL + SVE_TOTAL))
if [ "$TOTAL" -gt 0 ]; then
    VEC_RATE=$(echo "scale=1; $SIMD_TOTAL * 100 / $TOTAL" | bc)
    echo ""
    echo -e "  ${BOLD}SIMD 指令占比: ${VEC_RATE}%${RESET}"
    if (( $(echo "$VEC_RATE > 30" | bc -l) )); then
        echo -e "  ${GREEN}向量化程度: 良好${RESET}"
    elif (( $(echo "$VEC_RATE > 10" | bc -l) )); then
        echo -e "  ${YELLOW}向量化程度: 中等，可能有优化空间${RESET}"
    else
        echo -e "  ${RED}向量化程度: 低，建议检查编译选项和代码模式${RESET}"
    fi
fi

# 热点函数的 SIMD 分析
echo ""
echo -e "${BOLD}=== 函数级 SIMD 占比 (前 10) ===${RESET}"
echo "$ASM" | awk '
/^[0-9a-f]+ <.*>:/ {
    if (fname != "" && total > 0) {
        printf "  %-40s  %4d/%4d (%5.1f%%)\n", fname, simd, total, simd*100/total
    }
    fname = $0; sub(/.*</, "", fname); sub(/>.*/, "", fname)
    total = 0; simd = 0
}
/^\s+[0-9a-f]+:/ {
    total++
    if (/fmla|fadd|fmul|ld1|st1|ld2|st2|ld1w|st1w|whilel/) simd++
}
END {
    if (fname != "" && total > 0)
        printf "  %-40s  %4d/%4d (%5.1f%%)\n", fname, simd, total, simd*100/total
}' | sort -t'(' -k2 -rn | head -10

# 清理
[ -n "$TMPBIN" ] && rm -f "$TMPBIN"

echo ""
echo "完成。"
