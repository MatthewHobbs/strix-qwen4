#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/strix-qwen4}"
MODEL="${2:-${HOME}/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
DF2_INC="${DF2_INC:-${HOME}/models/Qwen4-35B-A3B-DFlash2-incoai}"
DF2_RAD="${DF2_RAD:-${HOME}/models/Qwen4-35B-A3B-DFlash2-RadixArk}"

run_case() {
    local label="$1"; shift
    local out
    out=$("$BIN" -m "$MODEL" --quiet "$@" 2>&1)
    local pf dec sp
    pf=$(echo "$out" | grep -E "^\s*Prefill :" | sed 's/^[[:space:]]*//')
    dec=$(echo "$out" | grep -E "^\s*Decode  :" | sed 's/^[[:space:]]*//')
    sp=$(echo "$out" | grep -E "^\s*Spec\["   | sed 's/^[[:space:]]*//' || true)
    printf "  %-28s | %s\n" "$label" "$dec"
    if [ -n "$sp" ]; then
        printf "  %-28s | %s\n" "" "$sp"
    fi
    if [ -n "$pf" ]; then
        printf "  %-28s | %s\n" "" "$pf"
    fi
}

echo "================================================================================"
echo " strix-qwen4 Real-World & Long-Context Benchmark Suite (Ryzen AI Max+ 395)"
echo "================================================================================"

echo ""
echo ">>> W1: Long-Context HIP Code Audit & Refactor (~6,605 input tokens, -c 16384, -n 220)"
run_case "Raw (--mtp 0, lossless)"      -c 16384 -n 220 --mtp 0 -f bench/prompts/w1_long_code.txt
run_case "MTP-auto (lossless)"          -c 16384 -n 220 --mtp auto -f bench/prompts/w1_long_code.txt
run_case "MTP-3 (lossless)"             -c 16384 -n 220 --mtp 3 -f bench/prompts/w1_long_code.txt
run_case "DFlash2-auto (lossless)"      -c 16384 -n 220 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 -f bench/prompts/w1_long_code.txt
run_case "MTP-auto (--higgs-w4)"        -c 16384 -n 220 --mtp auto --higgs-w4 -f bench/prompts/w1_long_code.txt
run_case "MTP-auto (--turbo-w4)"        -c 16384 -n 220 --mtp auto --turbo-w4 -f bench/prompts/w1_long_code.txt
run_case "DFlash2-auto (--turbo-w4)"    -c 16384 -n 220 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 --turbo-w4 -f bench/prompts/w1_long_code.txt

echo ""
echo ">>> W2: Long-Context Architecture Doc Needle Q&A (~9,288 input tokens, -c 16384, -n 220)"
run_case "Raw (--mtp 0, lossless)"      -c 16384 -n 220 --mtp 0 -f bench/prompts/w2_long_doc.txt
run_case "MTP-auto (lossless)"          -c 16384 -n 220 --mtp auto -f bench/prompts/w2_long_doc.txt
run_case "MTP-3 (lossless)"             -c 16384 -n 220 --mtp 3 -f bench/prompts/w2_long_doc.txt
run_case "DFlash2-auto (lossless)"      -c 16384 -n 220 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 -f bench/prompts/w2_long_doc.txt
run_case "MTP-auto (--higgs-w4)"        -c 16384 -n 220 --mtp auto --higgs-w4 -f bench/prompts/w2_long_doc.txt
run_case "MTP-auto (--turbo-w4)"        -c 16384 -n 220 --mtp auto --turbo-w4 -f bench/prompts/w2_long_doc.txt
run_case "DFlash2-auto (--turbo-w4)"    -c 16384 -n 220 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 --turbo-w4 -f bench/prompts/w2_long_doc.txt

echo ""
echo ">>> W3: Chain-of-Thought Algorithmic Reasoning (--think, -n 384)"
run_case "Raw (--mtp 0, lossless)"      -c 8192 -n 384 --think --mtp 0 -f bench/prompts/w3_reasoning.txt
run_case "MTP-auto (lossless)"          -c 8192 -n 384 --think --mtp auto -f bench/prompts/w3_reasoning.txt
run_case "MTP-3 (lossless)"             -c 8192 -n 384 --think --mtp 3 -f bench/prompts/w3_reasoning.txt
run_case "DFlash2-auto (lossless)"      -c 8192 -n 384 --think --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 -f bench/prompts/w3_reasoning.txt
run_case "MTP-auto (--higgs-w4)"        -c 8192 -n 384 --think --mtp auto --higgs-w4 -f bench/prompts/w3_reasoning.txt
run_case "MTP-auto (--turbo-w4)"        -c 8192 -n 384 --think --mtp auto --turbo-w4 -f bench/prompts/w3_reasoning.txt
run_case "DFlash2-auto (--turbo-w4)"    -c 8192 -n 384 --think --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 --turbo-w4 -f bench/prompts/w3_reasoning.txt

echo ""
echo ">>> W4: Practical C++20 Lock-Free SPSC Code Generation (-n 256)"
run_case "Raw (--mtp 0, lossless)"      -c 8192 -n 256 --mtp 0 -f bench/prompts/w4_codegen.txt
run_case "MTP-auto (lossless)"          -c 8192 -n 256 --mtp auto -f bench/prompts/w4_codegen.txt
run_case "MTP-3 (lossless)"             -c 8192 -n 256 --mtp 3 -f bench/prompts/w4_codegen.txt
run_case "DFlash2-auto (lossless)"      -c 8192 -n 256 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 -f bench/prompts/w4_codegen.txt
run_case "MTP-auto (--higgs-w4)"        -c 8192 -n 256 --mtp auto --higgs-w4 -f bench/prompts/w4_codegen.txt
run_case "MTP-auto (--turbo-w4)"        -c 8192 -n 256 --mtp auto --turbo-w4 -f bench/prompts/w4_codegen.txt
run_case "DFlash2-auto (--turbo-w4)"    -c 8192 -n 256 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 --turbo-w4 -f bench/prompts/w4_codegen.txt

echo ""
echo ">>> W5: Structured JSON Schema Output (-n 256)"
run_case "Raw (--mtp 0, lossless)"      -c 8192 -n 256 --mtp 0 -f bench/prompts/w5_structured_json.txt
run_case "MTP-auto (lossless)"          -c 8192 -n 256 --mtp auto -f bench/prompts/w5_structured_json.txt
run_case "MTP-3 (lossless)"             -c 8192 -n 256 --mtp 3 -f bench/prompts/w5_structured_json.txt
run_case "DFlash2-auto (lossless)"      -c 8192 -n 256 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 -f bench/prompts/w5_structured_json.txt
run_case "MTP-auto (--higgs-w4)"        -c 8192 -n 256 --mtp auto --higgs-w4 -f bench/prompts/w5_structured_json.txt
run_case "MTP-auto (--turbo-w4)"        -c 8192 -n 256 --mtp auto --turbo-w4 -f bench/prompts/w5_structured_json.txt
run_case "DFlash2-auto (--turbo-w4)"    -c 8192 -n 256 --dflash2 "$DF2_RAD" --dflash2-block auto --dflash2-quant sq4 --turbo-w4 -f bench/prompts/w5_structured_json.txt

echo ""
echo ">>> W6: Realistic HIP Kernel Edit & Refactor (~2,436 input tokens, -c 8192, -n 256)"
run_case "Raw (--mtp 0, lossless)"      -c 8192 -n 256 --mtp 0 -f bench/prompts/w6_code_edit.txt
run_case "MTP-auto (lossless)"          -c 8192 -n 256 --mtp auto -f bench/prompts/w6_code_edit.txt
run_case "MTP-auto (T=1.0, lossless)"   -c 8192 -n 256 --mtp auto --temp 1.0 --top-p 0.95 --top-k 20 --seed 42 -f bench/prompts/w6_code_edit.txt
run_case "MTP-auto (--higgs-w4)"        -c 8192 -n 256 --mtp auto --higgs-w4 -f bench/prompts/w6_code_edit.txt
run_case "MTP-auto (T=1.0, --higgs-w4)" -c 8192 -n 256 --mtp auto --higgs-w4 --temp 1.0 --top-p 0.95 --top-k 20 --seed 42 -f bench/prompts/w6_code_edit.txt
