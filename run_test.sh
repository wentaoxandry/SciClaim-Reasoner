#!/usr/bin/env bash
# Run formal-test Task 1 and Task 2 sequentially with one vLLM server.
# Usage: GPU=0 VLLM_PORT=8000 bash run_test.sh
# Existing server: START_VLLM=0 BASE_URL=http://localhost:8000/v1 bash run_test.sh

set -euo pipefail

GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
VLLM_PORT="${VLLM_PORT:-8000}"
BASE_URL="${BASE_URL:-http://localhost:${VLLM_PORT}/v1}"
API_KEY="${API_KEY:-token-abc123}"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-SOURCE/dataset_formal_run/data}"
SEED="${SEED:-22}"
SAMPLES="${SAMPLES:-3}"
TEMPERATURE="${TEMPERATURE:-0.7}"
RAG_TOP_K="${RAG_TOP_K:-3}"
START_VLLM="${START_VLLM:-1}"
VLLM_READY_TIMEOUT="${VLLM_READY_TIMEOUT:-900}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-}"
VLLM_EXTRA_FLAGS="${VLLM_EXTRA_FLAGS:-}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
OUT_ROOT="${OUT_ROOT:-output/qwen3.6-35b-a3b/formal_seed${SEED}}"

TASK1_SOURCE="${TASK1_SOURCE:-${DATA_DIR}/test_task1_release.json}"
TASK2_SOURCE="${TASK2_SOURCE:-${DATA_DIR}/test_task2_release.json}"
TASK1_OUT_DIR="${TASK1_OUT_DIR:-${OUT_ROOT}/task1}"
TASK2_OUT_DIR="${TASK2_OUT_DIR:-${OUT_ROOT}/task2}"
TASK1_INPUT="${TASK1_INPUT:-${TASK1_OUT_DIR}/inputs/test_task1_seed${SEED}.json}"
TASK2_INPUT="${TASK2_INPUT:-${TASK2_OUT_DIR}/inputs/test_task2_seed${SEED}.json}"
TASK1_OUTPUT="${TASK1_OUTPUT:-${TASK1_OUT_DIR}/figure_claim_qa_predictions.json}"
TASK2_OUTPUT="${TASK2_OUTPUT:-${TASK2_OUT_DIR}/figure_claim_qa_predictions.json}"
TASK1_HYBRID_OUTPUT="${TASK1_HYBRID_OUTPUT:-${TASK1_OUT_DIR}/task1_hybrid_from_task2_predictions.json}"

mkdir -p "$OUT_ROOT/logs" "$TASK1_OUT_DIR/logs" "$TASK2_OUT_DIR/logs" "$(dirname "$TASK1_INPUT")" "$(dirname "$TASK2_INPUT")"

vllm_flags_for() {
    local model="$1"
    case "$model" in
        *Qwen3.6*)
            local tp_flags=""
            if [[ -n "$VLLM_TP_SIZE" ]]; then
                tp_flags="--tensor-parallel-size $VLLM_TP_SIZE"
            fi
            echo "--gpu-memory-utilization 0.9 --max-model-len 32768 --max-num-seqs 64 --reasoning-parser qwen3 $tp_flags"
            ;;
        *Qwen3*)
            echo "--quantization bitsandbytes --load-format bitsandbytes --gpu-memory-utilization 0.9 --max-model-len 32768 --dtype float16 --reasoning-parser qwen3"
            ;;
        *Phi-3.5*)
            echo "--gpu-memory-utilization 0.9 --max-model-len 32768 --dtype float16 --trust-remote-code --limit-mm-per-prompt image=1"
            ;;
        *InternVL*)
            echo "--quantization bitsandbytes --load-format bitsandbytes --gpu-memory-utilization 0.9 --max-model-len 32768 --dtype float16 --trust-remote-code"
            ;;
        *llava*)
            echo "--quantization bitsandbytes --load-format bitsandbytes --gpu-memory-utilization 0.9 --max-model-len 8192 --dtype float16"
            ;;
        *deepseek*)
            echo "--gpu-memory-utilization 0.9 --max-model-len 32768 --dtype float16 --trust-remote-code"
            ;;
        *)
            echo "--gpu-memory-utilization 0.9 --max-model-len 32768 --dtype float16"
            ;;
    esac
}

VLLM_PID=""
cleanup() {
    if [[ -n "$VLLM_PID" ]]; then
        echo ""
        echo "Stopping vLLM server (PID $VLLM_PID)..."
        kill "$VLLM_PID" 2>/dev/null || true
        wait "$VLLM_PID" 2>/dev/null || true
        echo "vLLM stopped."
    fi
}
trap cleanup EXIT INT TERM

start_vllm() {
    local flags
    flags=$(vllm_flags_for "$MODEL")
    flags="$flags $VLLM_EXTRA_FLAGS"
    echo "Starting vLLM: $MODEL"
    echo "  GPU: $GPU"
    echo "  Port: $VLLM_PORT"
    echo "  Flags: $flags"
    # shellcheck disable=SC2086
    vllm serve "$MODEL" $flags --port "$VLLM_PORT" > "$OUT_ROOT/logs/vllm.log" 2>&1 &
    VLLM_PID=$!
    echo "vLLM started (PID $VLLM_PID), log: $OUT_ROOT/logs/vllm.log"
}

wait_for_vllm() {
    local url="${BASE_URL%/v1}/health"
    local timeout="$VLLM_READY_TIMEOUT"
    local elapsed=0
    echo "Waiting for vLLM at $url ..."
    while ! curl -sf "$url" > /dev/null 2>&1; do
        if [[ $elapsed -ge $timeout ]]; then
            echo "ERROR: vLLM not ready after ${timeout}s. Check log: $OUT_ROOT/logs/vllm.log"
            exit 1
        fi
        sleep 5
        elapsed=$((elapsed + 5))
        printf "."
    done
    echo " ready (${elapsed}s)."
}

shuffle_input() {
    local source="$1"
    local target="$2"
    "$PYTHON" - "$source" "$target" "$SEED" <<'PY'
import json
import random
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
seed = int(sys.argv[3])
items = json.loads(source.read_text(encoding="utf-8"))
random.Random(seed).shuffle(items)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote shuffled input: {target} ({len(items)} samples, seed={seed})")
PY
}

extra_args=(--no-eval)
if [[ -n "$MAX_SAMPLES" ]]; then
    extra_args+=(--max-samples "$MAX_SAMPLES")
fi

echo "======================================================"
echo " SciClaim-Reasoner formal-test run: Task 1 + Task 2"
echo "======================================================"
echo " Model    : $MODEL"
echo " GPU      : $GPU"
echo " Base URL : $BASE_URL"
echo " Seed     : $SEED"
echo " Output   : $OUT_ROOT"
echo "======================================================"

shuffle_input "$TASK1_SOURCE" "$TASK1_INPUT"
shuffle_input "$TASK2_SOURCE" "$TASK2_INPUT"

if [[ "$START_VLLM" == "1" ]]; then
    start_vllm
fi
wait_for_vllm

cat > "$TASK1_OUT_DIR/manifest.txt" <<EOF
Task: formal test Task 1 figure_claim_qa seed${SEED}
Model: $MODEL
GPU: $GPU
Base URL: $BASE_URL
Data dir: $DATA_DIR
Source input file: $TASK1_SOURCE
Input file: $TASK1_INPUT
Output: $TASK1_OUTPUT
Seed: $SEED
Samples: $SAMPLES
Temperature: $TEMPERATURE
RAG top-k: $RAG_TOP_K
Evaluation: off
EOF

echo ""
echo "Running formal-test Task 1..."
"$PYTHON" run_task1.py \
    --model "$MODEL" \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --data-dir "$DATA_DIR" \
    --input-file "$TASK1_INPUT" \
    --samples "$SAMPLES" \
    --temperature "$TEMPERATURE" \
    --rag-top-k "$RAG_TOP_K" \
    --context-mode normal \
    --context-policy baseline \
    --context-transform none \
    --symbolic-policy none \
    --verifier-mode standard \
    --figure-parser-mode claim_qa \
    --pair-adjudicator \
    --pair-adjudicator-mode conservative \
    --output "$TASK1_OUTPUT" \
    "${extra_args[@]}" \
    2>&1 | tee "$TASK1_OUT_DIR/logs/figure_claim_qa.log"

cat > "$TASK2_OUT_DIR/manifest.txt" <<EOF
Task: formal test Task 2 figure_claim_qa seed${SEED}
Model: $MODEL
GPU: $GPU
Base URL: $BASE_URL
Data dir: $DATA_DIR
Source input file: $TASK2_SOURCE
Input file: $TASK2_INPUT
Output: $TASK2_OUTPUT
Seed: $SEED
Samples: $SAMPLES
Temperature: $TEMPERATURE
RAG top-k: $RAG_TOP_K
Evaluation: off
EOF

echo ""
echo "Running formal-test Task 2..."
"$PYTHON" run_task2.py \
    --model "$MODEL" \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --data-dir "$DATA_DIR" \
    --input-file "$TASK2_INPUT" \
    --samples "$SAMPLES" \
    --temperature "$TEMPERATURE" \
    --rag-top-k "$RAG_TOP_K" \
    --figure-parser-mode claim_qa \
    --output "$TASK2_OUTPUT" \
    "${extra_args[@]}" \
    2>&1 | tee "$TASK2_OUT_DIR/logs/figure_claim_qa.log"

echo ""
echo "Building Task 2-to-Task 1 hybrid predictions..."
"$PYTHON" make_task1_hybrid_from_task2.py \
    --task1-data "$TASK1_SOURCE" \
    --task2-data "$TASK2_SOURCE" \
    --task1-pred "$TASK1_OUTPUT" \
    --task2-pred "$TASK2_OUTPUT" \
    --output "$TASK1_HYBRID_OUTPUT"

echo ""
echo "Done."
echo "Task 1 output: $TASK1_OUTPUT"
echo "Task 2 output: $TASK2_OUTPUT"
echo "Hybrid Task 1 output: $TASK1_HYBRID_OUTPUT"
