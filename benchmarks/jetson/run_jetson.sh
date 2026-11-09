#!/usr/bin/env bash
# Runs the Jetson benchmarks on one device (Orin Nano or Orin NX), one run after the other.
#
#   bash benchmarks/jetson/run_jetson.sh all          # llm, pruned, kd, speech, q3
#   bash benchmarks/jetson/run_jetson.sh llm          # base LLMs: q0, q8, q4
#   bash benchmarks/jetson/run_jetson.sh pruned       # pruned LLMs (FP16)
#   bash benchmarks/jetson/run_jetson.sh kd           # distilled Llama-3.2-1B-Instruct
#   bash benchmarks/jetson/run_jetson.sh speech       # SpeechT5 and SeamlessM4T v2: q0, q8, q4, p10-p30
#   bash benchmarks/jetson/run_jetson.sh q3           # 3-bit GPTQ LLMs (separate environment, see below)
#   DRY=1 bash benchmarks/jetson/run_jetson.sh all    # only print the commands
#
# Environment variables:
#   LLM_VENV, SPEECH_VENV   Python environments of the LLM and speech benchmarks (default: <repo>/.venv)
#   GPTQ_VENV               environment of the 3-bit runs (Transformers 4.57.1, Optimum 2.0.0, GPTQModel 4.2.5)
#   PRUNED                  folder ending with "/" that holds the pruned and distilled checkpoints (output of
#                           compression/pruning and compression/distillation)
#   GPTQ_DIR                folder with <org>/<model>-gptqmodel-3bit (default: checkpoints/gptq)
#   OUT                     working folder for the results (default: current folder; results go to results/llm
#                           and results/speech)
#   EXTRA_ARGS              further options for every benchmark call, e.g. EXTRA_ARGS="--samples 5"
#   CHECK_POWER_MODE        1 (default): stop unless the power mode is MAXN_SUPER (Orin Nano) or MAXN (Orin NX)
#
# Device settings:
#   Orin Nano: power mode MAXN_SUPER
#   Orin NX:   power mode MAXN, 20 s pause after every model
#   3-bit:     TORCHINDUCTOR_COMPILE_THREADS=1 (no compile worker processes, which would count as used memory);
#              on the Orin Nano PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False (PyTorch default; GPTQModel would
#              switch it on and loading gemma-2-2b-it/Llama-3.2-3B-Instruct then fails)
#   Not included: Phi-3-mini-4k-instruct on the Orin Nano (its FP16 model does not fit), pruned Phi-3-mini, VLMs
#   (see vlm_benchmark.py), Qwen2-Audio-7B-Instruct.
#   Llama-3.2-3B-Instruct (q0) and its pruned variants run out of memory on the Orin Nano.
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="${1:-all}"
DRY="${DRY:-0}"
LLM_VENV="${LLM_VENV:-$REPO/.venv}"
SPEECH_VENV="${SPEECH_VENV:-$LLM_VENV}"
GPTQ_VENV="${GPTQ_VENV:-}"
PRUNED="${PRUNED:-}"
GPTQ_DIR="${GPTQ_DIR:-checkpoints/gptq}"
OUT="${OUT:-.}"
read -ra EXTRA <<< "${EXTRA_ARGS:-}"

device="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
mode="$(nvpmodel -q 2>/dev/null | head -n 1)"
case "$device" in
    *"Orin NX"*)
        TAG="NxOrin"; WANT="NV Power Mode: MAXN"
        LLM_FLAGS=(--sleep-between-models 20)
        BASE_LLMS="meta-llama/Llama-3.2-1B-Instruct Qwen/Qwen2.5-1.5B-Instruct google/gemma-2-2b-it meta-llama/Llama-3.2-3B-Instruct microsoft/Phi-3-mini-4k-instruct" ;;
    *"Orin Nano"*)
        TAG="NanoOrin"; WANT="NV Power Mode: MAXN_SUPER"
        LLM_FLAGS=()
        BASE_LLMS="meta-llama/Llama-3.2-1B-Instruct Qwen/Qwen2.5-1.5B-Instruct google/gemma-2-2b-it meta-llama/Llama-3.2-3B-Instruct" ;;
    *) echo "STOP: unknown device '$device' (expected a Jetson Orin Nano or Orin NX)"; exit 1 ;;
esac
if [[ "${CHECK_POWER_MODE:-1}" == "1" && "$mode" != "$WANT" ]]; then
    echo "STOP: power mode is '$mode', expected '$WANT' (set it with sudo nvpmodel or use CHECK_POWER_MODE=0)"; exit 1
fi
PRUNED_LLMS="meta-llama/Llama-3.2-1B-Instruct Qwen/Qwen2.5-1.5B-Instruct google/gemma-2-2b-it meta-llama/Llama-3.2-3B-Instruct"

run() {  # run <python> <args...>
    local py="$1"; shift
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $py $*"
    [[ "$DRY" == "1" ]] || ( cd "$OUT" && "$py" "$@" )
}
llm() { run "$LLM_VENV/bin/python" "$REPO/benchmarks/jetson/llm_benchmark.py" 1 "$TAG" "${LLM_FLAGS[@]}" "$@" "${EXTRA[@]}"; }
speech() { run "$SPEECH_VENV/bin/python" "$REPO/benchmarks/jetson/speech_benchmark.py" 1 "$TAG" "$@" "${EXTRA[@]}"; }
need_pruned() { [[ -n "$PRUNED" ]] || { echo "STOP: set PRUNED to the folder of the pruned and distilled checkpoints (ending with /)"; exit 1; }; }

if [[ "$STAGE" == "all" || "$STAGE" == "llm" ]]; then
    for id in $BASE_LLMS; do
        for v in q0 q8 q4; do llm --variant "$v" --models "$id"; done
    done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "pruned" ]]; then
    need_pruned
    for id in $PRUNED_LLMS; do
        for p in 10 20 30; do llm --variant pruning --models "${PRUNED}${id/\//__}_p$p"; done
    done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "kd" ]]; then
    need_pruned
    llm --variant kd --models "${PRUNED}Llama-3.2-1B-Instruct-kd"
fi

if [[ "$STAGE" == "all" || "$STAGE" == "speech" ]]; then
    for m in speecht5 seamless; do
        for v in q0 q8 q4; do speech --model "$m" --variant "$v"; done
    done
    need_pruned
    for p in 10 20 30; do speech --model speecht5 --variant "p$p" --model-path "${PRUNED}speecht5_asr_depth_p$p"; done
    for p in 10 20 30; do speech --model seamless --variant "p$p" --model-path "${PRUNED}facebook__seamless-m4t-v2-large_depth_p$p"; done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "q3" ]]; then
    [[ -n "$GPTQ_VENV" && -x "$GPTQ_VENV/bin/python" ]] || { echo "STOP: set GPTQ_VENV (environment with GPTQModel and Optimum)"; exit 1; }
    export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
    [[ "$TAG" == "NanoOrin" ]] && export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
    for id in $BASE_LLMS; do
        run "$GPTQ_VENV/bin/python" "$REPO/benchmarks/jetson/llm_benchmark.py" 1 "$TAG" --variant q3 \
            --models "$GPTQ_DIR/$id-gptqmodel-3bit" "${EXTRA[@]}"
        [[ "$DRY" == "1" ]] || sleep 20
    done
fi
