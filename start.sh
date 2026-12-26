#!/usr/bin/env bash
set -Eeuo pipefail
case "${MODEL_PROFILE:-deepseek}" in
 deepseek) MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-R1-Distill-Qwen-14B}";;
 nemotron) MODEL_ID="${MODEL_ID:-nvidia/Llama-3.1-Nemotron-Nano-8B-v1}";;
 *) echo "Invalid MODEL_PROFILE" >&2; exit 2;;
esac
: "${WEBUI_SECRET_KEY:?Set a persistent secret}"
: "${OPENAI_API_KEY:?Set a private inference key}"
mkdir -p "$DATA_DIR" "$HF_HOME"
pids=()
trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait || true' EXIT
trap 'exit 143' TERM INT
/opt/webui/bin/open-webui serve --host 0.0.0.0 --port 8080 & pids+=("$!")
args=(--host 127.0.0.1 --port 8000 --served-model-name "$MODEL_PROFILE" --api-key "$OPENAI_API_KEY" --max-model-len "${MODEL_CONTEXT:-8192}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}")
if [[ -n "${MODEL_REVISION:-}" ]]; then args+=(--revision "$MODEL_REVISION"); fi
vllm serve "$MODEL_ID" "${args[@]}" & pids+=("$!")
wait -n "${pids[@]}"
exit 1
