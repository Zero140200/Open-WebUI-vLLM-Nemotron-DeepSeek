#!/usr/bin/env bash
set -Eeuo pipefail
case "${MODEL_PROFILE:-deepseek}" in
 deepseek) MODEL_ID="${MODEL_ID:-casperhansen/deepseek-r1-distill-qwen-32b-awq}";;
 nemotron) MODEL_ID="${MODEL_ID:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4}";;
 *) echo "Invalid MODEL_PROFILE" >&2; exit 2;;
esac
mkdir -p "$DATA_DIR" "$HF_HOME"
# Persist generated secrets across pod restarts; never print them.
umask 077
mkdir -p "$DATA_DIR/.secrets"
chmod 700 "$DATA_DIR/.secrets"
load_secret() {
  local name="$1" file="$DATA_DIR/.secrets/$1" value
  value="${!name:-}"
  if [[ -z "$value" || "$value" == REPLACE_WITH_PRIVATE_* ]]; then
    if [[ ! -s "$file" ]]; then
      /opt/webui/bin/python -c 'import secrets; print(secrets.token_hex(32))' > "$file"
    fi
    value="$(cat "$file")"
  fi
  printf -v "$name" '%s' "$value"
  export "$name"
}
load_secret WEBUI_SECRET_KEY
load_secret OPENAI_API_KEY
umask 022
pids=()
trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait || true' EXIT
trap 'exit 143' TERM INT
/opt/webui/bin/open-webui serve --host 0.0.0.0 --port 8080 & pids+=("$!")
args=(--host 127.0.0.1 --port 8000 --served-model-name "$MODEL_PROFILE" --api-key "$OPENAI_API_KEY" --max-model-len "${MODEL_CONTEXT:-8192}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}")
if [[ "$MODEL_PROFILE" == nemotron ]]; then args+=(--moe-backend marlin --reasoning-parser nemotron_v3); else args+=(--reasoning-parser deepseek_r1); fi
if [[ -n "${MODEL_REVISION:-}" ]]; then args+=(--revision "$MODEL_REVISION"); fi
vllm serve "$MODEL_ID" "${args[@]}" & pids+=("$!")
wait -n "${pids[@]}"
exit 1
