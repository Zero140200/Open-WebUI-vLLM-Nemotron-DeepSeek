#!/usr/bin/env bash
set -Eeuo pipefail
export MODEL_PROFILE="${MODEL_PROFILE:-deepseek}"
case "$MODEL_PROFILE" in deepseek|nemotron) ;; *) echo "Invalid MODEL_PROFILE" >&2; exit 2;; esac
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
export VECTOR_DB="${VECTOR_DB:-qdrant}"
case "$VECTOR_DB" in
  qdrant)
    load_secret QDRANT_API_KEY
    export QDRANT_URI=http://127.0.0.1:6333
    export QDRANT_READY_FILE=/run/qdrant-stack.ready
    ;;
  chroma) echo "Using ChromaDB rollback mode" ;;
  *) echo "Unsupported VECTOR_DB; use qdrant or chroma" >&2; exit 2 ;;
esac
# Force one internal router connection for both models.
export OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_BASE_URLS="$OPENAI_API_BASE_URL"
export OPENAI_API_KEYS="$OPENAI_API_KEY"
export AIOHTTP_CLIENT_TIMEOUT="${AIOHTTP_CLIENT_TIMEOUT:-3600}"
umask 022
pids=()
qdrant_pid=''
cleanup() {
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  for p in "${pids[@]}"; do wait "$p" 2>/dev/null || true; done
  # Stop WebUI before the final vector snapshot.
  if [[ -n "$qdrant_pid" ]]; then
    kill "$qdrant_pid" 2>/dev/null || true
    wait "$qdrant_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT
if [[ "$VECTOR_DB" == qdrant ]]; then
  rm -f "$QDRANT_READY_FILE"
  /opt/webui/bin/python /opt/router/qdrant_service.py & qdrant_pid=$!
  for ((i=0; i<${QDRANT_START_TIMEOUT:-900}; i++)); do
    [[ -f "$QDRANT_READY_FILE" ]] && break
    kill -0 "$qdrant_pid" 2>/dev/null || exit 1
    sleep 1
  done
  [[ -f "$QDRANT_READY_FILE" ]] || { echo "Qdrant not ready" >&2; exit 1; }
fi
/opt/webui/bin/python -m uvicorn model_router:app --app-dir /opt/router --host 127.0.0.1 --port 8000 & pids+=("$!")
for ((i=0; i<60; i++)); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  kill -0 "${pids[0]}" 2>/dev/null || exit 1
  sleep 1
done
curl -fsS http://127.0.0.1:8000/health >/dev/null
/opt/webui/bin/open-webui serve --host 0.0.0.0 --port 8080 & pids+=("$!")
if [[ -n "$qdrant_pid" ]]; then
  wait -n "${pids[@]}" "$qdrant_pid"
else
  wait -n "${pids[@]}"
fi
exit 1
