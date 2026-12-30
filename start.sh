#!/usr/bin/env bash
set -Eeuo pipefail
# Isolate the optional CourtListener token to the authenticated router process.
# Do not pass it to WebUI, storage services, the graph, or model downloads.
export ENABLE_LEGAL_RESEARCH="${ENABLE_LEGAL_RESEARCH:-false}"
unset legal_lookup_token
legal_lookup_token=""
if [[ "$ENABLE_LEGAL_RESEARCH" == true ]]; then
  legal_lookup_token="${COURTLISTENER_API_TOKEN:-}"
fi
unset COURTLISTENER_API_TOKEN
export MODEL_PROFILE="${MODEL_PROFILE:-deepseek}"
# Always authenticate; prevent unintended external tracing and private-body logging.
export WEBUI_AUTH=true ENABLE_OLLAMA_API=false ENABLE_PERSISTENT_CONFIG=false
export AUDIT_LOG_LEVEL=NONE GLOBAL_LOG_LEVEL=WARNING
for scope in AUDIO COMFYUI CONFIG DB IMAGES MAIN MODELS OLLAMA OPENAI RAG WEBHOOK SOCKET OAUTH; do
  export "${scope}_LOG_LEVEL=WARNING"
done
export ENABLE_OTEL=false ENABLE_OTEL_TRACES=false ENABLE_OTEL_METRICS=false ENABLE_OTEL_LOGS=false
export DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 ANONYMIZED_TELEMETRY=false
export QDRANT__TELEMETRY_DISABLED=true
export ENABLE_COMMUNITY_SHARING=false USER_PERMISSIONS_CHAT_SHARE=false ENABLE_USER_WEBHOOKS=false
export ENABLE_DIRECT_CONNECTIONS=false ENABLE_WEB_SEARCH=false ENABLE_SIGNUP=false
export ENABLE_PLUGINS=false ENABLE_TOOLS=false ENABLE_FUNCTIONS=false ENABLE_TOOL_SERVERS=false
export ENABLE_AUTOMATIONS=false ENABLE_CODE_EXECUTION=false ENABLE_CODE_INTERPRETER=false
export USER_PERMISSIONS_CHAT_WEB_UPLOAD=false ENABLE_MEMORY_SYSTEM_CONTEXT=false
export USER_AGENT="${USER_AGENT:-Private-Research-Stack/1.0}"
CORS_ALLOW_ORIGIN="$(/opt/webui/bin/python /opt/router/privacy_config.py)"
export CORS_ALLOW_ORIGIN
# Internal loopback traffic must not traverse an external HTTP proxy.
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export MODEL_CONTEXT="${MODEL_CONTEXT:-32768}"
case "$MODEL_PROFILE" in deepseek|nemotron) ;; *) echo "Invalid MODEL_PROFILE" >&2; exit 2;; esac
# Refuse a first v0.14.3 launch against known existing storage until the
# operator has preserved a separate, pre-migration backup. No auto-rollback.
version_marker="$DATA_DIR/.private-stack-webui-version"
if [[ "$(cat "$version_marker" 2>/dev/null || true)" != 0.14.3 ]]; then
  if [[ -e "$DATA_DIR/webui.db" || -e "$DATA_DIR/.secrets/WEBUI_SECRET_KEY" ||
        -e "${PG_BACKUP_DIR:-/workspace/postgres-backups}/latest.dump" ||
        -e "${PG_LOCAL_ROOT:-/var/lib/pg-stack}/data/PG_VERSION" ||
        -e "${QDRANT_BACKUP_DIR:-/workspace/qdrant-backups}/latest.snapshot" ||
        -d "${QDRANT_LOCAL_ROOT:-/var/lib/qdrant}/storage" ]]; then
    if [[ "${WEBUI_UPGRADE_BACKUP_CONFIRMED:-false}" != true ]]; then
      echo "Open WebUI 0.14.3 upgrade requires separate verified pre-upgrade backups. See README; set WEBUI_UPGRADE_BACKUP_CONFIRMED=true only after backing up." >&2
      exit 2
    fi
  fi
fi
mkdir -p "$DATA_DIR" "$HF_HOME"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$HF_HOME/hub}"
mkdir -p "$SENTENCE_TRANSFORMERS_HOME"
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
export APP_DB="${APP_DB:-postgresql}"
unset DATABASE_TYPE DATABASE_USER DATABASE_PASSWORD DATABASE_HOST DATABASE_PORT DATABASE_NAME
case "$APP_DB" in
  postgresql)
    load_secret POSTGRES_PASSWORD
    export DATABASE_URL="$(/opt/webui/bin/python -c 'import os, urllib.parse; print("postgresql://openwebui:" + urllib.parse.quote(os.environ["POSTGRES_PASSWORD"], safe="") + "@127.0.0.1:5432/openwebui")')"
    export PG_READY_FILE=/run/postgres-stack.ready
    ;;
  sqlite) unset DATABASE_URL; echo "Using SQLite rollback mode" ;;
  *) echo "Unsupported APP_DB; use postgresql or sqlite" >&2; exit 2 ;;
esac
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
export AIOHTTP_CLIENT_TIMEOUT="${AIOHTTP_CLIENT_TIMEOUT:-7200}"
export ENABLE_LANGGRAPH="${ENABLE_LANGGRAPH:-true}"
if [[ "$APP_DB" != postgresql ]]; then
  export ENABLE_LANGGRAPH=false
fi
# Prevent title/tag/query generation from invoking three-stage research runs.
export TASK_MODEL_EXTERNAL="${TASK_MODEL_EXTERNAL:-nemotron}"
case "$TASK_MODEL_EXTERNAL" in nemotron|deepseek) ;; *) echo "Invalid TASK_MODEL_EXTERNAL: select a base alias" >&2; exit 2;; esac
# v0.14 renames the background task model. Set both aliases explicitly.
export SYSTEM_MODEL_EXTERNAL="$TASK_MODEL_EXTERNAL"
export DEFAULT_MODEL_PARAMS='{"function_calling":"legacy"}'
# Avoid unnecessary single-GPU model switching; keep RAG query generation available.
export ENABLE_TITLE_GENERATION="${ENABLE_TITLE_GENERATION:-false}"
export ENABLE_TAGS_GENERATION="${ENABLE_TAGS_GENERATION:-false}"
export ENABLE_FOLLOW_UP_GENERATION="${ENABLE_FOLLOW_UP_GENERATION:-false}"
umask 077
pids=()
db_pids=()
agent_pid=
cleanup() {
  # Stop the graph (and close its checkpoint connection) before router and DB.
  if [[ -n "$agent_pid" ]]; then
    kill "$agent_pid" 2>/dev/null || true
    wait "$agent_pid" 2>/dev/null || true
  fi
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  for p in "${pids[@]}"; do wait "$p" 2>/dev/null || true; done
  # Stop WebUI before final database backups; run both shutdowns in parallel.
  for p in "${db_pids[@]}"; do kill "$p" 2>/dev/null || true; done
  for p in "${db_pids[@]}"; do wait "$p" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 143' TERM INT
if [[ "$APP_DB" == postgresql ]]; then
  rm -f "$PG_READY_FILE"
  /opt/webui/bin/python /opt/router/postgres_service.py & pg_pid=$!
  db_pids+=("$pg_pid")
  for ((i=0; i<${PG_START_TIMEOUT:-300}; i++)); do
    [[ -f "$PG_READY_FILE" ]] && break
    kill -0 "$pg_pid" 2>/dev/null || exit 1
    sleep 1
  done
  [[ -f "$PG_READY_FILE" ]] || { echo "PostgreSQL not ready" >&2; exit 1; }
fi
if [[ "$VECTOR_DB" == qdrant ]]; then
  rm -f "$QDRANT_READY_FILE"
  /opt/webui/bin/python /opt/router/qdrant_service.py & qdrant_pid=$!
  db_pids+=("$qdrant_pid")
  for ((i=0; i<${QDRANT_START_TIMEOUT:-900}; i++)); do
    [[ -f "$QDRANT_READY_FILE" ]] && break
    kill -0 "$qdrant_pid" 2>/dev/null || exit 1
    sleep 1
  done
  [[ -f "$QDRANT_READY_FILE" ]] || { echo "Qdrant not ready" >&2; exit 1; }
fi
COURTLISTENER_API_TOKEN="$legal_lookup_token" /opt/webui/bin/python -m uvicorn model_router:app --app-dir /opt/router --host 127.0.0.1 --port 8000 --no-access-log & pids+=("$!")
unset legal_lookup_token
for ((i=0; i<60; i++)); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  kill -0 "${pids[0]}" 2>/dev/null || exit 1
  sleep 1
done
curl -fsS http://127.0.0.1:8000/health >/dev/null
if [[ "$ENABLE_LANGGRAPH" == true ]]; then
  umask 077
  load_secret LANGGRAPH_CHECKPOINT_KEY
  umask 077
  env -u LANGSMITH_API_KEY -u LANGCHAIN_API_KEY -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN CUDA_VISIBLE_DEVICES="" LANGSMITH_TRACING=false LANGSMITH_TRACING_V2=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false LANGGRAPH_TELEMETRY_DISABLED=true \
    /opt/agent/bin/uvicorn agent_service:app --app-dir /opt/agent-app --host 127.0.0.1 --port 8002 --no-access-log & agent_pid=$!
  unset LANGGRAPH_CHECKPOINT_KEY
  for ((i=0; i<60; i++)); do
    if curl -fsS --max-time 2 http://127.0.0.1:8002/health >/dev/null 2>&1; then break; fi
    kill -0 "$agent_pid" 2>/dev/null || break
    sleep 1
  done
  if ! curl -fsS --max-time 2 http://127.0.0.1:8002/health >/dev/null 2>&1; then
    echo "LangGraph unavailable; direct chat models remain available. Check service logs." >&2
    kill "$agent_pid" 2>/dev/null || true
    wait "$agent_pid" 2>/dev/null || true
    agent_pid=
  fi
fi
# Cache the selected native BGE models before service start. No downloads of
# private documents occur here; the weights come from the upstream public repos.
# Scope GPU isolation to the retrieval/WebUI processes, not the inference router.
CUDA_VISIBLE_DEVICES="" USE_CUDA_DOCKER=false check-retrieval --prepare
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN CUDA_VISIBLE_DEVICES="" USE_CUDA_DOCKER=false /opt/webui/bin/open-webui serve --host 0.0.0.0 --port 8080 & pids+=("$!")
# Record only a successfully started application with a working database.
webui_ready=false
for ((i=0; i<${WEBUI_READY_TIMEOUT:-1200}; i++)); do
  if curl -fsS --max-time 2 http://127.0.0.1:8080/ready >/dev/null 2>&1; then
    printf '%s
' 0.14.3 > "$version_marker.tmp"
    mv -f "$version_marker.tmp" "$version_marker"
    webui_ready=true
    break
  fi
  for p in "${pids[@]}" "${db_pids[@]}"; do kill -0 "$p" 2>/dev/null || exit 1; done
  sleep 1
done
[[ "$webui_ready" == true ]] || { echo "WebUI readiness timed out" >&2; exit 1; }
wait -n "${pids[@]}" "${db_pids[@]}"
exit 1
