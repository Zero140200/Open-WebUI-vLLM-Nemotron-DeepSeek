FROM qdrant/qdrant:v1.14.1 AS qdrant
FROM vllm/vllm-openai:v0.27.1
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl tini ca-certificates openssl python3-venv build-essential python3-dev libgomp1 libgl1 libglib2.0-0 ffmpeg git libunwind8 util-linux gpg && rm -rf /var/lib/apt/lists/*
# Pin PostgreSQL major 16 from the upstream signed APT repository.
RUN set -eux; \
    . /etc/os-release; \
    install -d /usr/share/postgresql-common/pgdg; \
    curl -fsSL --retry 3 https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc; \
    gpg --batch --show-keys --with-colons /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc | grep -q B97B0AFCAA1A47F044F244A07FCC7D46ACCC4CF8; \
    echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg main" > /etc/apt/sources.list.d/pgdg.list; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends postgresql-16 postgresql-client-16; \
    rm -rf /var/lib/apt/lists/*
# Keep inference and the CPU-only WebUI retrieval environment isolated.
RUN python3 -m venv /opt/webui && /opt/webui/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 && /opt/webui/bin/pip install --no-cache-dir 'open-webui[postgres]==0.14.3' qdrant-client==1.14.3 && /opt/webui/bin/pip check
# The packaged wheel puts the built UI in open_webui/frontend. Direct imports
# (including database migrations) otherwise use a source-checkout build path.
# Resolve it without importing WebUI, validate real assets, and keep one stable
# path for CLI startup and direct imports; never generate placeholder assets.
RUN set -eu; \
    frontend="$(/opt/webui/bin/python -c 'from importlib.metadata import distribution; print(distribution("open-webui").locate_file("open_webui/frontend").resolve())')"; \
    test -s "$frontend/index.html"; \
    test -s "$frontend/static/favicon.png"; \
    ln -s "$frontend" /opt/webui/frontend-assets
ENV FRONTEND_BUILD_DIR=/opt/webui/frontend-assets
# Requests 2.32.5 rejects chardet >=6 (even with a compatible charset-normalizer).
# Repair the isolated inference interpreter too; fail the build on recurring warning.
RUN set -eu; p="$(head -n1 "$(command -v vllm)" | cut -c3-)"; \
    if "$p" -m pip --version >/dev/null 2>&1; then "$p" -m pip install --no-cache-dir chardet==5.2.0; else uv pip install --python "$p" chardet==5.2.0; fi; \
    "$p" -c 'import warnings; warnings.filterwarnings("error", message=r"urllib3 .*doesn.t match a supported version"); import requests'; \
    /opt/webui/bin/python -c 'import warnings; warnings.filterwarnings("error", message=r"urllib3 .*doesn.t match a supported version"); import requests'
COPY private_webui_patch.py /opt/router/private_webui_patch.py
RUN /opt/webui/bin/python /opt/router/private_webui_patch.py
COPY privacy_config.py /opt/router/privacy_config.py
COPY --from=qdrant /qdrant/qdrant /opt/qdrant/qdrant
COPY --from=qdrant /qdrant/config /opt/qdrant/config
# The official CPU image may use a newer glibc than the vLLM base. If needed,
# use Qdrant's official static musl binary of the same pinned version.
RUN if ! /opt/qdrant/qdrant --version; then curl -fsSL --retry 3 https://github.com/qdrant/qdrant/releases/download/v1.14.1/qdrant-x86_64-unknown-linux-musl.tar.gz -o /tmp/qdrant.tgz && tar -xzf /tmp/qdrant.tgz -C /opt/qdrant && rm /tmp/qdrant.tgz; fi && /opt/qdrant/qdrant --version
COPY qdrant_service.py /opt/router/qdrant_service.py
COPY postgres_service.py /opt/router/postgres_service.py
COPY start.sh /usr/local/bin/start-stack
COPY upgrade_guard.py /opt/router/upgrade_guard.py
COPY model_router.py /opt/router/model_router.py
COPY legal_research.py legal_motion.py official_legal.py legal_pdf_worker.py /opt/router/
# Isolate agent dependencies from Open WebUI and vLLM's Python environments.
COPY agent-requirements.txt /opt/agent-requirements.txt
RUN python3 -m venv /opt/agent && /opt/agent/bin/pip install --no-cache-dir -r /opt/agent-requirements.txt && /opt/agent/bin/pip check
COPY agent_service.py legal_research.py legal_motion.py official_legal.py /opt/agent-app/
COPY retrieval_models.py /opt/router/retrieval_models.py
RUN printf '#!/bin/sh\nexec /opt/webui/bin/python /opt/router/retrieval_models.py "$@"\n' > /usr/local/bin/check-retrieval && chmod 755 /usr/local/bin/check-retrieval
COPY prompts /opt/evidence/prompts
COPY evaluations /opt/evidence/evaluations
RUN chmod 755 /opt/evidence/evaluations/run.py && ln -s /opt/evidence/evaluations/run.py /usr/local/bin/evaluate-evidence
RUN chmod 755 /usr/local/bin/start-stack && /opt/webui/bin/python -c "import fastapi, httpx, uvicorn, qdrant_client, psycopg2, psycopg, pypdf" && /opt/qdrant/qdrant --version && pg_dump --version
ENV DATA_DIR=/workspace/webui HF_HOME=/workspace/huggingface ENABLE_OLLAMA_API=false WEBUI_AUTH=true OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ENABLE_PERSISTENT_CONFIG=false VECTOR_DB=qdrant QDRANT_URI=https://127.0.0.1:6333 QDRANT_TLS_DIR=/run/qdrant-stack-tls QDRANT_PREFER_GRPC=false QDRANT_ON_DISK=true ENABLE_QDRANT_MULTITENANCY_MODE=true QDRANT_TIMEOUT=60 APP_DB=postgresql MODEL_CONTEXT=32768 TASK_MODEL_EXTERNAL=nemotron
# Pinned Open WebUI 0.14.3 accepts these RAG_* config aliases. Keep the WebUI CPU-only.
ENV RAG_EMBEDDING_ENGINE="" RAG_EMBEDDING_MODEL=BAAI/bge-m3 RAG_EMBEDDING_MODEL_AUTO_UPDATE=false RAG_EMBEDDING_MODEL_TRUST_REMOTE_CODE=false RAG_RERANKING_ENGINE="" RAG_RERANKING_MODEL=BAAI/bge-reranker-v2-m3 RAG_RERANKING_MODEL_AUTO_UPDATE=false RAG_RERANKING_MODEL_TRUST_REMOTE_CODE=false ENABLE_RAG_HYBRID_SEARCH=true RAG_TOP_K=10 RAG_TOP_K_RERANKER=5 RAG_EMBEDDING_BATCH_SIZE=4 USE_CUDA_DOCKER=false HF_HUB_DOWNLOAD_TIMEOUT=180
ENV ENABLE_LEGAL_RESEARCH=false ENABLE_LEGAL_MOTION=false ENABLE_OFFICIAL_LEGAL_SOURCES=false
ENV ENABLE_LANGGRAPH=true AGENT_REVIEW_TOKENS=8192 AGENT_FINAL_TOKENS=8192 AGENT_INITIAL_TOKENS=4096 AGENT_MAX_ATTEMPTS=2 AGENT_NEMOTRON_THINKING_TOKENS=2048 AGENT_STAGE_TIMEOUT=3900 AGENT_WORKFLOW_TIMEOUT=6600 AGENT_MAX_INPUT_BYTES=160000
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=1200s CMD (test "$APP_DB" != postgresql || (test -f /run/postgres-stack.ready && pg_isready -q -h 127.0.0.1 -p 5432 -U openwebui -d openwebui)) && (test "$VECTOR_DB" != qdrant || (test -f /run/qdrant-stack.ready && curl -fsS --noproxy 127.0.0.1 --cacert "$QDRANT_TLS_DIR/ca.pem" https://127.0.0.1:6333/readyz)) && curl -fsS http://127.0.0.1:8000/health && curl -fsS http://127.0.0.1:8080/ready || exit 1
ENTRYPOINT ["/usr/bin/tini","-s","--","/usr/local/bin/start-stack"]
