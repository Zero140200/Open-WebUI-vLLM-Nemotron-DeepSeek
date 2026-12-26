FROM qdrant/qdrant:v1.14.1 AS qdrant
FROM vllm/vllm-openai:v0.27.1
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl tini ca-certificates python3-venv build-essential python3-dev libgomp1 libgl1 libglib2.0-0 ffmpeg git libunwind8 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/webui && /opt/webui/bin/pip install --no-cache-dir open-webui==0.6.32 && /opt/webui/bin/pip check
COPY --from=qdrant /qdrant/qdrant /opt/qdrant/qdrant
COPY --from=qdrant /qdrant/config /opt/qdrant/config
COPY qdrant_service.py /opt/router/qdrant_service.py
COPY start.sh /usr/local/bin/start-stack
COPY model_router.py /opt/router/model_router.py
RUN chmod 755 /usr/local/bin/start-stack && /opt/webui/bin/python -c "import fastapi, httpx, uvicorn, qdrant_client" && /opt/qdrant/qdrant --version
ENV DATA_DIR=/workspace/webui HF_HOME=/workspace/huggingface ENABLE_OLLAMA_API=false WEBUI_AUTH=true OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ENABLE_PERSISTENT_CONFIG=false VECTOR_DB=qdrant QDRANT_URI=http://127.0.0.1:6333 QDRANT_ON_DISK=true ENABLE_QDRANT_MULTITENANCY_MODE=true QDRANT_TIMEOUT=60
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s CMD (test "$VECTOR_DB" != qdrant || (test -f /run/qdrant-stack.ready && curl -fsS http://127.0.0.1:6333/readyz)) && curl -fsS http://127.0.0.1:8000/health && curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/bin/tini","-s","--","/usr/local/bin/start-stack"]
