FROM vllm/vllm-openai:v0.27.1
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl tini ca-certificates python3-venv build-essential python3-dev libgomp1 libgl1 libglib2.0-0 ffmpeg git && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/webui && /opt/webui/bin/pip install --no-cache-dir open-webui==0.6.32 && /opt/webui/bin/pip check
COPY start.sh /usr/local/bin/start-stack
COPY model_router.py /opt/router/model_router.py
RUN chmod 755 /usr/local/bin/start-stack && /opt/webui/bin/python -c "import fastapi, httpx, uvicorn"
ENV DATA_DIR=/workspace/webui HF_HOME=/workspace/huggingface ENABLE_OLLAMA_API=false WEBUI_AUTH=true OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ENABLE_PERSISTENT_CONFIG=false
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fsS http://127.0.0.1:8000/health && curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/bin/tini","-s","-g","--","/usr/local/bin/start-stack"]
