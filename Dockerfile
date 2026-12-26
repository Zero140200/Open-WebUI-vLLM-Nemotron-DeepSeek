FROM vllm/vllm-openai:v0.10.2
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl tini python3-venv && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/webui && /opt/webui/bin/pip install --no-cache-dir open-webui==0.6.32
COPY start.sh /usr/local/bin/start-stack
RUN chmod 755 /usr/local/bin/start-stack
ENV DATA_DIR=/workspace/webui HF_HOME=/workspace/huggingface ENABLE_OLLAMA_API=false WEBUI_AUTH=true OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ENABLE_PERSISTENT_CONFIG=false
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/bin/tini","-g","--","/usr/local/bin/start-stack"]
