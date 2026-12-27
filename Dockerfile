FROM qdrant/qdrant:v1.14.1 AS qdrant
FROM vllm/vllm-openai:v0.27.1
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl tini ca-certificates python3-venv build-essential python3-dev libgomp1 libgl1 libglib2.0-0 ffmpeg git libunwind8 util-linux gpg && rm -rf /var/lib/apt/lists/*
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
RUN python3 -m venv /opt/webui && /opt/webui/bin/pip install --no-cache-dir open-webui==0.6.32 qdrant-client==1.14.3 psycopg2-binary==2.9.10 && /opt/webui/bin/pip check
COPY --from=qdrant /qdrant/qdrant /opt/qdrant/qdrant
COPY --from=qdrant /qdrant/config /opt/qdrant/config
# The official CPU image may use a newer glibc than the vLLM base. If needed,
# use Qdrant's official static musl binary of the same pinned version.
RUN if ! /opt/qdrant/qdrant --version; then curl -fsSL --retry 3 https://github.com/qdrant/qdrant/releases/download/v1.14.1/qdrant-x86_64-unknown-linux-musl.tar.gz -o /tmp/qdrant.tgz && tar -xzf /tmp/qdrant.tgz -C /opt/qdrant && rm /tmp/qdrant.tgz; fi && /opt/qdrant/qdrant --version
COPY qdrant_service.py /opt/router/qdrant_service.py
COPY postgres_service.py /opt/router/postgres_service.py
COPY start.sh /usr/local/bin/start-stack
COPY model_router.py /opt/router/model_router.py
COPY prompts /opt/evidence/prompts
COPY evaluations /opt/evidence/evaluations
RUN chmod 755 /opt/evidence/evaluations/run.py && ln -s /opt/evidence/evaluations/run.py /usr/local/bin/evaluate-evidence
RUN chmod 755 /usr/local/bin/start-stack && /opt/webui/bin/python -c "import fastapi, httpx, uvicorn, qdrant_client, psycopg2" && /opt/qdrant/qdrant --version && pg_dump --version
ENV DATA_DIR=/workspace/webui HF_HOME=/workspace/huggingface ENABLE_OLLAMA_API=false WEBUI_AUTH=true OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ENABLE_PERSISTENT_CONFIG=false VECTOR_DB=qdrant QDRANT_URI=http://127.0.0.1:6333 QDRANT_ON_DISK=true ENABLE_QDRANT_MULTITENANCY_MODE=true QDRANT_TIMEOUT=60 APP_DB=postgresql
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=1200s CMD (test "$APP_DB" != postgresql || (test -f /run/postgres-stack.ready && pg_isready -q -h 127.0.0.1 -p 5432 -U openwebui -d openwebui)) && (test "$VECTOR_DB" != qdrant || (test -f /run/qdrant-stack.ready && curl -fsS http://127.0.0.1:6333/readyz)) && curl -fsS http://127.0.0.1:8000/health && curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/bin/tini","-s","--","/usr/local/bin/start-stack"]
