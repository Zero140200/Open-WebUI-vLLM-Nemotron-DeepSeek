# Open WebUI + vLLM: Nemotron and DeepSeek

Single-GPU, on-demand model switching. Open WebUI runs independently from the inference worker.

## RunPod configuration

- Container image: `ghcr.io/zero140200/open-webui-vllm-nemotron-deepseek:candidate` (wait for a successful build/publish; use the commit-SHA tag to pin a tested candidate).
- HTTP port: **8080** only. Internal router port 8000, vLLM worker port 8001, LangGraph port 8002 and Qdrant ports 6333/6334 and PostgreSQL port 5432 bind to loopback; do not expose them.
- Mount a persistent network volume at `/workspace`. Open WebUI data uses `/workspace/webui`; Hugging Face weights use `/workspace/huggingface`.
- Environment: see `.env.example`. Existing `MODEL_PROFILE=deepseek` or `nemotron` remains valid; it no longer restricts the selectable models.
- Use an authenticated WebUI and keep private keys out of GitHub and logs. The stack generates and persists a local WebUI secret and router key if not supplied; the key is not passed on a worker command line.

## Privacy and secure deployment

- Upstream Open WebUI 0.6.32 prints request payloads, metadata, events and tool arguments/results directly to stdout. The image applies an exact-version, fail-closed patch to those middleware statements rather than merely reducing log verbosity. WebUI/router/worker access logs and vLLM request logging are disabled. Audit logging and tracing are off. Operational warnings and errors remain; never assume arbitrary exception messages or historical logs are free of sensitive data.
- The CORS allowlist uses the exact current RunPod HTTPS proxy origin derived from `RUNPOD_POD_ID`, plus local origins on port 8080. If using a custom domain, set `CORS_ALLOW_ORIGIN` to its exact origin (semicolon-separated; no wildcard). An old lone `*` is replaced by the derived allowlist. If the RunPod pod ID is unavailable, supply the actual proxy origin explicitly. Do not expose service ports 8000–8002, 5432 or 6333–6334.
- Chat share creation, shared-chat retrieval and cloning routes are blocked server-side, including for administrators. Existing share records are not deleted; owners may still revoke links. Registration is closed except initial admin setup; direct connections, user webhooks, community sharing and web search are off at startup. Do not use external tools, functions, model APIs or web search with confidential inputs.
- Qdrant telemetry, vLLM usage stats, Hugging Face Hub telemetry, Chroma anonymized telemetry and LangSmith tracing are disabled. Optional `HF_TOKEN` is for private model downloads only; enter it in the RunPod secret/environment configuration, not GitHub, Docker build arguments or chat. It does not guarantee faster downloads. No content/network isolation or encryption-at-rest guarantee is implied; model download traffic, RunPod's TLS proxy, backups and provider access are distinct risks.
- Do not publicly share your proxy URL or chats. The stack does not remove previously captured RunPod logs; review their retention and delete/restrict existing copies where authorized. Back up data and secrets securely before changing image versions. The network volume still contains source documents, databases and backups; treat all as confidential.

## Model selection

Both **deepseek** and **nemotron** appear in the model list. The optional `langgraph-evidence` alias is described below. Select either model and send a message. The first request loads that model; repeat requests reuse the worker, and changing model serially shuts down its predecessor and starts a new worker. Model weights are cached on the mounted volume. Model discovery does not depend on an active inference worker. `PRELOAD_MODEL=true` optionally loads the default alias at startup. With the default `false`, the first message starts loading the chosen model.

| Alias | Default checkpoint |
|---|---|
| deepseek | casperhansen/deepseek-r1-distill-qwen-32b-awq |
| nemotron | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 |

Switching is not instantaneous; the first request after a switch may wait several minutes (longer for an uncached checkpoint). Requests are serialized, including streaming responses, to avoid unloading an active generation on a single GPU. A failing worker returns an inference error without stopping the WebUI, and another model can be selected. The router's private authenticated `/status` endpoint reports the active/loading model.

The default context target is 32,768 tokens for both models. This is a configuration target, not proof that every checkpoint/cache/GPU combination fits. If a model fails to initialize, temporarily set its per-model context to 8192 while investigating. Per-model context/checkpoint/revision overrides are available; legacy `MODEL_ID` and `MODEL_REVISION` apply only to the default alias. Validate memory and quality before raising context. Native FP4 activation acceleration is not assumed; the Nemotron profile retains Marlin for its MoE backend.

The router supplies `NEMOTRON_DEFAULT_TEMPERATURE=0.2` only when a request does not specify a temperature; explicit values in Open WebUI win. DeepSeek retains its checkpoint defaults unless `DEEPSEEK_DEFAULT_TEMPERATURE` is supplied. Compare both at the same explicit temperature using the synthetic evaluation runner; lower temperature does not establish accuracy. Title/tag/follow-up generation defaults off to reduce GPU worker switching; automatic RAG query generation still uses the selected background task alias (Nemotron by default).

Each model accepts a separately configurable `*_KV_CACHE_DTYPE` (default `auto`, preserving the working checkpoint's cache selection). For a controlled precision comparison, try `NEMOTRON_KV_CACHE_DTYPE=bfloat16` with a smaller per-model context first, then 32768 if supported. BF16 can increase VRAM use and may be incompatible with a model's required dtype; it is not enabled by default. Compare factual precision, token limits and GPU stability; revert to `auto` if loading fails. Weight quantization/Marlin are unchanged. Process switching now allows graceful server shutdown and waits for the old process group to terminate before starting the next; escalation is a last resort. Experimental checkpoint/expert-mapping warnings need GPU/model-specific investigation; do not suppress them.

## Qdrant vector database

Qdrant v1.14.1 ships in the custom image, matching the minor version of the Qdrant Python client pinned by Open WebUI 0.6.32. It starts before Open WebUI. Live Qdrant storage is local container disk at `/var/lib/qdrant`, not the NFS-mounted network volume. Qdrant authenticates with a generated private API key. Backups are full snapshots, copied atomically to `/workspace/qdrant-backups/latest.snapshot` every five minutes and on graceful shutdown. A fresh container restores the latest snapshot automatically. A forced shutdown can lose vector changes since the last successful snapshot; keep original files and reindex if necessary. Snapshot storage requires enough free space for the live index, temporary snapshot and archived copy. Use only one pod per backup directory. Review logs for backup failures; do not treat snapshots as a substitute for independent source-document backups.

Set `VECTOR_DB=qdrant` (the new default). PostgreSQL is the application database. The default embedding model is now BGE-M3; see the retrieval migration below. Existing Chroma data is not deleted or automatically migrated; existing knowledge bases need to be reindexed or reprocessed using the original files before relying on retrieval. To roll back temporarily, set `VECTOR_DB=chroma`. No public Qdrant port is required.

## Local evidence retrieval (BGE-M3 + reranker)

Open WebUI 0.6.32 uses its native SentenceTransformers engine with `BAAI/bge-m3` (1,024-dimensional dense vectors) and the local CrossEncoder `BAAI/bge-reranker-v2-m3`. Hybrid retrieval combines lexical BM25 and dense retrieval, with 10 candidates per configured retrieval stage and a final reranked top 5. BGE-M3 supports longer sequences, but this stack uses Open WebUI chunking and its dense SentenceTransformer output, not BGE-M3's native sparse or multi-vector output. Both retrieval models run on CPU, leaving the A40 for vLLM. The first start can download about 4.6 GB of weights plus configuration; startup will not proceed until the selected default BGE files are available. Cache files persist under `/workspace/huggingface/hub` (or `SENTENCE_TRANSFORMERS_HOME` when set). The startup helper checks a complete cached snapshot first, downloads only the required PyTorch/tokenizer files on a cache miss, and does not silently fall back to MiniLM. Upstream re-download checks are disabled by default to avoid repeated downloads and unintended embedding drift. Leave trust-remote-code disabled. Keep sufficient host RAM and network volume free; CPU processing may be slower during large imports.

**Migration for existing data:** MiniLM vectors (384 dimensions) cannot be queried using BGE-M3 (1,024 dimensions). Existing Qdrant collections and backups are **not** automatically deleted or rewritten by this stack. Preserve an independent copy of source uploads and the old Qdrant/PostgreSQL backups before changing the model. After the new image starts, verify the engine/model/reranker in Admin Panel > Settings > Documents. Reindex vectors using Open WebUI's document controls, or reprocess the original files into fresh knowledge collections if reindex is unavailable or fails; do not rely on an old collection until verified. Start with a small, new test collection; confirm relevant passages, source labels, and negative/no-answer cases before bulk reindexing. Do not change embedding models on a live index without reindexing. If needed, revert to the previously tested commit image and its corresponding independent backups, or restore the prior MiniLM configuration (`RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `RAG_RERANKING_MODEL=`, `ENABLE_RAG_HYBRID_SEARCH=false`) and reindex to match.

Because `ENABLE_PERSISTENT_CONFIG=false` is used by this deployment, set permanent retrieval changes through the RunPod environment or the image defaults. Remove conflicting older template variables. No additional API key or public port is needed for the local retrieval models. Run `check-retrieval --smoke` from the container terminal when idle (it loads additional CPU model instances and requires RAM); this tests real dense vectors and cross-encoder ordering on synthetic passages. In CI the real CPU model test is separate from Docker image build; the image also checks the installed retrieval dependencies. This does not validate the complete Open WebUI document ingestion, Qdrant query, OCR, source citation, or your case-specific retrieval accuracy, which require deployment testing.

## PostgreSQL application database

PostgreSQL 16 runs in the same image on private loopback port 5432 with a restricted `openwebui` role. The matching psycopg2 driver and Qdrant client are explicitly installed. The app's `DATABASE_URL` and password are generated by the startup script; no database port needs to be exposed. Set `APP_DB=postgresql` (default).

Live PostgreSQL files are kept on local block-backed container storage at `/var/lib/pg-stack`. The database is backed up in PostgreSQL custom archive format once per minute and on graceful shutdown to `/workspace/postgres-backups/latest.dump`, retaining `previous.dump` as an additional recovery point. A fresh local disk restores the latest backup before Open WebUI starts. Do not share writable backup directories between active pods. A forced stop, outage, or failed backup can lose data since the last good backup; the same-volume backups are not a substitute for an independent backup. For a strict no-data-loss requirement, use independently durable PostgreSQL storage or a dedicated database server instead of ephemeral container storage. Qdrant snapshots and PostgreSQL logical backups are taken independently; after an unexpected restore, some knowledge entries may need reindexing.

Existing SQLite data is preserved but not automatically migrated to PostgreSQL. A fresh PostgreSQL database requires creating the administrator account again unless the original SQLite records are migrated separately. For rollback, use `APP_DB=sqlite` (and `VECTOR_DB=chroma` if restoring the old original vector configuration). Never delete the original SQLite file or uploaded source documents.

## Verification

The build runs real CPU-only PostgreSQL connector/migration/backup/restore and Qdrant insert/snapshot/restore integration tests, dependency checks and a no-GPU mocked worker test for discovery, authentication, switching, streaming, failure recovery and shutdown. That test does not validate real inference or VRAM compatibility. Before using for important workloads, use the deployed GPU to send a short prompt to DeepSeek, switch to Nemotron and send a short prompt, then switch back to DeepSeek. Both aliases must remain visible throughout. Review the container logs for model-specific initialization errors and successful responses.


## LangGraph research workflow

The optional `langgraph-evidence` model alias appears alongside `deepseek` and `nemotron` when its separate local LangGraph service has successfully initialized PostgreSQL checkpoint tables. Open WebUI stays on port 8080. The agent uses loopback port 8002; do not expose it. Set `ENABLE_LANGGRAPH=true` (default) with `APP_DB=postgresql`. Disable the workflow with `ENABLE_LANGGRAPH=false`; if it cannot start, direct chat remains available and the workflow alias is omitted. LangGraph, its PostgreSQL checkpointer, and service dependencies are installed in an isolated Python environment, not the vLLM or WebUI environments.

Select **langgraph-evidence** in a new Open WebUI chat, attach a private Knowledge collection or supply excerpted text, and ask a focused review question. Open WebUI's existing BGE-M3/Qdrant hybrid RAG supplies retrieved context; the graph does not independently fetch extra records or search the internet. It performs exactly three sequential model calls: DeepSeek preliminary review, Nemotron independent review (original context only), then Nemotron reconciliation of both drafts against that context. Only the final reconciled answer is returned; hidden reasoning is not saved. The router's existing lock prevents simultaneous GPU workers. Other direct chats may interleave between stages, so avoid concurrent work during long reviews. The final result is a draft for human review, not validated legal conclusions.

The agent uses ordinary chat completions, not model-native tool/function calling. Native tool schemas, images, and tool-role messages are rejected explicitly; use existing document ingestion or select a direct model. No shell execution, external services, legal filing or unrestricted autonomous tool access is provided. The models' agreement is not factual or citation verification; check quoted passages, exhibit/page labels and law independently. This first implementation does not introduce an automatic external citation checker or direct access to every collection.

Each request receives a fresh random checkpoint thread ID. LangGraph keeps checkpoints in schema `langgraph_agent` within the existing PostgreSQL database, included in its logical backups. The serialized case-text state and draft outputs are encrypted with a dedicated persisted key (created in `/workspace/webui/.secrets/LANGGRAPH_CHECKPOINT_KEY` if not supplied); database metadata, the larger application database, source uploads and other backups are not necessarily encrypted. Keep the checkpoint key and independent backups safely and separately; loss/change of the key prevents reading encrypted checkpoints. No checkpoint history or resume endpoint is exposed via chat; restart persistence is for audit/recovery, not automatic resumption. Keep source records, checkpoints and outputs off public GitHub. External LangSmith tracing is disabled.

The stage budgets default to 3,072 output tokens each, including any reasoning tokens. The final stage receives original context plus both drafts; large requests may exceed the active model context (default 32,768). There is no silent truncation or automatic larger-context change. Narrow the question or use an independently validated larger context where VRAM permits. If any stage times out, is truncated, rejects input or returns no final text, the workflow reports failure and does not present a final review. Streaming sends keepalives during the workflow and the answer at completion. Select `TASK_MODEL_EXTERNAL=nemotron` (default) so background title, tag and query-generation tasks do not trigger the full graph; this may cause extra model switching in ordinary chats. Increase Open WebUI's timeout to 7,200 seconds when using the agent (the new template default).

CI verifies agent dependencies, authenticated alias routing and streaming with mock models, sequential independent analysis, failure handling and actual PostgreSQL checkpoint persistence/restore. Real GPU workflow quality, token budgets, Open WebUI RAG integration and latency still require deployment validation.

## Evidence-grounded research and regression testing

The base models remain unchanged and selectable. Configure optional research presets in Open WebUI so ordinary chats and internal title/query generation are not globally modified:

1. In Workspace > Models, create two custom models, e.g. **DeepSeek Evidence Review** (base: `deepseek`) and **Nemotron Evidence Review** (base: `nemotron`). The custom models use the existing workers; no additional checkpoints or GPU are required.
2. Copy [the evidence-review system prompt](prompts/evidence-review.md) to each preset's System Prompt field. Save the models; open a fresh conversation to test. If the selected checkpoint/template does not support the system role, leave the preset prompt empty and prepend the instructions to your first user message instead. Do not change the router or global defaults to work around prompt-role errors.
3. Create a private Knowledge collection in Workspace > Knowledge and upload original sources. Attach the appropriate collection to the evidence preset or select it in a chat. Qdrant stores embeddings; PostgreSQL stores application records; neither database establishes the accuracy of a retrieved passage. Reindex if switching from Chroma or changing embedding models. Check that retrieval surfaces the correct source, actual printed page or labeled exhibit, and surrounding context before relying on citations. If an excerpt is absent or OCR is unreliable, request a source rather than guessing. Keep credentials, source records, and evaluations out of this public repository.
4. Independently ask the other model to analyze the same sources, then supply the first draft with [the independent-review prompt](prompts/independent-review.md). Check disputed claims against original materials. Model agreement does not establish truth, and a model's output does not replace review by a qualified expert.
5. Measure baseline and alternative sampling settings using the same prompts and manually scored rubric; a larger context or lower sampling temperature is not proof of greater accuracy. Reserve enough context for retrieved excerpts and the final answer as well as reasoning tokens.

### Synthetic regression runner

The image includes a no-extra-dependency CLI, `evaluate-evidence`. Run it in the running container's terminal (do not expose router port 8000). It uses the existing private router key, either from the environment or from the persisted secrets file. If a custom key was injected at startup but is absent from terminal environment, supply it privately through the environment; never paste keys in chat or logs.

```bash
# Guided tests for both aliases (5 cases per alias, one model loaded at a time).
evaluate-evidence --model both --mode guided

# Compare baseline and guided answers using identical questions and output limits.
# This runs 20 requests and may take a while; avoid running concurrently with active chats.
evaluate-evidence --model both --mode both

# Compare matched temperatures with the same synthetic cases.
evaluate-evidence --model both --mode guided --temperature 1.0
evaluate-evidence --model both --mode guided --temperature 0.2

# Optional: use a user-role instruction instead if a checkpoint rejects system messages.
evaluate-evidence --model deepseek --mode guided --prompt-role user
```

The default output-token cap is 4096 (reasoning tokens may count toward the cap). Adjust `--max-tokens` within the deployed context if responses are truncated. A long model load or generation can take minutes; the runner defaults to a 3600-second HTTP timeout and honors router limits. It writes final answers, elapsed times, finish reasons, usage (if reported), prompt fingerprint, and review rubric incrementally to a uniquely named private JSONL file under `/workspace/evaluations`. It does not persist hidden reasoning or API keys. Results are not written to the application's database schema. Open WebUI chats and research presets remain managed by the application's PostgreSQL database.

The fixtures are synthetic and contain no private case records. All responses require human assessment against the included rubric. Score each criterion as met/not met, record supporting passages, and compare guided versus baseline results and both model aliases. A completed response is not a semantic pass. An error, truncated generation, or missing answer exits nonzero; review the results and container logs. The offline CI tests validate fixture and harness behavior, not actual model accuracy. The direct-router harness does not exercise Open WebUI retrieval, OCR, or citation display: additionally validate those with a private test collection containing known source labels, and check that answers abstain when the collection lacks the answer. No public web access or external model judges are required.
