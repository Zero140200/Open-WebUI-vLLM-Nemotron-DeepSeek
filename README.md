# Open WebUI + vLLM: Nemotron and DeepSeek

Single-GPU, on-demand model switching. Open WebUI runs independently from the inference worker.

## RunPod configuration

- Container image: `ghcr.io/zero140200/open-webui-vllm-nemotron-deepseek:candidate` (wait for a successful build/publish; use the commit-SHA tag to pin a tested candidate).
- HTTP port: **8080** only. Internal router port 8000, vLLM worker port 8001 and Qdrant ports 6333/6334 and PostgreSQL port 5432 bind to loopback; do not expose them.
- Mount a persistent network volume at `/workspace`. Open WebUI data uses `/workspace/webui`; Hugging Face weights use `/workspace/huggingface`.
- Environment: see `.env.example`. Existing `MODEL_PROFILE=deepseek` or `nemotron` remains valid; it no longer restricts the selectable models.
- Use an authenticated WebUI and keep private keys out of GitHub and logs. The stack generates and persists a local WebUI secret and router key if not supplied; the key is not passed on a worker command line.

## Model selection

Both **deepseek** and **nemotron** appear in the model list. Select either model and send a message. The first request loads that model; repeat requests reuse the worker, and changing model serially shuts down its predecessor and starts a new worker. Model weights are cached on the mounted volume. Model discovery does not depend on an active inference worker. `PRELOAD_MODEL=true` optionally loads the default alias at startup. With the default `false`, the first message starts loading the chosen model.

| Alias | Default checkpoint |
|---|---|
| deepseek | casperhansen/deepseek-r1-distill-qwen-32b-awq |
| nemotron | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 |

Switching is not instantaneous; the first request after a switch may wait several minutes (longer for an uncached checkpoint). Requests are serialized, including streaming responses, to avoid unloading an active generation on a single GPU. A failing worker returns an inference error without stopping the WebUI, and another model can be selected. The router's private authenticated `/status` endpoint reports the active/loading model.

The context remains 8,192 tokens by default. Per-model context/checkpoint/revision overrides are available; legacy `MODEL_ID` and `MODEL_REVISION` apply only to the default alias. Validate memory and quality before raising context. Native FP4 activation acceleration is not assumed; the Nemotron profile retains Marlin for its MoE backend.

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


## Evidence-grounded research and regression testing

The base models remain unchanged and selectable. Configure optional research presets in Open WebUI so ordinary chats and internal title/query generation are not globally modified:

1. In Workspace > Models, create two custom models, e.g. **DeepSeek Evidence Review** (base: `deepseek`) and **Nemotron Evidence Review** (base: `nemotron`). The custom models use the existing workers; no additional checkpoints or GPU are required.
2. Copy [the evidence-review system prompt](prompts/evidence-review.md) to each preset's System Prompt field. Save the models; open a fresh conversation to test. If the selected checkpoint/template does not support the system role, leave the preset prompt empty and prepend the instructions to your first user message instead. Do not change the router or global defaults to work around prompt-role errors.
3. Create a private Knowledge collection in Workspace > Knowledge and upload original sources. Attach the appropriate collection to the evidence preset or select it in a chat. Qdrant stores embeddings; PostgreSQL stores application records; neither database establishes the accuracy of a retrieved passage. Reindex if switching from Chroma or changing embedding models. Check that retrieval surfaces the correct source, actual printed page or labeled exhibit, and surrounding context before relying on citations. If an excerpt is absent or OCR is unreliable, request a source rather than guessing. Keep credentials, source records, and evaluations out of this public repository.
4. Independently ask the other model to analyze the same sources, then supply the first draft with [the independent-review prompt](prompts/independent-review.md). Check disputed claims against original materials. Model agreement does not establish truth, and a model's output does not replace review by a qualified expert.
5. Keep existing context and sampling defaults until you measure performance; a larger context or lower sampling temperature is not proof of greater accuracy. Reserve enough context for retrieved excerpts and the final answer as well as reasoning tokens.

### Synthetic regression runner

The image includes a no-extra-dependency CLI, `evaluate-evidence`. Run it in the running container's terminal (do not expose router port 8000). It uses the existing private router key, either from the environment or from the persisted secrets file. If a custom key was injected at startup but is absent from terminal environment, supply it privately through the environment; never paste keys in chat or logs.

```bash
# Guided tests for both aliases (5 cases per alias, one model loaded at a time).
evaluate-evidence --model both --mode guided

# Compare baseline and guided answers using identical questions and output limits.
# This runs 20 requests and may take a while; avoid running concurrently with active chats.
evaluate-evidence --model both --mode both

# Optional: use a user-role instruction instead if a checkpoint rejects system messages.
evaluate-evidence --model deepseek --mode guided --prompt-role user
```

The default output-token cap is 4096 (reasoning tokens may count toward the cap). Adjust `--max-tokens` within the deployed context if responses are truncated. A long model load or generation can take minutes; the runner defaults to a 3600-second HTTP timeout and honors router limits. It writes final answers, elapsed times, finish reasons, usage (if reported), prompt fingerprint, and review rubric incrementally to a uniquely named private JSONL file under `/workspace/evaluations`. It does not persist hidden reasoning or API keys. Results are not written to the application's database schema. Open WebUI chats and research presets remain managed by the application's PostgreSQL database.

The fixtures are synthetic and contain no private case records. All responses require human assessment against the included rubric. Score each criterion as met/not met, record supporting passages, and compare guided versus baseline results and both model aliases. A completed response is not a semantic pass. An error, truncated generation, or missing answer exits nonzero; review the results and container logs. The offline CI tests validate fixture and harness behavior, not actual model accuracy. The direct-router harness does not exercise Open WebUI retrieval, OCR, or citation display: additionally validate those with a private test collection containing known source labels, and check that answers abstain when the collection lacks the answer. No public web access or external model judges are required.
