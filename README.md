# Open WebUI + vLLM: Nemotron and DeepSeek

Single-GPU, on-demand model switching. Open WebUI runs independently from the inference worker.

## RunPod configuration

- Container image: `ghcr.io/zero140200/open-webui-vllm-nemotron-deepseek:candidate` (wait for a successful build/publish; use the commit-SHA tag to pin a tested candidate).
- HTTP port: **8080** only. Internal router port 8000, vLLM worker port 8001 and Qdrant ports 6333/6334 bind to loopback; do not expose them.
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

Set `VECTOR_DB=qdrant` (the new default). SQLite remains the application database, and the embedding model is unchanged. Existing Chroma data is not deleted or automatically migrated; existing knowledge bases need to be reindexed or reprocessed using the original files before relying on retrieval. To roll back temporarily, set `VECTOR_DB=chroma`. No public Qdrant port is required.

## Verification

The build runs a real CPU-only Qdrant insert/snapshot/restore integration test, dependency checks and a no-GPU mocked worker test for discovery, authentication, switching, streaming, failure recovery and shutdown. That test does not validate real inference or VRAM compatibility. Before using for important workloads, use the deployed GPU to send a short prompt to DeepSeek, switch to Nemotron and send a short prompt, then switch back to DeepSeek. Both aliases must remain visible throughout. Review the container logs for model-specific initialization errors and successful responses.
