"""Cache and smoke-test the native CPU BGE retrieval models; no case data."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

EMBEDDING = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"
COMMON = ("config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "sentencepiece.bpe.model")
FILES = {
    EMBEDDING: COMMON + ("pytorch_model.bin", "modules.json",
                         "config_sentence_transformers.json",
                         "sentence_bert_config.json", "1_Pooling/config.json"),
    RERANKER: COMMON + ("model.safetensors",),
}


def cache_root() -> Path:
    return Path(os.environ.get("SENTENCE_TRANSFORMERS_HOME") or
                Path(os.environ.get("HF_HOME", "/workspace/huggingface")) / "hub")


def chosen_models() -> list[str]:
    models = []
    if (not os.environ.get("RAG_EMBEDDING_ENGINE") and
            os.environ.get("RAG_EMBEDDING_MODEL", EMBEDDING) == EMBEDDING):
        models.append(EMBEDDING)
    if (not os.environ.get("RAG_RERANKING_ENGINE") and
            os.environ.get("ENABLE_RAG_HYBRID_SEARCH", "true").lower() == "true" and
            os.environ.get("RAG_RERANKING_MODEL", RERANKER) == RERANKER):
        models.append(RERANKER)
    return models


def complete(path: Path, model: str) -> bool:
    return all((path / name).is_file() and (path / name).stat().st_size > 0
               for name in FILES[model])


def prepare(model: str) -> Path:
    from huggingface_hub import snapshot_download

    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    path = None
    try:
        path = Path(snapshot_download(model, cache_dir=str(root), local_files_only=True))
    except Exception:
        # A first start or an incomplete cache needs a restricted download.
        pass
    if path is not None and complete(path, model):
        print(f"Retrieval cache verified: {model} ({path.name})", flush=True)
        return path
    print(f"Downloading required retrieval weights: {model}", flush=True)
    path = Path(snapshot_download(model, cache_dir=str(root),
                                  allow_patterns=list(FILES[model])))
    if not complete(path, model):
        raise RuntimeError(f"Incomplete retrieval model snapshot: {model}")
    print(f"Retrieval weights ready: {model} ({path.name})", flush=True)
    return path


def verify_dependencies() -> None:
    import torch
    from packaging.version import Version
    from sentence_transformers import CrossEncoder, SentenceTransformer
    import sentencepiece  # noqa: F401

    if Version(torch.__version__.split("+")[0]) < Version("2.6"):
        raise RuntimeError("BGE-M3 PyTorch weights require torch >= 2.6")
    print(f"Retrieval dependencies ready: torch {torch.__version__}, "
          f"{SentenceTransformer.__name__}, {CrossEncoder.__name__}", flush=True)


def smoke(paths: dict[str, Path]) -> None:
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if set(paths) != set(FILES):
        raise RuntimeError("Smoke test requires both recommended local BGE models.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    query = "When was the search warrant signed?"
    passages = ["The magistrate signed the search warrant on 7 March 2024.",
                "The recipe calls for two cups of flour and melted butter."]
    embedding = SentenceTransformer(str(paths[EMBEDDING]), device="cpu",
                                    trust_remote_code=False, local_files_only=True)
    vectors = embedding.encode([query, *passages], normalize_embeddings=True)
    if vectors.shape != (3, 1024) or not np.isfinite(vectors).all():
        raise RuntimeError(f"Invalid BGE-M3 vectors: {vectors.shape}")
    similarities = vectors[1:] @ vectors[0]
    if not similarities[0] > similarities[1]:
        raise RuntimeError("BGE-M3 did not rank the relevant synthetic passage first")
    print("BGE-M3: 1024-dimensional finite vectors; relevant passage ranked first", flush=True)
    del embedding
    gc.collect()
    reranker = CrossEncoder(str(paths[RERANKER]), device="cpu",
                            trust_remote_code=False, local_files_only=True)
    scores = np.asarray(reranker.predict([(query, text) for text in passages]))
    if scores.shape != (2,) or not np.isfinite(scores).all() or not scores[0] > scores[1]:
        raise RuntimeError("BGE reranker did not rank the relevant synthetic passage first")
    print("BGE reranker: relevant passage ranked first", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--verify-deps", action="store_true")
    args = parser.parse_args()
    # CPU isolation applies only to this process and to the WebUI child.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    verify_dependencies()
    if args.verify_deps:
        return
    paths = {model: prepare(model) for model in chosen_models()}
    if args.smoke:
        smoke(paths)


if __name__ == "__main__":
    main()
