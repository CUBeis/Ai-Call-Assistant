"""FAISS vector store utilities for the knowledge base."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PASSAGE_PREFIX,
    FAISS_INDEX_PATH,
    FAISS_INFO_PATH,
    FAISS_METADATA_PATH,
    INDEX_DIR,
)
from utils.helpers import ensure_directory


def _kb_signature(knowledge_base: list[dict[str, Any]]) -> dict[str, Any]:
    """Fingerprint of the embedding model + KB content, so the index auto-rebuilds
    whenever either changes (e.g. an in-place upgrade or a KB edit)."""
    raw = json.dumps(knowledge_base, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "count": len(knowledge_base),
        "kb_sha1": hashlib.sha1(raw).hexdigest(),
    }


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load sentence-transformer once for all embeddings."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def _kb_entry_to_text(entry: dict[str, Any]) -> str:
    steps = entry.get("steps", [])
    steps_text = " | ".join(steps) if isinstance(steps, list) else str(steps)
    return (
        f"problem: {entry.get('problem', '')}\n"
        f"category: {entry.get('category', '')}\n"
        f"steps: {steps_text}\n"
        f"agent_response: {entry.get('agent_response', '')}\n"
        f"solution: {entry.get('solution', '')}"
    )


def build_and_save_index(knowledge_base: list[dict[str, Any]]) -> None:
    ensure_directory(INDEX_DIR)
    model = get_embedding_model()

    corpus = [_kb_entry_to_text(item) for item in knowledge_base]
    # e5 models expect a "passage: " prefix on documents; store the clean text
    # in metadata but embed the prefixed version.
    vectors = model.encode(
        [f"{EMBEDDING_PASSAGE_PREFIX}{text}" for text in corpus],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype="float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    metadata = [{"id": idx, "text": corpus[idx], "record": knowledge_base[idx]} for idx in range(len(corpus))]
    with Path(FAISS_METADATA_PATH).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    with Path(FAISS_INFO_PATH).open("w", encoding="utf-8") as file:
        json.dump(_kb_signature(knowledge_base), file, ensure_ascii=False)


def index_exists() -> bool:
    return FAISS_INDEX_PATH.exists() and FAISS_METADATA_PATH.exists()


def index_is_current(knowledge_base: list[dict[str, Any]]) -> bool:
    """True only if the on-disk index was built with the current embedding model
    and the current KB content — otherwise it must be rebuilt."""
    if not index_exists() or not FAISS_INFO_PATH.exists():
        return False
    try:
        with Path(FAISS_INFO_PATH).open(encoding="utf-8") as file:
            info = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False
    return info == _kb_signature(knowledge_base)


def load_index_and_metadata() -> tuple[faiss.Index, list[dict[str, Any]]]:
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    with Path(FAISS_METADATA_PATH).open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    return index, metadata
