"""Semantic retrieval over FAISS index."""

from __future__ import annotations

from typing import Any

import numpy as np

from config import EMBEDDING_QUERY_PREFIX, TOP_K_RESULTS
from rag.vector_store import get_embedding_model, load_index_and_metadata


def retrieve_solutions(issue_text: str, top_k: int = TOP_K_RESULTS) -> list[dict[str, Any]]:
    index, metadata = load_index_and_metadata()
    model = get_embedding_model()

    # e5 models expect a "query: " prefix on search queries.
    query_vector = model.encode(
        [f"{EMBEDDING_QUERY_PREFIX}{issue_text}"], convert_to_numpy=True, normalize_embeddings=True
    )
    query_vector = np.asarray(query_vector, dtype="float32")

    scores, indices = index.search(query_vector, top_k)
    rows: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        meta_item = metadata[idx]
        rows.append(
            {
                "score": float(score),
                "confidence": round((float(score) + 1.0) / 2.0, 3),
                "record": meta_item["record"],
                "text": meta_item["text"],
            }
        )
    return rows
