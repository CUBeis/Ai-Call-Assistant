"""Knowledge base ingestion flow for FAISS indexing."""

from __future__ import annotations

from config import KNOWLEDGE_BASE_PATH
from rag.vector_store import build_and_save_index, index_is_current
from utils.helpers import load_json, log_event


def ingest_knowledge_base(force_rebuild: bool = False) -> None:
    """Build the FAISS index if missing or stale.

    The index is rebuilt automatically when the embedding model or the KB content
    changes, so an in-place upgrade or a KB edit never leaves a mismatched index.
    """
    records = load_json(KNOWLEDGE_BASE_PATH)
    if not force_rebuild and index_is_current(records):
        return

    build_and_save_index(records)
    log_event("kb_ingested", {"records": len(records), "force_rebuild": force_rebuild})
