"""Knowledge base ingestion flow for FAISS indexing."""

from __future__ import annotations

from config import KNOWLEDGE_BASE_PATH
from rag.vector_store import build_and_save_index, index_exists
from utils.helpers import load_json, log_event


def ingest_knowledge_base(force_rebuild: bool = False) -> None:
    """Create FAISS index from JSON knowledge base if needed."""
    if index_exists() and not force_rebuild:
        return

    records = load_json(KNOWLEDGE_BASE_PATH)
    build_and_save_index(records)
    log_event("kb_ingested", {"records": len(records), "force_rebuild": force_rebuild})
