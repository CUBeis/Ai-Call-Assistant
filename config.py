"""Central configuration for the AI Call Assistant."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
INDEX_DIR = BASE_DIR / "data" / "faiss_index"

KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
FAISS_INDEX_PATH = INDEX_DIR / "kb.index"
FAISS_METADATA_PATH = INDEX_DIR / "kb_meta.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
WHISPER_MODEL_SIZE = "tiny"
# Google Gemini: set GOOGLE_API_KEY or GEMINI_API_KEY (do not commit keys).
# Use a current model id (see https://ai.google.dev/gemini-api/docs/models ). Older ids like
# gemini-1.5-flash often return 404 on v1beta; gemini-2.0-flash works for generateContent.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

TOP_K_RESULTS = 3
MAX_HISTORY_TURNS = 4
LOG_FILE_PATH = LOG_DIR / "assistant.log"
