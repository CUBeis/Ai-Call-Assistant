"""Central configuration for the AI Call Assistant (voice edition)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load .env (next to this file) BEFORE reading any settings below, so values
# apply regardless of import order or the current working directory. Without
# this, importing config before load_dotenv() ran captured empty values.
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
INDEX_DIR = BASE_DIR / "data" / "faiss_index"

KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
FAISS_INDEX_PATH = INDEX_DIR / "kb.index"
FAISS_METADATA_PATH = INDEX_DIR / "kb_meta.json"
FAISS_INFO_PATH = INDEX_DIR / "kb_info.json"  # embedding model + KB signature, for auto-rebuild

# Multilingual retriever for Arabic KB search. e5 models need "query:"/"passage:"
# prefixes; set both prefixes empty if you switch to a non-e5 model. e5-small is
# ~470MB (loads reliably on modest machines); e5-base is more accurate but ~1.1GB.
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "query: ")
EMBEDDING_PASSAGE_PREFIX = os.getenv("EMBEDDING_PASSAGE_PREFIX", "passage: ")

# Speech-to-text. If DEEPGRAM_API_KEY is set, the bot uses Deepgram (far better
# Arabic, ~1s); otherwise it falls back to local faster-whisper on CPU (weak for
# Egyptian Arabic). Get a free Deepgram key at https://console.deepgram.com/ .
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
# nova-3-general supports Arabic streaming (nova-2 does NOT); ar-EG = Egyptian.
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3-general")
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "ar-EG")
# Local Whisper fallback size: tiny | base | small | medium | large | large_v3_turbo
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")

# LLM: NVIDIA NIM (OpenAI-compatible). Do not commit the key.
# Default is a small, fast model: on NVIDIA's free tier, large models (e.g.
# z-ai/glm-5.2, llama-3.3-70b) queue for tens of seconds — too slow for live
# voice. Grounded by the KB, the 8B model gives good Egyptian-Arabic coaching.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct")

# Text-to-speech. If HAMSA_API_KEY is set, the bot uses Hamsa (tryhamsa.com) for
# a natural Egyptian-Arabic voice; otherwise it falls back to free edge-tts.
HAMSA_API_KEY = os.getenv("HAMSA_API_KEY", "")
HAMSA_SPEAKER = os.getenv("HAMSA_SPEAKER", "Mariam")  # Egyptian: Mariam (f) / Samir (m)
HAMSA_DIALECT = os.getenv("HAMSA_DIALECT", "egy")
HAMSA_AUTH_SCHEME = os.getenv("HAMSA_AUTH_SCHEME", "Token")  # Hamsa uses "Token <key>"
# edge-tts fallback voice: ar-EG-SalmaNeural (female) | ar-EG-ShakirNeural (male)
TTS_VOICE = os.getenv("TTS_VOICE", "ar-EG-SalmaNeural")

TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))
MAX_HISTORY_TURNS = 4
LOG_FILE_PATH = LOG_DIR / "assistant.log"
