# AI Call Center Assistant — Voice Edition 🎧🗣️

A free, local, real-time **voice** agent-assist for call-center agents (Egyptian Arabic).
An agent speaks the customer's issue in the browser; the assistant transcribes it locally,
retrieves internal solutions from a FAISS knowledge base, and **speaks back** concise coaching
— the fix plus the exact phrase to say to the customer.

## Stack
- **UI/transport:** Pipecat SmallWebRTC (browser, no accounts)
- **STT:** Deepgram cloud (`nova-2`, Arabic — free tier) when `DEEPGRAM_API_KEY` is set; else local Whisper (`faster-whisper`, CPU) as a fallback. Deepgram is strongly recommended — CPU Whisper is weak/slow for Egyptian Arabic.
- **RAG:** FAISS + `all-MiniLM-L6-v2` over `data/knowledge_base.json`
- **LLM:** NVIDIA NIM `meta/llama-3.1-8b-instruct` (OpenAI-compatible, free; fast enough for live voice)
- **TTS:** Microsoft `edge-tts` — `ar-EG-SalmaNeural` (free, no key)

## Prerequisites
- Python 3.13
- An NVIDIA NIM API key from https://build.nvidia.com/ (free). No system FFmpeg needed.
- Recommended: a free Deepgram API key from https://console.deepgram.com/ for accurate Arabic STT
  (without it the bot falls back to local Whisper, which is weak for Egyptian Arabic).

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env   # then edit .env and paste your NVIDIA_API_KEY
```

## Run
```bash
python bot.py
```
Open the URL the runner prints (default http://localhost:7860), click **Connect**, allow the
microphone, and start talking. Say a customer's issue in Egyptian Arabic (e.g. «العميل بيقول النت بطيء
جدا») and the assistant will coach you back by voice.

## Configuration (`.env`)
| Variable | Default | Notes |
|---|---|---|
| `NVIDIA_API_KEY` | — | required (LLM) |
| `DEEPGRAM_API_KEY` | — | recommended; enables accurate Arabic STT (else local Whisper) |
| `NVIDIA_MODEL` | `meta/llama-3.1-8b-instruct` | any NIM model id; big models (GLM-5.2, llama-3.3-70b) are too slow for live voice on the free tier |
| `TTS_VOICE` | `ar-EG-SalmaNeural` | or `ar-EG-ShakirNeural` (male) |
| `WHISPER_MODEL_SIZE` | `base` | `tiny` is faster, `small`+ more accurate |

## Notes
- First run downloads the Whisper and embedding models (one-time).
- STT runs on CPU, so expect ~2–4s per turn on `tiny`/`base`. A GPU or a smaller model is snappier.
- Logs: `logs/assistant.log`.

## Tests
```bash
pytest -v
```

## License
MIT.
