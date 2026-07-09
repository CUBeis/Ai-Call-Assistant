# Real-time voice agent-assist — server image.
#
# WebRTC media uses UDP; on Linux, run with host networking for reliable audio:
#   docker build -t call-assistant .
#   docker run --rm --network host --env-file .env call-assistant
FROM python:3.13-slim

# System libraries required by pipecat[webrtc] (OpenCV).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Web UI + WebRTC signaling.
EXPOSE 7860

# Whisper-fallback and embedding models download on first run.
CMD ["python", "bot.py"]
