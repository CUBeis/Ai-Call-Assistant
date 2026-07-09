"""Tests for the edge-tts service's audio decoder."""

import io
import math
import struct
import wave

from pipecat_ext.edge_tts import EdgeTTSService, decode_audio_to_pcm


def _make_wav(rate: int = 16000, seconds: float = 0.2, freq: int = 440) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(3000 * math.sin(2 * math.pi * freq * i / rate)))
            for i in range(int(rate * seconds))
        )
        writer.writeframes(frames)
    return buf.getvalue()


def test_decode_audio_to_pcm_resamples_to_target_rate():
    wav = _make_wav(rate=16000, seconds=0.2)
    pcm, rate = decode_audio_to_pcm(wav, out_rate=24000)

    assert rate == 24000
    assert isinstance(pcm, bytes)
    # ~0.2s of 24 kHz mono s16 ≈ 0.2 * 24000 * 2 bytes; allow generous resampler slack.
    expected = int(0.2 * 24000 * 2)
    assert expected * 0.5 < len(pcm) < expected * 1.5


def test_edge_tts_service_constructs_with_arabic_voice():
    service = EdgeTTSService(voice="ar-EG-SalmaNeural")
    assert service._settings.voice == "ar-EG-SalmaNeural"
