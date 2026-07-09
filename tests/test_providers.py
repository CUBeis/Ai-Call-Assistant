"""Tests for the STT/TTS provider switches in bot.py (build_stt / build_tts).

These verify the selection logic only — they construct the lightweight service
objects (no network, no model download), so the Whisper fallback branch (which
loads a model) is intentionally not exercised here.
"""

import bot
from pipecat_ext.edge_tts import EdgeTTSService
from pipecat_ext.hamsa_tts import HamsaTTSService


def test_build_tts_uses_hamsa_when_key_set(monkeypatch):
    monkeypatch.setattr(bot, "HAMSA_API_KEY", "test-key")
    monkeypatch.setattr(bot, "HAMSA_SPEAKER", "Mariam")
    monkeypatch.setattr(bot, "HAMSA_DIALECT", "egy")
    monkeypatch.setattr(bot, "HAMSA_AUTH_SCHEME", "Token")

    tts = bot.build_tts()

    assert isinstance(tts, HamsaTTSService)


def test_build_tts_falls_back_to_edge_without_key(monkeypatch):
    monkeypatch.setattr(bot, "HAMSA_API_KEY", "")

    tts = bot.build_tts()

    assert isinstance(tts, EdgeTTSService)


def test_build_stt_uses_deepgram_when_key_set(monkeypatch):
    from pipecat.services.deepgram.stt import DeepgramSTTService

    monkeypatch.setattr(bot, "DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setattr(bot, "DEEPGRAM_MODEL", "nova-3-general")
    monkeypatch.setattr(bot, "STT_LANGUAGE", "ar-EG")

    stt = bot.build_stt()

    assert isinstance(stt, DeepgramSTTService)
