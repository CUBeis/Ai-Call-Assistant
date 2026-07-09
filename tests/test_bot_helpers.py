"""Tests for bot.py pure helpers (no model load, no network)."""

from pipecat.services.whisper.stt import Model

import bot


def test_map_whisper_model_known_sizes():
    assert bot.map_whisper_model("base") == Model.BASE
    assert bot.map_whisper_model("tiny") == Model.TINY
    assert bot.map_whisper_model("large_v3_turbo") == Model.LARGE_V3_TURBO


def test_map_whisper_model_unknown_falls_back_to_base():
    assert bot.map_whisper_model("does-not-exist") == Model.BASE


def test_system_prompt_is_arabic_and_agent_facing():
    assert bot.SYSTEM_PROMPT.strip()
    assert "الموظف" in bot.SYSTEM_PROMPT  # coaches the agent, not the customer


def test_transport_params_has_webrtc():
    assert "webrtc" in bot.transport_params
    params = bot.transport_params["webrtc"]()
    assert params.audio_in_enabled and params.audio_out_enabled
