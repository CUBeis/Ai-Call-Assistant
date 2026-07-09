"""Tests for HamsaTTSService error handling — it must never crash the pipeline."""

import io
import urllib.error

from pipecat.frames.frames import ErrorFrame

from pipecat_ext.hamsa_tts import HamsaTTSService


async def _anoop(*args, **kwargs):
    return None


async def _collect(async_gen):
    return [frame async for frame in async_gen]


def _service(monkeypatch):
    svc = HamsaTTSService(api_key="test-key")
    # These base-class metric helpers assume a running pipeline; stub them out.
    monkeypatch.setattr(svc, "start_tts_usage_metrics", _anoop)
    monkeypatch.setattr(svc, "stop_ttfb_metrics", _anoop)
    return svc


async def test_run_tts_empty_audio_yields_error_frame(monkeypatch):
    svc = _service(monkeypatch)
    monkeypatch.setattr(svc, "_synthesize", lambda text: b"")

    frames = await _collect(svc.run_tts("مرحبا", "ctx-1"))

    assert any(isinstance(f, ErrorFrame) for f in frames)


async def test_run_tts_http_error_yields_error_frame(monkeypatch):
    svc = _service(monkeypatch)

    def boom(text):
        raise urllib.error.HTTPError("https://api", 403, "Forbidden", None, io.BytesIO(b"error 1010"))

    monkeypatch.setattr(svc, "_synthesize", boom)

    frames = await _collect(svc.run_tts("مرحبا", "ctx-2"))

    errors = [f for f in frames if isinstance(f, ErrorFrame)]
    assert errors and "403" in errors[0].error
