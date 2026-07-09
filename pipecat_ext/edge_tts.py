"""Free Egyptian-Arabic TTS for Pipecat using Microsoft edge-tts."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import av
import edge_tts
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

_OUT_RATE = 24000  # edge-tts neural voices emit 24 kHz mono; keep decode output aligned.


def decode_audio_to_pcm(data: bytes, out_rate: int = _OUT_RATE) -> tuple[bytes, int]:
    """Decode encoded audio bytes (MP3/WAV/...) to signed-16-bit mono PCM at out_rate."""
    container = av.open(io.BytesIO(data))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=out_rate)
    pcm = bytearray()
    try:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm.extend(resampled.to_ndarray().tobytes())
        for resampled in resampler.resample(None):  # flush
            pcm.extend(resampled.to_ndarray().tobytes())
    finally:
        container.close()
    return bytes(pcm), out_rate


@dataclass
class EdgeTTSSettings(TTSSettings):
    """Settings for EdgeTTSService."""

    pass


class EdgeTTSService(TTSService):
    """Text-to-speech via edge-tts. Free, no API key, natural Egyptian-Arabic voices."""

    Settings = EdgeTTSSettings
    _settings: Settings

    def __init__(self, *, voice: str = "ar-EG-SalmaNeural", settings: Settings | None = None, **kwargs):
        default_settings = self.Settings(model=None, voice=voice, language=None)
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")
        try:
            await self.start_tts_usage_metrics(text)

            communicate = edge_tts.Communicate(text, voice=self._settings.voice)
            mp3 = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3.extend(chunk["data"])

            if not mp3:
                yield ErrorFrame(error="edge-tts returned no audio")
                return

            pcm, rate = await asyncio.to_thread(decode_audio_to_pcm, bytes(mp3), _OUT_RATE)

            async def _pcm_iter():
                yield pcm

            async for frame in self._stream_audio_frames_from_iterator(
                _pcm_iter(),
                in_sample_rate=rate,
                context_id=context_id,
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as exc:
            logger.error(f"{self} exception: {exc}")
            yield ErrorFrame(error=f"edge-tts error: {exc}")
        finally:
            await self.stop_ttfb_metrics()
