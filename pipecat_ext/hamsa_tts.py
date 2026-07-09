"""Hamsa TTS — natural Egyptian-Arabic voice (tryhamsa.com) for Pipecat.

Uses Hamsa's realtime endpoint, which returns a full WAV in the response body.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

_HAMSA_URL = "https://api.tryhamsa.com/v1/realtime/tts"


@dataclass
class HamsaTTSSettings(TTSSettings):
    """Settings for HamsaTTSService."""

    pass


class HamsaTTSService(TTSService):
    """Egyptian-Arabic TTS via Hamsa's realtime API (returns WAV audio)."""

    Settings = HamsaTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        speaker: str = "Mariam",
        dialect: str = "egy",
        auth_scheme: str = "Bearer",
        settings: Settings | None = None,
        **kwargs,
    ):
        default_settings = self.Settings(model=None, voice=speaker, language=None)
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )
        self._api_key = api_key
        self._speaker = speaker
        self._dialect = dialect
        self._auth_scheme = auth_scheme  # "Bearer" (quickstart) or "Token" (api ref)

    def can_generate_metrics(self) -> bool:
        return True

    def _synthesize(self, text: str) -> bytes:
        """Blocking POST to Hamsa; returns raw WAV bytes. Run via asyncio.to_thread."""
        body = json.dumps(
            {"text": text, "speaker": self._speaker, "dialect": self._dialect, "mulaw": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            _HAMSA_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"{self._auth_scheme} {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")
        try:
            await self.start_tts_usage_metrics(text)

            try:
                wav = await asyncio.to_thread(self._synthesize, text)
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "ignore")[:200]
                yield ErrorFrame(error=f"Hamsa TTS HTTP {err.code}: {detail}")
                return

            if not wav:
                yield ErrorFrame(error="Hamsa TTS returned no audio")
                return

            async def _wav_iter():
                yield wav

            # Hamsa returns a WAV with a header; strip_wav_header lets the base class
            # read the sample rate from the header and resample to the output rate.
            async for frame in self._stream_audio_frames_from_iterator(
                _wav_iter(),
                strip_wav_header=True,
                context_id=context_id,
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as exc:
            logger.error(f"{self} exception: {exc}")
            yield ErrorFrame(error=f"Hamsa TTS error: {exc}")
        finally:
            await self.stop_ttfb_metrics()
