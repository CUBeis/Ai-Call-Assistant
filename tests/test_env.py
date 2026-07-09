"""Smoke test: the pinned pipecat 1.5.0 API surface resolves and config is sane."""


def test_pipecat_imports_resolve():
    # These imports must all succeed on pipecat-ai==1.5.0.
    from pipecat.pipeline.pipeline import Pipeline  # noqa: F401
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: F401
    from pipecat.workers.runner import WorkerRunner  # noqa: F401
    from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: F401
    from pipecat.processors.aggregators.llm_response_universal import (  # noqa: F401
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.processors.frame_processor import (  # noqa: F401
        FrameDirection,
        FrameProcessor,
    )
    from pipecat.frames.frames import TranscriptionFrame  # noqa: F401
    from pipecat.services.nvidia.llm import NvidiaLLMService  # noqa: F401
    from pipecat.services.whisper.stt import Model, WhisperSTTService  # noqa: F401
    from pipecat.services.deepgram.stt import DeepgramSTTService  # noqa: F401
    from pipecat.services.tts_service import TTSService  # noqa: F401
    from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: F401


def test_config_defaults():
    import config

    assert config.NVIDIA_MODEL and "/" in config.NVIDIA_MODEL
    assert config.TTS_VOICE.startswith("ar-EG-")
    assert config.WHISPER_MODEL_SIZE in {
        "tiny", "base", "small", "medium", "large", "large_v3_turbo", "distil_large_v2",
    }
    assert config.TOP_K_RESULTS >= 1
