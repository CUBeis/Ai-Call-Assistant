"""Real-time voice agent-assist bot.

Pipecat pipeline: WebRTC ⟶ STT (Deepgram / Whisper) ⟶ FAISS RAG ⟶ NVIDIA NIM LLM
⟶ TTS (edge-tts / Hamsa) ⟶ WebRTC.
"""

from __future__ import annotations

import sys

# Windows consoles default to cp1252, which can't encode the emoji Pipecat's
# runner prints at startup — force UTF-8 so `python bot.py` doesn't crash.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

# The heavy imports below (torch / scipy / faster-whisper) take ~30-60s to load
# on the first run; print an early heartbeat so the terminal isn't silent.
print("Loading the voice bot… first start can take ~30-60s. Wait for '🚀 Bot ready!'.", flush=True)

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.whisper.stt import Model, WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    HAMSA_API_KEY,
    HAMSA_AUTH_SCHEME,
    HAMSA_DIALECT,
    HAMSA_SPEAKER,
    NVIDIA_API_KEY,
    NVIDIA_MODEL,
    STT_LANGUAGE,
    TOP_K_RESULTS,
    TTS_VOICE,
    WHISPER_MODEL_SIZE,
)
from pipecat_ext.edge_tts import EdgeTTSService
from pipecat_ext.kb_processor import KBRetrievalProcessor
from rag.ingest import ingest_knowledge_base
from utils.helpers import setup_logging

load_dotenv(override=True)

SYSTEM_PROMPT = """
أنت مساعد صوتي بيساعد موظف كول سنتر في فودافون مصر. دورك تدّي الموظف الحل بناءً على اللي بيقوله بس.

قواعد مهمة جدًا:
- رد بس على المشكلة اللي الموظف قالها فعلاً. ممنوع تمامًا تخترع مشكلة أو تفترض كلام من عندك.
- لو كلام الموظف مش واضح أو ناقص أو مش فاهمه، قول بالظبط: «معلش مسمعتش كويس، ممكن تقوللي مشكلة العميل تاني؟» وبس، من غير أي كلام تاني.
- ما تكتبش أي أسماء أو ألقاب قبل ردك (زي «موظف كول سنتر:» أو «العميل:»). ابدأ بالحل على طول.
- كلامك هيتقال بصوت، فخليه قصير وطبيعي بالعامية المصرية: جملتين لتلاتة بس، من غير رموز ولا نقط ولا شرطات ولا ترقيم.

في كل رد مفهوم:
- قول أهم خطوة للحل.
- بعدها قول الجملة اللي الموظف يقولها للعميل.

اعتمد على «الحلول الداخلية» المرفقة كمصدر أساسي. لو مفيش حل مطابق، اطلب من الموظف يوضّح أكتر.
""".strip()


def map_whisper_model(size: str) -> Model:
    """Map a config string like 'base' to the Pipecat Whisper Model enum."""
    try:
        return Model[size.upper()]
    except KeyError:
        logger.warning(f"Unknown WHISPER_MODEL_SIZE '{size}', falling back to BASE")
        return Model.BASE


def build_stt():
    """Deepgram STT when a key is set (far better Arabic, ~1s); else local Whisper.

    Local faster-whisper is pinned to CPU/int8 because ctranslate2's default
    device tries to load CUDA libs (cublas64_12.dll) even without CUDA.
    """
    if DEEPGRAM_API_KEY:
        from pipecat.services.deepgram.stt import DeepgramSTTService

        logger.info(f"STT: Deepgram (model={DEEPGRAM_MODEL}, language={STT_LANGUAGE})")
        return DeepgramSTTService(
            api_key=DEEPGRAM_API_KEY,
            settings=DeepgramSTTService.Settings(model=DEEPGRAM_MODEL, language=STT_LANGUAGE),
        )

    logger.info(f"STT: local Whisper (size={WHISPER_MODEL_SIZE}, cpu/int8)")
    return WhisperSTTService(
        device="cpu",
        compute_type="int8",
        settings=WhisperSTTService.Settings(
            model=map_whisper_model(WHISPER_MODEL_SIZE),
            language=Language.AR,
        ),
    )


def build_tts():
    """Hamsa TTS when a key is set (natural Egyptian voice); else free edge-tts."""
    if HAMSA_API_KEY:
        from pipecat_ext.hamsa_tts import HamsaTTSService

        logger.info(f"TTS: Hamsa (speaker={HAMSA_SPEAKER}, dialect={HAMSA_DIALECT})")
        return HamsaTTSService(
            api_key=HAMSA_API_KEY,
            speaker=HAMSA_SPEAKER,
            dialect=HAMSA_DIALECT,
            auth_scheme=HAMSA_AUTH_SCHEME,
        )

    logger.info(f"TTS: edge-tts (voice={TTS_VOICE})")
    return EdgeTTSService(voice=TTS_VOICE)


# Deferred so transport params are built only when the transport is selected at runtime.
transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(),  # segments audio for Whisper + turn-taking
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting voice agent-assist bot")

    if not NVIDIA_API_KEY:
        raise RuntimeError("Set NVIDIA_API_KEY in your environment or .env before running.")

    stt = build_stt()

    llm = NvidiaLLMService(
        api_key=NVIDIA_API_KEY,
        settings=NvidiaLLMService.Settings(model=NVIDIA_MODEL, temperature=0.3),
    )

    tts = build_tts()

    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    kb = KBRetrievalProcessor(context, top_k=TOP_K_RESULTS)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            kb,               # retrieve + inject KB context on each transcription
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Fixed greeting spoken directly by TTS — no LLM call, so the small model
        # can't hallucinate a fake scenario on connect.
        await worker.queue_frames(
            [TTSSpeakFrame("أهلاً بيك. قوللي مشكلة العميل وأنا هساعدك بالحل والرد المناسب.")]
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Entry point discovered by `pipecat.runner.run:main`."""
    setup_logging()
    ingest_knowledge_base(force_rebuild=False)  # builds the FAISS index on first run
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
