import os
from pathlib import Path

ROOT = Path(os.environ.get("MANAS_ROOT", Path.home() / "manasai")).expanduser().resolve()

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")
os.environ["TORCH_HOME"] = str(ROOT / "cache" / "torch")
os.environ["PIP_CACHE_DIR"] = str(ROOT / "cache" / "pip")
os.environ["TMPDIR"] = str(ROOT / "cache" / "temp")
os.environ["TEMP"] = str(ROOT / "cache" / "temp")
os.environ["TMP"] = str(ROOT / "cache" / "temp")
os.environ["OLLAMA_MODELS"] = str(ROOT / "models" / "ollama")

import asyncio
import logging
import time

from audio_io import AudioIO
from llm_qwen import QwenLLM
from stt_moonshine import MoonshineSTT
from tts_kokoro import KokoroTTS
from core.knowledge import KnowledgeBase
from timing import TurnTimer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("manas")


def vram_bytes() -> int | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        total = 0
        for index in range(pynvml.nvmlDeviceGetCount()):
            total += pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(index)).used
        return total
    except Exception as exc:
        log.warning("VRAM telemetry unavailable: %s", exc)
        return None


async def run() -> None:
    knowledge = KnowledgeBase.load(ROOT / "data" / "knowledge")
    stt = MoonshineSTT(ROOT / "models" / "moonshine")
    qwen_file = next(
        (path for path in (ROOT / "models" / "qwen").glob("*.gguf")
         if path.name.lower().endswith("q4_k_m.gguf")),
        None,
    )
    if qwen_file is None:
        raise FileNotFoundError(f"No *Q4_K_M.gguf found in {ROOT / 'models' / 'qwen'}")
    llm = QwenLLM(qwen_file, system_prompt=knowledge.system_prompt())
    tts = KokoroTTS(ROOT / "models" / "kokoro")
    log.info("Pre-warming STT, LLM, and TTS")
    stt.warmup()
    llm.warmup()
    tts.warmup()
    used = vram_bytes()
    if used is not None:
        log.info("Total visible GPU allocation: %.2f GiB (budget: 4.00 GiB)", used / 2**30)
        if used > 4 * 2**30:
            raise RuntimeError("VRAM budget exceeded; reduce GPU layers or use CPU Kokoro.")

    audio = AudioIO()
    audio.start()
    try:
        while True:
            timer = TurnTimer()
            utterance = await audio.capture_utterance()
            timer.mark_end_of_speech()
            if utterance.size == 0:
                continue
            timer.mark_stt_start()
            text = stt.transcribe(utterance)
            timer.mark_stt_final()
            if not text:
                continue
            log.info("Human: %s", text)
            timer.mark_llm_start()
            first_token_ms = None
            first_audio_ms = None
            first_sentence = True
            for sentence in llm.stream(text, system_prompt=knowledge.system_prompt(text)):
                if first_token_ms is None:
                    timer.mark_llm_first_token()
                    first_token_ms = (time.perf_counter() - timer.timings.llm_start) * 1000
                if first_sentence:
                    timer.mark_first_sentence_ready()
                    first_sentence = False
                if audio.user_is_speaking:
                    audio.flush_playback()
                    break
                timer.mark_tts_start()
                audio.queue_audio(tts.synthesize(sentence))
                timer.mark_tts_first_chunk()
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - timer.timings.tts_start) * 1000
            timer.mark_playback_started()
            timer.log()
    finally:
        audio.stop()


if __name__ == "__main__":
    asyncio.run(run())
