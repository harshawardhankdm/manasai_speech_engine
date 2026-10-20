#!/usr/bin/env python3
"""
Latency benchmark script for Manas voice assistant.
Measures end-to-end latency and per-stage breakdown.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("MANAS_ROOT", Path(__file__).parent)).resolve()
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))

from config import STT_PROVIDER, TTS_PROVIDER, LATENCY_LOGGING
from audio_io import AudioIO, AudioConfig
from core.knowledge import KnowledgeBase
from llm_qwen import QwenLLM
from stt_factory import create_stt
from tts_factory import create_tts
from vad_silero import SileroVAD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("manas.benchmark")


async def run_benchmark(
    num_turns: int = 5,
    test_audio_duration: float = 2.0,
) -> dict:
    log.info("Starting latency benchmark: STT=%s, TTS=%s", STT_PROVIDER, TTS_PROVIDER)

    knowledge = KnowledgeBase.load(ROOT / "data" / "knowledge")

    # STT
    stt = create_stt(
        ROOT / "models" / "moonshine",
        model_name="nvidia/parakeet-tdt-0.6b-v2",
        device="cuda",
        precision="fp16",
    )

    # VAD for Parakeet
    vad = None
    if STT_PROVIDER.lower() == "parakeet":
        vad = SileroVAD(sample_rate=stt.sample_rate, silence_ms=500, pre_roll_ms=300, chunk_ms=96, device="cuda")
        vad.load()

    # LLM
    qwen_file = next(
        (p for p in (ROOT / "models" / "qwen").glob("*.gguf")
         if p.name.lower().endswith("q4_k_m.gguf")),
        None,
    )
    if qwen_file is None:
        raise FileNotFoundError("No Q4_K_M model found")
    llm = QwenLLM(qwen_file, system_prompt=knowledge.system_prompt(), max_tokens=160)

    # TTS
    tts = create_tts(
        ROOT / "models" / "kokoro",
        voice="ryan" if TTS_PROVIDER == "qwen" else "am_michael",
        model_variant="0.6B",
        device="cuda",
        precision="bf16",
    )

    log.info("Warming up...")
    stt.warmup()
    llm.warmup()
    tts.warmup()
    log.info("Warmup complete")

    # Generate test audio (sine wave)
    import numpy as np
    sample_rate = stt.sample_rate
    test_audio = np.sin(2 * np.pi * 440 * np.arange(int(sample_rate * test_audio_duration)) / sample_rate).astype(np.float32) * 0.1

    results = {
        "stt": [],
        "llm_ttft": [],
        "llm_sentence": [],
        "tts": [],
        "total": [],
    }

    for i in range(num_turns):
        log.info("Turn %d/%d", i + 1, num_turns)

        # STT
        stt_start = time.perf_counter()
        text = stt.transcribe(test_audio)
        stt_ms = (time.perf_counter() - stt_start) * 1000
        results["stt"].append(stt_ms)
        log.info("  STT: %.1f ms -> '%s'", stt_ms, text[:50])

        if not text:
            continue

        # LLM first token
        llm_start = time.perf_counter()
        first_token_time = None
        first_sentence_time = None
        first_sentence = True

        for sentence in llm.stream(text, system_prompt=knowledge.system_prompt(text)):
            if first_token_time is None:
                first_token_time = time.perf_counter()
                results["llm_ttft"].append((first_token_time - llm_start) * 1000)

            if first_sentence:
                first_sentence_time = time.perf_counter()
                results["llm_sentence"].append((first_sentence_time - first_token_time) * 1000)
                first_sentence = False

            # TTS
            tts_start = time.perf_counter()
            _ = tts.synthesize(sentence)
            tts_ms = (time.perf_counter() - tts_start) * 1000
            results["tts"].append(tts_ms)
            break  # Only measure first sentence

        total_ms = (time.perf_counter() - stt_start) * 1000
        results["total"].append(total_ms)

    # Summary
    def avg(lst):
        return sum(lst) / len(lst) if lst else 0

    log.info("=" * 60)
    log.info("LATENCY BENCHMARK RESULTS (%d turns)", num_turns)
    log.info("=" * 60)
    log.info("STT (final):        %.1f ms", avg(results["stt"]))
    log.info("LLM TTFT:           %.1f ms", avg(results["llm_ttft"]))
    log.info("LLM first sentence: %.1f ms", avg(results["llm_sentence"]))
    log.info("TTS (first sent):   %.1f ms", avg(results["tts"]))
    log.info("Total (e2e):        %.1f ms", avg(results["total"]))
    log.info("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manas latency benchmark")
    parser.add_argument("--turns", type=int, default=5, help="Number of benchmark turns")
    parser.add_argument("--duration", type=float, default=2.0, help="Test audio duration (seconds)")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.turns, args.duration))