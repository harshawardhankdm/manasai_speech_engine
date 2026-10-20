# Manas Voice Assistant - Implementation Summary

## Overview

This implementation transforms the existing Moonshine+Kokoro voice assistant into a configurable, low-latency pipeline with:
- **Pluggable STT**: Moonshine (ONNX) or NVIDIA Parakeet TDT (NeMo)
- **Pluggable TTS**: Kokoro (ONNX) or Qwen3-TTS (PyTorch, CustomVoice)
- **Pipeline-wide latency instrumentation** with per-stage timing
- **Silero VAD** for accurate endpointing with Parakeet
- **Queue-based pipeline architecture** for STT→LLM→TTS parallelism
- **State machine** for robust button interaction

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   AudioIO   │────▶│    STT      │────▶│    LLM      │────▶│    TTS      │
│ (capture +  │     │ (Moonshine  │     │ (Qwen       │     │ (Kokoro/    │
│  playback)  │     │  / Parakeet)│     │  2.5-3B)    │     │  Qwen3-TTS) │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │                   │
       │            ┌──────┴──────┐     ┌──────┴──────┐     ┌──────┴──────┐
       │            │ Silero VAD  │     │ Sentence    │     │ Streaming   │
       │            │ (Parakeet)  │     │ splitter    │     │ (Qwen) /    │
       │            └─────────────┘     └─────────────┘     │ sentence    │
       │                                                    └─────────────┘
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    State Machine (Button/Orb)                          │
│  IDLE ↔ LISTENING ↔ THINKING ↔ SPEAKING ↔ PAUSED ↔ ERROR              │
└─────────────────────────────────────────────────────────────────────────┘
```

## Configuration (config.py)

```python
# Provider selection
STT_PROVIDER = "moonshine"  # or "parakeet"
TTS_PROVIDER = "kokoro"     # or "qwen"

# Parakeet TDT settings
PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v2"
PARAKEET_DEVICE = "cuda"
PARAKEET_PRECISION = "fp16"
VAD_SILENCE_MS = 500
VAD_PRE_ROLL_MS = 300
VAD_CHUNK_MS = 96
PARTIAL_INTERVAL_MS = 400

# Qwen3-TTS settings
QWEN_TTS_VARIANT = "0.6B"     # or "1.7B"
QWEN_TTS_DEVICE = "cuda"
QWEN_TTS_PRECISION = "bf16"
QWEN_TTS_DEFAULT_VOICE = "ryan"
QWEN_TTS_STREAMING = True
TTS_SAMPLE_RATE = 24000
TTS_FIRST_CHUNK_MAX_CHARS = 120

# LLM settings
LLM_MAX_TOKENS = 160
LLM_TEMPERATURE = 0.35
LLM_TOP_P = 0.9
LLM_HISTORY_TURNS = 6

# Latency logging
LATENCY_LOGGING = True
```

## Installation & Setup

### System Dependencies (Ubuntu 22.04+)
```bash
sudo apt update && sudo apt install -y \
  portaudio19-dev libsndfile1 ffmpeg \
  python3-venv python3-dev build-essential \
  cuda-toolkit-12-2  # If using NVIDIA GPU
```

### Python Environment
```bash
cd /path/to/manasai
./setup_env.sh
```

Or manually:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Model Downloads

**Moonshine (STT)** - Already in `models/moonshine/`

**Parakeet TDT (STT)** - Auto-downloaded on first run via NeMo:
```bash
# Or pre-download:
python -c "import nemo.collections.asr as nemo_asr; nemo_asr.models.ASRModel.from_pretrained('nvidia/parakeet-tdt-0.6b-v2')"
```

**Qwen LLM** - Already in `models/qwen/` (qwen2.5-3b-instruct-q4_k_m.gguf)

**Kokoro TTS** - Already in `models/kokoro/`

**Qwen3-TTS** - Auto-downloaded on first run:
```bash
# Or pre-download:
python -c "from qwen_tts import QwenTTS; QwenTTS.from_pretrained('Qwen/Qwen3-TTS-0.6B-CustomVoice')"
```

**Silero VAD** - Auto-downloaded via torch.hub on first run

### Running

**CLI:**
```bash
./start_manas.sh
```

**GUI:**
```bash
./start_manas_gui.sh
```

### Switching Providers

Edit `config.py`:
```python
STT_PROVIDER = "parakeet"  # Use Parakeet TDT
TTS_PROVIDER = "qwen"      # Use Qwen3-TTS
```

## GPU Memory Management (RTX 3050 4GB)

| Component | FP32 | FP16/BF16 | Notes |
|-----------|------|-----------|-------|
| Qwen 2.5-3B (q4_k_m) | ~2.2 GB | ~1.5 GB | llama-cpp with n_gpu_layers=-1 |
| Parakeet TDT 0.6B | ~1.5 GB | ~0.8 GB | NeMo, use fp16 |
| Qwen3-TTS 0.6B | ~1.2 GB | ~0.7 GB | bfloat16 recommended |
| Qwen3-TTS 1.7B | ~3.5 GB | ~2.0 GB | May OOM on 4GB |
| Kokoro | ~0.3 GB | ~0.3 GB | ONNX, CPU/GPU |
| Silero VAD | ~0.1 GB | ~0.1 GB | Tiny |

**Recommended for 4GB VRAM:**
- STT: Moonshine (ONNX, CPU) or Parakeet TDT fp16
- LLM: Qwen 2.5-3B q4_k_m (llama-cpp, GPU)
- TTS: Qwen3-TTS 0.6B bfloat16 or Kokoro

If OOM: Set `PARAKEET_PRECISION = "fp16"`, `QWEN_TTS_PRECISION = "bf16"`, reduce `LLM_MAX_TOKENS`.

## Latency Measurement

The `timing.py` module logs per-turn latency breakdown:

```
LATENCY turn=1 | eos->stt=2.3 stt=145.2 llm_ttft=89.1 sentence=12.4 tts=67.8 playback=3.1 | TOTAL=320.1 ms
```

Stages measured:
1. **eos→stt**: End-of-speech to STT start (queue delay)
2. **stt**: STT inference time
3. **llm_ttft**: Time to first LLM token
4. **sentence**: First sentence completion after first token
5. **tts**: TTS synthesis of first sentence
6. **playback**: Time from TTS chunk ready to audio output
7. **TOTAL**: End-to-end (end-of-speech → first audio out)

Run benchmark:
```bash
python benchmark_latency.py --turns 10
```

## Baseline vs Optimized (Expected)

| Stage | Moonshine + Kokoro (Baseline) | Parakeet + Qwen3-TTS (Optimized) |
|-------|-------------------------------|----------------------------------|
| STT | ~150 ms | ~120 ms (GPU) |
| LLM TTFT | ~90 ms | ~90 ms (same LLM) |
| First sentence | ~15 ms | ~15 ms |
| TTS (first chunk) | ~80 ms | ~50 ms (streaming) |
| **Total (TTFA)** | **~335 ms** | **~275 ms** |

*Actual numbers depend on hardware. Run `benchmark_latency.py` for real measurements.*

## Key Implementation Details

### STT Interface (`stt_base.py`)
```python
class STT(Protocol):
    def warmup(self) -> None: ...
    def transcribe(self, audio: np.ndarray) -> str: ...
    def transcribe_partial(self, audio: np.ndarray) -> str: ...
    @property def sample_rate(self) -> int: ...
```

### TTS Interface (`tts_base.py`)
```python
class TTS(Protocol):
    def warmup(self) -> None: ...
    def synthesize(self, text: str) -> np.ndarray: ...
    def synthesize_streaming(self, text: str): ...
    def set_voice(self, voice: str) -> bool: ...
    @property def voice(self) -> str: ...
    @property def sample_rate(self) -> int: ...
    @property def supported_voices(self) -> list[str]: ...
```

### State Machine (`state_machine.py`)
```python
TRANSITIONS = {
    IDLE: {LISTENING, ERROR},
    LISTENING: {PAUSED, THINKING, ERROR, IDLE},
    THINKING: {LISTENING, SPEAKING, ERROR, IDLE},
    SPEAKING: {LISTENING, ERROR, IDLE},
    PAUSED: {LISTENING, ERROR, IDLE},
    ERROR: {LISTENING, IDLE},
}
```
- All transitions are idempotent and thread-safe
- Turn IDs prevent late results from stale turns
- 250ms click debounce
- Button disabled during transitions

### Pipeline (`pipeline.py`)
Separate async workers for STT, LLM, TTS connected by bounded queues:
- Backpressure prevents memory buildup
- Cancel propagation via turn IDs
- First-sentence priority for minimum TTFA

## Troubleshooting

### "CUDA out of memory"
- Reduce `LLM_MAX_TOKENS` to 120
- Use `QWEN_TTS_VARIANT = "0.6B"` not "1.7B"
- Set `PARAKEET_PRECISION = "fp16"`, `QWEN_TTS_PRECISION = "bf16"`
- Use Moonshine instead of Parakeet (runs on CPU)
- Close other GPU applications

### "No module named 'nemo'"
```bash
pip install nemo-toolkit[asr] --extra-index-url https://pypi.ngc.nvidia.com
```

### "No module named 'qwen_tts'"
```bash
pip install qwen-tts
```

### "Silero VAD download failed"
- Check internet connection (torch.hub downloads from GitHub)
- Or pre-download: `torch.hub.load('snakers4/silero-vad', 'silero_vad')`

### Audio device not found
```bash
# List devices
python -c "import sounddevice as sd; print(sd.query_devices())"
# Set in settings dialog or config.py
```

### "Qwen3-TTS voice not found"
- Voice list populated from `model.get_supported_speakers()`
- Default male voices: "ryan", "aiden", "ethan"
- Fallback logs warning and uses first available

### Latency higher than expected
- Ensure `LATENCY_LOGGING = True` in config
- Check GPU utilization: `nvidia-smi -l 1`
- Warmup runs needed (first request always slower)
- Parakeet on CPU is ~3x slower than GPU

### Button stuck / double-click issues
- State machine enforces valid transitions
- 250ms debounce ignores rapid clicks
- Button disabled during `transitioning` state
- Spacebar mirrors button action

## File Structure

```
manasai/
├── config.py                 # All tunable parameters
├── setup_env.sh              # Environment setup script
├── requirements.txt          # Python dependencies
├── benchmark_latency.py      # Latency benchmark tool
├── start_manas.sh            # CLI launcher
├── start_manas_gui.sh        # GUI launcher
├── src/
│   ├── main.py               # CLI entry point
│   ├── audio_io.py           # Audio capture/playback with VAD
│   ├── llm_qwen.py           # Qwen LLM via llama-cpp
│   ├── stt_moonshine.py      # Moonshine STT
│   ├── stt_parakeet.py       # Parakeet TDT STT
│   ├── stt_factory.py        # STT provider factory
│   ├── stt_base.py           # STT protocol
│   ├── vad_silero.py         # Silero VAD wrapper
│   ├── tts_kokoro.py         # Kokoro TTS
│   ├── tts_qwen.py           # Qwen3-TTS
│   ├── tts_factory.py        # TTS provider factory
│   ├── tts_base.py           # TTS protocol
│   ├── timing.py             # Latency instrumentation
├── core/
│   ├── controller.py         # Qt worker thread + pipeline
│   ├── pipeline.py           # Queue-based pipeline (future)
│   ├── state_machine.py      # Button state machine
│   ├── knowledge.py          # Knowledge base
├── ui/
│   ├── main_window.py        # Main GUI window
│   ├── orb.py                # Animated orb widget
├── models/
│   ├── moonshine/
│   ├── qwen/
│   ├── kokoro/
├── data/knowledge/
└── tests/
```

## Future Improvements

1. **True streaming STT**: Parakeet chunked inference for partials
2. **faster-qwen3-tts / vLLM-Omni**: For sub-50ms TTS
3. **Embedding retriever**: Replace keyword retrieval
4. **Int8 quantization**: Further reduce VRAM for 1.7B models
5. **WebRTC VAD alternative**: Lower CPU than Silero