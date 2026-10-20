#!/usr/bin/env bash
set -euo pipefail

ROOT="${MANAS_ROOT:-$HOME/manasai}"

export HF_HOME="$ROOT/cache/huggingface"
export TORCH_HOME="$ROOT/cache/torch"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export TMPDIR="$ROOT/cache/temp"
export TEMP="$ROOT/cache/temp"
export TMP="$ROOT/cache/temp"
export OLLAMA_MODELS="$ROOT/models/ollama"

mkdir -p \
  "$ROOT/models/moonshine" \
  "$ROOT/models/qwen" \
  "$ROOT/models/kokoro" \
  "$ROOT/models/ollama" \
  "$ROOT/cache/huggingface" \
  "$ROOT/cache/torch" \
  "$ROOT/cache/pip" \
  "$ROOT/cache/temp" \
  "$ROOT/src"

python3 -m venv "$ROOT/.venv"

"$ROOT/.venv/bin/python" -m pip install --upgrade pip \
  --cache-dir "$PIP_CACHE_DIR"

"ROOT/.venv/bin/python" -m pip install \
  --cache-dir "$PIP_CACHE_DIR" \
  numpy \
  sounddevice \
  pynvml \
  onnxruntime \
  huggingface_hub \
  useful-moonshine-onnx \
  kokoro-onnx \
  llama-cpp-python \
  PyQt6 \
  pandas \
  nemo-toolkit[asr] \
  qwen-tts \
  torch \
  torchaudio
