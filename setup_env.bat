@echo off
setlocal EnableExtensions
set "ROOT=E:\codesII\manasai"
set "HF_HOME=%ROOT%\cache\huggingface"
set "TORCH_HOME=%ROOT%\cache\torch"
set "PIP_CACHE_DIR=%ROOT%\cache\pip"
set "TMPDIR=%ROOT%\cache\temp"
set "TEMP=%ROOT%\cache\temp"
set "TMP=%ROOT%\cache\temp"
set "OLLAMA_MODELS=%ROOT%\models\ollama"

for %%D in ("%ROOT%\models\moonshine" "%ROOT%\models\qwen" "%ROOT%\models\kokoro" "%ROOT%\models\ollama" "%ROOT%\cache\huggingface" "%ROOT%\cache\torch" "%ROOT%\cache\pip" "%ROOT%\cache\temp" "%ROOT%\src") do if not exist "%%~D" mkdir "%%~D"
if not exist "%ROOT%\.venv\Scripts\python.exe" py -3 -m venv "%ROOT%\.venv"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
"%PYTHON%" -m pip install --upgrade pip --cache-dir "%PIP_CACHE_DIR%"
"%PYTHON%" -m pip install --cache-dir "%PIP_CACHE_DIR%" numpy sounddevice pynvml onnxruntime huggingface_hub useful-moonshine-onnx kokoro-onnx llama-cpp-python

if "%MANAS_MOONSHINE_REPO%"=="" set "MANAS_MOONSHINE_REPO=UsefulSensors/moonshine"
if "%MANAS_QWEN_REPO%"=="" set "MANAS_QWEN_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF"
"%PYTHON%" -m huggingface_hub download "%MANAS_MOONSHINE_REPO%" --include "onnx/merged/tiny/float/*.onnx" --local-dir "%ROOT%\models\moonshine" --cache-dir "%HF_HOME%"
"%PYTHON%" -c "from pathlib import Path; import shutil; r=Path(r'%ROOT%\\models\\moonshine'); [shutil.copy2(p, r/p.name) for p in r.rglob('*.onnx') if p.parent != r]"
"%PYTHON%" -m huggingface_hub download "%MANAS_QWEN_REPO%" --include "*Q4_K_M.gguf" --local-dir "%ROOT%\models\qwen" --cache-dir "%HF_HOME%"
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx' -OutFile '%ROOT%\models\kokoro\kokoro-v1.0.onnx'"
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin' -OutFile '%ROOT%\models\kokoro\voices-v1.0.bin'"
echo Environment ready under %ROOT%
endlocal
