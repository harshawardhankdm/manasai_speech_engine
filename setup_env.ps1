$ErrorActionPreference = "Stop"

$Root = "E:\codesII\manasai"
$env:HF_HOME = "$Root\cache\huggingface"
$env:TORCH_HOME = "$Root\cache\torch"
$env:PIP_CACHE_DIR = "$Root\cache\pip"
$env:TMPDIR = "$Root\cache\temp"
$env:TEMP = "$Root\cache\temp"
$env:TMP = "$Root\cache\temp"
$env:OLLAMA_MODELS = "$Root\models\ollama"

$directories = @(
    "$Root\models\moonshine",
    "$Root\models\qwen",
    "$Root\models\kokoro",
    "$Root\models\ollama",
    "$Root\cache\huggingface",
    "$Root\cache\torch",
    "$Root\cache\pip",
    "$Root\cache\temp",
    "$Root\src"
)
$directories | ForEach-Object { New-Item -ItemType Directory -Path $_ -Force | Out-Null }

if (-not (Test-Path -LiteralPath "$Root\.venv\Scripts\python.exe")) {
    & py -3 -m venv "$Root\.venv"
}

$python = "$Root\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip --cache-dir $env:PIP_CACHE_DIR
& $python -m pip install --cache-dir $env:PIP_CACHE_DIR `
    numpy sounddevice pynvml onnxruntime huggingface_hub `
    useful-moonshine-onnx kokoro-onnx llama-cpp-python

# Downloads are written directly to E:. Set MANAS_QWEN_REPO and MANAS_KOKORO_REPO
# when using a mirror or an internally approved model repository.
$moonshineRepo = if ($env:MANAS_MOONSHINE_REPO) { $env:MANAS_MOONSHINE_REPO } else { "UsefulSensors/moonshine" }
$qwenRepo = if ($env:MANAS_QWEN_REPO) { $env:MANAS_QWEN_REPO } else { "Qwen/Qwen2.5-3B-Instruct-GGUF" }

& $python -m huggingface_hub download $moonshineRepo --include "onnx/merged/tiny/float/*.onnx" --local-dir "$Root\models\moonshine" --cache-dir $env:HF_HOME
Get-ChildItem -LiteralPath "$Root\models\moonshine" -Recurse -Filter "*.onnx" | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination "$Root\models\moonshine\$($_.Name)" -Force
}
& $python -m huggingface_hub download $qwenRepo --include "*Q4_K_M.gguf" --local-dir "$Root\models\qwen" --cache-dir $env:HF_HOME
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx" -OutFile "$Root\models\kokoro\kokoro-v1.0.onnx"
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin" -OutFile "$Root\models\kokoro\voices-v1.0.bin"

Write-Host "Environment ready under $Root"
Write-Host "HF_HOME=$env:HF_HOME"
Write-Host "PIP_CACHE_DIR=$env:PIP_CACHE_DIR"
Write-Host "TEMP=$env:TEMP"
