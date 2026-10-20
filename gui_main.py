#!/usr/bin/env python3
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MANAS_ROOT", Path(__file__).resolve().parent)).resolve()
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "temp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "temp"))
os.environ.setdefault("TMP", str(ROOT / "cache" / "temp"))
os.environ.setdefault("OLLAMA_MODELS", str(ROOT / "models" / "ollama"))
sys.path.insert(0, str(ROOT / "src"))

from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow

app = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app.exec())
