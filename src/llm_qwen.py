from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Iterator

from config import LLM_CONTEXT_TOKENS, LLM_TEMPERATURE, LLM_TOP_P, LLM_HISTORY_TURNS, LLM_MAX_TOKENS

DEFAULT_SYSTEM_PROMPT = (
    "You are Manas, an embodied robot assistant. Keep responses natural, "
    "spoken-style, punchy, and under 2 sentences unless asked for detail. "
    "No markdown or emojis."
)


class QwenLLM:
    def __init__(
        self,
        model_path: Path,
        n_ctx: int = LLM_CONTEXT_TOKENS,
        n_gpu_layers: int = -1,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError("Install llama-cpp-python in the project virtual environment.") from exc
        self.llm = Llama(
            model_path=str(model_path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers,
            n_batch=256, verbose=False,
        )
        self._history: list[dict[str, str]] = []
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens

    def warmup(self) -> None:
        next(self.stream("Reply with the word ready.", reset=True), "")

    def stream(self, prompt: str, reset: bool = False, system_prompt: str | None = None) -> Iterator[str]:
        if reset:
            self._history.clear()
        messages = [{"role": "system", "content": system_prompt or self.system_prompt}]
        messages.extend(self._history[-LLM_HISTORY_TURNS:])
        messages.append({"role": "user", "content": prompt})
        pieces: "queue.Queue[object]" = queue.Queue()
        done = object()

        def worker() -> None:
            try:
                for item in self.llm.create_chat_completion(
                    messages=messages, stream=True, max_tokens=self.max_tokens,
                    temperature=LLM_TEMPERATURE, top_p=LLM_TOP_P,
                ):
                    pieces.put(item["choices"][0]["delta"].get("content", ""))
            except Exception as exc:
                pieces.put(exc)
            finally:
                pieces.put(done)

        threading.Thread(target=worker, daemon=True).start()
        full: list[str] = []
        clause: list[str] = []
        while True:
            item = pieces.get()
            if item is done:
                break
            if isinstance(item, Exception):
                raise RuntimeError(f"LLM generation failed: {item}") from item
            text = str(item)
            full.append(text)
            clause.append(text)
            joined = "".join(clause)
            if any(joined.endswith(mark) for mark in (".", "!", "?", ";", "\n")):
                yield joined.strip()
                clause.clear()
        if clause and "".join(clause).strip():
            yield "".join(clause).strip()
        answer = "".join(full).strip()
        self._history.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}])
