from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import pandas as pd

from config import KB_MAX_CONTEXT_TOKENS, KB_RETRIEVAL_TOP_K

log = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"lang", "topic", "question", "answer"}


@dataclass(frozen=True)
class KnowledgeEntry:
    lang: str
    topic: str
    question: str
    answer: str
    keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def search_text(self) -> str:
        return " ".join((self.question, self.topic, *self.keywords)).lower()


class Retriever(Protocol):
    def retrieve(self, question: str, entries: Sequence[KnowledgeEntry],
                 top_k: int) -> list[KnowledgeEntry]:
        ...


class KeywordRetriever:
    def retrieve(self, question: str, entries: Sequence[KnowledgeEntry],
                 top_k: int) -> list[KnowledgeEntry]:
        terms = set(question.lower().split())
        ranked = sorted(
            entries,
            key=lambda entry: len(terms.intersection(set(entry.search_text.split()))),
            reverse=True,
        )
        return ranked[:top_k]


class KnowledgeBase:
    def __init__(self, folder: Path, max_context_tokens: int = KB_MAX_CONTEXT_TOKENS,
                 top_k: int = KB_RETRIEVAL_TOP_K, retriever: Retriever | None = None) -> None:
        self.folder = Path(folder)
        self.max_context_tokens = max_context_tokens
        self.top_k = top_k
        self.retriever = retriever or KeywordRetriever()
        self.entries: list[KnowledgeEntry] = []
        self.mode = "full"
        self._context = ""
        self._fingerprint: tuple[tuple[str, int, int], ...] = ()

    @classmethod
    def load(cls, folder: Path, **kwargs) -> KnowledgeBase:
        knowledge = cls(folder, **kwargs)
        knowledge.reload()
        return knowledge

    def reload(self) -> None:
        entries: list[KnowledgeEntry] = []
        seen: set[tuple[str, str, str]] = set()
        for path in sorted(self.folder.glob("*.csv")):
            try:
                frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                                    keep_default_na=False)
                missing = REQUIRED_COLUMNS.difference(frame.columns)
                if missing:
                    raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
                for row in frame.to_dict("records"):
                    lang = str(row["lang"]).strip().lower()
                    topic = str(row["topic"]).strip()
                    question = str(row["question"]).strip()
                    answer = str(row["answer"]).strip()
                    if lang != "en" or not question or not answer:
                        continue
                    key = (topic, question, answer)
                    if key in seen:
                        continue
                    seen.add(key)
                    raw_keywords = str(row.get("keywords", "")).strip()
                    keywords = tuple(
                        keyword.lstrip("!").strip()
                        for keyword in raw_keywords.split("|")
                        if keyword.lstrip("!").strip()
                    )
                    entries.append(KnowledgeEntry(lang, topic, question, answer, keywords))
            except Exception as exc:
                log.warning("Skipping knowledge file %s: %s", path, exc)
        self.entries = entries
        self._context = self._format(entries)
        self.mode = "full" if self.estimate_tokens(self._context) <= self.max_context_tokens else "retrieval"
        self._fingerprint = self._file_fingerprint()
        log.info("Knowledge base mode=%s, entries=%d, estimated_tokens=%d",
                 self.mode, len(self.entries), self.estimate_tokens(self._context))

    def reload_if_changed(self) -> bool:
        current = self._file_fingerprint()
        if current != self._fingerprint:
            self.reload()
            return True
        return False

    def build_context(self, question: str | None = None) -> str:
        self.reload_if_changed()
        if self.mode == "full" or not question:
            return self._context
        selected = self.retriever.retrieve(question, self.entries, self.top_k)
        return self._format(selected)

    def estimate_tokens(self, text: str | None = None) -> int:
        return len(self._context if text is None else text) // 4

    def system_prompt(self, question: str | None = None) -> str:
        return (
            "You are Manas, an embodied robot assistant. Keep responses natural, "
            "spoken-style, punchy, and under 2 sentences unless asked for detail. "
            "No markdown or emojis. You are also the voice assistant for M CAD Solutions. "
            "Answer ONLY using the knowledge base below. If the answer is not in it, "
            "say you don't have that information and suggest contacting the institute. "
            "Never invent fees, dates, phone numbers or placement figures. "
            "Replies are spoken aloud: keep them short and conversational (1-3 sentences), "
            "with no markdown, bullets, emojis or URLs read out. Answer in English only, "
            "even if the user speaks another language. Keep the exact wording of numbers, "
            "phone numbers and emails from the knowledge base. Some answers are spelled "
            'out for TTS (for example "U R D F", "X M L"); keep that spelling when quoting them.\n\n'
            f"<knowledge_base>\n{self.build_context(question)}\n</knowledge_base>"
        )

    def _format(self, entries: Sequence[KnowledgeEntry]) -> str:
        groups: dict[str, list[KnowledgeEntry]] = {}
        for entry in entries:
            groups.setdefault(entry.topic, []).append(entry)
        blocks = []
        for topic, topic_entries in groups.items():
            lines = [f"[topic: {topic}]"]
            for entry in topic_entries:
                lines.extend((f"Q: {entry.question}", f"A: {entry.answer}"))
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _file_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        return tuple(sorted((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                            for path in self.folder.glob("*.csv") if path.is_file()))
