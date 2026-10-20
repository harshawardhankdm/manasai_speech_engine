from pathlib import Path

from core.knowledge import KnowledgeBase


HEADER = "lang,topic,question,answer,keywords,audio_file\n"


def write_csv(path: Path, rows: str) -> None:
    path.write_text(HEADER + rows, encoding="utf-8")


def test_english_rows_and_duplicates_are_kept(tmp_path: Path) -> None:
    write_csv(
        tmp_path / "faq.csv",
        'en,fees,What is the fee?,The fee is 10.,!fee|!cost,fee.wav\n'
        'hi,fees,फीस क्या है?,दस,!,hi.wav\n'
        'en,fees,What is the fee?,The fee is 10.,!fee,fee.wav\n'
        'en,fees,Empty answer?,,,\n',
    )
    knowledge = KnowledgeBase.load(tmp_path)

    assert len(knowledge.entries) == 1
    assert knowledge.entries[0].keywords == ("fee", "cost")
    assert "The fee is 10." in knowledge.build_context()
    assert "दस" not in knowledge.build_context()


def test_reload_picks_up_new_csv(tmp_path: Path) -> None:
    write_csv(tmp_path / "first.csv", "en,a,First question?,First answer?,,\n")
    knowledge = KnowledgeBase.load(tmp_path)
    write_csv(tmp_path / "second.csv", "en,b,Second question?,Second answer?,,\n")

    knowledge.reload()

    assert len(knowledge.entries) == 2
    assert "Second answer?" in knowledge.build_context()


def test_retrieval_mode_when_context_exceeds_limit(tmp_path: Path) -> None:
    write_csv(
        tmp_path / "faq.csv",
        "en,a,Alpha question?,Alpha answer with enough text.,alpha,\n"
        "en,b,Beta question?,Beta answer with enough text.,beta,\n",
    )
    knowledge = KnowledgeBase.load(tmp_path, max_context_tokens=1, top_k=1)

    assert knowledge.mode == "retrieval"
    context = knowledge.build_context("beta")
    assert "Beta answer" in context
    assert "Alpha answer" not in context
