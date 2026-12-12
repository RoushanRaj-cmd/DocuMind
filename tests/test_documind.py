"""Unit tests for DocuMind RAG helpers, layout extraction, rate limiting, and audio synthesis."""

import asyncio
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from modules.audio import VOICE_ALEX, VOICE_JAMIE, generate_audio_file, parse_dialogue_script
from modules.ingestion import resolve_ingestion_mode
from modules.layout_extractor.cli import build_parser
from modules.layout_extractor.document_structurer import structure_document
from modules.layout_extractor.html_renderer import render_to_html
from modules.layout_extractor.pdf_extractor import (
    create_element_refs,
    group_by_page,
    is_text_inside_detection,
    merge_bboxes,
)
from modules.layout_extractor.pipeline import structured_doc_to_markdown
from modules.layout_extractor.text_cleaner import clean_text, merge_paragraphs
from modules.layout_extractor.yolo_segmentation import boxes_overlap, point_inside_mask
from modules.notebook_utils import (
    generate_briefing,
    generate_podcast_script,
    generate_suggested_questions,
    parse_suggested_questions,
)
from utils.exceptions import AudioGenerationError, IngestionError, log_exceptions
from utils.rate_limiter import RateLimiter


class _FakeQueryEngine:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts = []

    def query(self, prompt: str):
        self.prompts.append(prompt)
        return SimpleNamespace(response=self.reply)


def test_parse_dialogue_script():
    script = """
    Intro narration ignored
    Alex: How does dense retrieval reduce hallucinations?
    Jamie: It grounds each answer in retrieved chunks from ChromaDB.
    Alex:
    """
    turns = parse_dialogue_script(script)
    assert turns == [
        ("Alex", VOICE_ALEX, "How does dense retrieval reduce hallucinations?"),
        ("Jamie", VOICE_JAMIE, "It grounds each answer in retrieved chunks from ChromaDB."),
    ]


def test_parse_suggested_questions_strips_bullets_and_caps_count():
    raw = """
    1. What dataset was evaluated?
    - How does latency scale with chunk size?
    * What are the main failure modes?
    4. Should this fourth question be dropped?
    Not a question line
    """
    questions = parse_suggested_questions(raw, max_questions=3)
    assert questions == [
        "What dataset was evaluated?",
        "How does latency scale with chunk size?",
        "What are the main failure modes?",
    ]


def test_notebook_generators_use_query_engine():
    engine = _FakeQueryEngine("1. Question one?\n2. Question two?")
    assert "Question one?" in generate_briefing(engine)
    assert generate_suggested_questions(engine) == ["Question one?", "Question two?"]
    assert "Question one?" in generate_podcast_script(engine)
    assert len(engine.prompts) == 3


def test_rate_limiter_enforces_sliding_window():
    limiter = RateLimiter(max_requests=2, window_seconds=10)
    assert limiter.allow("sess-1", now=100.0) is True
    assert limiter.allow("sess-1", now=102.0) is True
    assert limiter.allow("sess-1", now=105.0) is False
    assert limiter.allow("sess-1", now=111.0) is True
    assert limiter.allow("sess-2", now=105.0) is True


def test_generate_audio_file_with_mock_edge_tts(tmp_path, monkeypatch):
    class _FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            self.text = text
            self.voice = voice

        async def stream(self):
            yield {"type": "audio", "data": f"[{self.voice}:{self.text}]".encode()}

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=_FakeCommunicate))

    out = tmp_path / "overview.mp3"
    result = asyncio.run(generate_audio_file("Alex: Hello.\nJamie: Welcome.", str(out)))
    assert result == str(out)
    payload = out.read_bytes()
    assert b"en-US-GuyNeural:Hello." in payload
    assert b"en-US-AriaNeural:Welcome." in payload


def test_generate_audio_file_rejects_empty_script(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace())
    with pytest.raises(AudioGenerationError):
        asyncio.run(generate_audio_file("No speakers here", str(tmp_path / "x.mp3")))


def test_log_exceptions_preserves_original_error():
    @log_exceptions
    def boom():
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        boom()


def test_yolo_mask_suppression_and_geometry():
    mask = np.zeros((200, 200), dtype=bool)
    mask[40:120, 40:120] = True
    det = {
        "page": 0,
        "type": "equation",
        "bbox_pdf": [20.0, 20.0, 60.0, 60.0],
        "mask_pixel": mask,
        "zoom": 2.0,
        "path": "assets/extracted/equations/p1_equation_0.png",
        "element_id": "p1_equation_0",
    }

    assert boxes_overlap((25, 25, 35, 35), det["bbox_pdf"]) is True
    assert boxes_overlap((100, 100, 120, 120), det["bbox_pdf"]) is False
    assert point_inside_mask((30, 30, 50, 50), mask, zoom=2.0) is True
    assert is_text_inside_detection((30, 30, 50, 50), [det]) is True
    assert is_text_inside_detection((70, 70, 90, 90), [det]) is False
    assert merge_bboxes((10, 20, 30, 40), (5, 25, 50, 35)) == (5, 20, 50, 40)
    assert list(group_by_page([det]).keys()) == [0]
    assert create_element_refs([det])[0]["element_id"] == "p1_equation_0"


def test_layout_structuring_markdown_and_html(tmp_path):
    cleaned = clean_text("NCERT Science 10 Reprint 2024-25  Chemical  reac-\ntions")
    assert "NCERT" not in cleaned
    assert "reactions" in cleaned
    assert merge_paragraphs(["Starts here", "ends here.", "Next."]) == [
        "Starts here ends here.",
        "Next.",
    ]

    pages = [
        {
            "page": 1,
            "content": [
                {"type": "paragraph", "text": "1.1 Chemical Equations", "y": 10},
                {"type": "paragraph", "text": "Mass is conserved across reactions.", "y": 30},
                {
                    "type": "element_ref",
                    "element_type": "equation",
                    "element_id": "p1_equation_0",
                    "path": "assets/extracted/equations/p1_equation_0.png",
                    "y": 50,
                },
            ],
        }
    ]
    doc = structure_document(pages, "Chemical Reactions")
    md = structured_doc_to_markdown(doc)
    assert "# Chemical Reactions" in md
    assert "Mass is conserved across reactions." in md
    assert "[EQUATION: p1_equation_0]" in md

    html_out = tmp_path / "preview.html"
    render_to_html(doc, html_out)
    assert "p1_equation_0" in html_out.read_text(encoding="utf-8")


def test_dual_mode_ingestion_resolution(tmp_path):
    fake_weights = tmp_path / "best.pt"
    fake_weights.write_bytes(b"weights")

    assert resolve_ingestion_mode("auto", str(fake_weights), "cloud-key") == "layout"
    assert resolve_ingestion_mode("auto", "", "cloud-key") == "llamaparse"
    assert resolve_ingestion_mode("auto", "", "") == "layout"
    assert resolve_ingestion_mode("llamaparse", str(fake_weights), "") == "llamaparse"

    with pytest.raises(IngestionError):
        resolve_ingestion_mode("invalid_mode")

    args = build_parser().parse_args(["--pdf", "book.pdf", "--html"])
    assert args.pdf == "book.pdf"
    assert args.html is True


def test_chapter_and_title_case_section_detection():
    pages = [
        {
            "page": 1,
            "content": [
                {"type": "paragraph", "text": "Chapter 1: Introduction to AI", "y": 10},
                {"type": "paragraph", "text": "1.1 Overview of Retrieval Systems", "y": 30},
                {"type": "paragraph", "text": "Dense retrieval grounds LLM outputs.", "y": 50},
            ],
        }
    ]
    doc = structure_document(pages, "AI Handbook")
    assert len(doc["chapters"]) == 1
    assert doc["chapters"][0]["chapter_id"] == "1"
    sections = doc["chapters"][0]["sections"]
    assert any("1.1 Overview of Retrieval Systems" in s["section_title"] for s in sections)


def test_ensure_sqlite_schema_creates_chainlit_tables(tmp_path):
    import sqlite3

    from utils.db_init import ensure_sqlite_schema

    db_file = tmp_path / "chainlit.db"
    ensure_sqlite_schema(f"sqlite+aiosqlite:///{db_file}")
    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {"users", "threads", "steps", "elements", "feedbacks"}.issubset(tables)
