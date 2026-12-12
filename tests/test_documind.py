"""Unit tests for DocuMind dialogue parsing, rate limiting, prompts, and audio synthesis."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from modules.audio import VOICE_ALEX, VOICE_JAMIE, generate_audio_file, parse_dialogue_script
from modules.notebook_utils import (
    generate_briefing,
    generate_podcast_script,
    generate_suggested_questions,
    parse_suggested_questions,
)
from utils.exceptions import AudioGenerationError, log_exceptions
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
    # After 10s window passes, quota frees up
    assert limiter.allow("sess-1", now=111.0) is True
    # Separate session has independent quota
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
    result = asyncio.run(
        generate_audio_file("Alex: Hello.\nJamie: Welcome.", str(out))
    )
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
