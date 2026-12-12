"""Asynchronous two-host podcast audio synthesis using Edge-TTS."""

from pathlib import Path
from typing import List, Tuple

from utils.exceptions import AudioGenerationError, async_log_exceptions
from utils.logger import setup_logger

logger = setup_logger(__name__)

VOICE_ALEX = "en-US-GuyNeural"
VOICE_JAMIE = "en-US-AriaNeural"


def parse_dialogue_script(script_text: str) -> List[Tuple[str, str, str]]:
    """Extract (speaker, voice_id, text) turns from an 'Alex: ... / Jamie: ...' script."""
    turns: List[Tuple[str, str, str]] = []
    for raw_line in script_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Alex:"):
            spoken = line[len("Alex:") :].strip()
            if spoken:
                turns.append(("Alex", VOICE_ALEX, spoken))
        elif line.startswith("Jamie:"):
            spoken = line[len("Jamie:") :].strip()
            if spoken:
                turns.append(("Jamie", VOICE_JAMIE, spoken))
    return turns


@async_log_exceptions
async def generate_audio_file(script_text: str, output_file: str = "podcast.mp3") -> str:
    """Synthesize a two-voice MP3 overview from a structured dialogue script."""
    import edge_tts

    turns = parse_dialogue_script(script_text)
    if not turns:
        raise AudioGenerationError("No valid 'Alex:' or 'Jamie:' dialogue lines found in script.")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Synthesizing %d dialogue turns to %s", len(turns), out_path)

    with out_path.open("wb") as handle:
        for _, voice, text in turns:
            communicate = edge_tts.Communicate(text, voice)
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    handle.write(chunk["data"])

    logger.info("Audio generation complete: %s", out_path)
    return str(out_path)
