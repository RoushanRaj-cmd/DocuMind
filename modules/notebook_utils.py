"""Document briefing, follow-up question, and podcast script generators."""

import re
from typing import List

from utils.exceptions import log_exceptions
from utils.logger import setup_logger

logger = setup_logger(__name__)

_BULLET_PREFIX = re.compile(r"^[\-\*\d\.\)\s]+")


def parse_suggested_questions(raw_text: str, max_questions: int = 3) -> List[str]:
    """Extract clean follow-up questions from newline-separated LLM output."""
    questions: List[str] = []
    for line in raw_text.strip().splitlines():
        cleaned = _BULLET_PREFIX.sub("", line.strip()).strip()
        if cleaned and "?" in cleaned:
            questions.append(cleaned)
        if len(questions) >= max_questions:
            break
    return questions


@log_exceptions
def generate_briefing(query_engine) -> str:
    """Generate a structured executive briefing from the indexed document."""
    logger.info("Generating briefing document...")
    prompt = (
        "Analyze the provided document and generate a structured briefing "
        "using the following format strictly:\n"
        "## Executive Summary\n"
        "[Provide a concise 3-sentence summary]\n\n"
        "## Key Insights\n"
        "- [Insight 1]\n"
        "- [Insight 2]\n"
        "- [Insight 3]\n\n"
        "## Critical Data/Methodology\n"
        "[Mention specific models, numbers, or techniques used]"
    )
    response = query_engine.query(prompt)
    return response.response


@log_exceptions
def generate_suggested_questions(query_engine, max_questions: int = 3) -> List[str]:
    """Generate up to max_questions follow-up prompts grounded in the document."""
    logger.info("Generating suggested questions...")
    prompt = (
        f"Based on the document, suggest {max_questions} specific questions "
        "a reader might ask to explore key claims or methodology. "
        "Return ONLY the questions, separated by newlines."
    )
    response = query_engine.query(prompt)
    return parse_suggested_questions(response.response, max_questions=max_questions)


@log_exceptions
def generate_podcast_script(query_engine) -> str:
    """Generate a 2-minute conversational dialogue between two hosts."""
    logger.info("Generating podcast script...")
    prompt = (
        "Turn the key findings of this document into a 2-minute engaging podcast script "
        "between two hosts, 'Alex' (skeptical/curious) and 'Jamie' (expert/analytical). "
        "Focus on why the findings matter. Strictly use this format:\n"
        "Alex: [Line]\n"
        "Jamie: [Line]\n"
        "Alex: [Line]"
    )
    response = query_engine.query(prompt)
    return response.response
