"""Chainlit web application entry point for DocuMind."""

import os
from pathlib import Path

import chainlit as cl
import chainlit.data as cl_data
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from dotenv import load_dotenv

from modules.audio import generate_audio_file
from modules.ingestion import load_document
from modules.notebook_utils import (
    generate_briefing,
    generate_podcast_script,
    generate_suggested_questions,
)
from modules.rag import create_query_engine
from utils.db_init import ensure_sqlite_schema
from utils.exceptions import async_log_exceptions
from utils.logger import setup_logger
from utils.rate_limiter import RateLimiter

load_dotenv()

DATA_DIR = Path("data")
UPLOAD_DIR = Path("assets")
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{DATA_DIR / 'chainlit.db'}")
ensure_sqlite_schema(DATABASE_URL)
cl_data._data_layer = SQLAlchemyDataLayer(conninfo=DATABASE_URL)

rate_limiter = RateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "20")),
    window_seconds=int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
    redis_url=os.getenv("REDIS_URL"),
)

logger = setup_logger(__name__)


@cl.on_chat_start
@async_log_exceptions
async def start():
    """Handle initial PDF upload, indexing, briefing generation, and suggested actions."""
    files = None
    while files is None:
        files = await cl.AskFileMessage(
            content="Upload a PDF document (up to 20 MB) to start analysis.",
            accept=["application/pdf"],
            max_size_mb=20,
            timeout=180,
        ).send()

    uploaded = files[0]
    safe_name = os.path.basename(uploaded.name)
    logger.info("Processing uploaded file: %s", safe_name)

    status_msg = cl.Message(content=f"Indexing `{safe_name}`...")
    await status_msg.send()

    file_path = UPLOAD_DIR / safe_name
    file_path.write_bytes(Path(uploaded.path).read_bytes())

    documents = await cl.make_async(load_document)(str(file_path))
    query_engine = await cl.make_async(create_query_engine)(documents)
    cl.user_session.set("query_engine", query_engine)

    status_msg.content = "Generating briefing document..."
    await status_msg.update()

    briefing_text = await cl.make_async(generate_briefing)(query_engine)
    await cl.Message(content=briefing_text).send()

    questions = await cl.make_async(generate_suggested_questions)(query_engine)
    actions = [cl.Action(name="question", value=q, label=q) for q in questions]
    actions.append(cl.Action(name="podcast", value="generate", label="Generate Audio Overview"))
    await cl.Message(content="**Suggested Actions:**", actions=actions).send()


@cl.action_callback("question")
@async_log_exceptions
async def on_action(action):
    await on_message(cl.Message(content=action.value))


@cl.action_callback("podcast")
@async_log_exceptions
async def generate_podcast(action):
    query_engine = cl.user_session.get("query_engine")
    if query_engine is None:
        await cl.Message(content="Upload a PDF first before generating an audio overview.").send()
        return

    msg = cl.Message(content="Scripting and synthesizing audio overview...")
    await msg.send()

    script = await cl.make_async(generate_podcast_script)(query_engine)
    session_id = cl.user_session.get("id") or "default"
    output_path = str(UPLOAD_DIR / f"podcast_{session_id}.mp3")
    await generate_audio_file(script, output_path)

    msg.content = "**Audio Overview Ready:**"
    msg.elements = [cl.Audio(name="DocuMind Audio Overview", path=output_path, display="inline")]
    await msg.update()


@cl.on_message
@async_log_exceptions
async def on_message(message: cl.Message):
    session_key = str(cl.user_session.get("id") or "anonymous")
    if not rate_limiter.allow(session_key):
        await cl.Message(
            content="Rate limit reached. Wait a moment before sending another query."
        ).send()
        return

    query_engine = cl.user_session.get("query_engine")
    if query_engine is None:
        await cl.Message(
            content="No document is indexed yet. Start a new chat and upload a PDF."
        ).send()
        return

    response = await cl.make_async(query_engine.query)(message.content)

    source_elements = []
    source_names = []
    if getattr(response, "source_nodes", None):
        for idx, node in enumerate(response.source_nodes, start=1):
            source_name = f"Source {idx}"
            source_elements.append(cl.Text(name=source_name, content=node.text, display="side"))
            source_names.append(source_name)

    if source_names:
        answer = f"{response.response}\n\n**Citations:**\n" + " ".join(source_names)
    else:
        answer = response.response

    await cl.Message(content=answer, elements=source_elements).send()
