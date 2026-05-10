import chainlit as cl
import os
from modules.ingestion import load_document
from modules.rag import create_query_engine
from modules.notebook_utils import generate_briefing, generate_suggested_questions, generate_podcast_script
from modules.audio import generate_audio_file
from utils.logger import setup_logger
from utils.exceptions import async_log_exceptions
import chainlit.data as cl_data
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

cl_data._data_layer = SQLAlchemyDataLayer(conninfo="sqlite+aiosqlite:///chainlit.db")

logger = setup_logger(__name__)

# Define where to save uploaded files temporarily
UPLOAD_DIR = "assets"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@cl.on_chat_start
@async_log_exceptions
async def start():
    """
    This function runs when the user opens the page.
    """
    # 1. Ask User to Upload a File
    files = None
    while files is None:
        files = await cl.AskFileMessage(
            content="👋 Welcome to DocuMind!\nPlease upload a research paper or insurance document (PDF) to begin analysis.",
            accept=["application/pdf"],
            max_size_mb=20,
            timeout=180
        ).send()

    file = files[0]
    
    # 2. Notify User: Processing Started
    logger.info(f"Processing uploaded file {file.name}")
    msg = cl.Message(content=f"Processing `{file.name}`... This may take a moment.")
    await msg.send()

    # 3. Save file locally
    with open(file.path, "rb") as f:
        file_content = f.read()

    file_path = os.path.join(UPLOAD_DIR, file.name)
    with open(file_path, "wb") as f:
        f.write(file_content)

    # 4. Run Ingestion
    logger.info("Running document ingestion...")
    documents = await cl.make_async(load_document)(file_path)
    
    # 5. Build the Brain
    logger.info("Creating query engine...")
    query_engine = await cl.make_async(create_query_engine)(documents)
    cl.user_session.set("query_engine", query_engine)

    # 6. Generate "NotebookLM" Style Outputs
    # A. Briefing Doc
    msg.content = "📝 Generating Briefing Document..."
    await msg.update()
    
    briefing_text = await cl.make_async(generate_briefing)(query_engine)
    await cl.Message(content=briefing_text).send()

    questions = await cl.make_async(generate_suggested_questions)(query_engine)
    
    actions = [
        cl.Action(name="question", value=q, label=q) 
        for q in questions
    ]
    
    # Podcast Action
    podcast_action = cl.Action(
        name="podcast", 
        value="generate", 
        label="🎧 Generate Audio Overview"
    )
    actions.append(podcast_action)

    await cl.Message(content="**Suggested Actions:**", actions=actions).send()


@cl.action_callback("question")
@async_log_exceptions
async def on_action(action):
    question_text = action.value
    await on_message(cl.Message(content=question_text))


@cl.action_callback("podcast")
@async_log_exceptions
async def generate_podcast(action):
    query_engine = cl.user_session.get("query_engine")
    
    msg = cl.Message(content="🎙️ Scripting and recording podcast... (This takes ~20 seconds)")
    await msg.send()
    
    # 1. Generate Script
    script = await cl.make_async(generate_podcast_script)(query_engine)
    
    # 2. Generate Audio File
    output_path = os.path.join(UPLOAD_DIR, "podcast.mp3")
    await generate_audio_file(script, output_path)
    
    # 3. Send Audio Player
    elements = [
        cl.Audio(name="DocuMind Podcast", path=output_path, display="inline")
    ]
    
    msg.content = "🎧 **Audio Overview Ready:**"
    msg.elements = elements
    await msg.update()


@cl.on_message
@async_log_exceptions
async def on_message(message: cl.Message):
    query_engine = cl.user_session.get("query_engine")
    
    # Query the RAG Brain
    response = await cl.make_async(query_engine.query)(message.content)
    
    source_elements = []
    source_names = []
    
    # Process the sources
    if response.source_nodes:
        for idx, node in enumerate(response.source_nodes):
            source_name = f"Source {idx+1}"
            
            source_elements.append(
                cl.Text(name=source_name, content=node.text, display="side")
            )
            source_names.append(source_name)
    
    if source_names:
        answer_with_citations = f"{response.response}\n\n**Citations:**\n" + " ".join(source_names)
    else:
        answer_with_citations = response.response

    # Send the message
    await cl.Message(
        content=answer_with_citations,
        elements=source_elements
    ).send()