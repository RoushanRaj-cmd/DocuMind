"""Persistent ChromaDB vector store and LlamaIndex + Groq query engine."""

import os

from dotenv import load_dotenv

from utils.exceptions import QueryEngineError, log_exceptions
from utils.logger import setup_logger

logger = setup_logger(__name__)
load_dotenv()

_MODELS_CONFIGURED = False


def configure_models(force: bool = False) -> None:
    """Lazily initialize local HuggingFace embeddings and Groq LLM settings."""
    global _MODELS_CONFIGURED
    if _MODELS_CONFIGURED and not force:
        return

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise QueryEngineError("GROQ_API_KEY is not set. Configure it in .env before querying.")

    from llama_index.core import Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.groq import Groq

    embed_model_name = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    groq_model_name = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")

    logger.info("Loading embedding model: %s", embed_model_name)
    Settings.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)

    logger.info("Configuring Groq LLM: %s", groq_model_name)
    Settings.llm = Groq(model=groq_model_name, api_key=api_key)
    _MODELS_CONFIGURED = True


@log_exceptions
def create_query_engine(
    documents=None,
    collection_name: str = "documind_collection",
    similarity_top_k: int = 3,
):
    """Connect to persistent ChromaDB, optionally index documents, and return a query engine."""
    configure_models()

    import chromadb
    from llama_index.core import VectorStoreIndex
    from llama_index.core.storage import StorageContext
    from llama_index.vector_stores.chroma import ChromaVectorStore

    chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    logger.info("Connecting to persistent ChromaDB at %s", chroma_db_path)

    db = chromadb.PersistentClient(path=chroma_db_path)
    chroma_collection = db.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if documents:
        logger.info("Indexing %d document(s) into ChromaDB.", len(documents))
        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    else:
        logger.info("Loading existing index from ChromaDB.")
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)

    return index.as_query_engine(similarity_top_k=similarity_top_k)
