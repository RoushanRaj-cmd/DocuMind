# modules/rag.py
import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from llama_index.core.storage import StorageContext
from utils.logger import setup_logger
from utils.exceptions import log_exceptions

logger = setup_logger(__name__)

# Load environment variables
load_dotenv()

# 1. SETUP: Configure models globally
# Use a smaller, faster embedding model optimized for CPU
logger.info("⚙️ Loading Embedding Model (Local)...")
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Use Groq for the LLM (Fast & Free)
logger.info("⚙️ Connecting to Groq LLM...")
Settings.llm = Groq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

@log_exceptions
def create_query_engine(documents=None):
    """
    Connects to the Persistent ChromaDB.
    If documents are provided, it indexes them.
    If no documents, it just connects to existing data.
    """
    
    # 1. Connect to local Persistent ChromaDB
    chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    logger.info(f"🔌 Connecting to persistent ChromaDB at {chroma_db_path}...")
    
    # Persistent Client connects to the local disk
    db = chromadb.PersistentClient(path=chroma_db_path)
    
    # Get or Create the collection
    chroma_collection = db.get_or_create_collection("documind_collection")
    
    # Set up LlamaIndex storage
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # 2. LOGIC: Index new docs OR Load existing index
    if documents:
        logger.info("🧠 Indexing new documents into Persistent DB...")
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context
        )
    else:
        logger.info("📂 Loading existing Index from Persistent DB...")
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context
        )
        
    return index.as_query_engine(similarity_top_k=3)

if __name__ == "__main__":
    # TEST BLOCK
    from ingestion import load_document
    
    # 1. Load Data
    docs = load_document("modules/test.pdf") # Ensure test.pdf is still there
    
    # 2. Build Brain
    engine = create_query_engine(docs)
    
    # 3. Ask Question
    question = "What is the main advantage of the Transformer model?"
    print(f"\n❓ Asking: {question}")
    response = engine.query(question)
    
    print("\n🤖 Answer:")
    print(response)