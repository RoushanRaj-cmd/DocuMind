import os
from dotenv import load_dotenv
from utils.logger import setup_logger
from utils.exceptions import log_exceptions

logger = setup_logger(__name__)

load_dotenv()
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader

@log_exceptions
def load_document(file_path):
    """
    Parses a document (PDF) into Markdown text.
    Optimized for research papers with columns and tables.
    """
    logger.info(f"📄 Processing: {file_path}")
    parser = LlamaParse(
        result_type="markdown",
        verbose=True,
        language="en"
    )

    file_extractor = {".pdf": parser}
    reader = SimpleDirectoryReader(
        input_files=[file_path],
        file_extractor=file_extractor
    )
    documents = reader.load_data()
    logger.info(f"✅ Successfully parsed {len(documents)} pages.")
    return documents

if __name__ == "__main__":
    docs = load_document("modules/test.pdf")
    print(docs[0].text[:500])