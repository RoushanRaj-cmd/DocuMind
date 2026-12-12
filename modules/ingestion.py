"""PDF document parsing via LlamaParse into structured Markdown documents."""

from pathlib import Path

from dotenv import load_dotenv

from utils.exceptions import IngestionError, log_exceptions
from utils.logger import setup_logger

logger = setup_logger(__name__)
load_dotenv()


@log_exceptions
def load_document(file_path: str):
    """Parse a PDF into Markdown-formatted LlamaIndex Document objects."""
    path = Path(file_path)
    if not path.is_file():
        raise IngestionError(f"Document not found: '{file_path}'")

    from llama_index.core import SimpleDirectoryReader
    from llama_parse import LlamaParse

    logger.info("Parsing document: %s", path.name)
    parser = LlamaParse(result_type="markdown", verbose=False, language="en")
    reader = SimpleDirectoryReader(input_files=[str(path)], file_extractor={".pdf": parser})
    documents = reader.load_data()
    logger.info("Parsed %d page(s) from %s.", len(documents), path.name)
    return documents
