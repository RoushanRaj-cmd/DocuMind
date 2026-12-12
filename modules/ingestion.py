"""Dual-mode PDF ingestion: Local Layout-Aware (YOLO + PyMuPDF) or Cloud LlamaParse."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from modules.layout_extractor.pipeline import extract_structured_pdf, structured_doc_to_markdown
from utils.exceptions import IngestionError, log_exceptions
from utils.logger import setup_logger

logger = setup_logger(__name__)
load_dotenv()


def resolve_ingestion_mode(
    mode: Optional[str] = None,
    yolo_model_path: Optional[str] = None,
    llama_cloud_api_key: Optional[str] = None,
) -> str:
    """Choose between 'layout' (local YOLO+PyMuPDF) and 'llamaparse' (cloud)."""
    requested = (mode or os.getenv("INGESTION_MODE", "auto")).strip().lower()
    if requested in ("layout", "llamaparse"):
        return requested
    if requested != "auto":
        raise IngestionError(
            f"Unsupported INGESTION_MODE '{requested}'. Use auto|layout|llamaparse."
        )

    model = yolo_model_path if yolo_model_path is not None else os.getenv("YOLO_MODEL_PATH", "")
    cloud_key = (
        llama_cloud_api_key
        if llama_cloud_api_key is not None
        else os.getenv("LLAMA_CLOUD_API_KEY", "")
    )
    if model and Path(model).is_file():
        return "layout"
    if cloud_key:
        return "llamaparse"
    return "layout"


@log_exceptions
def load_document(file_path: str, mode: Optional[str] = None):
    """Parse a PDF into LlamaIndex Document objects using layout-aware or LlamaParse ingestion."""
    path = Path(file_path)
    if not path.is_file():
        raise IngestionError(f"Document not found: '{file_path}'")

    selected = resolve_ingestion_mode(mode=mode)
    logger.info("Ingesting '%s' using mode=%s", path.name, selected)

    if selected == "llamaparse":
        from llama_index.core import SimpleDirectoryReader
        from llama_parse import LlamaParse

        parser = LlamaParse(result_type="markdown", verbose=False, language="en")
        reader = SimpleDirectoryReader(input_files=[str(path)], file_extractor={".pdf": parser})
        documents = reader.load_data()
        logger.info("Parsed %d page(s) via LlamaParse.", len(documents))
        return documents

    from llama_index.core import Document

    yolo_weights = os.getenv("YOLO_MODEL_PATH") or None
    structured = extract_structured_pdf(
        pdf_path=str(path),
        model_path=yolo_weights,
        output_dir="data/processed",
        generate_html=True,
    )
    markdown = structured_doc_to_markdown(structured)
    return [
        Document(
            text=markdown,
            metadata={
                "file_name": path.name,
                "ingestion_mode": "layout_yolo"
                if (yolo_weights and Path(yolo_weights).is_file())
                else "layout_pymupdf",
                "chapters": len(structured.get("chapters", [])),
            },
        )
    ]
