"""End-to-end structured PDF extraction pipeline and RAG Markdown serializer."""

import json
from pathlib import Path
from typing import Dict, List, Optional

from modules.layout_extractor.document_structurer import structure_document
from modules.layout_extractor.html_renderer import render_to_html
from modules.layout_extractor.pdf_extractor import extract_text_from_pdf
from modules.layout_extractor.yolo_segmentation import extract_yolo_detections


def structured_doc_to_markdown(doc: Dict) -> str:
    """Serialize hierarchical chapter/section JSON into clean Markdown for RAG indexing."""
    lines: List[str] = []
    title = doc.get("document_title", "").strip()
    if title:
        lines.append(f"# {title}\n")

    for ch in doc.get("chapters", []):
        ch_id = ch.get("chapter_id", "")
        ch_title = ch.get("title", "")
        lines.append(f"## Chapter {ch_id}: {ch_title}".strip() + "\n")
        for sec in ch.get("sections", []):
            sec_title = sec.get("section_title", "").strip()
            if sec_title:
                lines.append(f"### {sec_title}\n")
            for item in sec.get("content", []):
                if item.get("type") == "paragraph":
                    lines.append(item.get("text", "") + "\n")
                elif item.get("type") == "element_ref":
                    etype = item.get("element_type", "element")
                    eid = item.get("element_id", "")
                    path = item.get("path", "")
                    lines.append(f"[{etype.upper()}: {eid}]({path})\n")

    return "\n".join(lines).strip()


def extract_structured_pdf(
    pdf_path: str,
    model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    generate_html: bool = False,
) -> Dict:
    """Run optional YOLO segmentation + mask-filtered PyMuPDF extraction -> structured JSON."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF not found: '{pdf_path}'")

    detections = []
    if model_path and Path(model_path).is_file():
        assets_dir = str(Path(output_dir) / "extracted") if output_dir else "assets/extracted"
        detections = extract_yolo_detections(str(pdf_file), model_path, output_dir=assets_dir)

    pages = extract_text_from_pdf(str(pdf_file), detections)
    document = structure_document(pages, pdf_file.stem)

    if output_dir:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / f"{pdf_file.stem}.json").write_text(
            json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if generate_html:
            render_to_html(document, out_root / f"{pdf_file.stem}.html")

    return document
