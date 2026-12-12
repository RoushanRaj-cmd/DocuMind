"""Standalone CLI for batch textbook/technical PDF-to-JSON and HTML extraction."""

import argparse
import sys

from modules.layout_extractor.pipeline import extract_structured_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="documind-extract",
        description="Extract structured chapter/section JSON and HTML previews from PDFs.",
    )
    parser.add_argument("--pdf", "-p", required=True, help="Path to input PDF file.")
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Optional YOLO segmentation weights (.pt) for equations/tables/diagrams/activities.",
    )
    parser.add_argument("--output", "-o", default="data/processed", help="Output directory.")
    parser.add_argument("--html", action="store_true", help="Also generate HTML preview.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    doc = extract_structured_pdf(
        pdf_path=args.pdf,
        model_path=args.model,
        output_dir=args.output,
        generate_html=args.html,
    )
    chapters = doc.get("chapters", [])
    sections = sum(len(ch.get("sections", [])) for ch in chapters)
    print(f"Extracted {len(chapters)} chapter(s), {sections} section(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
