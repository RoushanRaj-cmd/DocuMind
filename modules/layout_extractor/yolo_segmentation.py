"""YOLO instance segmentation for extracting equations, tables, diagrams, and activities."""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

YOLO_CLASS_FOLDERS = {
    "image": "images",
    "equation": "equations",
    "table": "tables",
    "activity": "activities",
}


def point_inside_mask(bbox: tuple, mask: np.ndarray, zoom: float) -> bool:
    """Return True if the center of a PDF-space bbox lands inside a pixel-space binary mask."""
    x0, y0, x1, y1 = bbox
    cx, cy = int((x0 + x1) / 2 * zoom), int((y0 + y1) / 2 * zoom)
    h, w = mask.shape
    return bool(mask[cy, cx]) if 0 <= cx < w and 0 <= cy < h else False


def boxes_overlap(a: tuple, b: tuple) -> bool:
    """Axis-aligned bounding box intersection test in PDF coordinates."""
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def normalize_mask(mask: np.ndarray, size: tuple) -> np.ndarray:
    """Resize a segmentation mask to (height, width) uint8 in [0, 255]."""
    import cv2

    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8) * 255
    h, w = size
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def create_rgba_crop(image: np.ndarray, mask: np.ndarray, bounds: tuple) -> np.ndarray:
    """Crop an RGB region and attach the segmentation mask as its alpha channel."""
    import cv2

    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2]
    alpha = mask[y1:y2, x1:x2]
    if alpha.max() <= 1:
        alpha = (alpha * 255).astype(np.uint8)
    b, g, r = cv2.split(crop)
    return cv2.merge([b, g, r, alpha])


def extract_yolo_detections(
    pdf_path: str,
    model_path: str,
    output_dir: Optional[str] = None,
    confidence: Optional[float] = None,
    zoom: Optional[float] = None,
) -> List[Dict]:
    """Render each PDF page, run YOLO segmentation, and export transparent RGBA crops."""
    import cv2
    import fitz
    from ultralytics import YOLO

    out_root = Path(output_dir or "assets/extracted")
    conf = confidence if confidence is not None else float(os.getenv("YOLO_CONFIDENCE", "0.4"))
    render_zoom = zoom if zoom is not None else float(os.getenv("PDF_RENDER_ZOOM", "2.5"))
    temp_dir = Path(tempfile.gettempdir())

    for folder in YOLO_CLASS_FOLDERS.values():
        (out_root / folder).mkdir(parents=True, exist_ok=True)

    pdf = fitz.open(pdf_path)
    model = YOLO(model_path)
    detections: List[Dict] = []

    try:
        for page_idx, page in enumerate(pdf):
            img_path = temp_dir / f"documind_page_{page_idx}.png"
            page.get_pixmap(matrix=fitz.Matrix(render_zoom, render_zoom)).save(str(img_path))

            results = model.predict(source=str(img_path), conf=conf, verbose=False)[0]
            image = cv2.imread(str(img_path))
            if image is None or results.boxes is None:
                continue

            h, w = image.shape[:2]
            boxes = results.boxes.xyxy.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy()
            masks = (
                results.masks.data.cpu().numpy()
                if hasattr(results, "masks") and results.masks is not None
                else None
            )

            for idx, box in enumerate(boxes):
                if masks is None or idx >= masks.shape[0]:
                    continue

                x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
                x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
                if image[y1:y2, x1:x2].size == 0:
                    continue

                class_name = model.names[int(class_ids[idx])]
                mask = normalize_mask(masks[idx], (h, w))
                rgba = create_rgba_crop(image, mask, (x1, y1, x2, y2))

                folder = YOLO_CLASS_FOLDERS.get(class_name, "images")
                element_id = f"p{page_idx + 1}_{class_name}_{idx}"
                asset_path = out_root / folder / f"{element_id}.png"
                cv2.imwrite(str(asset_path), rgba)

                detections.append(
                    {
                        "page": page_idx,
                        "type": class_name,
                        "bbox_pdf": [
                            x1 / render_zoom,
                            y1 / render_zoom,
                            x2 / render_zoom,
                            y2 / render_zoom,
                        ],
                        "mask_pixel": mask > 0,
                        "zoom": render_zoom,
                        "path": asset_path.as_posix(),
                        "element_id": element_id,
                    }
                )
    finally:
        pdf.close()

    return detections
