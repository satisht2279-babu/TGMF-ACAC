"""EasyOCR text extraction (manuscript section 3.1.1, "OCR Extraction")."""
from __future__ import annotations

import numpy as np

from .config import PreprocessConfig
from .preprocess_image import load_rgb


class OcrExtractor:
    def __init__(self, cfg: PreprocessConfig, gpu: bool = True):
        import easyocr
        import torch

        self.cfg = cfg
        self.reader = easyocr.Reader(
            cfg.ocr_languages, gpu=gpu and torch.cuda.is_available(), verbose=False
        )

    def __call__(self, path) -> dict:
        """OCR the original-resolution image.

        Returns the joined text plus every detection with its bounding box and
        confidence score.
        """
        image = load_rgb(path)
        # Small creatives are upscaled 2x so that fine print stays legible.
        magnify = 2.0 if max(image.shape[:2]) < 800 else 1.0
        results = self.reader.readtext(image, mag_ratio=magnify)
        detections = [
            {
                "box": np.asarray(box).astype(int).tolist(),
                "text": text,
                "confidence": float(conf),
            }
            for box, text, conf in results
        ]
        text = " ".join(
            d["text"] for d in detections if d["confidence"] >= self.cfg.ocr_min_confidence
        )
        return {"text": text, "detections": detections}
