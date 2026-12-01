"""Image preprocessing (manuscript section 3.1.1).

Order: resize to 224x224 -> CLAHE (eq. 2) -> augmentation (training only)
-> min-max scaling to [0, 1] (eq. 1).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import PreprocessConfig


def load_rgb(path: str | Path) -> np.ndarray:
    """Read any image as uint8 RGB, compositing transparency onto white."""
    with Image.open(path) as img:
        img.load()
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba)
        return np.array(img.convert("RGB"))


def resize(image: np.ndarray, size: int) -> np.ndarray:
    shrinking = image.shape[0] > size or image.shape[1] > size
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """CLAHE on the lightness channel only, so that hues are preserved."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild label-preserving augmentation. No flips: ads contain text."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), rng.uniform(-7, 7), rng.uniform(0.9, 1.1)
    )
    matrix[0, 2] += rng.uniform(-0.05, 0.05) * w
    matrix[1, 2] += rng.uniform(-0.05, 0.05) * h
    out = cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    contrast = rng.uniform(0.85, 1.15)
    brightness = rng.uniform(-15, 15)
    return np.clip(out.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)


def min_max_scale(image: np.ndarray) -> np.ndarray:
    """Eq. (1), computed per image over all channels (keeps colour balance)."""
    image = image.astype(np.float32)
    low, high = float(image.min()), float(image.max())
    if high - low < 1e-8:
        return np.zeros_like(image)
    return (image - low) / (high - low)


def enhance(path: str | Path, cfg: PreprocessConfig) -> np.ndarray:
    """Deterministic part of the pipeline (resize + CLAHE), uint8 RGB."""
    image = resize(load_rgb(path), cfg.image_size)
    if not cfg.use_clahe:
        return image
    return apply_clahe(image, cfg.clahe_clip_limit, cfg.clahe_tile_grid)


def to_model_array(
    enhanced: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Optionally augment, min-max scale and return a CHW float32 array in [0, 1]."""
    if rng is not None:
        enhanced = augment(enhanced, rng)
    return min_max_scale(enhanced).transpose(2, 0, 1).copy()
