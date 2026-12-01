"""Central configuration.

The manuscript fixes the image size (224x224), the encoders (ViT, DeBERTa), the
class count (20) and the splits (80:20, 70:30). It gives no other
hyper-parameters, so every remaining value below is an implementation choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARCHIVE_PATH = DATA_DIR / "download" / "ads16-dataset.zip"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
NLTK_DIR = DATA_DIR / "nltk_data"
OUTPUT_DIR = ROOT / "outputs"

# Category ids 1..20, in the order of Table 2 of the manuscript.
CLASS_NAMES = [
    "Clothing and Shoes",
    "Automotive",
    "Baby",
    "Health and Beauty",
    "Media",
    "Consumer Electronics",
    "Console and Video Games",
    "Tools and Hardware",
    "Outdoor Living",
    "Grocery",
    "Home",
    "Betting",
    "Jewellery and Watches",
    "Musical Instruments",
    "Stationery and Office Supplies",
    "Pet Supplies",
    "Computer Software",
    "Sports",
    "Toys and Games",
    "Social Dating Sites",
]
NUM_CLASSES = len(CLASS_NAMES)


@dataclass
class PreprocessConfig:
    image_size: int = 224
    use_clahe: bool = True
    preprocess_text: bool = True  # False feeds the raw OCR text to the encoder
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    ocr_languages: list[str] = field(default_factory=lambda: ["en"])
    ocr_min_confidence: float = 0.20


@dataclass
class ModelConfig:
    vit_name: str = "google/vit-base-patch16-224-in21k"
    text_name: str = "microsoft/deberta-v3-base"
    max_text_length: int = 128
    fusion_dim: int = 512
    head_hidden_dim: int = 256
    dropout: float = 0.3
    num_classes: int = NUM_CLASSES
    # Big-Five audience profile as a third modality f_3 of the gated fusion.
    personality_dim: int = 5
    # Switches for the ablation study; the defaults are the proposed model.
    modalities: tuple[str, ...] = ("image", "text", "personality")
    fusion: str = "gated"  # "gated", "concat" or "mean"
    # The ViT patch and DeBERTa word embeddings stay at their pretrained values:
    # about 240 training ads cannot usefully update a 128k-token table.
    freeze_embeddings: bool = True


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 8
    # Memory savers; neither changes the optimisation mathematically.
    micro_batch_size: int = 4  # gradients are accumulated up to `batch_size`
    gradient_checkpointing: bool = True
    backbone_lr: float = 2e-5
    head_lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_fraction: float = 0.1
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True
    augment: bool = True
    num_workers: int = 0
    seed: int = 42
    stratify: bool = True
    # A rating >= this value (1..5 stars) counts as "the user liked the ad".
    like_threshold: int = 4
