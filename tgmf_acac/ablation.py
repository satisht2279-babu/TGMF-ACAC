"""Ablation study: remove or replace one component of TGMF-ACAC at a time.

Every variant uses the same split, seed and training settings as the full model.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import ModelConfig, PreprocessConfig, TrainConfig
from .train import load_inputs, run_split

# name -> (description, preprocessing changes, model changes, training changes)
VARIANTS: dict[str, tuple[str, dict, dict, dict]] = {
    "full": ("Proposed TGMF-ACAC", {}, {}, {}),
    "image_only": ("Image only", {}, {"modalities": ("image",)}, {}),
    "text_only": ("Text only", {}, {"modalities": ("text",)}, {}),
    "without_personality": (
        "Without personality", {}, {"modalities": ("image", "text")}, {},
    ),
    "without_text": (
        "Without text", {}, {"modalities": ("image", "personality")}, {},
    ),
    "without_image": (
        "Without image", {}, {"modalities": ("text", "personality")}, {},
    ),
    "concat_fusion": ("Concatenation instead of gate", {}, {"fusion": "concat"}, {}),
    "mean_fusion": ("Average instead of gate", {}, {"fusion": "mean"}, {}),
    "without_clahe": ("Without CLAHE", {"use_clahe": False}, {}, {}),
    "without_augmentation": ("Without augmentation", {}, {}, {"augment": False}),
    "without_text_preprocessing": (
        "Without text preprocessing", {"preprocess_text": False}, {}, {},
    ),
}

METRIC_COLUMNS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f_score", "F-Score"),
    ("auroc", "AUROC Score"),
    ("mcc", "MCC"),
]


def variant_configs(
    name: str,
    prep_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
):
    _, prep_changes, model_changes, train_changes = VARIANTS[name]
    return (
        replace(prep_cfg, **prep_changes),
        replace(model_cfg, **model_changes),
        replace(train_cfg, **train_changes),
    )


def ablation_table(out_dir: Path) -> pd.DataFrame:
    rows = []
    for name, (description, *_) in VARIANTS.items():
        path = out_dir / name / "metrics.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        row = {"Variant": name, "Description": description}
        row.update({label: run["test"][key] for key, label in METRIC_COLUMNS})
        row["Correct"] = run["test_correct"]
        row["Testing ads"] = run["n_test"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_ablation(
    ads: pd.DataFrame,
    test_size: float,
    out_dir: Path,
    prep_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    only: list[str] | None = None,
    skip_existing: bool = False,
) -> pd.DataFrame:
    selected = only or list(VARIANTS)
    unknown = set(selected) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variant(s) {sorted(unknown)}; choose from {list(VARIANTS)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in [v for v in VARIANTS if v in selected]:
        run_dir = out_dir / name
        if skip_existing and (run_dir / "metrics.json").exists():
            print(f"== {name}: already done, skipping", flush=True)
            continue
        print(f"== {name}", flush=True)
        prep, model, train = variant_configs(name, prep_cfg, model_cfg, train_cfg)
        inputs = load_inputs(ads, prep, model)
        run_split(ads, inputs, test_size, run_dir, prep, model, train, save_model=False)
        # Rewritten after every variant, so partial results are never lost.
        ablation_table(out_dir).to_csv(
            out_dir / "ablation.csv", index=False, float_format="%.2f"
        )

    table = ablation_table(out_dir)
    table.to_csv(out_dir / "ablation.csv", index=False, float_format="%.2f")
    return table
