"""Comparative study (manuscript Table 5): TGMF-ACAC against other methods.

All methods share one stratified split and are scored on its testing ads. The
manuscript does not define "computational time"; here it is the wall-clock time
to predict the whole testing set from the preprocessed images and cleaned text
(OCR and image preprocessing, which all methods share, are excluded).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import CNN_NAMES, CNNBaseline, FeatureBuilder, classical_models
from .config import ModelConfig, PreprocessConfig, TrainConfig
from .data import TRAITS, split_indices, standardise_profiles
from .metrics import evaluate
from .train import (
    evaluate_neural,
    fit,
    load_inputs,
    make_loader,
    run_split,
    save_results,
    seed_everything,
)

PROPOSED = "TGMF-ACAC"
# Row order of manuscript Table 5.
METHODS = [
    "Decision Tree",
    "Logistic Regression",
    "SVM",
    "GTB",
    "Enhanced UBOC",
    "AlexNet",
    "VGG16",
    "InceptionV3",
    PROPOSED,
]


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def run_classical(name, ads, images, test_size, out_dir, model_cfg, train_cfg) -> dict:
    labels = ads["label"].to_numpy()
    train_idx, test_idx = split_indices(labels, test_size, train_cfg.seed, train_cfg.stratify)
    personality = standardise_profiles(ads[TRAITS].to_numpy(np.float32), train_idx)[0]
    texts = ads["clean_text"].tolist()

    def pick(index):
        return [images[i] for i in index], [texts[i] for i in index]

    builder = FeatureBuilder().fit(*pick(train_idx))
    model = classical_models(train_cfg.seed)[name]
    model.fit(builder.transform(*pick(train_idx), personality[train_idx]), labels[train_idx])

    results = {
        "test_size": test_size,
        "seed": train_cfg.seed,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }
    for phase, index in (("train", train_idx), ("test", test_idx)):
        start = time.perf_counter()
        predicted = model.predict(builder.transform(*pick(index), personality[index]))
        elapsed = time.perf_counter() - start
        results[phase], cm = evaluate(labels[index], predicted, model_cfg.num_classes)
    results["computational_time_sec"] = elapsed
    save_results(results, cm, test_size, out_dir)
    return results


def run_cnn(name, ads, inputs, test_size, out_dir, model_cfg, train_cfg) -> dict:
    seed_everything(train_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, tokens = inputs
    labels = ads["label"].to_numpy()
    train_idx, test_idx = split_indices(labels, test_size, train_cfg.seed, train_cfg.stratify)
    personality = standardise_profiles(ads[TRAITS].to_numpy(np.float32), train_idx)[0]
    arrays = (images, tokens, personality, labels)

    model = CNNBaseline(name, model_cfg.num_classes).to(device)
    fit(model, make_loader(arrays, train_idx, train_cfg, training=True), train_cfg, device)
    results = {
        "test_size": test_size,
        "seed": train_cfg.seed,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }
    scores, cm = evaluate_neural(
        model, arrays, train_idx, test_idx, train_cfg, device, model_cfg.num_classes
    )
    results.update(scores)
    save_results(results, cm, test_size, out_dir)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def comparison_table(out_dir: Path) -> pd.DataFrame:
    """Testing-phase table in the column layout of manuscript Table 5."""
    rows = []
    for name in METHODS:
        path = out_dir / slug(name) / "metrics.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        test = run["test"]
        rows.append(
            {
                "Model": name,
                "Accuracy": test["accuracy"],
                "Error Rate (%)": 100 - test["accuracy"],
                "Precision": test["precision"],
                "Recall": test["recall"],
                "F-Score": test["f_score"],
                "Computational Time (sec)": run["computational_time_sec"],
            }
        )
    return pd.DataFrame(rows)


def plot_comparison(table: pd.DataFrame, out_dir: Path) -> None:
    """Metric comparison and error-rate figures (manuscript Figs. 8 and 9)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for columns, filename, ylabel in (
        (["Accuracy", "Precision", "Recall", "F-Score"], "comparison.png", "Value (%)"),
        (["Error Rate (%)"], "error_rate.png", "Error rate (%)"),
    ):
        ax = table.plot.bar(x="Model", y=columns, figsize=(11, 5), width=0.8)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        if len(columns) > 1:
            ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        else:
            ax.legend().remove()
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=200)
        plt.close()


def run_comparison(
    ads: pd.DataFrame,
    test_size: float,
    out_dir: Path,
    prep_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    only: list[str] | None = None,
    skip_existing: bool = False,
) -> pd.DataFrame:
    selected = only or METHODS
    unknown = set(selected) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown method(s) {sorted(unknown)}; choose from {METHODS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(ads, prep_cfg, model_cfg)

    for name in [m for m in METHODS if m in selected]:
        run_dir = out_dir / slug(name)
        if skip_existing and (run_dir / "metrics.json").exists():
            print(f"== {name}: already done, skipping", flush=True)
            continue
        print(f"== {name}", flush=True)
        if name == PROPOSED:
            run_split(
                ads, inputs, test_size, run_dir, prep_cfg, model_cfg,
                replace(train_cfg), save_model=False,
            )
        elif name in CNN_NAMES:
            run_cnn(name, ads, inputs, test_size, run_dir, model_cfg, train_cfg)
        else:
            run_classical(name, ads, inputs[0], test_size, run_dir, model_cfg, train_cfg)
        # Rewritten after every method, so partial results are never lost.
        comparison_table(out_dir).to_csv(
            out_dir / "comparison.csv", index=False, float_format="%.2f"
        )

    table = comparison_table(out_dir)
    table.to_csv(out_dir / "comparison.csv", index=False, float_format="%.2f")
    plot_comparison(table, out_dir)
    return table
