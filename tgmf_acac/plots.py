"""Figures matching the manuscript: confusion matrices and train/test bar charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

REPORT_KEYS = [
    ("accuracy", "Accuracy"),
    ("auroc", "AUROC Score"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f_score", "F-Score"),
    ("mcc", "MCC"),
]


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    ticks = [str(i + 1) for i in range(len(cm))]
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=ticks, yticklabels=ticks, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_phase_metrics(train: dict, test: dict, labels: tuple[str, str], path: Path) -> None:
    x = np.arange(len(REPORT_KEYS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, values, label in ((-width / 2, train, labels[0]), (width / 2, test, labels[1])):
        bars = ax.bar(x + offset, [values[k] for k, _ in REPORT_KEYS], width, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [name for _, name in REPORT_KEYS])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Avg. values (%)")
    # Above the axes, so that it never covers the bar labels.
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
