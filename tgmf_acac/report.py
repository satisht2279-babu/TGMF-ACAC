"""Write the metrics as tables laid out like manuscript Tables 3 and 4."""
from __future__ import annotations

import json
from pathlib import Path

ROWS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f_score", "F-Score"),
    ("auroc", "AUROC Score"),
    ("mcc", "MCC"),
]


def write_report(output_dir: Path) -> Path:
    """Rebuild RESULTS.md from every outputs/split_*/metrics.json."""
    lines = [
        "# TGMF-ACAC results",
        "",
        "All table values are percentages, averaged one-vs-rest over the 20 classes.",
        "",
    ]
    for split_dir in sorted(output_dir.glob("split_*"), reverse=True):
        path = split_dir / "metrics.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        train_pct, test_pct = split_dir.name.split("_")[1:]
        lines += [
            f"## {train_pct}:{test_pct} split",
            "",
            f"| Metric | Training ({train_pct}%, {run['n_train']} ads) "
            f"| Testing ({test_pct}%, {run['n_test']} ads) |",
            "|---|---|---|",
        ]
        lines += [
            f"| {label} | {run['train'][key]:.2f} | {run['test'][key]:.2f} |"
            for key, label in ROWS
        ]
        lines += [
            "",
            f"Testing confusion matrix diagonal: {run['test_correct']} of "
            f"{run['n_test']} ads classified correctly "
            f"({100 * run['test_correct'] / run['n_test']:.2f}%).",
            "",
        ]
    report = output_dir / "RESULTS.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
