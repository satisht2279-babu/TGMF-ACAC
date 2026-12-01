"""TGMF-ACAC: gated vision-language fusion for advertisement classification (ADS-16).

Setup (Python 3.11):
    pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt
    kaggle datasets download groffo/ads16-dataset -p data/download   # needs a Kaggle token

Commands:
    python run.py prepare     extract data, run OCR, clean text, build personality profiles
    python run.py train       proposed model on the 80:20 and 70:30 splits
    python run.py compare     proposed model against the other methods
    python run.py ablate      ablation study
    python run.py all         the four steps above, in order

Examples:
    python run.py compare --split 80_20 --only SVM VGG16 TGMF-ACAC
    python run.py ablate --only full image_only text_only --skip-existing

Tests:  python -m pytest tests

Results are written to outputs/. Pretrained weights are downloaded on first use.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tgmf_acac.config import OUTPUT_DIR, ModelConfig, PreprocessConfig, TrainConfig

SPLITS = {"80_20": 0.2, "70_30": 0.3}  # name -> testing fraction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["prepare", "train", "compare", "ablate", "all"])
    parser.add_argument(
        "--split",
        choices=list(SPLITS),
        default="70_30",
        help="split used by compare and ablate (train always runs both)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="compare: method names; ablate: variant names",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="compare/ablate: keep runs that are already finished",
    )
    parser.add_argument("--force-ocr", action="store_true", help="ignore the OCR cache")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        help="cap this process's share of GPU memory (useful on a shared GPU)",
    )
    args = parser.parse_args()
    if args.only and args.command not in ("compare", "ablate"):
        parser.error("--only applies to compare or ablate")
    return args


def main() -> None:
    args = parse_args()
    prep_cfg = PreprocessConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    def selected(command: str) -> bool:
        return args.command in (command, "all")

    if selected("prepare"):
        from tgmf_acac.data import prepare

        prepare(prep_cfg, train_cfg.like_threshold, force_ocr=args.force_ocr)
    if args.command == "prepare":
        return

    from tgmf_acac.data import load_prepared

    if args.gpu_memory_fraction:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    ads = load_prepared()

    if selected("train"):
        from tgmf_acac.report import write_report
        from tgmf_acac.train import load_inputs, run_split

        inputs = load_inputs(ads, prep_cfg, model_cfg)
        for name, test_size in SPLITS.items():
            print(f"== split_{name}", flush=True)
            run_split(
                ads,
                inputs,
                test_size,
                args.output_dir / f"split_{name}",
                prep_cfg,
                model_cfg,
                train_cfg,
            )
            report = write_report(args.output_dir)
        print(report.read_text(encoding="utf-8"))

    if selected("compare"):
        from tgmf_acac.comparison import run_comparison

        table = run_comparison(
            ads,
            SPLITS[args.split],
            args.output_dir / "comparison" / f"split_{args.split}",
            prep_cfg,
            model_cfg,
            train_cfg,
            only=args.only,
            skip_existing=args.skip_existing,
        )
        print(table.to_string(index=False, float_format="%.2f"))

    if selected("ablate"):
        from tgmf_acac.ablation import run_ablation

        table = run_ablation(
            ads,
            SPLITS[args.split],
            args.output_dir / "ablation" / f"split_{args.split}",
            prep_cfg,
            model_cfg,
            train_cfg,
            only=args.only,
            skip_existing=args.skip_existing,
        )
        print(table.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
