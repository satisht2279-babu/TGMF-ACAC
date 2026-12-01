"""Training and evaluation of TGMF-ACAC on one train/test split.

There is no validation split, so training runs for a fixed number of epochs and
the test set is evaluated once, at the end.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .config import RAW_DIR, ModelConfig, PreprocessConfig, TrainConfig
from .data import TRAITS, split_indices, standardise_profiles
from .metrics import evaluate
from .models import TGMFACAC
from .plots import plot_confusion, plot_phase_metrics
from .preprocess_image import enhance, to_model_array


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AdDataset(Dataset):
    def __init__(self, images, tokens, personality, labels, index, rng=None):
        self.images, self.tokens = images, tokens
        self.personality, self.labels = personality, labels
        self.index = np.asarray(index)
        self.rng = rng  # set => augmentation on

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        i = int(self.index[item])
        return {
            "pixel_values": torch.from_numpy(to_model_array(self.images[i], self.rng)),
            "input_ids": self.tokens["input_ids"][i],
            "attention_mask": self.tokens["attention_mask"][i],
            "personality": torch.from_numpy(self.personality[i]),
            "label": int(self.labels[i]),
        }


def to_device(batch: dict, device: torch.device) -> tuple[dict, torch.Tensor]:
    batch = {k: v.to(device) for k, v in batch.items()}
    labels = batch.pop("label")
    # Drop padding columns that no sample in the batch uses.
    length = int(batch["attention_mask"].sum(dim=1).max())
    batch["input_ids"] = batch["input_ids"][:, :length]
    batch["attention_mask"] = batch["attention_mask"][:, :length]
    return batch, labels


def autocast(device: torch.device, enabled: bool):
    # bfloat16: DeBERTa-v3 is numerically fragile in float16.
    use = enabled and device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use)


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def predict_loader(model, loader, device, amp: bool):
    model.eval()
    predicted, actual = [], []
    for batch in loader:
        batch, y = to_device(batch, device)
        with autocast(device, amp):
            probabilities = model.predict_proba(**batch)
        predicted.append(probabilities.argmax(1).cpu())
        actual.append(y.cpu())
    return torch.cat(predicted).numpy(), torch.cat(actual).numpy()


def load_inputs(ads: pd.DataFrame, prep_cfg: PreprocessConfig, model_cfg: ModelConfig):
    images = [enhance(RAW_DIR / p, prep_cfg) for p in ads["path"]]
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.text_name)
    column = "clean_text" if prep_cfg.preprocess_text else "raw_text"
    tokens = tokenizer(
        ads[column].tolist(),
        padding="max_length",
        truncation=True,
        max_length=model_cfg.max_text_length,
        return_tensors="pt",
    )
    return images, tokens


def make_loader(arrays, index, train_cfg: TrainConfig, training: bool = False):
    """`arrays` = (images, tokens, personality, labels) for all advertisements."""
    rng = np.random.default_rng(train_cfg.seed) if training and train_cfg.augment else None
    return DataLoader(
        AdDataset(*arrays, index, rng),
        batch_size=train_cfg.batch_size if training else train_cfg.micro_batch_size,
        shuffle=training,
        num_workers=train_cfg.num_workers,
        generator=torch.Generator().manual_seed(train_cfg.seed) if training else None,
    )


def fit(model, train_loader, train_cfg: TrainConfig, device: torch.device) -> None:
    """Train for a fixed number of epochs. Used by every neural model."""
    if train_cfg.gradient_checkpointing:
        for encoder in model.pretrained_encoders():
            if hasattr(encoder, "gradient_checkpointing_enable"):
                encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            train_cfg.backbone_lr, train_cfg.head_lr, train_cfg.weight_decay
        ),
        fused=device.type == "cuda",
    )
    total_steps = train_cfg.epochs * len(train_loader)
    warmup_steps = int(train_cfg.warmup_fraction * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, warmup_steps, total_steps)
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.label_smoothing)

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        loss_sum = correct = seen = 0
        for batch in train_loader:
            batch, y = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(y), train_cfg.micro_batch_size):
                part = slice(start, start + train_cfg.micro_batch_size)
                target = y[part]
                with autocast(device, train_cfg.amp):
                    logits = model(**{k: v[part] for k, v in batch.items()})
                loss = criterion(logits.float(), target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch}")
                # Weighted so the accumulated gradient equals the full-batch mean.
                (loss * len(target) / len(y)).backward()
                loss_sum += loss.item() * len(target)
                correct += (logits.argmax(1) == target).sum().item()
                seen += len(target)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            scheduler.step()
        print(
            f"  epoch {epoch:2d}/{train_cfg.epochs}  loss {loss_sum / seen:.4f}  "
            f"train-acc {100 * correct / seen:5.1f}%",
            flush=True,
        )


def evaluate_neural(model, arrays, train_idx, test_idx, train_cfg, device, num_classes):
    """Metrics for both phases, test confusion matrix and test prediction time."""
    results, cm = {}, None
    for phase, index in (("train", train_idx), ("test", test_idx)):
        loader = make_loader(arrays, index, train_cfg)
        if phase == "test":
            # One untimed pass removes first-call start-up cost from the timing.
            predict_loader(model, loader, device, train_cfg.amp)
        start = time.perf_counter()
        y_pred, y_true = predict_loader(model, loader, device, train_cfg.amp)
        elapsed = time.perf_counter() - start
        results[phase], cm = evaluate(y_true, y_pred, num_classes)
    results["computational_time_sec"] = elapsed
    return results, cm


def save_results(results: dict, cm: np.ndarray, test_size: float, out_dir: Path) -> None:
    """metrics.json, the testing confusion matrix and the train/test chart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results["test_correct"] = int(np.trace(cm))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    plot_confusion(cm, out_dir / "confusion_matrix.png", "Confusion Matrix")
    train_pct = round(100 * (1 - test_size))
    plot_phase_metrics(
        results["train"],
        results["test"],
        (f"Training ({train_pct}%)", f"Testing ({100 - train_pct}%)"),
        out_dir / "metrics.png",
    )
    # Written last: its presence marks a completed run (see --skip-existing).
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))


def run_split(
    ads: pd.DataFrame,
    inputs,
    test_size: float,
    out_dir: Path,
    prep_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    save_model: bool = True,
) -> dict:
    seed_everything(train_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    images, tokens = inputs
    labels = ads["label"].to_numpy()
    train_idx, test_idx = split_indices(labels, test_size, train_cfg.seed, train_cfg.stratify)
    personality, mean, std = standardise_profiles(
        ads[TRAITS].to_numpy(dtype=np.float32), train_idx
    )
    arrays = (images, tokens, personality, labels)

    model = TGMFACAC(model_cfg).to(device)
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

    if save_model:
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_config": asdict(model_cfg),
                "preprocess_config": asdict(prep_cfg),
                "train_config": asdict(train_cfg),
                "personality_mean": mean.tolist(),
                "personality_std": std.tolist(),
            },
            out_dir / "model.pt",
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results
