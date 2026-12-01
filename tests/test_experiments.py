"""Smoke tests for the comparison and ablation code on synthetic data.

Tiny stand-in encoders, random images and CPU only: these check that the code
runs, not how well any method performs.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import tgmf_acac.ablation as ablation
import tgmf_acac.comparison as comparison
import tgmf_acac.train as train
from tgmf_acac.baselines import (
    CNN_NAMES,
    CNNBaseline,
    FeatureBuilder,
    classical_models,
    cluster_undersample,
)
from tgmf_acac.config import ModelConfig, PreprocessConfig, TrainConfig
from tgmf_acac.data import TRAITS
from tgmf_acac.models import TGMFACAC


class TinyEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, **inputs):
        batch = next(iter(inputs.values())).shape[0]
        hidden = self.proj(torch.ones(batch, 2, self.config.hidden_size))
        return SimpleNamespace(last_hidden_state=hidden)


def tiny_model(cfg):
    return TGMFACAC(cfg, TinyEncoder(12), TinyEncoder(10))


def synthetic(per_class=6, classes=20):
    rng = np.random.default_rng(0)
    n = per_class * classes
    ads = pd.DataFrame(
        {"label": np.repeat(np.arange(classes), per_class), "clean_text": ["ad offer"] * n}
    )
    for trait in TRAITS:
        ads[trait] = rng.normal(size=n)
    images = [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(n)]
    tokens = {
        "input_ids": torch.ones(n, 4, dtype=torch.long),
        "attention_mask": torch.ones(n, 4, dtype=torch.long),
    }
    return ads, (images, tokens)


@pytest.fixture
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "TGMFACAC", tiny_model)


SMALL_MODEL = ModelConfig(fusion_dim=16, head_hidden_dim=8)
SMALL_TRAIN = TrainConfig(epochs=1, batch_size=16, micro_batch_size=8)


@pytest.mark.parametrize("name", list(ablation.VARIANTS))
def test_every_ablation_variant_builds_and_trains(name):
    prep, model_cfg, _ = ablation.variant_configs(
        name, PreprocessConfig(), SMALL_MODEL, SMALL_TRAIN
    )
    model = tiny_model(model_cfg)
    batch = dict(
        pixel_values=torch.rand(2, 3, 32, 32),
        input_ids=torch.ones(2, 4, dtype=torch.long),
        attention_mask=torch.ones(2, 4, dtype=torch.long),
        personality=torch.randn(2, 5),
    )
    logits = model(**batch)
    assert logits.shape == (2, 20)
    logits.sum().backward()
    assert (model.image_encoder is None) == ("image" not in model_cfg.modalities)
    assert (model.text_encoder is None) == ("text" not in model_cfg.modalities)


def test_variants_change_exactly_what_they_name():
    base = (PreprocessConfig(), ModelConfig(), TrainConfig())
    assert ablation.variant_configs("full", *base) == base
    for name in ablation.VARIANTS:
        if name != "full":
            changed = ablation.variant_configs(name, *base)
            assert sum(a != b for a, b in zip(changed, base)) == 1


def test_ablation_run_writes_table(tmp_path, cpu_only, monkeypatch):
    ads, inputs = synthetic()
    monkeypatch.setattr(ablation, "load_inputs", lambda *_: inputs)
    table = ablation.run_ablation(
        ads, 0.3, tmp_path, PreprocessConfig(), SMALL_MODEL, SMALL_TRAIN,
        only=["full", "mean_fusion"],
    )
    assert table["Variant"].tolist() == ["full", "mean_fusion"]
    assert (tmp_path / "ablation.csv").exists()
    assert not list(tmp_path.rglob("model.pt"))


def test_cluster_undersampling_balances_classes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4))
    y = np.array([0] * 20 + [1] * 6 + [2] * 4)
    x_new, y_new = cluster_undersample(x, y, seed=0)
    assert np.bincount(y_new).tolist() == [4, 4, 4] and len(x_new) == 12


def test_classical_models_fit_and_predict():
    ads, (images, _) = synthetic(per_class=3, classes=4)
    texts = ads["clean_text"].tolist()
    personality = ads[TRAITS].to_numpy(np.float32)
    features = FeatureBuilder().fit(images, texts).transform(images, texts, personality)
    assert np.isfinite(features).all()
    for model in classical_models(seed=0).values():
        model.fit(features, ads["label"].to_numpy())
        assert model.predict(features).shape == (len(ads),)


@pytest.mark.parametrize("name", list(CNN_NAMES))
def test_cnn_baselines_forward(name):
    torch.manual_seed(0)
    model = CNNBaseline(name, num_classes=20, pretrained=False).train()
    logits = model(pixel_values=torch.rand(2, 3, 224, 224), input_ids=None)
    assert logits.shape == (2, 20)
    groups = model.parameter_groups(1e-5, 1e-3, 0.1)
    new = sum(p.numel() for g in groups if g["lr"] == 1e-3 for p in g["params"])
    layer = model.network.get_submodule(model.new_prefix[len("network.") : -1])
    assert new == sum(p.numel() for p in layer.parameters())


def test_comparison_run_writes_table(tmp_path, cpu_only, monkeypatch):
    ads, inputs = synthetic()
    monkeypatch.setattr(comparison, "load_inputs", lambda *_: inputs)
    table = comparison.run_comparison(
        ads, 0.3, tmp_path, PreprocessConfig(), SMALL_MODEL, SMALL_TRAIN,
        only=["Decision Tree", "SVM", "TGMF-ACAC"],
    )
    assert table["Model"].tolist() == ["Decision Tree", "SVM", "TGMF-ACAC"]
    np.testing.assert_allclose(table["Error Rate (%)"], 100 - table["Accuracy"])
    assert (table["Computational Time (sec)"] > 0).all()
    for name in ("comparison.csv", "comparison.png", "error_rate.png"):
        assert (tmp_path / name).exists()
