"""Fast unit tests with tiny stand-in encoders (no downloads, CPU only)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from tgmf_acac.config import ModelConfig, PreprocessConfig
from tgmf_acac.data import audience_profiles, big_five_scores, standardise_profiles
from tgmf_acac.models import TGMFACAC, GatedMultimodalFusion
from tgmf_acac.preprocess_image import enhance, min_max_scale, to_model_array
from tgmf_acac.preprocess_text import preprocess_text


def test_image_pipeline(tmp_path):
    from PIL import Image

    rgba = np.zeros((90, 300, 4), dtype=np.uint8)
    rgba[:, :150] = (200, 30, 30, 255)  # right half stays fully transparent
    path = tmp_path / "ad.png"
    Image.fromarray(rgba, "RGBA").save(path)
    enhanced = enhance(path, PreprocessConfig())
    assert enhanced.shape == (224, 224, 3)
    assert enhanced[112, 200].min() > 200  # transparency became white
    array = to_model_array(enhanced, np.random.default_rng(0))
    assert array.shape == (3, 224, 224)
    assert array.min() == 0.0 and array.max() == 1.0


def test_min_max_constant_image():
    assert not min_max_scale(np.full((4, 4, 3), 7, dtype=np.uint8)).any()


def test_text_pipeline():
    assert preprocess_text("The BEST Shoes, running!! 25% OFF.") == "best shoe run 25"
    assert preprocess_text("the of and !!!") == ""


def test_fusion_matches_equations():
    torch.manual_seed(0)
    fusion = GatedMultimodalFusion([6, 4, 5], 8)
    features = [torch.randn(2, d) for d in (6, 4, 5)]
    fused, gates = fusion(features)
    aligned = [layer(f) for layer, f in zip(fusion.align, features)]
    expected_gates = torch.sigmoid(fusion.gate(torch.cat(aligned, -1))).view(2, 3, 8)
    expected = sum(expected_gates[:, i] * aligned[i] for i in range(3))
    torch.testing.assert_close(gates, expected_gates)
    torch.testing.assert_close(fused, expected)


class TinyEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, **inputs):
        batch = next(iter(inputs.values())).shape[0]
        hidden = self.proj(torch.ones(batch, 2, self.config.hidden_size))
        return SimpleNamespace(last_hidden_state=hidden)


def test_model_shapes_and_gradients():
    cfg = ModelConfig(fusion_dim=16, head_hidden_dim=8)
    model = TGMFACAC(cfg, TinyEncoder(12), TinyEncoder(10))
    batch = dict(
        pixel_values=torch.rand(3, 3, 224, 224),
        input_ids=torch.ones(3, 4, dtype=torch.long),
        attention_mask=torch.ones(3, 4, dtype=torch.long),
        personality=torch.randn(3, 5),
    )
    logits = model(**batch)
    assert logits.shape == (3, 20)
    logits.sum().backward()
    assert model.fusion.gate.weight.grad is not None
    torch.testing.assert_close(model.eval().predict_proba(**batch).sum(1), torch.ones(3))
    groups = model.parameter_groups(1e-5, 1e-3, 0.1)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))


def test_personality_profiles():
    answers = {q: 0.0 for q in range(1, 11)}
    answers.update({6: 2.0, 1: -2.0})
    assert big_five_scores(answers).tolist() == [0, 0, 2, 0, 0]

    ads = pd.DataFrame({"category": [1, 1, 1], "index": [1, 2, 16]})
    traits = np.array([[1.0] * 5, [-1.0] * 5], dtype=np.float32)
    ratings = np.zeros((2, 20, 15), dtype=np.float32)
    ratings[0, 0, 0], ratings[1, 0, 0] = 5, 4  # weights 2 and 1
    profiles, likes = audience_profiles(ads, traits, ratings, like_threshold=4)
    np.testing.assert_allclose(profiles[0], 1 / 3, rtol=1e-6)
    assert np.isnan(profiles[1:]).all() and likes.tolist() == [2, 0, 0]
    scaled, mean, _ = standardise_profiles(profiles, np.array([0, 1]))
    assert not np.isnan(scaled).any()
    np.testing.assert_allclose(mean, 1 / 3, rtol=1e-6)
