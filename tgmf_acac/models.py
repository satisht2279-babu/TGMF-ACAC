"""TGMF-ACAC network (manuscript sections 3.2 - 3.4)."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from .config import ModelConfig


class GatedMultimodalFusion(nn.Module):
    """GMA-Net fusion, eqs. (5)-(8), for any number of modalities.

    (5)  f~_i = W_i f_i + b_i
    (6)  g_i  = sigmoid(W_g [f~_1; ...; f~_n] + b_g)      (one vector gate per modality)
    (7)  f_fused = sum_i g_i * f~_i                       (element-wise product)
    (8)  F_final = f_fused
    """

    def __init__(self, input_dims: list[int], fusion_dim: int):
        super().__init__()
        self.align = nn.ModuleList(nn.Linear(d, fusion_dim) for d in input_dims)
        n = len(input_dims)
        self.gate = nn.Linear(n * fusion_dim, n * fusion_dim)
        self.n_modalities = n
        self.fusion_dim = fusion_dim
        self.output_dim = fusion_dim

    def forward(self, features: list[torch.Tensor]):
        if len(features) != self.n_modalities:
            raise ValueError(f"expected {self.n_modalities} modalities, got {len(features)}")
        aligned = [layer(f) for layer, f in zip(self.align, features)]
        gates = torch.sigmoid(self.gate(torch.cat(aligned, dim=-1)))
        gates = gates.view(-1, self.n_modalities, self.fusion_dim)
        fused = (gates * torch.stack(aligned, dim=1)).sum(dim=1)
        return fused, gates


class ConcatFusion(nn.Module):
    """Ablation: aligned features (eq. 5) concatenated, without a gate."""

    def __init__(self, input_dims: list[int], fusion_dim: int):
        super().__init__()
        self.align = nn.ModuleList(nn.Linear(d, fusion_dim) for d in input_dims)
        self.output_dim = fusion_dim * len(input_dims)

    def forward(self, features: list[torch.Tensor]):
        aligned = [layer(f) for layer, f in zip(self.align, features)]
        return torch.cat(aligned, dim=-1), None


class MeanFusion(nn.Module):
    """Ablation: aligned features (eq. 5) averaged, i.e. fixed equal weights."""

    def __init__(self, input_dims: list[int], fusion_dim: int):
        super().__init__()
        self.align = nn.ModuleList(nn.Linear(d, fusion_dim) for d in input_dims)
        self.output_dim = fusion_dim

    def forward(self, features: list[torch.Tensor]):
        aligned = [layer(f) for layer, f in zip(self.align, features)]
        return torch.stack(aligned, dim=1).mean(dim=1), None


FUSIONS = {"gated": GatedMultimodalFusion, "concat": ConcatFusion, "mean": MeanFusion}
MODALITIES = ("image", "text", "personality")


def group_parameters(named_parameters, is_pretrained, backbone_lr, head_lr, weight_decay):
    """Small LR for pretrained weights, larger LR for new layers; no bias decay."""
    groups: dict[tuple[float, float], list] = {}
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        lr = backbone_lr if is_pretrained(name) else head_lr
        decay = 0.0 if param.ndim <= 1 else weight_decay
        groups.setdefault((lr, decay), []).append(param)
    return [{"params": p, "lr": lr, "weight_decay": wd} for (lr, wd), p in groups.items()]


class ClassificationHead(nn.Module):
    """Dense (9) -> ReLU (10) -> Dropout (11) -> fully connected.

    Returns logits; softmax (12) is applied inside the cross-entropy loss during
    training and by `TGMFACAC.predict_proba` at inference.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.dense = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.activation(self.dense(x))))


class TGMFACAC(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        image_encoder: nn.Module | None = None,
        text_encoder: nn.Module | None = None,
    ):
        super().__init__()
        unknown = set(cfg.modalities) - set(MODALITIES)
        if unknown or not cfg.modalities:
            raise ValueError(f"modalities must be a non-empty subset of {MODALITIES}")
        self.cfg = cfg
        use_image, use_text = "image" in cfg.modalities, "text" in cfg.modalities
        if use_image and image_encoder is None:
            image_encoder = AutoModel.from_pretrained(
                cfg.vit_name, add_pooling_layer=False, dtype=torch.float32
            )
        if use_text and text_encoder is None:
            text_encoder = AutoModel.from_pretrained(cfg.text_name, dtype=torch.float32)
        self.image_encoder = image_encoder if use_image else None
        self.text_encoder = text_encoder if use_text else None
        if cfg.freeze_embeddings:
            for encoder in self.pretrained_encoders():
                if hasattr(encoder, "embeddings"):
                    encoder.embeddings.requires_grad_(False)

        sizes = {"personality": cfg.personality_dim}
        if use_image:
            sizes["image"] = self.image_encoder.config.hidden_size
        if use_text:
            sizes["text"] = self.text_encoder.config.hidden_size
        self.modalities = [name for name in MODALITIES if name in cfg.modalities]
        self.fusion = FUSIONS[cfg.fusion](
            [sizes[name] for name in self.modalities], cfg.fusion_dim
        )
        self.head = ClassificationHead(
            self.fusion.output_dim, cfg.head_hidden_dim, cfg.num_classes, cfg.dropout
        )

    def pretrained_encoders(self) -> list[nn.Module]:
        return [e for e in (self.image_encoder, self.text_encoder) if e is not None]

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        personality: torch.Tensor,
    ) -> torch.Tensor:
        features = []
        if self.image_encoder is not None:
            # `pixel_values` arrive min-max scaled to [0, 1]; the pretrained ViT
            # expects them centred as (x - 0.5) / 0.5.
            pixels = (pixel_values - 0.5) / 0.5
            output = self.image_encoder(pixel_values=pixels)
            features.append(output.last_hidden_state[:, 0].float())
        if self.text_encoder is not None:
            output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            features.append(output.last_hidden_state[:, 0].float())
        if "personality" in self.modalities:
            features.append(personality.float())

        fused, _ = self.fusion(features)
        return self.head(fused)

    @torch.no_grad()
    def predict_proba(self, **batch) -> torch.Tensor:
        return torch.softmax(self(**batch).float(), dim=-1)

    def parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        return group_parameters(
            self.named_parameters(),
            lambda name: name.startswith(("image_encoder.", "text_encoder.")),
            backbone_lr,
            head_lr,
            weight_decay,
        )
