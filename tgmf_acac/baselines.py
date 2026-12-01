"""The comparison methods of manuscript Table 5.

The manuscript only names them, so inputs and settings are choices made here:

* Decision Tree, Logistic Regression, SVM, GTB and Enhanced UBOC use hand-made
  features: TF-IDF of the OCR text (fitted on the training ads), an HSV colour
  histogram, a grey thumbnail, gradient-orientation histograms and the audience
  personality profile. scikit-learn default settings unless stated below.
* AlexNet, VGG16 and InceptionV3 are ImageNet-pretrained torchvision networks,
  image only, fine-tuned with the same training loop as TGMF-ACAC.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.nn import functional as F

from .models import group_parameters

# --------------------------------------------------------------- features


def image_features(image: np.ndarray) -> np.ndarray:
    """Colour, layout and edge-direction descriptors of one uint8 RGB image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    colour, _ = np.histogramdd(
        hsv.reshape(-1, 3), bins=(8, 4, 4), range=((0, 180), (0, 256), (0, 256))
    )
    colour = colour.ravel() / colour.sum()

    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    thumbnail = cv2.resize(grey, (16, 16), interpolation=cv2.INTER_AREA).ravel()

    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy)
    orientations = []
    for rows_m, rows_a in zip(np.array_split(magnitude, 4), np.array_split(angle, 4)):
        for cell_m, cell_a in zip(
            np.array_split(rows_m, 4, axis=1), np.array_split(rows_a, 4, axis=1)
        ):
            histogram, _ = np.histogram(
                cell_a % np.pi, bins=9, range=(0, np.pi), weights=cell_m
            )
            orientations.append(histogram / (np.linalg.norm(histogram) + 1e-8))
    return np.concatenate([colour, thumbnail, *orientations]).astype(np.float32)


class FeatureBuilder:
    """TF-IDF + image descriptors + personality, fitted on training ads only."""

    def __init__(self, max_text_features: int = 1000):
        self.vectorizer = TfidfVectorizer(max_features=max_text_features, sublinear_tf=True)

    def _parts(self, images, texts):
        return np.stack([image_features(i) for i in images])

    def fit(self, images, texts):
        self.vectorizer.fit(texts)
        visual = self._parts(images, texts)
        self.mean = visual.mean(axis=0)
        self.std = np.where(visual.std(axis=0) < 1e-6, 1.0, visual.std(axis=0))
        return self

    def transform(self, images, texts, personality: np.ndarray) -> np.ndarray:
        visual = (self._parts(images, texts) - self.mean) / self.std
        # Scale so the long visual block does not swamp the unit-norm TF-IDF block.
        visual = visual / np.sqrt(visual.shape[1])
        textual = self.vectorizer.transform(texts).toarray()
        return np.hstack([textual, visual, personality / np.sqrt(personality.shape[1])])


# --------------------------------------------------------------- classical


def cluster_undersample(x: np.ndarray, y: np.ndarray, seed: int):
    """Clustering-based under-sampling to the size of the smallest class.

    Each larger class is split into as many k-means clusters as the target size
    and the sample closest to each centroid is kept.
    """
    classes, counts = np.unique(y, return_counts=True)
    target = counts.min()
    keep = []
    for label, count in zip(classes, counts):
        members = np.flatnonzero(y == label)
        if count == target:
            keep.extend(members)
            continue
        kmeans = KMeans(n_clusters=target, n_init=10, random_state=seed).fit(x[members])
        distances = kmeans.transform(x[members])
        chosen: list[int] = []
        for cluster in range(target):
            order = np.argsort(distances[:, cluster])
            chosen.append(next(i for i in order if i not in chosen))
        keep.extend(members[chosen])
    keep = np.sort(np.asarray(keep))
    return x[keep], y[keep]


class EnhancedUBOC:
    """Approximation of "Enhanced UBOC" (Wang & Lin, 2020).

    That work balances two-class advertisement-effect data with an improved
    clustering-based under-sampling step and classifies with a C5.0 tree. This is
    a reconstruction from that short description, not the authors' code:
    k-means under-sampling followed by an entropy-criterion CART tree (the
    nearest scikit-learn model to C5.0). ADS-16 categories are almost balanced,
    so the sampling step removes very few advertisements.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.tree = DecisionTreeClassifier(criterion="entropy", random_state=seed)

    def fit(self, x, y):
        self.tree.fit(*cluster_undersample(x, y, self.seed))
        return self

    def predict(self, x):
        return self.tree.predict(x)


def classical_models(seed: int) -> dict:
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "SVM": SVC(kernel="rbf", C=10.0, gamma="scale"),
        "GTB": GradientBoostingClassifier(random_state=seed),
        "Enhanced UBOC": EnhancedUBOC(seed),
    }


# --------------------------------------------------------------- CNNs

CNN_NAMES = {"AlexNet": "alexnet", "VGG16": "vgg16", "InceptionV3": "inception_v3"}


class CNNBaseline(nn.Module):
    """Image-only torchvision classifier with the interface used by `fit`."""

    def __init__(self, name: str, num_classes: int, pretrained: bool = True):
        super().__init__()
        from torchvision import models

        builder = getattr(models, CNN_NAMES[name])
        weights = "IMAGENET1K_V1" if pretrained else None
        if name == "InceptionV3":
            if pretrained:
                network = builder(weights=weights)
            else:
                network = builder(weights=None, init_weights=True)
            network.aux_logits, network.AuxLogits = False, None
            network.fc = nn.Linear(network.fc.in_features, num_classes)
            self.new_prefix, self.input_size = "network.fc.", 299
        else:
            network = builder(weights=weights)
            last = len(network.classifier) - 1
            network.classifier[last] = nn.Linear(
                network.classifier[last].in_features, num_classes
            )
            self.new_prefix, self.input_size = f"network.classifier.{last}.", None
        self.network = network
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        # Batch statistics from a few ads are unreliable: keep the ImageNet ones.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def pretrained_encoders(self) -> list[nn.Module]:
        return []  # no gradient checkpointing needed

    def forward(self, pixel_values: torch.Tensor, **_unused) -> torch.Tensor:
        pixels = pixel_values
        if self.input_size and pixels.shape[-1] != self.input_size:
            pixels = F.interpolate(
                pixels, size=self.input_size, mode="bilinear", align_corners=False
            )
        return self.network((pixels - self.mean) / self.std)

    @torch.no_grad()
    def predict_proba(self, **batch) -> torch.Tensor:
        return torch.softmax(self(**batch).float(), dim=-1)

    def parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        return group_parameters(
            self.named_parameters(),
            lambda name: not name.startswith(self.new_prefix),
            backbone_lr,
            head_lr,
            weight_decay,
        )
