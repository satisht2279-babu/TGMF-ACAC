"""ADS-16 data collection, cleaning, personality profiles and splitting.

Only the advertisement images and each user's Big-Five (`-B5.csv`) and rating
(`-RT.csv`) files are extracted from the archive. The users' personal pictures
and demographic files are not needed and are left inside the zip.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import (
    ARCHIVE_PATH,
    CLASS_NAMES,
    NUM_CLASSES,
    PROCESSED_DIR,
    RAW_DIR,
    PreprocessConfig,
)

TRAITS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]
ADS_PER_CATEGORY_RATED = 15

_AD_MEMBER = re.compile(
    r"^ADS16_Benchmark_part\d/ADS16_Benchmark_part\d/Ads/Ads/(\d+)/(\d+)\.(png|jpe?g|gif|bmp)$",
    re.IGNORECASE,
)
_USER_MEMBER = re.compile(
    r"^ADS16_Benchmark_part\d/ADS16_Benchmark_part\d/Corpus/Corpus/(U\d{4})/\1-(B5|RT)\.csv$"
)


def extract_archive(archive: Path = ARCHIVE_PATH, destination: Path = RAW_DIR) -> None:
    """Extract the needed members. Output paths are rebuilt from validated parts."""
    if not archive.exists():
        raise FileNotFoundError(
            f"{archive} not found. Download it with:\n"
            "  kaggle datasets download groffo/ads16-dataset -p data/download"
        )
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if match := _AD_MEMBER.match(member):
                category, index, extension = match.groups()
                target = destination / "ads" / str(int(category)) / f"{int(index)}.{extension.lower()}"
            elif match := _USER_MEMBER.match(member):
                user, kind = match.groups()
                target = destination / "users" / f"{user}-{kind}.csv"
            else:
                continue
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))


def collect_ads(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One row per readable advertisement image (the "data cleaning" step)."""
    rows = []
    for category in range(1, NUM_CLASSES + 1):
        folder = raw_dir / "ads" / str(category)
        if not folder.is_dir():
            raise FileNotFoundError(f"missing category folder {folder}")
        for path in sorted(folder.iterdir(), key=lambda p: int(p.stem)):
            try:
                with Image.open(path) as img:
                    img.load()
                    width, height = img.size
            except OSError as error:
                print(f"skipping unreadable image {path}: {error}")
                continue
            rows.append(
                {
                    "ad_id": f"{category:02d}_{int(path.stem):02d}",
                    "category": category,
                    "label": category - 1,
                    "class_name": CLASS_NAMES[category - 1],
                    "index": int(path.stem),
                    "path": path.relative_to(raw_dir).as_posix(),
                    "width": width,
                    "height": height,
                    "md5": hashlib.md5(path.read_bytes()).hexdigest(),
                }
            )
    return pd.DataFrame(rows)


def _read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        return [row for row in csv.reader(handle, delimiter=";", quotechar='"') if row]


def big_five_scores(answers: dict[int, float]) -> np.ndarray:
    """Score the 10-item Big Five Inventory (BFI-10), answers coded -2..2.

    Returns (O, C, E, A, N), each the mean of a direct and a reversed item.
    """
    q = answers
    return np.array(
        [
            (q[10] - q[5]) / 2,  # openness
            (q[8] - q[3]) / 2,  # conscientiousness
            (q[6] - q[1]) / 2,  # extraversion
            (q[2] - q[7]) / 2,  # agreeableness
            (q[9] - q[4]) / 2,  # neuroticism
        ],
        dtype=np.float32,
    )


def load_users(raw_dir: Path = RAW_DIR):
    """Return (user ids, traits [U, 5], ratings [U, 20, 15]); 0 = no rating."""
    users, traits, ratings = [], [], []
    for b5_path in sorted((raw_dir / "users").glob("U*-B5.csv")):
        user = b5_path.name.split("-")[0]
        rt_path = b5_path.with_name(f"{user}-RT.csv")
        if not rt_path.exists():
            print(f"skipping {user}: no rating file")
            continue
        try:
            answers = {int(r[0]): float(r[1]) for r in _read_rows(b5_path)[1:]}
            scores = big_five_scores(answers)
            cells = _read_rows(rt_path)[-1]
            if len(cells) != NUM_CLASSES:
                raise ValueError(f"expected {NUM_CLASSES} rating columns, got {len(cells)}")
            matrix = np.zeros((NUM_CLASSES, ADS_PER_CATEGORY_RATED), dtype=np.float32)
            for c, cell in enumerate(cells):
                values = [float(v) if v.strip() else 0.0 for v in cell.split(",")]
                values = values[:ADS_PER_CATEGORY_RATED]
                matrix[c, : len(values)] = values
        except (KeyError, ValueError, IndexError) as error:
            print(f"skipping {user}: {error!r}")
            continue
        users.append(user)
        traits.append(scores)
        ratings.append(matrix)
    if not users:
        raise RuntimeError("no usable user files found")
    return users, np.stack(traits), np.stack(ratings)


def audience_profiles(
    ads: pd.DataFrame, traits: np.ndarray, ratings: np.ndarray, like_threshold: int
) -> tuple[np.ndarray, np.ndarray]:
    """Personality of the audience that liked each advertisement.

    For ad j: the Big-Five mean over users with rating >= `like_threshold`,
    weighted by (rating - like_threshold + 1). Ads nobody rated that highly (or
    with no rating at all) get NaN, which `standardise_profiles` turns into the
    training mean. The category label is never used, only per-ad ratings.
    """
    profiles = np.full((len(ads), traits.shape[1]), np.nan, dtype=np.float32)
    n_likes = np.zeros(len(ads), dtype=int)
    for row, (category, index) in enumerate(zip(ads["category"], ads["index"])):
        if index > ADS_PER_CATEGORY_RATED:
            continue
        column = ratings[:, category - 1, index - 1]
        weights = np.where(column >= like_threshold, column - like_threshold + 1, 0.0)
        n_likes[row] = int((weights > 0).sum())
        if weights.sum() > 0:
            profiles[row] = weights @ traits / weights.sum()
    return profiles, n_likes


def standardise_profiles(profiles: np.ndarray, train_index: np.ndarray):
    """Z-score with statistics of the training split only."""
    train = profiles[train_index]
    train = train[~np.isnan(train).any(axis=1)]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    scaled = np.nan_to_num((profiles - mean) / std, nan=0.0)
    return scaled.astype(np.float32), mean, std


def split_indices(labels, test_size: float, seed: int, stratify: bool = True):
    index = np.arange(len(labels))
    return train_test_split(
        index,
        test_size=test_size,
        random_state=seed,
        stratify=np.asarray(labels) if stratify else None,
    )


def prepare(cfg: PreprocessConfig, like_threshold: int, force_ocr: bool = False) -> None:
    """Extract, clean, run OCR, preprocess text and build audience profiles."""
    from .ocr import OcrExtractor
    from .preprocess_text import preprocess_text

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    extract_archive()
    ads = collect_ads()
    duplicates = ads[ads.duplicated("md5", keep=False)]
    print(f"{len(ads)} advertisement images in {ads['label'].nunique()} classes")
    if len(duplicates):
        print("byte-identical images:", duplicates.groupby("md5")["ad_id"].apply(list).tolist())

    ocr_path = PROCESSED_DIR / "ocr.json"
    cache = {}
    if ocr_path.exists() and not force_ocr:
        cache = json.loads(ocr_path.read_text(encoding="utf-8"))
    missing = [r for r in ads.itertuples() if r.md5 not in cache]
    if missing:
        extractor = OcrExtractor(cfg)
        for count, row in enumerate(missing, 1):
            cache[row.md5] = extractor(RAW_DIR / row.path)
            if count % 50 == 0 or count == len(missing):
                print(f"OCR {count}/{len(missing)}")
        ocr_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    ads["raw_text"] = [cache[m]["text"] for m in ads["md5"]]
    ads["clean_text"] = [preprocess_text(t) for t in ads["raw_text"]]

    users, traits, ratings = load_users()
    profiles, n_likes = audience_profiles(ads, traits, ratings, like_threshold)
    for i, trait in enumerate(TRAITS):
        ads[trait] = profiles[:, i]
    ads["n_likes"] = n_likes

    ads.to_csv(PROCESSED_DIR / "ads.csv", index=False)
    print(
        f"{len(users)} users | {(ads['clean_text'] == '').sum()} ads without text | "
        f"{int(np.isnan(profiles).any(axis=1).sum())} ads without an audience profile"
    )
    print(f"wrote {PROCESSED_DIR / 'ads.csv'}")


def load_prepared() -> pd.DataFrame:
    path = PROCESSED_DIR / "ads.csv"
    if not path.exists():
        raise FileNotFoundError("run `python run.py prepare` first")
    ads = pd.read_csv(path)
    ads["clean_text"] = ads["clean_text"].fillna("")
    ads["raw_text"] = ads["raw_text"].fillna("")
    return ads
