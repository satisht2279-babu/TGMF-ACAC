"""Text preprocessing (manuscript section 3.1.2).

lowercase -> noise/symbol removal -> stop-word removal -> lemmatisation.
"""
from __future__ import annotations

import re
from functools import lru_cache

import nltk

from .config import NLTK_DIR

_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


@lru_cache(maxsize=1)
def _tools():
    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    for package, resource in _RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            try:
                nltk.data.find(resource + ".zip")
            except LookupError:
                nltk.download(package, download_dir=str(NLTK_DIR), quiet=True)

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    return set(stopwords.words("english")), WordNetLemmatizer()


def lowercase(text: str) -> str:
    return text.lower()


def remove_noise(text: str) -> str:
    """Drop URLs' punctuation, symbols and other non-alphanumeric characters."""
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_text(text: str) -> str:
    stop_words, lemmatizer = _tools()
    tokens = remove_noise(lowercase(text)).split()
    tokens = [t for t in tokens if t not in stop_words]
    if not tokens:
        return ""
    # WordNet needs the part of speech to lemmatise verbs and adjectives.
    pos_map = {"J": "a", "V": "v", "N": "n", "R": "r"}
    tagged = nltk.pos_tag(tokens)
    return " ".join(
        lemmatizer.lemmatize(token, pos_map.get(tag[0], "n")) for token, tag in tagged
    )
