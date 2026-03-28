"""Morphological features for German noun lemmas (suffixes, length, compound heuristic)."""

from __future__ import annotations

import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Common Fugen between morphemes (heuristic; not a full decompounder).
FUGEN_SPLIT = re.compile(
    r"(?<=[a-zäöüß])(?:ens|en|er|em|es|s|e|n)(?=[a-zäöüß])",
    re.IGNORECASE,
)

CAT_COLS = ["suf1", "suf2", "suf3"]
NUM_COLS = [
    "length",
    "num_hyphens",
    "has_internal_upper",
    "compound_flag",
    "longest_segment_len",
]


def suffix_k(word: str, k: int) -> str:
    w = word.lower().strip()
    if not w:
        return "_"
    take = min(len(w), k)
    return w[-take:] if take else "_"


def row_features(lemma: str) -> dict[str, str | int]:
    w = lemma.strip()
    wl = w.lower()
    parts = [p for p in FUGEN_SPLIT.split(wl) if p]
    longest_seg = max((len(p) for p in parts), default=len(wl))
    return {
        "suf1": suffix_k(wl, 1),
        "suf2": suffix_k(wl, 2),
        "suf3": suffix_k(wl, 3),
        "length": len(wl),
        "num_hyphens": wl.count("-"),
        "has_internal_upper": int(any(ch.isupper() for ch in w[1:])),
        "compound_flag": int(len(parts) > 1),
        "longest_segment_len": longest_seg,
    }


def lemmas_to_dataframe(lemmas: list[str]) -> pd.DataFrame:
    return pd.DataFrame([row_features(x) for x in lemmas])


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ],
        remainder="drop",
    )
