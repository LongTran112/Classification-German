"""Train gender classifiers (baselines, LR, RF) and save sklearn Pipelines."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor, lemmas_to_dataframe

LOGGER = logging.getLogger(__name__)

GENDER_TO_ARTICLE = {"m": "der", "f": "die", "n": "das"}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class LastLetterBaseline(BaseEstimator, ClassifierMixin):
    """Predict the most frequent gender in training for each final character."""

    def fit(self, X, y):
        X = np.asarray(X).ravel()
        y = np.asarray(y).ravel()
        buckets: dict[str, list[str]] = {}
        for lemma, g in zip(X, y):
            key = lemma[-1].lower() if lemma else ""
            buckets.setdefault(key, []).append(g)
        self.lookup_ = {k: Counter(v).most_common(1)[0][0] for k, v in buckets.items()}
        self.fallback_ = Counter(y).most_common(1)[0][0]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        X = np.asarray(X).ravel()
        return np.array(
            [self.lookup_.get(lem[-1].lower() if lem else "", self.fallback_) for lem in X],
            dtype=object,
        )


def print_confusion(y_true, y_pred, labels: list[str]) -> None:
    names = [GENDER_TO_ARTICLE[l] for l in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = "true\\pred  " + "  ".join(f"{n:>6}" for n in names)
    LOGGER.info(header)
    for i, row_label in enumerate(names):
        row = "  ".join(f"{cm[i, j]:>6}" for j in range(len(labels)))
        LOGGER.info("%-10s %s", row_label, row)


def error_samples(
    lemmas: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int = 12,
) -> None:
    mask = y_true != y_pred
    idx = np.where(mask)[0][:k]
    if len(idx) == 0:
        LOGGER.info("No errors on held-out set (small or easy data).")
        return
    LOGGER.info("Sample errors (lemma, true, pred):")
    for i in idx:
        LOGGER.info(
            "  %r -> %s (predicted %s)",
            lemmas[i],
            GENDER_TO_ARTICLE[str(y_true[i])],
            GENDER_TO_ARTICLE[str(y_pred[i])],
        )


def run_training(
    data_path: Path,
    test_size: float,
    random_state: int,
    models_dir: Path,
) -> None:
    df = pd.read_csv(data_path)
    if "lemma" not in df.columns or "gender" not in df.columns:
        raise ValueError("CSV must have columns: lemma, gender")
    df = df.dropna(subset=["lemma", "gender"])
    df["lemma"] = df["lemma"].astype(str).str.strip().str.lower()
    df["gender"] = df["gender"].astype(str).str.strip().str.lower()
    valid = df["gender"].isin(["m", "f", "n"])
    df = df.loc[valid].reset_index(drop=True)

    lemmas = df["lemma"].values
    y = df["gender"].values

    if len(df) < 10:
        LOGGER.warning("Very few training rows; metrics will be noisy.")

    X_train, X_test, y_train, y_test = train_test_split(
        lemmas,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train_f = lemmas_to_dataframe(X_train.tolist())
    X_test_f = lemmas_to_dataframe(X_test.tolist())

    labels = ["m", "f", "n"]
    LOGGER.info("Train size=%d, test size=%d", len(X_train), len(X_test))

    # --- Baselines ---
    maj = DummyClassifier(strategy="most_frequent")
    maj.fit(np.zeros((len(y_train), 1)), y_train)
    pred_maj = maj.predict(np.zeros((len(y_test), 1)))
    LOGGER.info("Baseline: majority class")
    LOGGER.info("\n%s", classification_report(y_test, pred_maj, labels=labels, zero_division=0))
    print_confusion(y_test, pred_maj, labels)

    ll = LastLetterBaseline()
    ll.fit(X_train, y_train)
    pred_ll = ll.predict(X_test)
    LOGGER.info("Baseline: last letter only")
    LOGGER.info("\n%s", classification_report(y_test, pred_ll, labels=labels, zero_division=0))
    print_confusion(y_test, pred_ll, labels)

    preprocess = build_preprocessor()

    lr_pipe = Pipeline(
        [
            ("prep", preprocess),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("prep", preprocess),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=24,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    lr_pipe.fit(X_train_f, y_train)
    rf_pipe.fit(X_train_f, y_train)

    pred_lr = lr_pipe.predict(X_test_f)
    pred_rf = rf_pipe.predict(X_test_f)

    f1_lr_macro = f1_score(y_test, pred_lr, average="macro", labels=labels, zero_division=0)
    f1_rf_macro = f1_score(y_test, pred_rf, average="macro", labels=labels, zero_division=0)

    LOGGER.info("LogisticRegression (macro F1=%.4f)", f1_lr_macro)
    LOGGER.info("\n%s", classification_report(y_test, pred_lr, labels=labels, zero_division=0))
    print_confusion(y_test, pred_lr, labels)
    error_samples(X_test, y_test, pred_lr)

    LOGGER.info("RandomForest (macro F1=%.4f)", f1_rf_macro)
    LOGGER.info("\n%s", classification_report(y_test, pred_rf, labels=labels, zero_division=0))
    print_confusion(y_test, pred_rf, labels)
    error_samples(X_test, y_test, pred_rf)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipe, models_dir / "gender_lr.joblib")
    joblib.dump(rf_pipe, models_dir / "gender_rf.joblib")
    LOGGER.info("Saved %s and %s", models_dir / "gender_lr.joblib", models_dir / "gender_rf.joblib")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = project_root()
    p = argparse.ArgumentParser(description="Train der/die/das classifiers.")
    p.add_argument(
        "--data",
        type=Path,
        default=root / "data" / "processed" / "german_nouns.csv",
        help="CSV with lemma,gender (m/f/n). Use data/sample/nouns_small.csv for a quick run.",
    )
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--models-dir", type=Path, default=root / "models")
    args = p.parse_args(argv)

    if not args.data.is_file():
        LOGGER.error(
            "Data file not found: %s\nRun: python -m src.download_data\nOr: python -m src.train --data %s",
            args.data,
            root / "data" / "sample" / "nouns_small.csv",
        )
        return 1

    run_training(args.data, args.test_size, args.random_state, args.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
