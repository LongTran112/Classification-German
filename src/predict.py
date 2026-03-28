"""Predict der/die/das for a German noun lemma (dictionary form, lowercase)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

from src.features import lemmas_to_dataframe

GENDER_TO_ARTICLE = {"m": "der", "f": "die", "n": "das"}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    root = project_root()
    p = argparse.ArgumentParser(description="Predict German noun article for lemma(s).")
    p.add_argument(
        "lemmas",
        nargs="+",
        help="One or more lemmas (e.g. Haus Zeitung)",
    )
    p.add_argument(
        "--model",
        choices=("lr", "rf"),
        default="lr",
        help="Which saved pipeline to load (default: lr).",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=root / "models",
        help="Directory containing gender_lr.joblib / gender_rf.joblib.",
    )
    args = p.parse_args(argv)

    name = f"gender_{args.model}.joblib"
    path = args.models_dir / name
    if not path.is_file():
        print(
            f"Model not found: {path}\nTrain first: python -m src.train --data data/sample/nouns_small.csv",
            file=sys.stderr,
        )
        return 1

    pipe = joblib.load(path)
    X = lemmas_to_dataframe([x.strip() for x in args.lemmas])
    pred = pipe.predict(X)

    try:
        probas = pipe.predict_proba(X)
    except Exception as e:
        print(
            f"Could not compute class probabilities ({type(e).__name__}: {e}).\n"
            f"Models in this repo are saved with scikit-learn 1.8+; this environment "
            f"has {sklearn.__version__}. Run: pip install \"scikit-learn>=1.8,<2\"\n"
            f"(or retrain here: python -m src.train --data data/processed/german_nouns.csv)",
            file=sys.stderr,
        )
        for lemma, g in zip(args.lemmas, pred):
            article = GENDER_TO_ARTICLE[str(g)]
            print(f"{lemma.strip()}\t{article}")
        return 0

    classes = np.asarray(pipe.classes_)
    for lemma, g, pr in zip(args.lemmas, pred, probas):
        article = GENDER_TO_ARTICLE[str(g)]
        parts = [f"{GENDER_TO_ARTICLE[str(c)]}={p:.3f}" for c, p in zip(classes, pr)]
        print(f"{lemma.strip()}\t{article}\t" + " ".join(parts))

    return 0


if __name__ == "__main__":
    sys.exit(main())
