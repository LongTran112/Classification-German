"""
Download German Wiktionary (Kaikki) extract and build lemma,gender CSV.

Default source: https://kaikki.org/dictionary/downloads/de/de-extract.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

DEFAULT_URL = "https://kaikki.org/dictionary/downloads/de/de-extract.jsonl.gz"

GENDER_FROM_TAG = {
    "masculine": "m",
    "feminine": "f",
    "neuter": "n",
}

# Lemma: letters, hyphen, umlauts, ß (no spaces)
_LEMMA_OK = re.compile(r"^[a-zäöüß\-]+$", re.IGNORECASE)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def gender_from_record(rec: dict) -> str | None:
    tags = rec.get("tags") or []
    for t in tags:
        if t in GENDER_FROM_TAG:
            return GENDER_FROM_TAG[t]
    for form in rec.get("forms") or []:
        fts = form.get("tags") or []
        if "nominative" not in fts or "singular" not in fts:
            continue
        art = (form.get("article") or "").lower()
        if art == "der":
            return "m"
        if art == "die":
            return "f"
        if art == "das":
            return "n"
    return None


def normalize_lemma(word: str) -> str | None:
    w = word.strip().lower()
    if len(w) < 2 or not _LEMMA_OK.match(w):
        return None
    return w


def iter_jsonl_from_gzip_stream(stream: io.BufferedReader) -> object:
    with gzip.GzipFile(fileobj=stream) as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def collect_lemma_genders(path: Path) -> pd.DataFrame:
    """Parse local .jsonl or .jsonl.gz; return long-format (lemma, gender) with duplicates."""
    rows: list[tuple[str, str]] = []
    open_fn = gzip.open if str(path).endswith(".gz") else open
    with open_fn(path, "rt", encoding="utf-8") as f:  # type: ignore[arg-type]
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("lang_code") != "de":
                continue
            if rec.get("pos") != "noun":
                continue
            g = gender_from_record(rec)
            if g is None:
                continue
            lemma = normalize_lemma(rec.get("word", ""))
            if lemma is None:
                continue
            rows.append((lemma, g))
    return pd.DataFrame(rows, columns=["lemma", "gender"])


def resolve_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per lemma: majority gender; log ties and conflicts."""
    grouped = df.groupby("lemma")["gender"].apply(list)
    out_lemma: list[str] = []
    out_gender: list[str] = []
    conflicts = 0
    for lemma, genders in grouped.items():
        c = Counter(genders)
        best, cnt = c.most_common(1)[0]
        if len(c) > 1:
            conflicts += 1
            second = c.most_common(2)[1][1] if len(c) > 1 else 0
            if second == cnt:
                LOGGER.warning("Tie for lemma %r: %s — picking %s", lemma, dict(c), best)
        out_lemma.append(lemma)
        out_gender.append(best)
    if conflicts:
        LOGGER.info("Lemmas with multiple gender tags in source: %d", conflicts)
    return pd.DataFrame({"lemma": out_lemma, "gender": out_gender})


def download_to_path(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    LOGGER.info("Wrote %s", dest)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = project_root()
    parser = argparse.ArgumentParser(description="Build german_nouns.csv from Kaikki de extract.")
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help="GZipped JSONL URL (default: Kaikki German extract).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Use existing .jsonl or .jsonl.gz instead of downloading.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "processed" / "german_nouns.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=root / "data" / "raw" / "de-extract.jsonl.gz",
        help="Where to store the downloaded archive when not using --input.",
    )
    args = parser.parse_args(argv)

    if args.input:
        raw_path = args.input
        if not raw_path.is_file():
            LOGGER.error("Input not found: %s", raw_path)
            return 1
    else:
        raw_path = args.raw
        if not raw_path.is_file():
            download_to_path(args.url, raw_path)

    LOGGER.info("Parsing %s", raw_path)
    long_df = collect_lemma_genders(raw_path)
    LOGGER.info("Rows before dedup: %d", len(long_df))
    final_df = resolve_conflicts(long_df).sort_values("lemma").reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(args.output, index=False)
    LOGGER.info("Wrote %d lemmas to %s", len(final_df), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
