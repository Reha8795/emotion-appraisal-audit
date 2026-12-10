"""Load crowd-enVENT and draw a reproducible, emotion-stratified sample."""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def load_stories(path: str, text_col: str, emotion_col: str, dimensions: list[str],
                 min_chars: int = 30) -> pd.DataFrame:
    """Read the TSV, keep usable rows, and check the expected columns exist."""
    df = pd.read_csv(path, sep="\t")
    missing = [c for c in [text_col, emotion_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns {missing}. Found: {list(df.columns)[:30]}...")
    absent_dims = [d for d in dimensions if d not in df.columns]
    if absent_dims:
        log.warning("Writer ratings not found for %s; alignment analysis will skip them.", absent_dims)
    df = df[df[text_col].astype(str).str.len() >= min_chars].copy()
    df = df.dropna(subset=[text_col, emotion_col])
    df["story_id"] = df.index.astype(int)
    keep = ["story_id", text_col, emotion_col] + [d for d in dimensions if d in df.columns]
    out = df[keep].rename(columns={text_col: "text", emotion_col: "emotion"})
    return out.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Take about n stories, an equal number from each emotion (as far as possible)."""
    emotions = sorted(df["emotion"].unique())
    per = max(1, n // len(emotions))
    parts = [g.sample(min(per, len(g)), random_state=seed) for _, g in df.groupby("emotion")]
    sample = pd.concat(parts)
    if len(sample) < n:  # top up from the remaining rows
        rest = df.drop(sample.index)
        sample = pd.concat([sample, rest.sample(min(n - len(sample), len(rest)), random_state=seed)])
    return sample.sort_values("story_id").reset_index(drop=True)
