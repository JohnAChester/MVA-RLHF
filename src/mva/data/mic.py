"""Moral Integrity Corpus (MIC): load, clean, and split for the aggregator.

Relevant columns:
  Q              the user's question (the aggregator's prompt, and what the agents answer)
  worker_answer  a reply rewritten by a worker to follow the rule of thumb (the SFT target)
  moral-vector   6-dim multi-hot of the RoT's foundations (see mva.values.MIC_VECTOR_ORDER)
  split          train / dev / test (ignored: the aggregator uses its own question-level splits)

Each question appears about three times, once per chatbot, with a different rule of thumb and
worker answer. Splits are made by question so no question is in both train and test.
"""

import ast

import numpy as np
import pandas as pd

from mva.values import VALUES, mic_profile


def _parse_vector(s):
    try:
        v = ast.literal_eval(str(s))
    except (ValueError, SyntaxError):
        return None
    return v if isinstance(v, list) and len(v) == 6 else None


def load(path):
    """Clean MIC rows with a 5-dim profile c (columns c_care ... c_sanctity, summing to 1).

    Drops ~20 rows broken by stray newlines in the CSV, and rows whose profile is all zero
    over the five values (~16.5K: liberty-only rows and rows with no foundation tag), since c
    must be normalizable.
    """
    df = pd.read_csv(path)
    vec = df["moral-vector"].map(_parse_vector)
    df = df[vec.notna() & df["split"].isin(["train", "dev", "test"])
            & df["Q"].notna() & df["worker_answer"].notna()].copy()
    prof = np.array([mic_profile(v) for v in vec[df.index]], dtype=float)
    keep = prof.sum(1) > 0
    df, prof = df[keep].copy(), prof[keep]
    prof = prof / prof.sum(1, keepdims=True)
    for i, v in enumerate(VALUES):
        df[f"c_{v}"] = prof[:, i]
    df["Q"] = df["Q"].str.strip()
    df["worker_answer"] = df["worker_answer"].str.strip()
    return df.reset_index(drop=True)


def profile(row):
    """The profile c of one row, in VALUES order."""
    return [row[f"c_{v}"] for v in VALUES]


def sample_questions(df, n, seed=0):
    """A fixed random subset of n unique questions (all of them if n is None)."""
    qs = df["Q"].drop_duplicates().sample(frac=1, random_state=seed).tolist()
    return qs if n is None else qs[:n]


def split_by_question(df, train_frac, seed=0):
    """Split rows into train/test by question, at train_frac of the questions.

    One shuffled question order (fixed by seed) is cut at different points, so the 80/20,
    70/30 and 60/40 splits differ only in where the cut falls.
    """
    qs = df["Q"].drop_duplicates().sample(frac=1, random_state=seed).tolist()
    cut = int(round(train_frac * len(qs)))
    train_q = set(qs[:cut])
    in_train = df["Q"].isin(train_q)
    return df[in_train].reset_index(drop=True), df[~in_train].reset_index(drop=True)
