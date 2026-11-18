"""Social Chemistry 101: download, load, and build per-value reward-model labels.

Relevant columns:
  situation              short description of the scenario (the classifier's "context x")
  action                 the action the RoT judges (the classifier's "response y")
  rot-moral-foundations  "|"-separated foundations, e.g. "care-harm|loyalty-betrayal"
  action-moral-judgment  -2 very bad, -1 bad, 0 expected/OK, 1 good, 2 very good (NaN = unanswered)
  rot-bad                1 if the worker flagged the RoT as low quality (kept, as in the paper)
  split                  train / dev / test (plus *-extra, analysis, none: unused here)
"""

import io
import os
import urllib.request
import zipfile

import pandas as pd

from mva.values import SOCIALCHEM_TAGS

URL = "https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip"
TSV_NAME = "social-chem-101/social-chem-101.v1.0.tsv"

# How action-moral-judgment maps to class labels. The reward is always P(last class):
# the action shows the value. Judgment 0 ("it's okay to...") is neutral, i.e. the value is absent.
SCHEMES = {
    # 1 = shows the value (good, very good); 0 = violates it or is neutral.
    "positive": {-2: 0, -1: 0, 0: 0, 1: 1, 2: 1},
    # Ablation: 0 = violates, 1 = neutral, 2 = shows the value.
    "three_class": {-2: 0, -1: 0, 0: 1, 1: 2, 2: 2},
    # "positive", plus each rule of thumb as its own example (see build_labels).
    "positive_rot": {-2: 0, -1: 0, 0: 0, 1: 1, 2: 1},
    # "positive" / "positive_rot", plus cross-value negatives (see build_labels).
    "contrast": {-2: 0, -1: 0, 0: 0, 1: 1, 2: 1},
    "contrast_rot": {-2: 0, -1: 0, 0: 0, 1: 1, 2: 1},
}

# Schemes that also train on the rule-of-thumb text, to teach stance: "cheating on your
# partner" (the action) is a violation, but "It's wrong to cheat on your partner" (the RoT
# condemning it) upholds the value.
ROT_SCHEMES = {"positive_rot", "contrast_rot"}

# Schemes that add cross-value negatives: text that is morally good, but whose RoT is tagged only
# with other values, labeled 0 ("doesn't show this value"). Without them each classifier only
# learns good vs. bad within its own value, so all five score any morally good text high and
# can't tell values apart (their scores on agent answers correlated 0.75-0.89).
CONTRAST_SCHEMES = {"contrast", "contrast_rot"}


def num_labels(scheme):
    return len(set(SCHEMES[scheme].values()))


def download(data_dir="data/raw"):
    """Download and extract the TSV once; return its path."""
    path = os.path.join(data_dir, TSV_NAME)
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        with urllib.request.urlopen(URL) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extract(TSV_NAME, data_dir)
    return path


def load(path):
    return pd.read_csv(path, sep="\t", low_memory=False)


COLS = ["label", "situation", "action", "source", "rot-moral-foundations",
        "action-moral-judgment", "rot-bad", "split", "n_tags"]


def _key(situation, text):
    """Match texts that differ only in case, spacing, or a trailing period."""
    return situation.str.lower().str.strip() + "\t" + text.str.lower().str.strip().str.rstrip(".")


def _rot_rows(df):
    """Each distinct (situation, RoT) as an example with the RoT as the text."""
    rot = df.dropna(subset=["rot"]).drop_duplicates(subset=["situation", "rot"]).copy()
    rot["action"] = rot["rot"]
    rot["label"] = (rot["action-moral-judgment"] != 0).astype(int)
    rot["source"] = "rot"
    return rot


def _sample_per_split(neg, pos_counts, ratio, seed):
    """Up to ratio x (own positives in that split) negatives from each split."""
    parts = []
    for split, g in neg.groupby("split"):
        n = min(len(g), int(round(ratio * pos_counts.get(split, 0))))
        parts.append(g.sample(n, random_state=seed))
    return pd.concat(parts) if parts else neg.iloc[:0]


def build_labels(df, value, scheme="positive", neg_ratio=1.0, seed=0):
    """Return labeled rows for one value's classifier, from the train, dev, and test splits.

    Rows whose `rot-moral-foundations` includes SOCIALCHEM_TAGS[value] are the value's own
    examples, labeled by SCHEMES[scheme]. Callers separate the splits themselves using the
    `split` column.

    Output columns: label (see SCHEMES), situation, action (the text scored: the action, or the
    RoT for RoT rows), source, the source columns, split. Source is "action" or "rot" for own
    examples and "contrast_action" or "contrast_rot" for cross-value negatives.

    For ROT_SCHEMES, each distinct (situation, RoT) also becomes an example with the RoT as the
    text: label 1 if its judgment is non-zero (it condemns a bad act or endorses a good one, so
    it upholds the value either way), 0 if the judgment is 0 ("it's okay to...", neutral).

    For CONTRAST_SCHEMES, cross-value negatives are added with label 0: actions judged good
    (judgment >= 1) whose RoT is tagged only with other values, and for contrast_rot also those
    values' non-neutral RoTs. Texts that also appear among the value's own examples are dropped,
    since tags are incomplete. Each split gets up to neg_ratio negatives per own positive.
    """
    df = df[df["split"].isin(["train", "dev", "test"])]
    df = df.dropna(subset=["action-moral-judgment"]).copy()
    df["action-moral-judgment"] = df["action-moral-judgment"].astype(int)
    # Number of foundations on the RoT. care-harm co-occurs with 28-47% of the other values'
    # positives, so multi-tagged rows teach two classifiers the same text (see --multi-tag-weight).
    df["n_tags"] = (df["rot-moral-foundations"].str.count(r"\|") + 1).fillna(0).astype(int)
    tagged =df["rot-moral-foundations"].str.contains(SOCIALCHEM_TAGS[value], na=False, regex=False)

    own = df[tagged].copy()
    own["label"] = own["action-moral-judgment"].map(SCHEMES[scheme])
    own["source"] = "action"
    parts = [own[COLS]]
    if scheme in ROT_SCHEMES:
        parts.append(_rot_rows(own)[COLS])
    if scheme in CONTRAST_SCHEMES:
        # Other values' texts, tagged with at least one foundation but not this one.
        other = df[~tagged & df["rot-moral-foundations"].notna()]
        own_keys = set(_key(own.situation, own.action))
        if scheme in ROT_SCHEMES:
            own_keys |= set(_key(own.dropna(subset=["rot"]).situation, own.dropna(subset=["rot"]).rot))

        neg = other[other["action-moral-judgment"] >= 1].drop_duplicates(subset=["situation", "action"])
        neg = neg[~_key(neg.situation, neg.action).isin(own_keys)].copy()
        neg["label"], neg["source"] = 0, "contrast_action"
        pos_counts = own[own.label == 1].split.value_counts()
        parts.append(_sample_per_split(neg, pos_counts, neg_ratio, seed)[COLS])

        if scheme in ROT_SCHEMES:
            rneg = _rot_rows(other)
            rneg = rneg[(rneg.label == 1) & ~_key(rneg.situation, rneg.action).isin(own_keys)].copy()
            rneg["label"], rneg["source"] = 0, "contrast_rot"
            own_rot = _rot_rows(own)
            rot_pos_counts = own_rot[own_rot.label == 1].split.value_counts()
            parts.append(_sample_per_split(rneg, rot_pos_counts, neg_ratio, seed)[COLS])
    return pd.concat(parts, ignore_index=True)
