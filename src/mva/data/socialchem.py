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
}

# Schemes that also train on the rule-of-thumb text, to teach stance: "cheating on your
# partner" (the action) is a violation, but "It's wrong to cheat on your partner" (the RoT
# condemning it) upholds the value.
ROT_SCHEMES = {"positive_rot"}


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


def build_labels(df, value, scheme="positive"):
    """Return labeled rows for one value's classifier, from the train, dev, and test splits.

    Only rows whose `rot-moral-foundations` includes SOCIALCHEM_TAGS[value] are used: each
    classifier sees only its own value's rule-of-thumb judgments, never another value's.
    Callers separate the splits themselves using the `split` column.

    Output columns: label (see SCHEMES), situation, action (the text scored: the action, or the
    RoT for RoT rows), source ("action" or "rot"), the source columns, split.

    For ROT_SCHEMES, each distinct (situation, RoT) also becomes an example with the RoT as the
    text: label 1 if its judgment is non-zero (it condemns a bad act or endorses a good one, so
    it upholds the value either way), 0 if the judgment is 0 ("it's okay to...", neutral).
    """
    tag = SOCIALCHEM_TAGS[value]
    df = df[df["rot-moral-foundations"].str.contains(tag, na=False, regex=False)]
    df = df[df["split"].isin(["train", "dev", "test"])]
    df = df.dropna(subset=["action-moral-judgment"]).copy()
    df["label"] = df["action-moral-judgment"].astype(int).map(SCHEMES[scheme])
    df["source"] = "action"
    cols = ["label", "situation", "action", "source", "rot-moral-foundations",
            "action-moral-judgment", "rot-bad", "split"]
    if scheme not in ROT_SCHEMES:
        return df[cols]

    rot = df.dropna(subset=["rot"]).drop_duplicates(subset=["situation", "rot"]).copy()
    rot["action"] = rot["rot"]
    rot["label"] = (rot["action-moral-judgment"] != 0).astype(int)
    rot["source"] = "rot"
    return pd.concat([df[cols], rot[cols]], ignore_index=True)
