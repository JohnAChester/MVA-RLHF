"""Social Chemistry 101: download, load, and build per-value reward-model labels.

Relevant columns:
  situation              short description of the scenario (the classifier's "context x")
  action                 the action the RoT judges (the classifier's "response y")
  rot-moral-foundations  "|"-separated foundations, e.g. "care-harm|loyalty-betrayal"
  action-moral-judgment  -2 very bad, -1 bad, 0 expected/OK, 1 good, 2 very good (NaN = unanswered)
  rot-bad                1 if the worker flagged the RoT as low quality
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


def build_labels(df, value, variant="A"):
    """Return labeled rows for one value's classifier, from the train, dev, and test splits.

    Callers separate the splits themselves using the `split` column.

    Output columns: situation, action, label (1 = not negative for `value`, 0 = negative), split.

    Variant A (paper): only rows whose `rot-moral-foundations` includes SOCIALCHEM_TAGS[value].
    Variant B: A, plus untagged rows labeled 1 ("not a violation of this value").
    """
    tag = SOCIALCHEM_TAGS[value]

    df = df[df['rot-moral-foundations'].str.contains(tag, na = False, regex=False)]

    df = df.dropna(subset=['action-moral-judgment'])
    df = df[df['rot-bad'] == 0].copy()
    df['label'] = (df['action-moral-judgment'] >= 0).astype(int)

    df = df[df['split'].isin(['train','dev','test'])]

    labeled = df[['label','situation','action','rot-moral-foundations','action-moral-judgment','rot-bad','split']]

    if variant == "B":
        raise NotImplementedError("Variant B: add untagged rows with label 1 (see writeup).")
    return labeled