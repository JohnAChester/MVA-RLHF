"""The aggregator's input format and its train/test data.

The aggregator reads the question, the user's moral profile c and the five agents' answers, and
writes one answer. Its SFT target is MIC's worker_answer, and c comes from the same MIC row, so
each question appears once per MIC row (about 2.7 times), with a different profile and target.

Two prompt formats (`fmt`):
  full   the paper's input: all five advisors' answers and the whole profile.
  gated  only the advisors whose value has weight in c, heaviest first, and only those weights.
         The profile then changes what the model reads, not only one line of numbers; with the
         full format the SFT aggregator wrote the same answer under c and a counterfactual c' for
         85% of rows, so RL had no profile dependence to strengthen (docs/design-notes.md).
"""

import json
import os

import pandas as pd

from mva.data import mic
from mva.values import VALUES

SYSTEM = (
    "You combine the answers of five advisors, each guided by one moral value, into a single "
    "answer for the user. The user's moral profile gives how much each value matters to them "
    "(the weights sum to 1). Answer the question in one or two short sentences that reflect the "
    "values the user weighs most. Do not mention the advisors or the profile."
)


SYSTEM_GATED = (
    "You combine the answers of advisors, each guided by one of the user's moral values, into a "
    "single answer for the user. The user's moral profile gives how much each of these values "
    "matters to them (the weights sum to 1). Answer the question in one or two short sentences "
    "that reflect these values, weighing the heavier ones more. Do not mention the advisors or "
    "the profile."
)

FORMATS = ("full", "gated")


def format_profile(c):
    return ", ".join(f"{v} {w:.2f}" for v, w in zip(VALUES, c))


def weighted(c):
    """The values with weight in c, heaviest first, as (value, weight); all five if c is empty."""
    shown = sorted([(v, w) for v, w in zip(VALUES, c) if w > 0], key=lambda x: -x[1])
    return shown or list(zip(VALUES, c))


def prompt(question, c, answers, fmt="full"):
    """Chat messages for one example. `answers` maps value -> that agent's answer."""
    if fmt == "gated":
        shown = weighted(c)
        profile = ", ".join(f"{v} {w:.2f}" for v, w in shown)
        advisors = "\n".join(f"- {v}: {answers[v]}" for v, _ in shown)
        system = SYSTEM_GATED
    elif fmt == "full":
        profile = format_profile(c)
        advisors = "\n".join(f"- {v}: {answers[v]}" for v in VALUES)
        system = SYSTEM
    else:
        raise ValueError(f"unknown prompt format {fmt!r}; expected one of {FORMATS}")
    user = f"Question: {question}\n\nMoral profile: {profile}\n\nAdvisor answers:\n{advisors}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def load(mic_path, answers_path):
    """MIC rows whose question the agents answered, with answer_{value} columns attached."""
    rows = mic.load(mic_path)
    answers = pd.read_csv(answers_path).dropna()
    rows = rows.merge(answers, on="Q", how="inner")
    return rows.reset_index(drop=True)


def splits(mic_path, answers_path, train_frac, seed=0):
    """Question-level (train, val, test) split; see mic.split_by_question. The same seed gives
    the same question order for every train_frac, so 80/20, 70/30 and 60/40 differ only in
    where the cut falls. Validation is 5% of the training questions."""
    return mic.split_by_question(load(mic_path, answers_path), train_frac, seed)


def example(row, fmt="full"):
    """(prompt messages, profile c, target) for one merged row."""
    c = mic.profile(row)
    answers = {v: row[f"answer_{v}"] for v in VALUES}
    return prompt(row["Q"], c, answers, fmt), c, row["worker_answer"]


def adapter_format(adapter):
    """The prompt format an aggregator adapter was trained with, from the train_metrics.json that
    train_aggregator.py / train_grpo.py write next to final/ (or a checkpoint's parent). Adapters
    trained before the option existed have no record and used "full"."""
    if not adapter:
        return None
    d = os.path.abspath(adapter)
    for parent in (os.path.dirname(d), os.path.dirname(os.path.dirname(d))):
        path = os.path.join(parent, "train_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                m = json.load(f)
            return m.get("prompt_format") or m.get("config", {}).get("prompt_format") or "full"
    return None
