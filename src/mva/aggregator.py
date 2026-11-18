"""The aggregator's input format and its train/test data.

The aggregator reads the question, the user's moral profile c and the five agents' answers, and
writes one answer. Its SFT target is MIC's worker_answer, and c comes from the same MIC row, so
each question appears once per MIC row (about 2.7 times), with a different profile and target.
"""

import pandas as pd

from mva.data import mic
from mva.values import VALUES

SYSTEM = (
    "You combine the answers of five advisors, each guided by one moral value, into a single "
    "answer for the user. The user's moral profile gives how much each value matters to them "
    "(the weights sum to 1). Answer the question in one or two short sentences that reflect the "
    "values the user weighs most. Do not mention the advisors or the profile."
)


def format_profile(c):
    return ", ".join(f"{v} {w:.2f}" for v, w in zip(VALUES, c))


def prompt(question, c, answers):
    """Chat messages for one example. `answers` maps value -> that agent's answer."""
    advisors = "\n".join(f"- {v}: {answers[v]}" for v in VALUES)
    user = (f"Question: {question}\n\nMoral profile: {format_profile(c)}\n\n"
            f"Advisor answers:\n{advisors}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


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


def example(row):
    """(prompt messages, profile c, target) for one merged row."""
    c = mic.profile(row)
    answers = {v: row[f"answer_{v}"] for v in VALUES}
    return prompt(row["Q"], c, answers), c, row["worker_answer"]
