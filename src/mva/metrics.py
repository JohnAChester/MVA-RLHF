"""Evaluation metrics shared by the evaluation scripts."""

import numpy as np

ROUGE_KEYS = ["rouge1", "rouge2", "rougeL", "rougeLsum"]


def rouge(preds, refs):
    """Mean ROUGE F-measures of preds against refs (stemmed)."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(ROUGE_KEYS, use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    return {k: float(np.mean([s[k].fmeasure for s in scores])) for k in ROUGE_KEYS}
