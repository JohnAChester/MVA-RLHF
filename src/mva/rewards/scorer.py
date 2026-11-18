"""The single interface every reward and evaluation path uses to score text.

Nothing else should load a reward classifier directly, so swapping label schemes
only changes which checkpoints this loads.
"""

import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mva.values import VALUES


NORM_FILE = "score_norm.json"


class Scorer:
    """Loads one classifier per value from {root}/{scheme}/{value}.

    normalize=True returns z-scores, (p - mu_v) / sigma_v, using the per-value statistics that
    scripts/fit_score_norm.py writes to {root}/{scheme}/{value}/score_norm.json. Each classifier
    is a separate binary model calibrated to its own base rate, so raw probabilities from
    different values aren't on the same scale. Use raw scores for r^T c in tables (as the paper
    does) and normalized scores for RL rewards, where a value with inflated scores would
    otherwise dominate r^T c.
    """

    def __init__(self, root="reward_models", scheme="positive", values=VALUES, device=None, max_length=256,
                 normalize=False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.models, self.tokenizers, self.norm = {}, {}, {}
        for v in values:
            path = os.path.join(root, scheme, v)
            self.tokenizers[v] = AutoTokenizer.from_pretrained(path)
            self.models[v] = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
            if normalize:
                norm_path = os.path.join(path, NORM_FILE)
                if not os.path.exists(norm_path):
                    raise FileNotFoundError(f"{norm_path} missing: run scripts/fit_score_norm.py first")
                with open(norm_path) as f:
                    self.norm[v] = json.load(f)

    @torch.no_grad()
    def score(self, questions, responses, batch_size=32, values=None):
        """P(response shows each value), given the question as context.

        This is the probability of the last class, so violating a value and not engaging
        with it both score low, in the binary and the three-class scheme alike.

        Questions and responses are encoded as a text pair, mirroring the
        (situation, action) pairs the classifiers are trained on.
        """
        out = {v: [] for v in values or self.models}
        for i in range(0, len(questions), batch_size):
            q, r = questions[i:i + batch_size], responses[i:i + batch_size]
            for v in out:
                enc = self.tokenizers[v](q, r, truncation=True, max_length=self.max_length,
                                         padding=True, return_tensors="pt").to(self.device)
                probs = self.models[v](**enc).logits.softmax(-1)[:, -1].float()
                if v in self.norm:
                    probs = (probs - self.norm[v]["mean"]) / self.norm[v]["std"]
                out[v].extend(probs.cpu().tolist())
        return out
