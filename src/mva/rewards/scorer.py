"""The single interface every reward and evaluation path uses to score text.

Nothing else should load a reward classifier directly, so swapping label schemes
only changes which checkpoints this loads.
"""

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mva.values import VALUES


class Scorer:
    """Loads one classifier per value from {root}/{scheme}/{value}."""

    def __init__(self, root="reward_models", scheme="positive", values=VALUES, device=None, max_length=256):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.models, self.tokenizers = {}, {}
        for v in values:
            path = os.path.join(root, scheme, v)
            self.tokenizers[v] = AutoTokenizer.from_pretrained(path)
            self.models[v] = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()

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
                probs = self.models[v](**enc).logits.softmax(-1)[:, -1]
                out[v].extend(probs.float().cpu().tolist())
        return out
