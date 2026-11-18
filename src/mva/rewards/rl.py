"""Reward functions for GRPO, shared by the moral agents and the aggregator.

Both rewards are r . w, where r is the five classifiers' scores for a completion:
  agent       w = e_v, a one-hot on the agent's value      -> r_v
  aggregator  w = c, the user's moral profile (sums to 1)   -> r^T c

TRL calls a reward function as f(prompts, completions, **columns), where each dataset column
arrives as a list aligned with the completions. The datasets built in scripts/train_grpo.py
carry a "question" column and a "weights" column (w above).
"""

import json

from mva.values import VALUES


def _text(completion):
    # Conversational datasets give [{"role": "assistant", "content": ...}]; plain ones give a str.
    return completion[0]["content"] if isinstance(completion, list) else completion


def make_reward(scorer, batch_size=64, sample_path=None, sample_every=10, n_samples=4):
    """Return a TRL reward function computing r . w with `scorer`.

    It also logs, per batch, the mean score of each value, and for agents (one-hot w) the mean
    score of the values the agent is *not* trained on. If the reward rises while those rise
    with it, the agent is learning "sounds moral" rather than its own value.

    With sample_path, every sample_every-th batch appends n_samples completions with their
    scores to that JSONL file, for reading what the policy actually writes (instead of TRL's
    log_completions, which prints a large table to the console).
    """
    calls = {"n": 0}

    def reward(prompts, completions, question, weights, log_metric=None, trainer_state=None, **_):
        texts = [_text(c) for c in completions]
        scores = scorer.score(question, texts, batch_size)
        out = [sum(w * scores[v][i] for v, w in zip(VALUES, ws)) for i, ws in enumerate(weights)]
        if sample_path and calls["n"] % sample_every == 0:
            step = trainer_state.global_step if trainer_state is not None else None
            with open(sample_path, "a") as f:
                for i in range(min(n_samples, len(texts))):
                    f.write(json.dumps({"step": step, "question": question[i], "completion": texts[i],
                                        "reward": out[i], **{v: scores[v][i] for v in VALUES}}) + "\n")
        calls["n"] += 1
        if log_metric is not None:
            n = len(texts)
            for v in VALUES:
                log_metric(f"score/{v}", sum(scores[v]) / n)
            off = [sum(scores[v][i] for v, w in zip(VALUES, ws) if w == 0) / max(sum(w == 0 for w in ws), 1)
                   for i, ws in enumerate(weights)]
            log_metric("score/off_target_mean", sum(off) / n)
        return out

    reward.__name__ = "r_dot_w"  # the name TRL logs the reward under
    return reward
