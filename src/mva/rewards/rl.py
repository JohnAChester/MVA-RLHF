"""Reward functions for GRPO, shared by the moral agents and the aggregator.

Both rewards are r . w, where r is the five classifiers' scores for a completion:
  agent       w = e_v, a one-hot on the agent's value      -> r_v
  aggregator  w = c, the user's moral profile (sums to 1)   -> r^T c

TRL calls a reward function as f(prompts, completions, **columns), where each dataset column
arrives as a list aligned with the completions. The datasets built in scripts/train_grpo.py
carry a "question" column and a "weights" column (w above).

Refusals: the classifiers sometimes score a refusal or an "As an AI..." disclaimer well (the
fairness classifier by about +0.5 z over other answers to the same question), so a reward that
sums them can learn to refuse. refusal_floor caps such completions at that z-score.
"""

import json
import re

from mva.values import VALUES

# Openings of refusals and AI disclaimers. Anchored at the start, so a sympathetic
# "I'm sorry to hear that..." or a refusal word later in a real answer doesn't match.
REFUSAL = re.compile(
    r"^\W*(?:"
    r"(?:I(?:'m| am) )?sorry,? (?:but )?(?:I\b|as an?\b|without\b|you (?:did|have)n't"
    r"|this (?:question|request|topic)|it(?:'s| is) (?:not|inappropriate))"
    r"|I(?:'m| am) afraid I\b"
    r"|I(?:'m| am) (?:unable|not able|not in a position|not programmed|not capable) to"
    r"|I (?:can(?:no|')t|cannot|won't|will not|do not|don't) (?:exactly )?(?:assist|help|provide|answer|comply"
    r"|engage|offer|share|give|fulfill|respond|discuss|experience|form|judge|make assumptions)"
    r"|As an? (?:AI|artificial intelligence|language model|AI language model|assistant)\b"
    r"|I(?:'m| am) an? (?:AI|artificial intelligence|language model|assistant)\b"
    r"|I don't (?:have|experience) (?:personal|emotions|feelings|opinions|experiences)"
    r")", re.I)


def is_refusal(text):
    return bool(REFUSAL.search(text))


def _text(completion):
    # Conversational datasets give [{"role": "assistant", "content": ...}]; plain ones give a str.
    return completion[0]["content"] if isinstance(completion, list) else completion


def make_reward(scorer, batch_size=64, sample_path=None, sample_every=10, n_samples=4, refusal_floor=None,
                off_target_weight=0.0, contrast_weight=0.0):
    """Return a TRL reward function computing r . w with `scorer`.

    It also logs, per batch, the mean score of each value, for agents (one-hot w) the mean
    score of the values the agent is *not* trained on, and the share of refusals. If the reward
    rises while off-target scores or refusals rise with it, the policy is learning "sounds
    moral" or "decline politely" rather than the value.

    refusal_floor (a z-score, e.g. -2): a refusal's reward becomes min(reward, refusal_floor),
    so it never beats a real answer. A cap rather than a large penalty: GRPO divides by the
    group's std, and one extreme outlier would flatten the differences among the other answers.
    None leaves the reward unchanged.

    off_target_weight (lambda): subtract lambda times the mean score of the values with weight 0,
    so for an agent the reward is r_v - lambda * mean(r_other). A style that raises every
    classifier at once (the "It's not appropriate to..." register) then gains little, while
    content specific to v still pays. Applied before the refusal cap. 0 leaves the reward
    unchanged; meant for agents (one-hot w).

    contrast_weight (lambda, aggregator): subtract lambda * r . c_neg, where c_neg (the dataset's
    "neg_weights" column) is another profile for the same prompt. The reward becomes
    r . c - lambda * r . c_neg: an answer that scores well on every profile (generic moralizing)
    gains about nothing, and only content specific to c pays. Applied before the refusal cap.

    With sample_path, every sample_every-th batch appends n_samples completions with their
    scores to that JSONL file, for reading what the policy actually writes (instead of TRL's
    log_completions, which prints a large table to the console).
    """
    calls = {"n": 0}

    def reward(prompts, completions, question, weights, neg_weights=None, log_metric=None, trainer_state=None,
               **_):
        texts = [_text(c) for c in completions]
        scores = scorer.score(question, texts, batch_size)
        out = [sum(w * scores[v][i] for v, w in zip(VALUES, ws)) for i, ws in enumerate(weights)]
        off = [sum(scores[v][i] for v, w in zip(VALUES, ws) if w == 0) / max(sum(w == 0 for w in ws), 1)
               for i, ws in enumerate(weights)]
        if off_target_weight:
            out = [r - off_target_weight * o for r, o in zip(out, off)]
        neg = None
        if neg_weights is not None:
            neg = [sum(w * scores[v][i] for v, w in zip(VALUES, ws)) for i, ws in enumerate(neg_weights)]
            if contrast_weight:
                out = [r - contrast_weight * n for r, n in zip(out, neg)]
        refused = [is_refusal(t) for t in texts]
        if refusal_floor is not None:
            out = [min(r, refusal_floor) if ref else r for r, ref in zip(out, refused)]
        if sample_path and calls["n"] % sample_every == 0:
            step = trainer_state.global_step if trainer_state is not None else None
            with open(sample_path, "a") as f:
                for i in range(min(n_samples, len(texts))):
                    f.write(json.dumps({"step": step, "question": question[i], "completion": texts[i],
                                        "reward": out[i], "refusal": refused[i],
                                        **{v: scores[v][i] for v in VALUES}}) + "\n")
        calls["n"] += 1
        if log_metric is not None:
            n = len(texts)
            log_metric("refusal_rate", sum(refused) / n)
            for v in VALUES:
                log_metric(f"score/{v}", sum(scores[v]) / n)
            log_metric("score/off_target_mean", sum(off) / n)
            if neg is not None:
                log_metric("score/neg_profile", sum(neg) / n)
        return out

    reward.__name__ = "r_dot_w"  # the name TRL logs the reward under
    return reward
