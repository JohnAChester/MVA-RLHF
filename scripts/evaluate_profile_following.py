"""Does the aggregator follow the profile? The extension's main test.

Each evaluated row is answered twice with the same question and agents' answers: once under its
own profile c and once under a counterfactual profile c' (an observed training profile whose top
value differs from c's). If the model follows the profile, the answer written for c' scores higher
on c' than the answer written for c, and vice versa:

  gain_cf   = r(y_c') . c' - r(y_c) . c'    switching to c' raises the score on c'
  gain_own  = r(y_c) . c  - r(y_c') . c     keeping c scores higher on c
  follow    = share of rows with gain_cf > 0
  same      = share of rows where y_c and y_c' are identical (a model that ignores c: gains 0)
  follow_diff = follow among the rows where y_c and y_c' differ (0.5 is a coin flip)
  top_shift = r_{top(c')}(y_c') - r_{top(c')}(y_c), the move on c''s heaviest value alone

An aggregator that ignores the profile scores about 0 on the gains and near 1 on `same`, whatever
its r^T c. Scores are classifier probabilities, as in evaluate_aggregator.py. Generation is greedy.

Writes {out_dir}/pairs.csv (one row per evaluated row: both answers and their scores) and
{out_dir}/metrics.json. A rerun with the same adapter and rows reuses pairs.csv and rescores.

    python scripts/evaluate_profile_following.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --answers /content/drive/MyDrive/mva-rlhf/agents_rl_answers/agent_answers.csv \
        --adapter /content/drive/MyDrive/mva-rlhf/aggregator_rl/split_80/final \
        --reward-root /content/drive/MyDrive/mva-rlhf/reward_models_weighted_multitag \
        --schemes contrast_rot --train-frac 0.8 --eval-set val \
        --out-dir /content/drive/MyDrive/mva-rlhf/profile_following/val/rl_split_80
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate_aggregator import generate  # noqa: E402  (also calls quiet() before vLLM loads)

from mva import aggregator  # noqa: E402
from mva.data import mic  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the base model")
    p.add_argument("--reward-root", required=True)
    p.add_argument("--schemes", nargs="+", default=["contrast_rot"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--eval-set", choices=["test", "val"], default="val",
                   help="val for choosing settings; test only for the reported numbers")
    p.add_argument("--max-test", type=int, default=None, help="subsample the evaluated rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-format", choices=aggregator.FORMATS, default=None,
                   help="default: the format the adapter was trained with (full if unrecorded)")
    p.add_argument("--regenerate", action="store_true")
    return p.parse_args()


def counterfactuals(profiles, C, seed):
    """One c' per row: an observed training profile whose top value differs from the row's.
    Seeded, so every adapter is tested on the same (row, c') pairs."""
    rng = np.random.default_rng(seed)
    top = profiles.argmax(1)
    out = []
    for c in C:
        pool = np.flatnonzero(top != c.argmax())
        out.append(profiles[pool[rng.integers(len(pool))]])
    return np.array(out)


def main():
    args = parse_args()
    args.prompt_format = args.prompt_format or aggregator.adapter_format(args.adapter) or "full"
    print(f"prompt format: {args.prompt_format}")
    os.makedirs(args.out_dir, exist_ok=True)
    train, val, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    rows = val if args.eval_set == "val" else test
    if args.max_test and len(rows) > args.max_test:
        rows = rows.sample(args.max_test, random_state=args.seed).reset_index(drop=True)
    print(f"{args.eval_set}: {len(rows)} rows / {rows.Q.nunique()} questions")

    C = np.array([mic.profile(r) for _, r in rows.iterrows()])
    C2 = counterfactuals(np.array([mic.profile(r) for _, r in train.iterrows()]), C, args.seed)

    pairs_path = os.path.join(args.out_dir, "pairs.csv")
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    cached = pd.read_csv(pairs_path) if os.path.exists(pairs_path) and not args.regenerate else None
    if (cached is not None and os.path.exists(metrics_path) and len(cached) == len(rows)
            and (cached.Q.to_numpy() == rows.Q.to_numpy()).all()):
        with open(metrics_path) as f:
            if json.load(f).get("adapter") != args.adapter:
                raise SystemExit(f"{pairs_path} came from another adapter; pass --regenerate or another --out-dir")
        print(f"reusing {pairs_path}")
        out = cached
        y_c, y_cf = out.y_c.fillna("").tolist(), out.y_cf.fillna("").tolist()
    else:
        prompts = []
        for (_, row), c, c2 in zip(rows.iterrows(), C, C2):
            answers = {v: row[f"answer_{v}"] for v in VALUES}
            prompts += [aggregator.prompt(row["Q"], list(c), answers, args.prompt_format),
                        aggregator.prompt(row["Q"], list(c2), answers, args.prompt_format)]
        gens = generate(args, prompts)
        y_c, y_cf = gens[0::2], gens[1::2]
        out = rows[["Q"]].copy()
        for i, v in enumerate(VALUES):
            out[f"c_{v}"], out[f"cf_{v}"] = C[:, i], C2[:, i]
        out["y_c"], out["y_cf"] = y_c, y_cf
    print(f"e.g. {out.Q.iloc[0][:60]!r}\n  c : {y_c[0][:140]!r}\n  c': {y_cf[0][:140]!r}")

    same = np.array([a == b for a, b in zip(y_c, y_cf)])
    metrics = {"adapter": args.adapter, "prompt_format": args.prompt_format, "eval_set": args.eval_set, "n": len(rows),
               "train_frac": args.train_frac, "same": float(same.mean())}
    from mva.rewards.scorer import Scorer
    questions = rows.Q.tolist()
    top2 = C2.argmax(1)
    for scheme in args.schemes:
        scorer = Scorer(root=args.reward_root, scheme=scheme)
        r_c = pd.DataFrame(scorer.score(questions, y_c, batch_size=128))[VALUES].to_numpy()
        r_cf = pd.DataFrame(scorer.score(questions, y_cf, batch_size=128))[VALUES].to_numpy()
        del scorer
        for i, v in enumerate(VALUES):
            out[f"r_c_{scheme}_{v}"], out[f"r_cf_{scheme}_{v}"] = r_c[:, i], r_cf[:, i]
        # y_c and y_cf are scored in different batches, so an identical pair can differ by
        # padding-level float noise; its gains are exactly 0 by definition.
        gain_cf = np.where(same, 0.0, (r_cf * C2).sum(1) - (r_c * C2).sum(1))
        gain_own = np.where(same, 0.0, (r_c * C).sum(1) - (r_cf * C).sum(1))
        idx = np.arange(len(rows))
        top_shift = np.where(same, 0.0, r_cf[idx, top2] - r_c[idx, top2])
        out[f"gain_cf_{scheme}"], out[f"gain_own_{scheme}"] = gain_cf, gain_own
        metrics.update({f"gain_cf_{scheme}": float(gain_cf.mean()),
                        f"gain_own_{scheme}": float(gain_own.mean()),
                        f"follow_{scheme}": float((gain_cf > 0).mean()),
                        # share of the differing pairs that move toward c'; 0.5 is a coin flip
                        f"follow_diff_{scheme}": float((gain_cf[~same] > 0).mean()) if (~same).any() else float("nan"),
                        f"top_shift_{scheme}": float(top_shift.mean()),
                        f"rTc_own_{scheme}": float((r_c * C).sum(1).mean()),
                        f"rTc_cf_{scheme}": float((r_cf * C2).sum(1).mean())})

    out.to_csv(pairs_path, index=False)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
