"""Fit per-value score normalization (mean, std) for one classifier set.

Scores a fixed sample of MIC train-split worker answers with every classifier and writes
{out_root}/{scheme}/{value}/score_norm.json. Scorer(normalize=True) then returns z-scores.
MIC train is never used to evaluate the classifiers (validation scores MIC dev), and the
aggregator's question-level splits only see these rows as SFT targets, not as reward inputs.

    python scripts/fit_score_norm.py --scheme contrast_rot --out-root .../reward_models_weighted --mic .../MIC.csv
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.data import mic  # noqa: E402
from mva.rewards.scorer import NORM_FILE, Scorer  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True, help="path to MIC.csv")
    p.add_argument("--out-root", default="reward_models")
    p.add_argument("--scheme", default="contrast_rot")
    p.add_argument("--n", type=int, default=5000, help="MIC train rows to score")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    rows = mic.load(args.mic)
    rows = rows[rows.split == "train"]
    rows = rows.sample(min(args.n, len(rows)), random_state=args.seed)
    scorer = Scorer(root=args.out_root, scheme=args.scheme)
    scores = pd.DataFrame(scorer.score(rows.Q.tolist(), rows.worker_answer.tolist(), args.batch_size))
    for v in VALUES:
        stats = {"mean": float(scores[v].mean()), "std": float(scores[v].std()), "n": len(scores),
                 "source": "MIC train worker_answer", "seed": args.seed}
        with open(os.path.join(args.out_root, args.scheme, v, NORM_FILE), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"{v:10} mean {stats['mean']:.3f}  std {stats['std']:.3f}")


if __name__ == "__main__":
    main()
