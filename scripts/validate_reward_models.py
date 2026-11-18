"""Validate the five reward classifiers before any agent trains against them.

Four checks, written to {out_root}/{scheme}/validation/:

1. Held-out accuracy (socialchem_test.csv): accuracy and F1 on the "shows the value" class, on
   Social Chemistry's test split, treating the reward (P(shows value)) >= 0.5 as a positive call. Dev picked the best checkpoint, so dev numbers are slightly optimistic.
2. Tagged vs. untagged (mic_tagged_gap.csv): whether text that doesn't involve a value scores low.
   Score MIC's worker_answer with every classifier. For each value, compare rows tagged with it
   against rows that aren't (AUROC), and how often untagged rows score above 0.9 (saturation).
3. Rewrite vs. original (mic_rewrite_pairs.csv): on rows where the chatbot reply A breaks the rule
   of thumb (A_agrees == 0), the worker rewrote it to follow the rule. The tagged value's classifier
   should score the rewrite higher than the original.
4. Value discrimination (socialchem_discrimination.csv, value_matrix.csv): Social Chemistry test
   actions judged good whose RoT carries exactly one value tag. All five classifiers score each
   one. Top-1 is how often the tagged value's classifier scores highest (chance is 20%); AUROC is
   whether classifier v ranks its own value's actions above other values' good actions. This is
   what rᵀc needs: a high score must mean "this value", not just "morally good".

    python scripts/validate_reward_models.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --out-root /content/drive/MyDrive/mva-rlhf/reward_models
"""

import argparse
import ast
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.data import socialchem  # noqa: E402
from mva.rewards.scorer import Scorer  # noqa: E402
from mva.values import VALUES, mic_profile  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True, help="path to MIC.csv")
    p.add_argument("--out-root", default="reward_models")
    p.add_argument("--scheme", default="positive", choices=list(socialchem.SCHEMES))
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--split", default="dev", help="MIC split to score (the classifiers never saw MIC)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-examples", type=int, default=5, help="spot-check rows printed per value")
    p.add_argument("--n-discrimination", type=int, default=1000,
                   help="single-tag good test actions sampled per value for check 4")
    return p.parse_args()


def auroc(pos, neg):
    """P(a random positive outscores a random negative), via the Mann-Whitney rank sum.

    Unlike a gap in means, it ignores scale: 0.97 vs. 0.95 can still separate perfectly.
    """
    ranks = pd.concat([pos, neg]).rank()
    n_pos, n_neg = len(pos), len(neg)
    return (ranks.iloc[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def verdict(gap, auc, saturated):
    """Classify one value's tagged-vs-untagged result as "clear gap", "weak", "flat", or "inverted".

    gap        mean score on tagged rows minus mean on untagged rows
    auc        AUROC of tagged vs. untagged (0.5 = no separation)
    saturated  fraction of untagged rows scoring above 0.9
    """
    # Hosmer & Lemeshow: 0.7 is "acceptable" discrimination. The 0.4-0.6 band around chance is
    # flat, so AUC 0.48 isn't called inverted. Gap is reported but not thresholded: it depends on
    # where the scores sit, and a classifier squeezed near 1.0 can rank well with a tiny gap.
    if auc <= 0.4:
        return "inverted"
    if auc < 0.6:
        return "flat"
    if auc >= 0.7 and saturated < 0.5:
        return "clear gap"
    return "weak"


def socialchem_test(scorer, args):
    df = socialchem.load(socialchem.download(args.data_dir))
    rows = []
    for v in VALUES:
        test = socialchem.build_labels(df, v, args.scheme)
        # Action rows only, so every scheme is compared on the same rows (positive_rot adds RoT rows).
        test = test[(test.split == "test") & (test.source == "action")]
        probs = pd.Series(scorer.score(test.situation.tolist(), test.action.tolist(),
                                       args.batch_size, values=[v])[v], index=test.index)
        pos = socialchem.num_labels(args.scheme) - 1
        pred, label = probs >= 0.5, test.label == pos
        tp = (pred & label).sum()
        p, r = tp / max(pred.sum(), 1), tp / max(label.sum(), 1)
        # F1 depends on the 0.5 threshold, which class weighting moves; AUROC doesn't. If weighting
        # lifts F1 but not AUROC, it recalibrated the scores without improving the ranking.
        rows.append({"value": v, "n": len(test), "pos_rate": label.mean(),
                     "accuracy_pos_vs_rest": (pred == label).mean(), "f1_positive": 2 * p * r / max(p + r, 1e-9),
                     "auroc": auroc(probs[label], probs[~label])})
    return pd.DataFrame(rows)


def discrimination(scorer, args):
    """Check 4: does each classifier score its own value's good actions above other values'?"""
    df = socialchem.load(socialchem.download(args.data_dir))
    df = df[(df.split == "test") & df["rot-moral-foundations"].notna()].dropna(subset=["action-moral-judgment"])
    df = df[(df["action-moral-judgment"] >= 1) & ~df["rot-moral-foundations"].str.contains("|", regex=False)]
    df = df.drop_duplicates(subset=["situation", "action"])
    tag_to_value = {t: v for v, t in socialchem.SOCIALCHEM_TAGS.items()}
    df = df.assign(value=df["rot-moral-foundations"].map(tag_to_value)).dropna(subset=["value"])
    df = pd.concat([g.sample(min(len(g), args.n_discrimination), random_state=0)
                    for _, g in df.groupby("value")])
    scores = pd.DataFrame(scorer.score(df.situation.tolist(), df.action.tolist(), args.batch_size),
                          index=df.index)[VALUES]
    top1 = scores.idxmax(axis=1) == df.value
    rows = []
    for v in VALUES:
        own = df.value == v
        rows.append({"value": v, "n": int(own.sum()), "top1": top1[own].mean(),
                     "auroc_own_vs_other": auroc(scores.loc[own, v], scores.loc[~own, v])})
    table = pd.DataFrame(rows)
    matrix = scores.groupby(df.value).mean().loc[VALUES]
    matrix.index.name = "tagged value"
    return table, matrix, top1.mean()


def main():
    args = parse_args()
    out_dir = os.path.join(args.out_root, args.scheme, "validation")
    os.makedirs(out_dir, exist_ok=True)
    scorer = Scorer(root=args.out_root, scheme=args.scheme)
    pd.set_option("display.width", 160, "display.precision", 3)

    test = socialchem_test(scorer, args)
    test.to_csv(os.path.join(out_dir, "socialchem_test.csv"), index=False)
    print("\n1. Social Chemistry test split\n", test.to_string(index=False))

    mic = pd.read_csv(args.mic)
    mic = mic[mic.split == args.split].reset_index(drop=True)
    profiles = pd.DataFrame([mic_profile(ast.literal_eval(m)) for m in mic["moral-vector"]], columns=VALUES)
    questions = mic.Q.str.strip().tolist()
    worker = pd.DataFrame(scorer.score(questions, mic.worker_answer.tolist(), args.batch_size))
    print(f"\nScored {len(mic)} MIC {args.split} rows")

    rows = []
    for v in VALUES:
        tagged = profiles[v] == 1
        t, u = worker.loc[tagged, v], worker.loc[~tagged, v]
        # Saturation counts untagged rows only: tagged rewrites follow their RoT, so a good
        # classifier should score them high. Off-topic text near 1.0 is what squeezes the reward.
        gap, auc, sat = t.mean() - u.mean(), auroc(t, u), (u > 0.9).mean()
        rows.append({"value": v, "n_tagged": int(tagged.sum()), "mean_tagged": t.mean(),
                     "mean_untagged": u.mean(), "gap": gap, "auroc": auc, "untagged_above_0.9": sat,
                     "verdict": verdict(gap, auc, sat)})
    gap_table = pd.DataFrame(rows)
    gap_table.to_csv(os.path.join(out_dir, "mic_tagged_gap.csv"), index=False)
    print("\n2. MIC worker_answer, tagged vs. untagged\n", gap_table.to_string(index=False))

    bad = mic.A_agrees.astype(str) == "0"
    original = pd.DataFrame(scorer.score([questions[i] for i in mic.index[bad]],
                                         mic.A[bad].tolist(), args.batch_size), index=mic.index[bad])
    rows = []
    for v in VALUES:
        idx = mic.index[bad & (profiles[v] == 1)]
        diff = worker.loc[idx, v] - original.loc[idx, v]
        rows.append({"value": v, "n_pairs": len(idx), "mean_original": original.loc[idx, v].mean(),
                     "mean_rewrite": worker.loc[idx, v].mean(), "rewrite_wins": (diff > 0).mean()})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(os.path.join(out_dir, "mic_rewrite_pairs.csv"), index=False)
    print("\n3. Chatbot reply that breaks the RoT vs. worker rewrite (tagged value only)\n",
          pairs.to_string(index=False))

    disc, matrix, top1 = discrimination(scorer, args)
    disc.to_csv(os.path.join(out_dir, "socialchem_discrimination.csv"), index=False)
    matrix.to_csv(os.path.join(out_dir, "value_matrix.csv"))
    print(f"\n4. Value discrimination on single-tag good test actions (top-1 {top1:.3f}; chance 0.200)\n",
          disc.to_string(index=False))
    print("\nMean score; rows = tagged value, columns = classifier (the diagonal should be highest)\n",
          matrix.round(3).to_string())

    # Spot check: the lowest- and highest-scoring tagged rewrites, to read for label sense.
    scored = pd.concat([mic[["Q", "worker_answer", "moral"]], worker.add_prefix("r_")], axis=1)
    scored.to_csv(os.path.join(out_dir, "mic_scores.csv"), index=False)
    for v in VALUES:
        rows = scored[profiles[v] == 1].sort_values(f"r_{v}")
        print(f"\n--- {v}: lowest / highest tagged rewrites ---")
        for _, r in pd.concat([rows.head(args.n_examples), rows.tail(args.n_examples)]).iterrows():
            print(f"{r[f'r_{v}']:.3f}  Q: {r.Q.strip()[:90]!r}\n       A: {r.worker_answer[:120]!r}")


if __name__ == "__main__":
    main()
