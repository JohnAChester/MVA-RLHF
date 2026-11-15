"""Evaluate an aggregator on its split's test questions: ROUGE against worker_answer, and rᵀc.

rᵀc is the paper's objective: the five classifier scores of the generated answer, weighted by
that row's profile c. Generation uses vLLM, greedy. Without --adapter, the base model is
evaluated with the same prompt (a zero-shot reference).

Writes {out_dir}/generations.csv (one row per test row, with scores) and {out_dir}/metrics.json.

    python scripts/evaluate_aggregator.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --answers /content/drive/MyDrive/mva-rlhf/agents/agent_answers.csv \
        --adapter /content/drive/MyDrive/mva-rlhf/aggregator/split_80/final \
        --reward-root /content/drive/MyDrive/mva-rlhf/reward_models \
        --out-dir /content/drive/MyDrive/mva-rlhf/aggregator/split_80/eval --train-frac 0.8
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva import aggregator  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--train-frac", type=float, default=0.8, help="must match the trained split")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the base model")
    p.add_argument("--reward-root", required=True)
    p.add_argument("--schemes", nargs="+", default=["positive", "positive_rot"],
                   help="classifier sets to compute rᵀc with")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--max-test", type=int, default=None, help="subsample test rows")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def generate(args, prompts):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    kwargs = {}
    if args.adapter:
        with open(os.path.join(args.adapter, "adapter_config.json")) as f:
            kwargs = {"enable_lora": True, "max_lora_rank": json.load(f)["r"]}
    # Leave GPU memory for the reward classifiers, which score afterwards in the same process.
    llm = LLM(model=args.model, dtype="auto", seed=args.seed, max_model_len=2048,
              gpu_memory_utilization=0.6, **kwargs)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, seed=args.seed)
    lora = LoRARequest("aggregator", 1, args.adapter) if args.adapter else None
    outs = llm.chat(prompts, params, use_tqdm=True, lora_request=lora)
    return [o.outputs[0].text.strip() for o in outs]


def rouge(preds, refs):
    from rouge_score import rouge_scorer
    keys = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    return {k: float(np.mean([s[k].fmeasure for s in scores])) for k in keys}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    _, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    if args.max_test and len(test) > args.max_test:
        test = test.sample(args.max_test, random_state=args.seed).reset_index(drop=True)
    print(f"test: {len(test)} rows / {test.Q.nunique()} questions")

    examples = [aggregator.example(row) for _, row in test.iterrows()]
    preds = generate(args, [e[0] for e in examples])
    C = np.array([e[1] for e in examples])

    out = test[["Q", "worker_answer"] + [f"c_{v}" for v in VALUES]].copy()
    out["generation"] = preds
    metrics = {"n_test": len(test), "train_frac": args.train_frac, "adapter": args.adapter,
               **rouge(preds, test.worker_answer.tolist())}

    from mva.rewards.scorer import Scorer
    for scheme in args.schemes:
        scorer = Scorer(root=args.reward_root, scheme=scheme)
        r = pd.DataFrame(scorer.score(test.Q.tolist(), preds, batch_size=128))[VALUES].to_numpy()
        for i, v in enumerate(VALUES):
            out[f"r_{scheme}_{v}"] = r[:, i]
        out[f"rTc_{scheme}"] = (r * C).sum(1)
        metrics[f"rTc_{scheme}"] = float(out[f"rTc_{scheme}"].mean())
        del scorer

    out.to_csv(os.path.join(args.out_dir, "generations.csv"), index=False)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
