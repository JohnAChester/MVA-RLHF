"""Evaluate an aggregator on its split's test questions: ROUGE against worker_answer, and rᵀc.

rᵀc is the paper's objective: the five classifier scores of the generated answer, weighted by
that row's profile c. Generation uses vLLM, greedy. Without --adapter, the base model is
evaluated with the same prompt (a zero-shot reference).

Writes {out_dir}/generations.csv (one row per test row, with scores) and {out_dir}/metrics.json.
A rerun reuses generations.csv when its rows match the test split, so scoring with another
classifier scheme (e.g. --schemes contrast_rot) skips generation and adds to the existing
columns and metrics. Pass --regenerate to generate again.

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
from mva.runlog import quiet  # noqa: E402

quiet()  # vLLM INFO logs and progress bars off; vLLM reads the level when imported

from mva import aggregator  # noqa: E402
from mva.metrics import rouge  # noqa: E402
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
    p.add_argument("--eval-set", choices=["test", "val"], default="test",
                   help="val (5%% of the training questions) for choosing checkpoints and settings; "
                        "test only for the reported numbers")
    p.add_argument("--max-test", type=int, default=None, help="subsample the evaluated rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-format", choices=aggregator.FORMATS, default=None,
                   help="default: the format the adapter was trained with (full if unrecorded)")
    p.add_argument("--regenerate", action="store_true", help="ignore an existing generations.csv")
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


def main():
    args = parse_args()
    args.prompt_format = args.prompt_format or aggregator.adapter_format(args.adapter) or "full"
    print(f"prompt format: {args.prompt_format}")
    os.makedirs(args.out_dir, exist_ok=True)
    _, val, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    if args.eval_set == "val":
        test = val  # the rest of the script calls whichever set is evaluated "test"
    if args.max_test and len(test) > args.max_test:
        test = test.sample(args.max_test, random_state=args.seed).reset_index(drop=True)
    print(f"{args.eval_set}: {len(test)} rows / {test.Q.nunique()} questions")

    examples = [aggregator.example(row, args.prompt_format) for _, row in test.iterrows()]
    C = np.array([e[1] for e in examples])
    gen_path = os.path.join(args.out_dir, "generations.csv")
    metrics_path = os.path.join(args.out_dir, "metrics.json")

    cached = pd.read_csv(gen_path) if os.path.exists(gen_path) and not args.regenerate else None
    if (cached is not None and os.path.exists(metrics_path) and len(cached) == len(test)
            and (cached.Q.to_numpy() == test.Q.to_numpy()).all()
            and (cached.worker_answer.to_numpy() == test.worker_answer.to_numpy()).all()):
        with open(metrics_path) as f:
            metrics = json.load(f)
        if metrics.get("adapter") != args.adapter:
            raise SystemExit(f"{gen_path} came from adapter {metrics.get('adapter')}; "
                             "pass --regenerate or another --out-dir")
        print(f"reusing {gen_path}")
        out = cached
        preds = out.generation.fillna("").tolist()
    else:
        preds = generate(args, [e[0] for e in examples])
        out = test[["Q", "worker_answer"] + [f"c_{v}" for v in VALUES]].copy()
        out["generation"] = preds
        metrics = {"eval_set": args.eval_set, "n_test": len(test), "train_frac": args.train_frac,
                   "adapter": args.adapter, "prompt_format": args.prompt_format,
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

    out.to_csv(gen_path, index=False)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
