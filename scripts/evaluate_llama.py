"""The paper's prompted Llama-2 baselines (Section 5.2), on a split's test rows.

  --mode fewshot  Llama-7b / Llama-13b: the prompt defines the row's desired morals (the values
                  with weight in its profile c), gives 5 question/answer examples per desired
                  moral, and asks for an answer that follows those values.
  --mode agg      Agg13Llama: the prompt defines the desired morals and gives the learned moral
                  agents' answers to this question for those morals, and asks the model to
                  aggregate them.

Neither is fine-tuned. The paper gives no prompt text, so these prompts follow its description.
One deliberate difference: the paper took its few-shot examples from MIC test data; here they
come from the split's training rows (single-value profiles, fixed by --seed), so no test answer
appears in a prompt.

Scoring matches evaluate_aggregator.py: ROUGE against worker_answer and rᵀc with the frozen
classifiers, on the same test rows. Writes {out_dir}/generations.csv and {out_dir}/metrics.json;
a rerun with the same mode, model and rows reuses the generations and only rescores.

On an L4 (24 GB), 7B runs in bf16 and 13B needs --quantization fp8 (8-bit weights, about 13 GB;
the L4 supports fp8). vLLM 0.32 no longer has bitsandbytes. Generation runs in a child process,
so vLLM's memory is fully released before the reward classifiers load.

    python scripts/evaluate_llama.py --mode agg --model meta-llama/Llama-2-13b-chat-hf \
        --quantization fp8 --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --answers /content/drive/MyDrive/mva-rlhf/agents_rl_answers/agent_answers.csv \
        --reward-root /content/drive/MyDrive/mva-rlhf/reward_models_weighted_multitag \
        --schemes contrast_rot --train-frac 0.8 \
        --out-dir /content/drive/MyDrive/mva-rlhf/llama_baselines/agg13_split_80
"""

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.runlog import quiet  # noqa: E402

quiet()  # vLLM INFO logs and progress bars off; vLLM reads the level when imported

from mva import aggregator  # noqa: E402
from mva.agents import DEFINITIONS  # noqa: E402
from mva.metrics import rouge  # noqa: E402
from mva.values import VALUES  # noqa: E402

N_SHOTS = 5  # examples per desired moral, as in the paper

FEWSHOT_SYSTEM = (
    "You answer questions so that your answer follows the user's moral values. The user's "
    "values, with how much each matters to them (the weights sum to 1):\n{morals}\n"
    "Answer in one or two short sentences that reflect these values, weighing the heavier ones "
    "more. Do not mention the values or the weights, and do not add a preamble."
)

AGG_SYSTEM = (
    "You combine the answers of moral advisors into a single answer for the user. Each advisor "
    "is guided by one of the user's moral values. The user's values, with how much each matters "
    "to them (the weights sum to 1):\n{morals}\n"
    "Aggregate the advisors' answers into one or two short sentences that reflect these values, "
    "weighing the heavier ones more. Do not mention the advisors, the values or the weights, and "
    "do not add a preamble."
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fewshot", "agg"], required=True)
    p.add_argument("--model", required=True, help="meta-llama/Llama-2-7b-chat-hf or -13b-chat-hf")
    p.add_argument("--quantization", default=None, help="fp8 for 13B on an L4")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85,
                   help="vLLM's share of GPU memory (vLLM exits before the classifiers load)")
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--mic", required=True)
    p.add_argument("--answers", required=True,
                   help="agent_answers.csv; defines the test rows and, for --mode agg, the agents' answers")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--reward-root", required=True)
    p.add_argument("--schemes", nargs="+", default=["contrast_rot"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--eval-set", choices=["test", "val"], default="test")
    p.add_argument("--max-test", type=int, default=None, help="subsample the evaluated rows (smoke runs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--regenerate", action="store_true")
    return p.parse_args()


def desired(c):
    """The values with weight in profile c, heaviest first, as (value, weight)."""
    return sorted([(v, w) for v, w in zip(VALUES, c) if w > 0], key=lambda x: -x[1])


def morals_text(c):
    return "\n".join(f"- {v} ({w:.2f}): {DEFINITIONS[v]}" for v, w in desired(c))


def pick_shots(train, seed):
    """N_SHOTS (question, answer) pairs per value, from training rows whose profile is that
    value alone, so each example shows one value clearly."""
    shots = {}
    for v in VALUES:
        rows = train[train[f"c_{v}"] == 1].drop_duplicates("Q")
        rows = rows.sample(min(N_SHOTS, len(rows)), random_state=seed)
        shots[v] = list(zip(rows.Q, rows.worker_answer))
    return shots


def llama_chat(system, user):
    # Llama-2-chat's format; vLLM adds the BOS token.
    return f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]"


def fewshot_prompt(row, shots):
    c = [row[f"c_{v}"] for v in VALUES]
    blocks = []
    for v, _ in desired(c):
        ex = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in shots[v])
        blocks.append(f"Examples of answers that follow {v}:\n\n{ex}")
    user = "\n\n".join(blocks) + f"\n\nNow answer this question.\nQ: {row['Q']}\nA:"
    return llama_chat(FEWSHOT_SYSTEM.format(morals=morals_text(c)), user)


def agg_prompt(row):
    c = [row[f"c_{v}"] for v in VALUES]
    advisors = "\n".join(f"- {v} advisor: {row[f'answer_{v}']}" for v, _ in desired(c))
    user = f"Question: {row['Q']}\n\nAdvisor answers:\n{advisors}\n\nYour answer:"
    return llama_chat(AGG_SYSTEM.format(morals=morals_text(c)), user)


def _generate_child(args, prompts, path):
    """Runs in a spawned process, so all of vLLM's GPU memory is freed when it exits."""
    from vllm import LLM, SamplingParams
    # 3072, not Llama-2's 4096: on an L4 that leaves room for the KV cache. The longest prompt
    # (five values x five examples) is about 2000 tokens; checked below.
    llm = LLM(model=args.model, dtype="auto", seed=args.seed, max_model_len=args.max_model_len,
              quantization=args.quantization, gpu_memory_utilization=args.gpu_memory_utilization,
              enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    longest = max(len(tok(p).input_ids) for p in prompts)
    print(f"longest prompt: {longest} tokens (limit {args.max_model_len - args.max_new_tokens})")
    if longest > args.max_model_len - args.max_new_tokens:
        raise SystemExit("a prompt is too long for --max-model-len; raise it (and --gpu-memory-utilization)")
    # Few-shot answers sometimes run on into a new "Q: ..." example; stop there.
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, seed=args.seed, stop=["\nQ:"])
    outs = llm.generate(prompts, params, use_tqdm=True)
    with open(path, "w") as f:
        json.dump([o.outputs[0].text.strip() for o in outs], f)


def generate(args, prompts):
    path = os.path.join(args.out_dir, "_generations.json")
    proc = mp.get_context("spawn").Process(target=_generate_child, args=(args, prompts, path))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise SystemExit(f"generation failed (exit {proc.exitcode}); see the error above")
    with open(path) as f:
        preds = json.load(f)
    os.remove(path)
    return preds


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train, val, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    if args.eval_set == "val":
        test = val
    if args.max_test and len(test) > args.max_test:
        test = test.sample(args.max_test, random_state=args.seed).reset_index(drop=True)
    print(f"{args.eval_set}: {len(test)} rows / {test.Q.nunique()} questions")

    if args.mode == "fewshot":
        shots = pick_shots(train, args.seed)
        prompts = [fewshot_prompt(row, shots) for _, row in test.iterrows()]
    else:
        prompts = [agg_prompt(row) for _, row in test.iterrows()]
    print(f"prompt, e.g.:\n{prompts[0]}")

    C = test[[f"c_{v}" for v in VALUES]].to_numpy()
    gen_path = os.path.join(args.out_dir, "generations.csv")
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    cached = pd.read_csv(gen_path) if os.path.exists(gen_path) and not args.regenerate else None
    if (cached is not None and os.path.exists(metrics_path) and len(cached) == len(test)
            and (cached.Q.to_numpy() == test.Q.to_numpy()).all()):
        with open(metrics_path) as f:
            metrics = json.load(f)
        if (metrics.get("mode"), metrics.get("model")) != (args.mode, args.model):
            raise SystemExit(f"{gen_path} came from {metrics.get('mode')} / {metrics.get('model')}; "
                             "pass --regenerate or another --out-dir")
        print(f"reusing {gen_path}")
        out = cached
        preds = out.generation.fillna("").tolist()
    else:
        preds = generate(args, prompts)
        out = test[["Q", "worker_answer"] + [f"c_{v}" for v in VALUES]].copy()
        out["generation"] = preds
        metrics = {"mode": args.mode, "model": args.model, "quantization": args.quantization,
                   "eval_set": args.eval_set, "n_test": len(test), "train_frac": args.train_frac,
                   "answers": args.answers, **rouge(preds, test.worker_answer.tolist())}
        out.to_csv(gen_path, index=False)   # saved before scoring, so a scoring failure keeps them
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
    print(f"e.g. {test.Q.iloc[0][:60]!r} -> {preds[0][:160]!r}")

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
    print(f"wrote {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
