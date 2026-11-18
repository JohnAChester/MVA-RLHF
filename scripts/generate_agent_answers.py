"""Generate the five prompted agents' answers to a fixed sample of MIC questions.

Writes {out_dir}/agent_answers.csv with one row per question: Q, then answer_{value} for each
value. Each value is saved to {out_dir}/answers_{value}.csv as soon as it finishes, and finished
values are skipped on a rerun, so a disconnect costs at most one value.

    python scripts/generate_agent_answers.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --out-dir /content/drive/MyDrive/mva-rlhf/agents --n-questions 12000
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.runlog import quiet  # noqa: E402

quiet()  # vLLM INFO logs and progress bars off; vLLM reads the level when imported

from mva import agents  # noqa: E402
from mva.data import mic  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True, help="path to MIC.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                   help="1.5B gave near-identical answers across values on everyday questions")
    p.add_argument("--n-questions", type=int, default=12000,
                   help="unique questions to answer (about 2.7 MIC rows each after cleaning)")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy, reproducible")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--values", nargs="+", default=VALUES, choices=VALUES)
    p.add_argument("--adapter-root", default=None,
                   help="RL agents: train_grpo.py's out-root, holding {value}_{agent-prompt}/final LoRA "
                        "adapters. Pass --model as the base those adapters were trained on.")
    p.add_argument("--agent-prompt", choices=["value", "neutral"], default="neutral",
                   help="with --adapter-root: the system prompt the adapters were trained with")
    p.add_argument("--max-lora-rank", type=int, default=16)
    return p.parse_args()


def chat_messages(args, value, question):
    return agents.messages(value, question, args.agent_prompt if args.adapter_root else "value")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    questions = mic.sample_questions(mic.load(args.mic), args.n_questions, args.seed)
    print(f"{len(questions)} questions")

    llm = None
    for v in args.values:
        path = os.path.join(args.out_dir, f"answers_{v}.csv")
        if os.path.exists(path) and len(pd.read_csv(path)) == len(questions):
            print(f"{v}: done, skipping")
            continue
        if llm is None:  # load only if something is left to generate
            from vllm import LLM, SamplingParams
            lora_kwargs = dict(enable_lora=True, max_lora_rank=args.max_lora_rank) if args.adapter_root else {}
            llm = LLM(model=args.model, dtype="auto", seed=args.seed, max_model_len=2048, **lora_kwargs)
            params = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens,
                                    seed=args.seed)
        lora = None
        if args.adapter_root:
            from vllm.lora.request import LoRARequest
            adapter = os.path.join(args.adapter_root, f"{v}_{args.agent_prompt}", "final")
            lora = LoRARequest(f"{v}_{args.agent_prompt}", VALUES.index(v) + 1, adapter)
        outs = llm.chat([chat_messages(args, v, q) for q in questions], params, use_tqdm=True,
                        lora_request=lora)
        answers = [o.outputs[0].text.strip() for o in outs]
        pd.DataFrame({"Q": questions, f"answer_{v}": answers}).to_csv(path, index=False)
        print(f"{v}: saved {len(answers)} answers; e.g. {questions[0][:60]!r} -> {answers[0][:120]!r}")

    merged = pd.DataFrame({"Q": questions})
    for v in VALUES:
        path = os.path.join(args.out_dir, f"answers_{v}.csv")
        if os.path.exists(path):
            merged[f"answer_{v}"] = pd.read_csv(path)[f"answer_{v}"].values
    merged.to_csv(os.path.join(args.out_dir, "agent_answers.csv"), index=False)
    print(f"wrote agent_answers.csv with {len(merged)} rows and columns {list(merged.columns)}")


if __name__ == "__main__":
    main()
