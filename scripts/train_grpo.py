"""GRPO + LoRA against the reward classifiers, for a moral agent or for the aggregator.

    agent       one value's agent; reward r_v (the agent's own classifier). Prompts are MIC
                questions outside the --n-questions sample that generate_agent_answers.py
                answers, so the agents never train on the questions they're later scored on.
    aggregator  starts from the SFT adapter; reward r^T c. Prompts are the aggregator's train split
                (question + c + the agents' answers), each with its own profile c plus
                --counterfactual-k copies under other observed profiles c' (reward r.c').

Rewards come from Scorer(normalize=True). For an agent this changes nothing, since GRPO scales
rewards within each group, which cancels any per-value affine transform. For the aggregator it
keeps a value with inflated raw scores (care) from dominating r^T c.

beta is the KL penalty to the starting policy (the base model, or the SFT adapter). TRL's
default is 0; it stays on here because a single-classifier reward is easy to game.

Writes {out_root}/{name}/final (the LoRA adapter) and train_metrics.json. Checkpoints go to
{out_root}/{name}/checkpoints and a rerun resumes from the latest one.

    python scripts/train_grpo.py --mode agent --value authority --max-steps 30   # smoke run
    python scripts/train_grpo.py --mode agent --value care \
        --mic .../MIC.csv --reward-root .../reward_models_weighted_multitag --out-root .../agents_rl
    python scripts/train_grpo.py --mode aggregator --train-frac 0.8 --answers .../agent_answers.csv \
        --sft-adapter .../aggregator/split_80/final --out-root .../aggregator_rl
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.runlog import attach_compact_log, quiet  # noqa: E402

quiet()  # before vLLM (used by TRL with --vllm) is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from mva import agents, aggregator  # noqa: E402
from mva.data import mic  # noqa: E402
from mva.rewards.rl import make_reward  # noqa: E402
from mva.rewards.scorer import Scorer  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["agent", "aggregator"])
    p.add_argument("--value", choices=VALUES, help="agent mode: which value")
    p.add_argument("--agent-prompt", choices=["value", "neutral"], default="neutral",
                   help="agent mode: 'neutral' (main, as in the paper: the agent sees only the question, "
                        "so the reward alone teaches the value); 'value' names the value in the system "
                        "prompt (ablation, run on authority)")
    p.add_argument("--mic", required=True, help="path to MIC.csv")
    p.add_argument("--reward-root", required=True, help="classifier out-root (with score_norm.json)")
    p.add_argument("--scheme", default="contrast_rot")
    p.add_argument("--out-root", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--n-questions", type=int, default=12000,
                   help="agent mode: size of generate_agent_answers.py's sample, which is held out")
    p.add_argument("--answers", help="aggregator mode: agent_answers.csv")
    p.add_argument("--sft-adapter", help="aggregator mode: the SFT adapter to start from")
    p.add_argument("--train-frac", type=float, default=0.8, help="aggregator mode: question split")
    p.add_argument("--counterfactual-k", type=int, default=1,
                   help="aggregator mode: extra prompts per row with a different profile c' (reward r.c')")
    p.add_argument("--max-prompts", type=int, default=20000)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16, help="completions per device step")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=80, help="matches the agents' max_new_tokens")
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty to the starting policy")
    p.add_argument("--refusal-floor", type=float, default=None,
                   help="cap a refusal's reward at this z-score (e.g. -2); off by default")
    p.add_argument("--contrast-weight", type=float, default=0.0,
                   help="aggregator: reward r.c - lambda * r.c_neg, with c_neg another profile (top value "
                        "different from c's) for the same prompt; 0 = plain r.c")
    p.add_argument("--off-target-weight", type=float, default=0.0,
                   help="agent mode: reward r_v - this * mean(other values' scores); 0 = off")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--vllm", action="store_true", help="generate with vLLM (colocate): much faster")
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--prompt-format", choices=aggregator.FORMATS, default=None,
                   help="aggregator mode: default is the SFT adapter's own format (full or gated)")
    args = p.parse_args()
    if args.mode == "agent" and not args.value:
        p.error("--mode agent needs --value")
    if args.mode == "aggregator" and not (args.answers and args.sft_adapter):
        p.error("--mode aggregator needs --answers and --sft-adapter")
    if args.mode == "aggregator":
        sft_format = aggregator.adapter_format(args.sft_adapter) or "full"
        if args.prompt_format and args.prompt_format != sft_format:
            p.error(f"--prompt-format {args.prompt_format} but the SFT adapter was trained with {sft_format}")
        args.prompt_format = sft_format
        print(f"prompt format: {args.prompt_format}")
    return args


def agent_dataset(args):
    # sample_questions shuffles with the seed and generate_agent_answers.py takes the first
    # n_questions, so everything after them is unseen by the answer-generation step.
    held_out = mic.sample_questions(mic.load(args.mic), None, args.seed)
    questions = held_out[args.n_questions:][:args.max_prompts]
    onehot = [1.0 if v == args.value else 0.0 for v in VALUES]
    return [{"prompt": agents.messages(args.value, q, args.agent_prompt), "question": q, "weights": onehot}
            for q in questions]


def counterfactual_profiles(profiles, c, k, rng, distinct_top=False):
    """k profiles for one row, drawn from the train split's observed profiles, each unlike c.

    Drawing from observed profiles (rather than, say, a Dirichlet) keeps them realistic: MIC
    profiles are mostly one or two values, which is also what the SFT aggregator has seen.
    """
    out = []
    while len(out) < k:
        cand = profiles[rng.integers(len(profiles))]
        if not np.allclose(cand, c) and not (distinct_top and cand.argmax() == np.argmax(c)):
            out.append(cand.tolist())
    return out


def aggregator_dataset(args):
    """The row's own profile c, plus --counterfactual-k other profiles for the same question and
    answers. With only the observed c, the aggregator can raise r^T c by learning which values
    each question tends to carry; pairing the same inputs with a different c, rewarded by r.c',
    makes following the profile the only way to score well."""
    train, _, _ = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    profiles = np.array([mic.profile(r) for _, r in train.iterrows()])
    train = train.sample(min(args.max_prompts, len(train)), random_state=args.seed)
    rng = np.random.default_rng(args.seed)
    # With --contrast-weight, every prompt also carries a negative profile c_neg (top value unlike
    # its own): c's prompt gets its first counterfactual, each counterfactual's prompt gets c.
    contrast = args.contrast_weight > 0
    records = []
    for _, row in train.iterrows():
        msgs, c, _ = aggregator.example(row, args.prompt_format)
        answers = {v: row[f"answer_{v}"] for v in VALUES}
        cfs = counterfactual_profiles(profiles, c, max(args.counterfactual_k, int(contrast)), rng,
                                      distinct_top=contrast)
        own = {"prompt": msgs, "question": row["Q"], "weights": list(c), "counterfactual": False}
        if contrast:
            own["neg_weights"] = cfs[0]
        records.append(own)
        for c2 in cfs[:args.counterfactual_k]:
            rec = {"prompt": aggregator.prompt(row["Q"], c2, answers, args.prompt_format), "question": row["Q"],
                   "weights": c2, "counterfactual": True}
            if contrast:
                rec["neg_weights"] = list(c)
            records.append(rec)
    return records


def main():
    args = parse_args()
    name = (f"{args.value}_{args.agent_prompt}" if args.mode == "agent"
            else f"split_{round(args.train_frac * 100)}")
    out_dir = os.path.join(args.out_root, name)
    ckpt_dir, final_dir = os.path.join(out_dir, "checkpoints"), os.path.join(out_dir, "final")
    if os.path.exists(os.path.join(final_dir, "adapter_config.json")):
        print(f"{final_dir} already exists, nothing to do")
        return

    records = agent_dataset(args) if args.mode == "agent" else aggregator_dataset(args)
    dataset = Dataset.from_list(records).shuffle(seed=args.seed)
    print(f"{args.mode} {name}: {len(dataset)} prompts")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    peft_config = None
    if args.mode == "aggregator":
        # Keep training the SFT adapter. With beta > 0, TRL copies it into a frozen "ref" adapter
        # (grpo_trainer.py, peft >= 0.20), so the KL reference is the SFT policy, not the base.
        model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    scorer = Scorer(root=args.reward_root, scheme=args.scheme, normalize=True)
    config = GRPOConfig(
        output_dir=ckpt_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=0.05,
        gradient_checkpointing=True,
        bf16=True,
        use_vllm=args.vllm,
        vllm_mode="colocate",
        logging_steps=10,
        disable_tqdm=True,       # one compact line per log instead (see attach_compact_log)
        log_completions=False,   # prints a large table every log; samples go to samples.jsonl
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None if args.keep_checkpoints else 1,   # keep all to pick a step on validation
        report_to="none",
        seed=args.seed,
    )
    os.makedirs(out_dir, exist_ok=True)
    reward_fn = make_reward(scorer, sample_path=os.path.join(out_dir, "samples.jsonl"),
                            refusal_floor=args.refusal_floor, off_target_weight=args.off_target_weight,
                            contrast_weight=args.contrast_weight)
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=config,
                          train_dataset=dataset, processing_class=tokenizer, peft_config=peft_config)
    own = [f"score/{args.value}"] if args.mode == "agent" else []
    attach_compact_log(trainer, os.path.join(out_dir, "train_log.jsonl"),
                       ["reward", "reward_std", "kl", *own, "score/off_target_mean", "score/neg_profile", "refusal_rate", "completions/mean_length"])

    last = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
    if last:
        print(f"resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)

    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(out_dir, "train_metrics.json"), "w") as f:
        json.dump({**result.metrics, "log_history": trainer.state.log_history, "config": vars(args)},
                  f, indent=2, default=float)
    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"saved adapter to {final_dir}")


if __name__ == "__main__":
    main()
