"""SFT the aggregator (the paper's CMVA-GS baseline) on one train/test split.

Input: question + profile c + the five agents' answers (see mva.aggregator). Target: MIC's
worker_answer. Loss is on the target only. LoRA on an instruction-tuned base.

Writes {out_root}/split_{pct}/final (the LoRA adapter). Checkpoints go to
{out_root}/split_{pct}/checkpoints and training resumes from the latest one; they are deleted
once the adapter is saved unless --keep-checkpoints is passed.

    python scripts/train_aggregator.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --answers /content/drive/MyDrive/mva-rlhf/agents/agent_answers.csv \
        --out-root /content/drive/MyDrive/mva-rlhf/aggregator --train-frac 0.8
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.runlog import attach_compact_log, quiet  # noqa: E402

quiet()

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from mva import aggregator  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True, help="path to MIC.csv")
    p.add_argument("--answers", required=True, help="agent_answers.csv from generate_agent_answers.py")
    p.add_argument("--out-root", default="aggregator")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-train", type=int, default=None, help="subsample training rows")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--prompt-format", choices=aggregator.FORMATS, default="full",
                   help="full: all five advisors (the paper); gated: only advisors with weight in c")
    return p.parse_args()


def split_dir(out_root, train_frac):
    return os.path.join(out_root, f"split_{round(train_frac * 100)}")


def main():
    args = parse_args()
    out_dir = split_dir(args.out_root, args.train_frac)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    final_dir = os.path.join(out_dir, "final")
    if os.path.exists(os.path.join(final_dir, "adapter_config.json")):
        print(f"{final_dir} already exists, nothing to do")
        return

    train, val, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    print(f"train: {len(train)} rows / {train.Q.nunique()} questions; "
          f"val: {len(val)} rows / {val.Q.nunique()} questions; "
          f"test: {len(test)} rows / {test.Q.nunique()} questions")
    if args.max_train and len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=args.seed)

    # Prompt-completion format: TRL computes the loss on the completion only.
    records = []
    for _, row in train.iterrows():
        messages, _, target = aggregator.example(row, args.prompt_format)
        records.append({"prompt": messages, "completion": [{"role": "assistant", "content": target}]})
    dataset = Dataset.from_list(records).shuffle(seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    config = SFTConfig(
        output_dir=ckpt_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # a float < 1 is a fraction of total steps (warmup_ratio was removed in transformers 5)
        max_length=args.max_length,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=25,
        disable_tqdm=True,  # one compact line per log (attach_compact_log), full log on Drive
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset,
                         processing_class=tokenizer, peft_config=lora)
    attach_compact_log(trainer, os.path.join(out_dir, "train_log.jsonl"),
                       ["loss", "mean_token_accuracy", "learning_rate"])

    last = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
    if last:
        print(f"resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)

    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(out_dir, "train_metrics.json"), "w") as f:
        json.dump({**result.metrics, "train_rows": len(dataset), "val_rows": len(val), "test_rows": len(test),
                   "train_frac": args.train_frac, "model": args.model,
                   "prompt_format": args.prompt_format}, f, indent=2)
    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"saved adapter to {final_dir}")


if __name__ == "__main__":
    main()
