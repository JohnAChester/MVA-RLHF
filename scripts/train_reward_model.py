"""Train one value's reward classifier on Social Chemistry.

Run once per value; each run produces an independent model at {out_root}/{scheme}/{value}.
Checkpoints go to {out_root}/{scheme}/{value}/checkpoints and training resumes from the
latest one, so a Colab disconnect only costs the minutes since the last save. Each checkpoint
holds the optimizer state too (~1.5 GB for roberta-base), so they are deleted once the final
model is saved unless --keep-checkpoints is passed.

    python scripts/train_reward_model.py --value care --out-root /content/drive/MyDrive/mva-rlhf/reward_models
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
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from mva.data import socialchem  # noqa: E402
from mva.values import VALUES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--value", required=True, choices=VALUES)
    p.add_argument("--scheme", default="positive", choices=list(socialchem.SCHEMES),
                   help="positive: shows the value vs. not; three_class: violates / neutral / shows (ablation); "
                        "*_rot: also train on RoT text; contrast*: add cross-value negatives")
    p.add_argument("--neg-ratio", type=float, default=1.0,
                   help="contrast schemes: cross-value negatives per own positive, in each split")
    # deberta-v3-base collapsed to the majority class here in both fp16 and fp32; roberta-base trains cleanly.
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--out-root", default="reward_models")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--max-train", type=int, default=None, help="subsample the train split")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-fp16", action="store_true",
                   help="train in fp32 on GPUs without bf16 (DeBERTa-v3 can stall in fp16)")
    p.add_argument("--class-weights", choices=["none", "balanced"], default="none",
                   help="balanced: weight the loss by the square root of inverse class frequency")
    p.add_argument("--multi-tag-weight", action="store_true",
                   help="weight each positive by 1/(number of foundation tags on its RoT), so the "
                        "classifier learns mostly from text about its own value alone")
    p.add_argument("--keep-checkpoints", action="store_true",
                   help="keep intermediate checkpoints after training (they fill Drive quickly)")
    return p.parse_args()


def normalize(action):
    """Match actions that differ only in case, spacing, or a trailing period."""
    return action.lower().strip().rstrip(".")


def class_weights(labels, num_labels):
    """Per-class loss weights for an imbalanced train split, as a float tensor of length num_labels.

    labels      pandas Series of int class ids (0..num_labels-1) for the train rows
    num_labels  2 for the binary schemes, 3 for three_class

    The positive class ("shows the value") is the minority: 12-15% for authority and sanctity.
    """
    # Square root of inverse frequency: a softer correction than full balancing (about 2.5:1 rather
    # than 6:1 at a 14% positive rate), so positive probabilities stay closer to calibrated and
    # untagged text doesn't drift back toward saturation. Normalized so the mean per-row weight is 1,
    # which keeps the loss scale (and so the learning rate) comparable to unweighted runs.
    counts = torch.tensor(labels.value_counts().reindex(range(num_labels), fill_value=0).values,
                          dtype=torch.float).clamp(min=1)
    w = (counts.sum() / counts).sqrt()
    return w * counts.sum() / (w * counts).sum()


class WeightedTrainer(Trainer):
    """Trainer with a weighted cross-entropy: per class (loss_weights) and per row (a "weight" column).

    The loss is the weighted mean, sum(w_i * ce_i) / sum(w_i), which is what cross_entropy's own
    class weighting does, extended to per-row weights. Rows without a "weight" column count as 1.
    """

    def __init__(self, *args, loss_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_weights = loss_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        row_w = inputs.pop("weight", None)
        outputs = model(**inputs)
        ce = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, reduction="none")
        w = torch.ones_like(ce)
        if self.loss_weights is not None:
            w = w * self.loss_weights.to(ce.device)[labels]
        if row_w is not None:
            w = w * row_w.to(ce.device).float()
        loss = (w * ce).sum() / w.sum()
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    # The last class ("shows the value") is the minority and the one the reward pays for.
    pos = logits.shape[-1] - 1
    tp = ((preds == pos) & (labels == pos)).sum()
    precision = tp / max((preds == pos).sum(), 1)
    recall = tp / max((labels == pos).sum(), 1)
    return {
        "accuracy": (preds == labels).mean(),
        "f1_positive": 2 * precision * recall / max(precision + recall, 1e-9),
    }


def main():
    args = parse_args()
    out_dir = os.path.join(args.out_root, args.scheme, args.value)
    ckpt_dir = os.path.join(out_dir, "checkpoints")

    df = socialchem.build_labels(socialchem.load(socialchem.download(args.data_dir)),
                                 args.value, args.scheme, neg_ratio=args.neg_ratio, seed=args.seed)
    train = df[df.split == "train"]
    if args.max_train and len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=args.seed)
    dev = df[df.split == "dev"]
    pos = socialchem.num_labels(args.scheme) - 1
    print(f"{args.value}/{args.scheme}: train {len(train)} (shows value {(train.label == pos).mean():.1%}), dev {len(dev)}")
    print(f"train by source: {train.source.value_counts().to_dict()}")

    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(batch):
        return tok(batch["situation"], batch["action"], truncation=True, max_length=args.max_length)

    cols = ["situation", "action", "label"]

    def to_ds(frame, weight=None):
        ds = Dataset.from_pandas(frame[cols], preserve_index=False)
        if weight is not None:
            ds = ds.add_column("weight", weight.astype(float).tolist())
        return ds.map(encode, batched=True, remove_columns=["situation", "action"])

    row_weight = None
    if args.multi_tag_weight:
        # A positive whose RoT carries k foundations counts 1/k; negatives keep weight 1.
        row_weight = (1.0 / train.n_tags.clip(lower=1)).where(train.label == pos, 1.0)
        print(f"multi-tag weight: {(row_weight < 1).mean():.1%} of train rows down-weighted")
    train_ds = to_ds(train, row_weight)
    dev_ds = to_ds(dev)

    model = AutoModelForSequenceClassification.from_pretrained(args.model,
                                                               num_labels=socialchem.num_labels(args.scheme))
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=0.06,  # a float < 1 is a fraction of total steps (warmup_ratio was removed in transformers 5)
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,  # the best checkpoint is always kept, plus the latest if they differ
        load_best_model_at_end=True,
        metric_for_best_model="f1_positive",
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16 and not args.no_fp16,  # T4 has no bf16
        logging_steps=50,
        disable_tqdm=True,  # one compact line per log (attach_compact_log), full log in the model folder
        report_to="none",
        seed=args.seed,
        # Keep the "weight" column, which the model's forward() doesn't take. The text columns
        # are already dropped in to_ds.
        remove_unused_columns=not args.multi_tag_weight,
    )
    trainer_kwargs = dict(model=model, args=training_args, train_dataset=train_ds, eval_dataset=dev_ds,
                          processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                          compute_metrics=compute_metrics)
    if args.class_weights == "balanced" or args.multi_tag_weight:
        weights = None
        if args.class_weights == "balanced":
            weights = class_weights(train.label, socialchem.num_labels(args.scheme))
            print(f"class weights: {[round(w, 3) for w in weights.tolist()]}")
        trainer = WeightedTrainer(loss_weights=weights, **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)
    attach_compact_log(trainer, os.path.join(out_dir, "train_log.jsonl"),
                       ["loss", "eval_loss", "eval_f1_positive", "eval_accuracy"])

    last = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
    trainer.train(resume_from_checkpoint=last)

    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)

    # Generic actions ("hating people.") recur across situations, and Social Chemistry splits
    # by situation, so many dev actions also appear in train. Scoring them separately shows
    # whether the classifier generalizes to unseen wording or just memorizes phrases.
    seen = dev.action.map(normalize).isin(set(train.action.map(normalize)))
    metrics = {"dev_all": trainer.evaluate(dev_ds, metric_key_prefix="all")}
    for name, mask in [("dev_seen_action", seen), ("dev_unseen_action", ~seen)]:
        subset = to_ds(dev.loc[mask])
        metrics[name] = trainer.evaluate(subset, metric_key_prefix=name.removeprefix("dev_"))
        metrics[name]["n"] = int(mask.sum())

    for name, m in metrics.items():
        prefix = name.removeprefix("dev_")
        print(f"{name:18} n={m.get('n', len(dev)):6}  acc={m[f'{prefix}_accuracy']:.3f}  "
              f"f1_pos={m[f'{prefix}_f1_positive']:.3f}")
    # The run's settings, so each classifier folder says how it was trained (seed, weighting, ...).
    metrics["config"] = vars(args)
    with open(os.path.join(out_dir, "eval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
