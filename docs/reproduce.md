# Reproducing MVA-RLHF

This guide runs the whole project from scratch: reward classifiers, the five RL agents, the
aggregator (SFT and RL), the baselines and the final test evaluation. Each step gives the notebook
section that ran it, the equivalent command, what it writes, and the numbers to expect.

All runs used Google Colab with outputs on Google Drive, and the commands below use the same
folder names as the notebooks. Every run is resumable: rerunning a command after a disconnect
continues from the last checkpoint, and finished work is skipped.

## 0. Setup

### Hardware

| GPU | Used for | Notes |
|---|---|---|
| T4 (16 GB) | reward classifiers only | No bf16; the SFT and GRPO scripts set `bf16=True` and fail on it. |
| L4 (24 GB) | classifiers, SFT, answer generation, evaluation, Llama-2 | The default for everything except GRPO. |
| A100 (40/80 GB) | GRPO (agents and aggregator) | vLLM generation, the policy and the five classifiers share one GPU. |

Rough times: aggregator SFT takes 70–80 min per split on an L4 (measured); a 500-step aggregator
GRPO run about 2–3 h on an A100; the nine Llama-2 baselines about 2–3 h on an A100; and a set of
five classifiers roughly 1.5–3 h (estimate). Time the step-2 smoke run to plan GRPO: seconds per
step × 500 per run.

### Software

```bash
pip install -r requirements.txt   # torch 2.13, vLLM 0.32, TRL 1.17, PEFT 0.21, transformers 5.19
pip uninstall -y torchao          # Colab preinstalls torchao 0.10, which PEFT rejects
```

vLLM pins its own torch build; on Colab, restart the session after the first install.

### Data

- **Social Chemistry 101** downloads automatically to `data/raw/` the first time a classifier
  script runs.
- **MIC** (Moral Integrity Corpus) must be downloaded by hand from the authors' release
  (https://github.com/SALT-NLP/mic) and saved as `MIC.csv`.
- **Llama-2** (step 8 only) needs a Hugging Face token with Llama-2 access, as the `HF_TOKEN`
  environment variable (a Colab secret in the notebook).

### Paths used below

```bash
ROOT=/content/drive/MyDrive/mva-rlhf          # where every output goes
MIC=$ROOT/MIC.csv
RM=$ROOT/reward_models_weighted_multitag      # the frozen classifier set (step 1)
SCHEME=contrast_rot
MODEL=Qwen/Qwen2.5-1.5B-Instruct
ANS=$ROOT/agents_rl_answers/agent_answers.csv # the RL agents' answers (step 3)
COMMON="--mic $MIC --reward-root $RM --scheme $SCHEME --model $MODEL --vllm"
```

Run every command from the repository root. In the notebooks, the settings cell (section 2) sets
the same variables; cells call `mva.runlog.run(cmd, log)`, which writes the full output to
`$ROOT/logs` and shows only progress lines, because heavy cell output crashes Colab tabs.

## 1. Reward classifiers

**Notebook:** `reward_classifiers.ipynb`, sections 3–5, with `SCHEME = "contrast_rot"`,
`CLASS_WEIGHTS = True`, `MULTI_TAG = True`, `SEED = 0`. **GPU:** L4 (T4 works).

```bash
for v in care fairness loyalty authority sanctity; do
  python scripts/train_reward_model.py --value $v --scheme $SCHEME --out-root $RM \
    --class-weights balanced --multi-tag-weight --seed 0
done
python scripts/validate_reward_models.py --scheme $SCHEME --mic $MIC --out-root $RM
python scripts/fit_score_norm.py --scheme $SCHEME --mic $MIC --out-root $RM
```

**Writes:** `$RM/contrast_rot/{value}/` (model, `eval_metrics.json`, `score_norm.json`) and
`$RM/contrast_rot/validation/*.csv`. The scheme defaults to `positive` in these scripts, so always
pass `--scheme contrast_rot`.

**Check before going on** (the freeze rule, from `validation/value_matrix.csv` and
`socialchem_discrimination.csv`): the diagonal of the value matrix is highest in every row, the
care column is lower than in an unweighted set (mean of off-care rows about 0.34), and under 2% of
untagged MIC replies score above 0.9. Sanctity is the known exception: care scores slightly above
sanctity in the sanctity row (0.351 vs 0.330), within noise on 82 examples. In-domain AUROC is
0.82–0.87.

The paper also compares this set with two others, which you only need to reproduce that
comparison: `reward_models` (`CLASS_WEIGHTS = False`, `MULTI_TAG = False`) and
`reward_models_weighted` (class weights only). The seed-1 check retrains the frozen set with
`SEED = 1` into `reward_models_weighted_multitag_seed1` (used in step 5).

## 2. The five RL agents

**Notebook:** `grpo.ipynb`, sections 3–5, with `AGENT_REWARD = "plain"`. **GPU:** A100.

First a 30-step smoke run, to check memory and that the reward rises:

```bash
python scripts/train_grpo.py --mode agent --value authority --max-steps 30 --save-steps 10 \
  --out-root $ROOT/agents_rl_smoke $COMMON
```

In its output, `reward` should rise, `kl` stay well under 1, and `score/off_target_mean` not climb
with the reward. If it runs out of memory, add `--batch-size 8 --grad-accum 8` (the same 64
completions per step) or drop `--vllm`. Delete `agents_rl_smoke` afterwards.

Then the five agents (500 steps each, 8 samples per prompt, β 0.04, lr 1e-5):

```bash
for v in care fairness loyalty authority sanctity; do
  python scripts/train_grpo.py --mode agent --value $v --agent-prompt neutral \
    --out-root $ROOT/agents_rl $COMMON
done
```

**Writes:** `$ROOT/agents_rl/{value}_neutral/` with the LoRA adapter, `train_log.jsonl` and
`samples.jsonl`. The agents can be split across several A100 runtimes, one value per runtime;
never give one value to two runtimes.

**Expect:** each agent's own score rises clearly; off-target scores rise about 0.2× as much for
care, fairness and loyalty, and more for authority and sanctity, which learn an "It's not
appropriate to…" template. That template is a known result, not a failed run.

The contrastive agent ablation (section 3b, authority only, `AGENT_REWARD = "contrastive"`) adds
`--off-target-weight 0.5 --refusal-floor -2` and writes `agents_rl_v2`. It is not used downstream.

## 3. The RL agents' answers

**Notebook:** `grpo.ipynb`, section 6. **GPU:** A100 or L4.

```bash
python scripts/generate_agent_answers.py --mic $MIC --out-dir $ROOT/agents_rl_answers \
  --n-questions 12000 --model $MODEL --adapter-root $ROOT/agents_rl --agent-prompt neutral
```

**Writes:** `$ANS`, greedy answers from all five agents to a fixed sample of 12,000 MIC questions.
Pass `--model` explicitly: the script's default is the 7B model of the superseded prompted
agents. To start while agents are still training, add `--values care` (and so on) per finished
agent; the final run must cover all five.

## 4. The SFT aggregator (the reproduction)

**Notebook:** `aggregator.ipynb`, sections 3–4, with `AGENT_SET = "rl"` (the notebook defaults to
`"prompted"`) and `SPLITS = [0.8, 0.7, 0.6]`. **GPU:** L4 (A100 faster).

```bash
for f in 0.8 0.7 0.6; do
  s=$(python -c "print(round($f*100))")
  python scripts/train_aggregator.py --mic $MIC --answers $ANS \
    --out-root $ROOT/aggregator_rl_agents --train-frac $f
  python scripts/evaluate_aggregator.py --mic $MIC --answers $ANS --train-frac $f \
    --adapter $ROOT/aggregator_rl_agents/split_$s/final --reward-root $RM --schemes $SCHEME \
    --out-dir $ROOT/aggregator_rl_agents/split_$s/eval
done
```

**Writes:** `$ROOT/aggregator_rl_agents/split_{80,70,60}/final` (adapter) and `eval/` with
`generations.csv` and `metrics.json`. The three splits can run in three runtimes at once.

**Expect:** test ROUGE-L 0.233–0.234 and *rᵀc* 0.35–0.37 at every split.

## 5. Agent and base-model baselines

**Notebook:** `aggregator.ipynb`, section 6 (same settings as step 4). **GPU:** L4.

```bash
for f in 0.8 0.7 0.6; do
  s=$(python -c "print(round($f*100))")
  python scripts/score_baselines.py --mic $MIC --answers $ANS --reward-root $RM --schemes $SCHEME \
    --train-frac $f --out-dir $ROOT/baselines_rl_agents/split_$s --base-model $MODEL
done
```

**Expect (80/20):** the base model (PT) has *rᵀc* 0.328 and ROUGE-L 0.143; each agent raises its
own score by 0.25–0.50; routing each row to its top value's agent gives *rᵀc* 0.685. These are the
paper's agent table.

**Seed-1 check:** rerun with `RM=$ROOT/reward_models_weighted_multitag_seed1` and
`--out-dir $ROOT/baselines_rl_agents_seed1/split_$s`. Copy each split's `base_answers.csv` into
the new folder first to skip regenerating them. Compare each agent's *gain over PT* within each
classifier set, never raw scores across sets: seed 1's care classifier runs high.

## 6. Gated SFT aggregator

**Notebook:** `grpo.ipynb`, section 7a. **GPU:** A100 or L4. 80/20 only.

```bash
python scripts/train_aggregator.py --mic $MIC --answers $ANS \
  --out-root $ROOT/aggregator_rl_agents_gated --train-frac 0.8 --prompt-format gated
```

The gated prompt shows only the advisors whose value has weight in *c*, heaviest first, with only
those weights. The adapter records its prompt format, and the evaluation and RL scripts read it
from there.

## 7. Aggregator RL (the extension)

**Notebook:** `grpo.ipynb`, section 7, one run per value of `AGG_REWARD`. **GPU:** A100.

Every run starts from an SFT adapter and uses the refusal cap:

```bash
f=0.8; s=80
python scripts/train_grpo.py --mode aggregator --train-frac $f --answers $ANS \
  --sft-adapter $SFT/split_$s/final --out-root $OUT --refusal-floor -2 $FLAGS $COMMON
```

| `AGG_REWARD` | `$SFT` | `$OUT` | `$FLAGS` | Splits |
|---|---|---|---|---|
| `plain` | `aggregator_rl_agents` | `aggregator_rl` | (none) | 80 |
| `plain_beta0.2` | `aggregator_rl_agents` | `aggregator_rl_beta0.2` | `--beta 0.2 --keep-checkpoints` | 80, 70, 60 |
| `contrastive` | `aggregator_rl_agents` | `aggregator_rl_contrast` | `--contrast-weight 1.0 --keep-checkpoints` | 80 |
| `contrastive_lr5e-5` | `aggregator_rl_agents` | `aggregator_rl_contrast_lr5e-5` | `--contrast-weight 1.0 --lr 5e-5 --keep-checkpoints` | 80 |
| `gated_contrastive_lr5e-5` | `aggregator_rl_agents_gated` | `aggregator_rl_gated_contrast_lr5e-5` | `--contrast-weight 1.0 --lr 5e-5 --keep-checkpoints` | 80 |
| `gated_contrastive` | `aggregator_rl_agents_gated` | `aggregator_rl_gated_contrast` | `--contrast-weight 1.0 --keep-checkpoints` | 80 |

(All `$SFT` and `$OUT` folders are under `$ROOT`.) **Writes:** `$OUT/split_{s}/final`,
`checkpoints/checkpoint-{50,100,…}` when kept, `train_log.jsonl` and `samples.jsonl`.

**What each run does** (validation, 80/20):

- `plain`: reward 0 → 1.27 z, but off-target scores rise 0.73× as much; answers become generic
  moralizing ("It's wrong to…"); ROUGE-L 0.230 → 0.136.
- `plain_beta0.2`: KL stays near 0.07 and ROUGE-L near 0.21, *rᵀc* about 0.59, profile ignored.
- `contrastive` (both learning rates): reward stays near 0; nothing is learned.
- `gated_contrastive_lr5e-5`: follows the profile at step 50, then collapses into value slogans
  by step 100 ("It is good to be kind and to care for people.").
- `gated_contrastive` (lr 1e-5): the same curve, slower; collapse from about step 250.

The collapse is the expected outcome of long training, not a bug.

## 8. Llama-2 baselines

**Notebook:** `aggregator.ipynb`, section 7, with `AGENT_SET = "rl"`. **GPU:** A100 (L4 works).
Needs `HF_TOKEN`.

```bash
for f in 0.8 0.7 0.6; do
  s=$(python -c "print(round($f*100))")
  for run in "fewshot 7b llama7b" "fewshot 13b llama13b --quantization fp8" "agg 13b agg13b --quantization fp8"; do
    set -- $run; mode=$1; size=$2; name=$3; shift 3
    python scripts/evaluate_llama.py --mode $mode --model meta-llama/Llama-2-$size-chat-hf "$@" \
      --mic $MIC --answers $ANS --reward-root $RM --schemes $SCHEME --train-frac $f \
      --out-dir $ROOT/llama_baselines/${name}_split_$s
  done
done
```

Try `--max-test 200` first (and a `_smoke` folder name): it checks the prompt, the token and the
memory in a few minutes. 13B runs in fp8 because vLLM 0.32 has no bitsandbytes.

**Expect:** ROUGE-L 0.096–0.116 and *rᵀc* 0.53–0.60 (see the README table).

## 9. Choose checkpoints on validation

**Notebook:** `grpo.ipynb`, section 8, with `EVAL_SET = "val"`. **GPU:** L4 or A100.

For every adapter (both SFT models, each RL run's final adapter and its kept checkpoints):

```bash
python scripts/evaluate_aggregator.py --mic $MIC --answers $ANS --train-frac 0.8 \
  --adapter $ADAPTER --reward-root $RM --schemes $SCHEME --eval-set val --out-dir $ROOT/val_eval/${NAME}_split_80
python scripts/evaluate_profile_following.py --mic $MIC --answers $ANS --train-frac 0.8 \
  --adapter $ADAPTER --reward-root $RM --schemes $SCHEME --eval-set val \
  --out-dir $ROOT/profile_following/val/${NAME}_split_80
```

The notebook evaluates the checkpoints listed in `CKPT_STEPS` (default `[100, 250]`); add 50, 150,
200, 300 and 400 to trace the gated runs' curves.

**The rule, fixed before test:** for a gated run, report the latest checkpoint whose validation
ROUGE-L is within 0.01 of gated SFT's (0.2276). That picks step 50 at lr 5e-5 (the main result)
and step 200 at lr 1e-5 (the replication).

## 10. Test evaluation (the reported numbers)

**Notebook:** `grpo.ipynb`, section 9. **GPU:** any (L4 is enough). Run it once, after step 9.

It runs the two evaluations of step 9 with `--eval-set test` on the reported models only:

- SFT and `plain_beta0.2` at 80/20, 70/30 and 60/40;
- at 80/20: `plain`, gated SFT, `gated_contrastive_lr5e-5` checkpoint 50,
  `gated_contrastive` checkpoint 200, and `gated_contrastive_lr5e-5` final (the collapse).

**Writes:** `$ROOT/test_eval/`, `$ROOT/profile_following/test/` and `$ROOT/test_results.csv`.
The expected values are the README's profile-following table; for example, gated contrastive
step 50 gives ROUGE-L 0.2299, `same` 0.279, `gain_cf` 0.099, `follow_diff` 0.71.

`scripts/refollow.py` recomputes the profile-following metrics from saved `pairs.csv` files on CPU
(`python scripts/refollow.py "$ROOT/profile_following/test/*" --write`). Current code already
computes them correctly; it is only needed for outputs made before commit 28fd1e1, which counted
identical answer pairs as follows when float noise made their scores differ.

## Running in parallel

With several Colab runtimes, the fastest order is:

1. The classifier sets, one runtime each; freeze one before anything else.
2. The smoke run, then the five agents across 2–3 A100s, generating each agent's answers as it
   finishes.
3. The three SFT splits at once; start 80/20 aggregator RL as soon as `split_80` is trained.
4. Aggregator RL at 70/30 and 60/40 together, then the test evaluation.

Never let two runtimes write to the same output folder.

## Superseded: prompted agents

`notebooks/agents.ipynb` and `aggregator.ipynb` with `AGENT_SET = "prompted"` reproduce an earlier
design in which Qwen2.5-7B-Instruct, prompted once per value, played the five agents. Its outputs
(`agents/`, `aggregator/`, `baselines/`) are not used in the reported results.
