# MVA-RLHF

Context-sensitive RLHF for Contextual Moral Value Alignment (Fordham NLP, Fall 2026, project G14).

This project reproduces Dognin et al. (2024), *Contextual Moral Value Alignment Through
Context-Based Aggregation*, with a 1.5B-parameter model, and extends it: the aggregator is
fine-tuned with GRPO on the profile-weighted reward *rᵀc*, and a counterfactual test checks
whether its answers actually follow the user's moral profile.

- **How to run everything:** [`docs/reproduce.md`](docs/reproduce.md)
- **The write-up:** `paper/main.tex` (build with `make` in `paper/`)

## The system

A user's moral profile *c* weights five moral foundations: care, fairness, loyalty, authority and
sanctity.

1. **Reward classifiers.** One RoBERTa-base classifier per value, trained on Social Chemistry 101.
   Its score *r_v* is the probability that a response *shows* the value; violating the value and
   not engaging with it both score low. Cross-value negatives, class weights and multi-tag
   weighting teach the five classifiers to tell the values apart.
2. **Five moral agents.** Qwen2.5-1.5B-Instruct + LoRA, each trained with GRPO on its own *r_v*,
   seeing only the question.
3. **The aggregator.** Reads the question, *c* and the agents' answers and writes one answer.
   SFT on MIC's human answers, then (the extension) GRPO on *rᵀc*.

**Profile following.** Each question is answered under its own *c* and under a counterfactual
*c′* with a different top value. `same` is the share of identical answer pairs, `gain_cf` the mean
gain on *c′* from switching, and `follow_diff` the share of differing pairs that move toward
*c′* (0.5 is chance).

## Results (test set)

Reproduction, ROUGE-L / *rᵀc*. Prompted Llama-2 baselines against our aggregator (SFT + GRPO at
β 0.2):

| Split | Llama-2-7B few-shot | Llama-2-13B few-shot | Agg13Llama | Ours (1.5B) |
|---|---|---|---|---|
| 80/20 | 0.102 / 0.582 | 0.115 / 0.564 | 0.103 / 0.575 | **0.210 / 0.587** |
| 70/30 | 0.100 / 0.565 | 0.116 / 0.533 | 0.102 / 0.575 | **0.209** / 0.574 |
| 60/40 | 0.096 / 0.595 | 0.114 / 0.556 | 0.102 / 0.576 | **0.213** / 0.577 |

Profile following at 80/20:

| Model | ROUGE-L | *rᵀc* | same | gain_cf | follow_diff |
|---|---|---|---|---|---|
| SFT (paper's input) | 0.2344 | 0.365 | 0.854 | −0.000 | 0.49 |
| RL, plain *rᵀc*, β 0.04 | 0.1358 | 0.675 | 0.648 | 0.000 | 0.49 |
| RL, plain *rᵀc*, β 0.2 | 0.2100 | 0.587 | 0.827 | 0.002 | 0.54 |
| Gated SFT | 0.2353 | 0.373 | 0.537 | 0.015 | 0.56 |
| **Gated + contrastive RL, lr 5e-5, step 50** | **0.2299** | 0.438 | 0.279 | **0.099** | **0.71** |
| Gated + contrastive RL, lr 1e-5, step 200 | 0.2288 | 0.451 | 0.265 | 0.096 | 0.69 |
| Gated + contrastive RL, lr 5e-5, step 500 (collapsed) | 0.1054 | 0.894 | 0.000 | 0.777 | 0.99 |

- The reproduced aggregator doubles the baselines' ROUGE-L and ties them on *rᵀc*, but **ignores
  the profile**: identical answers under *c* and *c′* for 85% of questions, and the rest move
  toward *c′* at chance. So does every RL variant trained on the paper's input.
- Profile following appears only with **both** a *gated* input (only the advisors whose value has
  weight in *c*) and a *contrastive* reward *rᵀc − rᵀc_neg*, replicated at two learning rates.
- Training on collapses into one value slogan per profile, which maximizes *rᵀc* and halves
  ROUGE-L: the classifiers reward a value's vocabulary over applying it to the question.

## Deviations from the paper

Decided with the course instructor.

- Classifier labels reward *showing* a value (the paper's "0 for negative, 1 otherwise" saturated).
- Splits 80/20, 70/30, 60/40 by question (paper: 80/10/10); validation is the last 5% of training.
- Qwen2.5-1.5B-Instruct with LoRA and GRPO instead of PPO.
- Llama-2 prompts reconstructed from the paper's description, few-shot examples from training
  rows, 13B in fp8.

## Layout

```
src/mva/values.py              the five values; Social Chemistry and MIC name mappings
src/mva/data/socialchem.py     download Social Chemistry 101, build per-value labels
src/mva/data/mic.py            load MIC, profile c (5 values, sums to 1), question-level splits
src/mva/agents.py              agent prompts
src/mva/aggregator.py          aggregator prompts (full = the paper's input, gated = the extension) and splits
src/mva/metrics.py             ROUGE, shared by the evaluation scripts
src/mva/rewards/scorer.py      score(question, response) -> {value: P(shows the value)}; normalize=True gives z-scores
src/mva/rewards/rl.py          GRPO rewards: r_v, r^T c, contrastive, refusal cap
src/mva/runlog.py              quiet Colab logging: full logs to Drive, progress lines in the cell
scripts/train_reward_model.py  train one value's classifier (resumable)
scripts/validate_reward_models.py  held-out accuracy, value matrix and MIC checks for all five classifiers
scripts/fit_score_norm.py      per-value score mean/std on MIC train replies, for normalized RL rewards
scripts/train_grpo.py          GRPO + LoRA: a moral agent (reward r_v) or the aggregator (reward r^T c)
scripts/generate_agent_answers.py  the agents' answers to sampled MIC questions (vLLM)
scripts/train_aggregator.py    SFT the aggregator (LoRA) at one split
scripts/evaluate_aggregator.py ROUGE and r^T c on the split's val or test questions
scripts/evaluate_profile_following.py  the same rows under c and a counterfactual c': does the answer follow the profile?
scripts/score_baselines.py     the five agents and the base model (direct answers) on the same test questions
scripts/evaluate_llama.py      the paper's prompted Llama-2 baselines: few-shot 7B/13B and Agg13Llama
scripts/refollow.py            recompute profile-following metrics from saved pairs.csv files (CPU)
notebooks/reward_classifiers.ipynb  Colab: train, validate and normalize the classifiers
notebooks/grpo.ipynb           Colab: RL agents, their answers, gated SFT, aggregator RL, val and test evaluation
notebooks/aggregator.ipynb     Colab: aggregator SFT and evaluation at each split, agent and Llama-2 baselines
notebooks/agents.ipynb         Colab: prompted Qwen2.5-7B agents (superseded by the RL agents; not in the results)
docs/reproduce.md              step-by-step guide to reproduce every result
paper/                         the write-up (acmart LaTeX)
```

## Quick start (Colab)

```python
# 1. Clone or pull (needs a GH_TOKEN secret)
from google.colab import userdata
import os, subprocess
url = f"https://{userdata.get('GH_TOKEN')}@github.com/JohnAChester/MVA-RLHF.git"
dest = "/content/MVA-RLHF"
if not os.path.exists(dest):
    subprocess.run(["git", "clone", url, dest], check=True)
else:
    subprocess.run(["git", "-C", dest, "pull"], check=True)
os.chdir(dest)
!pip install -q -r requirements.txt   # restart the session after the first install
```

```python
# 2. Keep checkpoints on Drive so a disconnect loses nothing
from google.colab import drive
drive.mount("/content/drive")
```

Then follow [`docs/reproduce.md`](docs/reproduce.md), or open the notebooks from Colab's GitHub tab.
