# MVA-RLHF

Context-sensitive RLHF for Contextual Moral Value Alignment (Fordham NLP, Fall 2026, project G14).
Extends Dognin et al. (2024), *Contextual Moral Value Alignment Through Context-Based Aggregation*:
five reward classifiers → five RL-trained moral agents → an aggregator, which this project
RL-fine-tunes with a counterfactual-profile reward.

## Layout

```
src/mva/values.py              the five values; Social Chemistry and MIC name mappings
src/mva/data/socialchem.py     download Social Chemistry 101, build per-value labels
src/mva/data/mic.py           load MIC, profile c (5 values, sums to 1), question-level splits
src/mva/agents.py              prompts for the five prompted moral agents
src/mva/aggregator.py          aggregator prompt (question + profile c + agents' answers) and splits
src/mva/metrics.py             ROUGE, shared by the evaluation scripts
src/mva/rewards/scorer.py      score(question, response) -> {value: P(shows the value)}; normalize=True gives z-scores
src/mva/rewards/rl.py          GRPO reward r . w (one-hot for an agent, profile c for the aggregator)
scripts/train_reward_model.py  train one value's classifier (resumable)
scripts/validate_reward_models.py  held-out accuracy + MIC checks for all five classifiers
scripts/fit_score_norm.py      per-value score mean/std on MIC train replies, for normalized RL rewards
scripts/train_grpo.py          GRPO + LoRA: a moral agent (reward r_v) or the aggregator (reward r^T c)
scripts/generate_agent_answers.py  the five agents' answers to sampled MIC questions (vLLM)
scripts/train_aggregator.py    SFT the aggregator (LoRA) at one train/test split
scripts/evaluate_aggregator.py ROUGE and r^T c on the split's test questions
scripts/score_baselines.py     the five agents and the base model (direct answers) on the same test questions
scripts/evaluate_llama.py      the paper's prompted Llama-2 baselines: few-shot 7B/13B and Agg13Llama
scripts/evaluate_profile_following.py  the same rows under c and a counterfactual c': does the answer follow the profile?
notebooks/agents.ipynb         Colab: preview and generate agent answers
notebooks/aggregator.ipynb     Colab: train and evaluate the aggregator at each split
notebooks/reward_classifiers.ipynb  Colab: setup, train all five, validate, show results
docs/design-notes.md           decisions from the professor (labels, splits, agents) and Colab logging rules
```

Reward classifiers are five separate models saved under `reward_models/{scheme}/{value}`.
Each classifier trains only on Social Chemistry rows tagged with its own value, and the reward is
P(the response shows the value): violating the value and not engaging with it both score low.
`--scheme positive` (default) is binary (judgment 1-2 vs. -2-0); `--scheme three_class`
(violates / neutral / shows) is the ablation.
`--scheme contrast` and `contrast_rot` add cross-value negatives: good actions (and, for
`contrast_rot`, rules of thumb) tagged only with other values, labeled 0. Without them all five
classifiers score any morally good text high and can't tell values apart.

## Colab

Open `notebooks/reward_classifiers.ipynb` from Colab's GitHub tab, or paste these cells into a new notebook:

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

```python
# 3. Train one value's classifier (rerun the same command to resume)
!python scripts/train_reward_model.py --value care --out-root /content/drive/MyDrive/mva-rlhf/reward_models
```
