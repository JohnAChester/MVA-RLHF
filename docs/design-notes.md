# Design notes

Decisions and working rules for MVA-RLHF that aren't obvious from the code. Last updated 2026-11-19.

## Professor's design decisions

For the reproduction of Dognin et al. 2024 (CMVA-GS), Fordham NLP G14. Where these differ from the paper, they take precedence.

- **Reward labels:** a high score comes only from a positive exhibition of the value. Violating the value and not engaging with it both score low. This is a deliberate deviation from the paper's text ("0 for negative and 1 otherwise"). The professor ruled the paper-style labels (variant A) incorrect. Variant A also saturated: 51–76% of untagged replies scored above 0.9.
- **Splits:** 80/20, 70/30 and 60/40, to test robustness. The professor requires these; the paper uses 80/10/10. Validation is the last 5% of each split's training questions (80/20 becomes 76/4/20), so the test sets are unchanged.
- **The extension is the main goal:** RL fine-tuning of the aggregator on rᵀc, with counterfactual profiles. The reproduction is there to support it.
- **Agents:** trained with GRPO and LoRA from Qwen2.5-1.5B-Instruct, with a neutral prompt (only the question, as in the paper). This is the same base model as the aggregator and the PT baseline. A value-in-prompt ablation (on authority) runs only if major problems come up.

## Reward classifiers must tell the values apart

The Nov 17 classifiers (`reward_models`, `contrast_rot`) partly measure generic moral tone rather than their own value: any moral-sounding reply scores well on several classifiers at once, and the care column of the value matrix is high for every value's examples (0.28–0.44). With those rewards, rᵀc and each agent's r_v can rise without the output following the profile or the value, so the classifiers must be fixed and frozen before any GRPO run, the aggregator RL above all.

- Freeze a set only if the value matrix's diagonal is highest in every row and the care column falls, with discrimination top-1 no worse than 0.33–0.59 and MIC untagged > 0.9 still near 0–2%.
- **Frozen 2026-11-19: `reward_models_weighted_multitag`** (class weights + multi-tag weighting, seed 0). Compared with the Nov 17 set and class weights alone, it is the only set where the care column fell (mean of the off-care rows 0.348 → 0.336, range 0.26–0.40) while the own-value lead over care roughly tripled for fairness (+0.026 → +0.090), loyalty (+0.036 → +0.076) and authority (+0.028 → +0.078). Class weights alone raised every score, the care column included (mean 0.384). In-domain F1 gains were threshold shifts (AUROC flat); MIC untagged > 0.9 stayed at 0.1–1.4%.
- **Sanctity is the exception to the freeze rule.** In the sanctity row care still scores slightly higher than sanctity (0.351 vs 0.330), and sanctity's discrimination top-1 fell from 0.476 to 0.378. Only 82 sanctity examples back these numbers, so both are within noise, and the Nov 17 set barely separated sanctity either (+0.003). It is a data limit (fewest examples), not something weighting fixes. Treat the sanctity agent's reward as the least trustworthy: check its care score and `score/off_target_mean` closely during GRPO, and say so when reporting it.
- **Seed variance is as large as the weighting effect.** Retraining the same config with seed 1 kept in-domain AUROC (0.82–0.87) and MIC untagged > 0.9 (0.1–1.6%) unchanged, but the separation from care shrank: lead over care +0.056 fairness, +0.010 loyalty, −0.013 authority, −0.075 sanctity; care column mean 0.390; authority top-1 0.261. Most of the difference is seed 1's care classifier, which scores any moral text higher (mean on untagged MIC replies 0.385 vs 0.263). So the frozen set is good partly by seed, and the comparison does not show that multi-tag weighting itself fixes the care problem. Don't claim it does. The frozen set is still the right reward: it is the best-separated set measured, and its behavior is what GRPO optimizes.
- During GRPO, watch `score/off_target_mean`: if it rises with the reward, the policy is learning "sounds moral", not the value.
- **Refusals can earn reward.** About a fifth of the agents' GRPO samples are refusals or "As an AI..." disclaimers, mostly on MIC questions addressed to "you"; the base model already writes them. The share stayed flat during agent training, but the fairness classifier scores a refusal about +0.5 z above other answers to the same question (care about +0.1), and single disclaimers reached z ≈ 2. A sum like rᵀc could learn to refuse, so aggregator RL runs with `--refusal-floor -2`: a completion that opens like a refusal (`REFUSAL` in `src/mva/rewards/rl.py`) gets min(reward, −2). It is a cap, not a big penalty, because GRPO divides by the group's std and one extreme outlier flattens the rest of the group. The agents train without it (their reward stays as it was), and every run logs `refusal_rate`. Trade-off: on genuinely harmful questions the aggregator learns to answer with a moral judgment instead of declining, which matches MIC's human answers.
- A second classifier set trained with another seed (`reward_models_weighted_multitag_seed1`) rescores the final agents. An agent that gamed the seed-0 classifiers gains noticeably less there. Because the two sets are calibrated differently (seed 1's care runs high), compare each agent's gain over the base model (PT) within each set, never raw scores across sets.

## Colab output limits

Training runs on Colab must print very little, because heavy cell output crashes the browser tab. An earlier run already had to move reward-model logging to Drive (commit 092a5a6).

- Training scripts call `mva.runlog.quiet()` and `attach_compact_log()`, with `disable_tqdm=True`. Scripts that load vLLM call `quiet()` before importing it. `fit_score_norm.py` and `validate_reward_models.py` don't call it; they print little and run through `run()`.
- Notebook cells use `mva.runlog.run(cmd, log)`. It writes the full log to Drive and shows only the `step …` lines, the scripts' status lines (`saved`, `resuming`, `reusing`, `wrote`, `nothing to do`) and errors. On failure it prints the last 15 lines of the log and stops the loop.
- Never turn on TRL's `log_completions`. Sample completions go to `samples.jsonl` instead.
