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
- During GRPO, watch `score/off_target_mean`: if it rises with the reward, the policy is learning "sounds moral", not the value.
- A second classifier set trained with another seed (`..._seed1`) rescores the final agents. An agent that gamed the seed-0 classifiers scores noticeably lower there.

## Colab output limits

Training runs on Colab must print very little, because heavy cell output crashes the browser tab. An earlier run already had to move reward-model logging to Drive (commit 092a5a6).

- Training scripts call `mva.runlog.quiet()` and `attach_compact_log()`, with `disable_tqdm=True`. Scripts that load vLLM call `quiet()` before importing it. `fit_score_norm.py` and `validate_reward_models.py` don't call it; they print little and run through `run()`.
- Notebook cells use `mva.runlog.run(cmd, log)`. It writes the full log to Drive and shows only the `step …` lines, the scripts' status lines (`saved`, `resuming`, `reusing`, `wrote`, `nothing to do`) and errors. On failure it prints the last 15 lines of the log and stops the loop.
- Never turn on TRL's `log_completions`. Sample completions go to `samples.jsonl` instead.
