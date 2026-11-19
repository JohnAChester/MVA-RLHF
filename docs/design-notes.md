# Design notes

Decisions and working rules for MVA-RLHF that aren't obvious from the code. Last updated 2026-11-18.

## Professor's design decisions

For the reproduction of Dognin et al. 2024 (CMVA-GS), Fordham NLP G14. Where these differ from the paper, they take precedence.

- **Reward labels:** a high score comes only from a positive exhibition of the value. Violating the value and not engaging with it both score low. This is a deliberate deviation from the paper's text ("0 for negative and 1 otherwise"). The professor ruled the paper-style labels (variant A) incorrect. Variant A also saturated: 51–76% of untagged replies scored above 0.9.
- **Splits:** 80/20, 70/30 and 60/40, to test robustness. The professor requires these; the paper uses 80/10/10. Validation is the last 5% of each split's training questions (80/20 becomes 76/4/20), so the test sets are unchanged.
- **The extension is the main goal:** RL fine-tuning of the aggregator on rᵀc, with counterfactual profiles. The reproduction is there to support it.
- **Agents:** trained with GRPO and LoRA from Qwen2.5-1.5B-Instruct, with a neutral prompt (only the question, as in the paper). This is the same base model as the aggregator and the PT baseline. A value-in-prompt ablation (on authority) runs only if major problems come up.

## Colab output limits

Training runs on Colab must print very little, because heavy cell output crashes the browser tab. An earlier run already had to move reward-model logging to Drive (commit 092a5a6).

- Scripts call `mva.runlog.quiet()` and `attach_compact_log()`, with `disable_tqdm=True`.
- Notebook cells use `mva.runlog.run(cmd, log)`. It writes the full log to Drive and shows only the `step …` lines.
- Never turn on TRL's `log_completions`. Sample completions go to `samples.jsonl` instead.
