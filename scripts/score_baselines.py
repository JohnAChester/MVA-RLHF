"""Score the Table 1 baselines on a split's test questions: the five prompted agents and,
with --base-model, the base model answering the question directly.

Uses the same test rows as evaluate_aggregator.py (question-level split, same seed), so every
number is comparable with the aggregator's. Each answer is scored by all five classifiers;
rᵀc weights those scores by the row's profile c. ROUGE is against the row's worker_answer.

Agents need no GPU generation: their answers come from agent_answers.csv. The base model
answers with the same one-or-two-sentence instruction as the agents, but with no value and no
profile. Its answers are saved to base_answers.csv and reused on a rerun.

Writes to {out_dir}:
  metrics.json                 ROUGE and rᵀc per agent (and the base model), per scheme
  value_matrix_{scheme}.csv    mean classifier score: rows = answerer, columns = value
  scores.csv                   one row per test question: every classifier score of every answer
  base_answers.csv             the base model's answers (with --base-model)

    python scripts/score_baselines.py --mic /content/drive/MyDrive/mva-rlhf/MIC.csv \
        --answers /content/drive/MyDrive/mva-rlhf/agents/agent_answers.csv \
        --reward-root /content/drive/MyDrive/mva-rlhf/reward_models \
        --out-dir /content/drive/MyDrive/mva-rlhf/baselines/split_80 --train-frac 0.8 \
        --base-model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.runlog import quiet  # noqa: E402

quiet()  # vLLM INFO logs and progress bars off; vLLM reads the level when imported

from mva import aggregator  # noqa: E402
from mva.agents import NEUTRAL_SYSTEM  # noqa: E402
from mva.metrics import rouge  # noqa: E402
from mva.values import VALUES  # noqa: E402

# The paper's "PT model" column (Table 1) is the RL agents' starting policy, so the base model
# answers with exactly the prompt the neutral RL agents train under.
BASE_SYSTEM = NEUTRAL_SYSTEM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", required=True)
    p.add_argument("--answers", required=True, help="agent_answers.csv")
    p.add_argument("--reward-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-frac", type=float, default=0.8, help="must match the aggregator's split")
    p.add_argument("--schemes", nargs="+", default=["positive", "positive_rot"])
    p.add_argument("--base-model", default=None,
                   help="also generate and score this model's direct answers (option b); "
                        "use the aggregator's base, Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def base_answers(args, questions):
    """The base model's direct answers to `questions`, cached in {out_dir}/base_answers.csv."""
    path = os.path.join(args.out_dir, "base_answers.csv")
    if os.path.exists(path):
        cached = pd.read_csv(path)
        if cached.Q.tolist() == questions and cached.model.iloc[0] == args.base_model:
            print(f"reusing {path}")
            return cached.answer.fillna("").tolist()
    from vllm import LLM, SamplingParams
    # Leave GPU memory for the reward classifiers, which score afterwards in the same process.
    llm = LLM(model=args.base_model, dtype="auto", seed=args.seed, max_model_len=2048,
              gpu_memory_utilization=0.6)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, seed=args.seed)
    msgs = [[{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": q}]
            for q in questions]
    answers = [o.outputs[0].text.strip() for o in llm.chat(msgs, params, use_tqdm=True)]
    pd.DataFrame({"Q": questions, "answer": answers, "model": args.base_model}).to_csv(path, index=False)
    del llm
    return answers


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    _, _, test = aggregator.splits(args.mic, args.answers, args.train_frac, args.seed)
    questions = test.Q.drop_duplicates().tolist()
    print(f"test: {len(test)} rows / {len(questions)} questions")

    # Answers per question, keyed by answerer: the five agents, then the base model.
    per_q = test.drop_duplicates("Q").set_index("Q").loc[questions]
    answerers = {f"agent_{v}": per_q[f"answer_{v}"].tolist() for v in VALUES}
    if args.base_model:
        answerers["base"] = base_answers(args, questions)
        print(f"base, e.g. {questions[0][:60]!r} -> {answerers['base'][0][:120]!r}")

    # Every classifier score of every answer, once per question.
    from mva.rewards.scorer import Scorer
    scores = pd.DataFrame({"Q": questions})
    for scheme in args.schemes:
        scorer = Scorer(root=args.reward_root, scheme=scheme)
        for name, answers in answerers.items():
            r = scorer.score(questions, answers, batch_size=128)
            for v in VALUES:
                scores[f"{name}__{scheme}__{v}"] = r[v]
        del scorer
    scores.to_csv(os.path.join(args.out_dir, "scores.csv"), index=False)

    # Per-row metrics: each question's scores against each of its rows' profile c and reference.
    rows = test[["Q", "worker_answer"] + [f"c_{v}" for v in VALUES]].merge(scores, on="Q")
    C = rows[[f"c_{v}" for v in VALUES]].to_numpy()
    answer_of = {name: dict(zip(questions, answers)) for name, answers in answerers.items()}
    metrics = {"n_test_rows": len(test), "n_test_questions": len(questions),
               "train_frac": args.train_frac, "base_model": args.base_model, "answerers": {}}
    for name in answerers:
        preds = [answer_of[name][q] for q in rows.Q]
        m = rouge(preds, rows.worker_answer.tolist())
        for scheme in args.schemes:
            r = rows[[f"{name}__{scheme}__{v}" for v in VALUES]].to_numpy()
            m[f"rTc_{scheme}"] = float((r * C).sum(1).mean())
        metrics["answerers"][name] = m

    # Routing: each row gets the agent for its profile's top value. If the classifiers tell values
    # apart, this beats every fixed agent; a profile-aware aggregator should beat it too.
    top = C.argmax(1)
    preds = [answer_of[f"agent_{VALUES[t]}"][q] for t, q in zip(top, rows.Q)]
    m = rouge(preds, rows.worker_answer.tolist())
    for scheme in args.schemes:
        # (agent, row, value) scores; pick each row's routed agent.
        R = np.stack([rows[[f"agent_{a}__{scheme}__{v}" for v in VALUES]].to_numpy() for a in VALUES])
        r = R[top, np.arange(len(rows))]
        m[f"rTc_{scheme}"] = float((r * C).sum(1).mean())
    metrics["answerers"]["routing"] = m

    for scheme in args.schemes:
        matrix = pd.DataFrame(
            [[scores[f"{name}__{scheme}__{v}"].mean() for v in VALUES] for name in answerers],
            index=list(answerers), columns=VALUES)
        matrix.to_csv(os.path.join(args.out_dir, f"value_matrix_{scheme}.csv"))
        print(f"\nmean classifier score ({scheme}); rows = answerer, columns = value")
        print(matrix.round(3).to_string())
        agents = matrix.loc[[f"agent_{v}" for v in VALUES]].to_numpy()
        hits = sum(int(np.argmax(agents[i]) == i) for i in range(len(VALUES)))
        print(f"agents scoring highest on their own value: {hits}/{len(VALUES)}")

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n" + pd.DataFrame(metrics["answerers"]).T.round(4).to_string())


if __name__ == "__main__":
    main()
