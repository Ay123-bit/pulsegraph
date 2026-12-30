"""Educational epsilon-greedy contextual bandit for a synthetic review queue.

The action is review/hold, context is a bucketed evidence score, and reward
trades off detecting synthetic positives against consuming analyst capacity.
This is not a production fraud policy or a claim about real investigators.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulsegraph import generate_synthetic_cases, score_transaction


def reward(label: int, review: int) -> float:
    if review:
        return 1.0 if label else -0.25
    return -1.0 if label else 0.05


def report(labels: np.ndarray, actions: np.ndarray) -> dict:
    positives = labels == 1
    reviewed = actions == 1
    tp = int(np.sum(positives & reviewed)); fp = int(np.sum(~positives & reviewed))
    fn = int(np.sum(positives & ~reviewed)); tn = int(np.sum(~positives & ~reviewed))
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return {"review_rate": float(reviewed.mean()), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "reward_total": float(sum(reward(int(y), int(a)) for y, a in zip(labels, actions))),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def main() -> None:
    rows = sorted(generate_synthetic_cases(), key=lambda r: (r["minute"], r["transaction_id"]))
    scores = np.asarray([score_transaction(rows, row)["risk_score"] for row in rows])
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    states = np.minimum(scores // 20, 5).astype(int)
    cut = int(.70 * len(rows)); q = np.zeros((6, 2), dtype=np.float64)
    rng = random.Random(23); alpha = .2; epsilon = .15
    for _ in range(40):
        for i in range(cut):
            state = int(states[i])
            action = rng.randrange(2) if rng.random() < epsilon else int(np.argmax(q[state]))
            q[state, action] += alpha * (reward(int(labels[i]), action) - q[state, action])
    learned = np.asarray([int(np.argmax(q[int(state)])) for state in states[cut:]])
    baseline = (scores[cut:] >= 40).astype(int)
    result = {"dataset": "deterministic synthetic transaction events", "method": "epsilon-greedy contextual bandit",
              "state": "bucketed existing evidence risk score", "actions": {"0": "hold", "1": "send for human review"},
              "reward": {"review_synthetic_positive": 1.0, "review_synthetic_negative": -0.25,
                         "hold_synthetic_positive": -1.0, "hold_synthetic_negative": .05},
              "split": {"train": cut, "test": len(rows)-cut, "policy": "chronological 70/30"},
              "learned_policy_test": report(labels[cut:], learned),
              "fixed_threshold_baseline_test": report(labels[cut:], baseline),
              "learned_q_values": q.round(4).tolist(),
              "caveat": "Synthetic contextual-bandit teaching exercise only. Rewards are invented and do not encode real analyst preferences, costs, or PayPal outcomes."}
    output = Path("research/rl_review_queue_results.json"); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
