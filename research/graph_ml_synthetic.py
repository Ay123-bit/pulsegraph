"""Tiny point-in-time GraphSAGE-style classifier on PulseGraph synthetic events.

The ULB public transaction table has no account, card, device, or IP IDs, so it
cannot validate entity-graph learning. This experiment uses only generated
events and keeps each node's edges pointed to earlier events.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulsegraph import generate_synthetic_cases


def build_graph(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    rows = sorted(rows, key=lambda r: (r["minute"], r["transaction_id"]))
    n = len(rows)
    x = np.zeros((n, 7), dtype=np.float32)
    adjacency = np.eye(n, dtype=np.float32)
    prior_by_device: dict[str, list[int]] = {}
    prior_by_ip: dict[str, list[int]] = {}
    prior_by_account: dict[str, list[int]] = {}
    prior_out: dict[str, list[tuple[int, int]]] = {}
    for i, row in enumerate(rows):
        related = set(prior_by_device.get(row["device"], [])) | set(prior_by_ip.get(row["ip"], []))
        for account in (row["sender"], row["receiver"]):
            related.update(prior_by_account.get(account, []))
        for j in related:
            adjacency[i, j] = 1.0
        recent_out = sum(1 for minute, _ in prior_out.get(row["sender"], []) if row["minute"] - minute <= 60)
        x[i] = [row["amount"] / 100.0, row["minute"] / 1800.0,
                min(recent_out, 10) / 10.0, min(len(prior_by_device.get(row["device"], [])), 10) / 10.0,
                min(len(prior_by_ip.get(row["ip"], [])), 10) / 10.0,
                min(len(related), 20) / 20.0, float(row["sender"] == row["receiver"])]
        prior_by_device.setdefault(row["device"], []).append(i)
        prior_by_ip.setdefault(row["ip"], []).append(i)
        for account in (row["sender"], row["receiver"]):
            prior_by_account.setdefault(account, []).append(i)
        prior_out.setdefault(row["sender"], []).append((row["minute"], i))
    # Every node receives only its own features and features from past neighbors.
    adjacency /= np.maximum(adjacency.sum(axis=1, keepdims=True), 1.0)
    return x, adjacency


class GraphSAGE(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.self1 = nn.Linear(features, 16)
        self.neighbor1 = nn.Linear(features, 16, bias=False)
        self.self2 = nn.Linear(16, 1)
        self.neighbor2 = nn.Linear(16, 1, bias=False)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.self1(x) + self.neighbor1(a @ x))
        return self.self2(h).squeeze(-1) + self.neighbor2(a @ h).squeeze(-1)


def main() -> None:
    rows = sorted(generate_synthetic_cases(), key=lambda r: (r["minute"], r["transaction_id"]))
    x, a = build_graph(rows)
    y = np.asarray([r["label"] for r in rows], dtype=np.float32)
    n = len(rows); train_end = int(n * .70); val_end = int(n * .85)
    train = torch.arange(train_end); val = torch.arange(train_end, val_end); test = torch.arange(val_end, n)
    torch.manual_seed(19)
    xt = torch.tensor(x); at = torch.tensor(a); yt = torch.tensor(y)
    model = GraphSAGE(x.shape[1])
    pos_weight = torch.tensor([(y[:train_end] == 0).sum() / max(1, (y[:train_end] == 1).sum())])
    loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-3)
    started = time.perf_counter()
    for _ in range(150):
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits = model(xt, at); batch_loss = loss(logits[train], yt[train]); batch_loss.backward(); optimizer.step()
    fit_ms = (time.perf_counter() - started) * 1000
    model.eval()
    with torch.no_grad(): probabilities = torch.sigmoid(model(xt, at)).numpy()
    candidates = np.linspace(.05, .95, 91)
    threshold = float(max(candidates, key=lambda t: f1_score(y[val], probabilities[val] >= t, zero_division=0)))
    pred = probabilities[test] >= threshold
    result = {"dataset": "PulseGraph deterministic synthetic scenarios", "nodes": n,
              "positive_nodes": int(y.sum()), "split": {"train": int(train_end), "validation": int(val_end-train_end),
              "test": int(n-val_end), "policy": "chronological 70/15/15"},
              "graph": "directed point-in-time transaction graph; edges join earlier nodes by shared account/device/IP",
              "model": "two-layer GraphSAGE-style mean-neighbor aggregation", "threshold_selected_on_validation": threshold,
              "test_metrics": {"precision": float(precision_score(y[test], pred, zero_division=0)),
                               "recall": float(recall_score(y[test], pred, zero_division=0)),
                               "f1": float(f1_score(y[test], pred, zero_division=0)),
                               "pr_auc": float(average_precision_score(y[test], probabilities[test])),
                               "roc_auc": float(roc_auc_score(y[test], probabilities[test]))},
              "training_ms": round(fit_ms, 2),
              "caveat": "Small synthetic scenario demonstration only; not graph ML evidence on real or PayPal entity relationships."}
    output = Path("research/graph_ml_results.json"); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
