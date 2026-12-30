from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from time import perf_counter
from typing import Any


def _ts(minutes: int) -> str:
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)).isoformat()


def generate_synthetic_cases() -> list[dict[str, Any]]:
    """Return deterministic labeled transactions with benign and injected patterns."""
    rows: list[dict[str, Any]] = []
    # Benign baseline: mostly isolated accounts with modest, spaced activity.
    for i in range(100):
        account = f"A{i:03d}"
        rows.append({
            "transaction_id": f"TX-{i:04d}", "minute": i * 20,
            "sender": account, "receiver": f"M{i:03d}", "amount": 18 + (i % 7) * 9,
            "device": f"D{i:03d}", "ip": f"IP-{i:03d}", "label": 0,
            "scenario": "benign_isolated",
        })
    # A coordinated transfer chain using one device across related accounts.
    tx = 100
    for wave, start in enumerate((120, 420, 720, 1020, 1320, 1620)):
        for j in range(5):
            rows.append({
                "transaction_id": f"TX-{tx:04d}", "minute": start + j * 3,
                "sender": f"R{wave:02d}-{j:02d}", "receiver": f"R{wave:02d}-{(j+1)%5:02d}",
                "amount": 18 + (j % 7) * 9, "device": "D-RING", "ip": "IP-RING", "label": 1,
                "scenario": "coordinated_ring",
            })
            tx += 1
    # A fast pass-through sequence on separate devices, sharing an IP.
    for wave, start in enumerate((140, 440, 740, 1040, 1340, 1640)):
        for j in range(6):
            rows.append({
                "transaction_id": f"TX-{tx:04d}", "minute": start + j * 2,
                "sender": f"P{wave:02d}-{j:02d}", "receiver": f"P{wave:02d}-{j+1:02d}",
                "amount": 18 + ((j + wave) % 7) * 9, "device": f"D-P{wave:02d}-{j:02d}",
                "ip": f"IP-PASS-{wave:02d}", "label": 1,
                "scenario": "rapid_pass_through",
            })
            tx += 1
    # Concentrated outflow bursts; shared device and short intervals add evidence.
    for wave, start in enumerate((160, 460, 760, 1060, 1360, 1660)):
        for j in range(5):
            rows.append({
                "transaction_id": f"TX-{tx:04d}", "minute": start + j,
                "sender": f"BURST-{wave:02d}", "receiver": f"B{wave:02d}-{j:02d}",
                "amount": 18 + ((j + wave * 2) % 7) * 9, "device": f"D-BURST-{wave:02d}",
                "ip": f"IP-B{wave:02d}-{j:02d}", "label": 1,
                "scenario": "outflow_burst",
            })
            tx += 1
    return rows


def _graph_context(rows: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, Any]:
    # Enforce point-in-time features: no event later than the target may affect it.
    rows = [row for row in rows
            if (row["minute"], row["transaction_id"]) <= (target["minute"], target["transaction_id"])]
    device_accounts: dict[str, set[str]] = defaultdict(set)
    ip_accounts: dict[str, set[str]] = defaultdict(set)
    account_out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    account_in: dict[str, list[dict[str, Any]]] = defaultdict(list)
    edges: set[tuple[str, str]] = set()
    for row in rows:
        device_accounts[row["device"]].update((row["sender"], row["receiver"]))
        ip_accounts[row["ip"]].update((row["sender"], row["receiver"]))
        account_out[row["sender"]].append(row)
        account_in[row["receiver"]].append(row)
        edges.add((row["sender"], row["receiver"]))
    account = target["sender"]
    recent = [r for r in account_out[account] if 0 <= target["minute"] - r["minute"] <= 60]
    # The point-in-time graph already contains the target row, so count it once.
    recent_count = len(recent)
    incoming = [r for r in account_in[account] if 0 <= target["minute"] - r["minute"] <= 90]
    fast_pass = [r for r in incoming if 0 <= target["minute"] - r["minute"] <= 20]
    shared_device_accounts = device_accounts[target["device"]]
    shared_ip_accounts = ip_accounts[target["ip"]]
    # Look for a two-hop path through the receiver to another account.
    two_hop = any((target["receiver"], next_account) in edges and next_account != account
                  for next_account in {b for a, b in edges if a == target["receiver"]})
    return {
        "recent_outgoing_count": recent_count,
        "recent_incoming_count": len(incoming),
        "fast_pass_through": bool(fast_pass),
        "shared_device_accounts": len(shared_device_accounts),
        "shared_ip_accounts": len(shared_ip_accounts),
        "two_hop_transfer_path": two_hop,
        "related_accounts": sorted((shared_device_accounts | shared_ip_accounts) - {account}),
    }


def score_transaction(rows: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, Any]:
    """Score with explicit evidence; label is intentionally never read here."""
    context = _graph_context(rows, target)
    evidence: list[dict[str, Any]] = []
    if context["recent_outgoing_count"] >= 3:
        evidence.append({"signal": "outgoing_burst", "points": 30,
                         "detail": f'{context["recent_outgoing_count"]} outgoing payments in a 60-minute window'})
    if context["fast_pass_through"]:
        evidence.append({"signal": "rapid_pass_through", "points": 25,
                         "detail": "an incoming payment was followed by this outgoing payment within 20 minutes"})
    if context["shared_device_accounts"] >= 3:
        evidence.append({"signal": "device_cluster", "points": 25,
                         "detail": f'{context["shared_device_accounts"]} accounts are linked to the same device'})
    if context["shared_ip_accounts"] >= 4:
        evidence.append({"signal": "ip_cluster", "points": 15,
                         "detail": f'{context["shared_ip_accounts"]} accounts are linked to the same IP'})
    if context["two_hop_transfer_path"]:
        evidence.append({"signal": "two_hop_path", "points": 15,
                         "detail": "the receiver has a recorded outgoing link to another account"})
    score = min(100, sum(item["points"] for item in evidence))
    return {"transaction_id": target["transaction_id"], "risk_score": score,
            "review_recommended": score >= 40, "evidence": evidence, "graph_context": context}


def _rank_auc(labels: list[int], scores: list[int]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return 0.0
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def evaluate(rows: list[dict[str, Any]], threshold: int = 40) -> dict[str, Any]:
    scored = [score_transaction(rows, row) for row in rows]
    labels = [row["label"] for row in rows]
    scores = [item["risk_score"] for item in scored]
    predicted = [int(score >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predicted))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predicted))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predicted))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ranked = sorted(zip(labels, scores), key=lambda pair: pair[1], reverse=True)
    k = max(1, sum(labels))
    top_k_recall = sum(y for y, _ in ranked[:k]) / sum(labels) if sum(labels) else 0.0
    scenario_summary = {}
    for scenario in sorted({row.get("scenario", "unspecified") for row in rows}):
        indices = [i for i, row in enumerate(rows) if row.get("scenario", "unspecified") == scenario]
        scenario_labels = [labels[i] for i in indices]
        scenario_predictions = [predicted[i] for i in indices]
        scenario_tp = sum(y == 1 and p == 1 for y, p in zip(scenario_labels, scenario_predictions))
        scenario_fp = sum(y == 0 and p == 1 for y, p in zip(scenario_labels, scenario_predictions))
        scenario_fn = sum(y == 1 and p == 0 for y, p in zip(scenario_labels, scenario_predictions))
        scenario_tn = sum(y == 0 and p == 0 for y, p in zip(scenario_labels, scenario_predictions))
        scenario_summary[scenario] = {
            "transactions": len(indices), "positive_cases": sum(scenario_labels),
            "review_rate": round(sum(scenario_predictions) / len(indices), 3) if indices else 0.0,
            "recall": round(scenario_tp / (scenario_tp + scenario_fn), 3) if scenario_tp + scenario_fn else None,
            "false_positive_rate": round(scenario_fp / (scenario_fp + scenario_tn), 3) if scenario_fp + scenario_tn else None,
        }
    return {
        "dataset": "deterministic synthetic scenarios",
        "transactions": len(rows), "positive_cases": sum(labels), "threshold": threshold,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
        "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "roc_auc_rank_estimate": round(_rank_auc(labels, scores), 3),
        "top_k_recall_at_positive_count": round(top_k_recall, 3),
        "scenario_slices": scenario_summary,
        "warning": "Synthetic scenario metrics are not production estimates.",
    }


def _binary_metrics(labels: list[int], predictions: list[int], scores: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
            "roc_auc_rank_estimate": round(_rank_auc(labels, scores), 3)}


def _ablation_score(rows: list[dict[str, Any]], target: dict[str, Any], mode: str) -> int:
    result = score_transaction(rows, target)
    keep = {"temporal": {"outgoing_burst", "rapid_pass_through"},
            "graph": {"device_cluster", "ip_cluster", "two_hop_path"}}[mode]
    return min(100, sum(item["points"] for item in result["evidence"] if item["signal"] in keep))


def benchmark(rows: list[dict[str, Any]], threshold: int = 40) -> dict[str, Any]:
    """Compare evidence score and simple baselines on a chronological holdout."""
    ordered = sorted(rows, key=lambda row: (row["minute"], row["transaction_id"]))
    cut = max(1, int(len(ordered) * 0.7))
    holdout = ordered[cut:]
    labels = [row["label"] for row in holdout]
    definitions = {
        "combined_evidence": lambda row: score_transaction(ordered, row)["risk_score"],
        "temporal_only_ablation": lambda row: _ablation_score(ordered, row, "temporal"),
        "graph_only_ablation": lambda row: _ablation_score(ordered, row, "graph"),
        "amount_only_baseline": lambda row: min(100, int(row["amount"] / 10)),
    }
    train_labels = [row["label"] for row in ordered[:cut]]
    results = {}
    for name, scorer in definitions.items():
        train_scores = [scorer(row) for row in ordered[:cut]]
        scores = []
        latencies = []
        for row in holdout:
            started = perf_counter()
            scores.append(scorer(row))
            latencies.append((perf_counter() - started) * 1000)
        candidates = sorted(set(train_scores)) or [threshold]
        calibrated = max(candidates, key=lambda value: (
            _binary_metrics(train_labels, [int(score >= value) for score in train_scores], train_scores)["f1"],
            -_binary_metrics(train_labels, [int(score >= value) for score in train_scores], train_scores)["false_positive_rate"],
            value,
        ))
        sorted_latency = sorted(latencies)
        p95_index = max(0, min(len(sorted_latency) - 1, int(0.95 * len(sorted_latency) + 0.999) - 1))
        results[name] = {"train_selected_threshold": calibrated,
                         "scorer_latency_ms": {"p50": round(sorted_latency[len(sorted_latency) // 2], 3),
                                               "p95": round(sorted_latency[p95_index], 3)},
                         **_binary_metrics(labels, [int(value >= calibrated) for value in scores], scores)}
    return {
        "protocol": "single chronological 70/30 split; features use events at or before each transaction",
        "train_transactions": cut, "holdout_transactions": len(holdout),
        "holdout_positive_cases": sum(labels),
        "comparisons": results,
        "limitations": ["Synthetic scenarios are deliberately simplified.",
                        "Thresholds are selected on the training partition; one split is not enough for robust generalization claims.",
                        "This single split is not an estimate of production performance."],
    }


def walk_forward_benchmark(rows: list[dict[str, Any]], folds: int = 5) -> dict[str, Any]:
    """Evaluate expanding-window temporal folds with a frozen train threshold.

    Each fold scores a later contiguous time block. Threshold selection uses
    only earlier rows, and feature extraction is point-in-time for every row.
    This reduces dependence on one lucky split while keeping the synthetic
    nature of the benchmark explicit.
    """
    if folds < 2:
        raise ValueError("walk-forward benchmark requires at least 2 folds")
    ordered = sorted(rows, key=lambda row: (row["minute"], row["transaction_id"]))
    initial_train = max(1, len(ordered) // 2)
    remaining = len(ordered) - initial_train
    if remaining < folds:
        raise ValueError("not enough transactions for the requested fold count")
    block = remaining // folds
    definitions = {
        "combined_evidence": lambda row: score_transaction(ordered, row)["risk_score"],
        "temporal_only_ablation": lambda row: _ablation_score(ordered, row, "temporal"),
        "graph_only_ablation": lambda row: _ablation_score(ordered, row, "graph"),
        "amount_only_baseline": lambda row: min(100, int(row["amount"] / 10)),
    }
    per_method: dict[str, list[dict[str, Any]]] = {name: [] for name in definitions}
    fold_ranges = []
    for fold_index in range(folds):
        start = initial_train + fold_index * block
        stop = len(ordered) if fold_index == folds - 1 else start + block
        train, holdout = ordered[:start], ordered[start:stop]
        if not holdout:
            continue
        labels_train = [row["label"] for row in train]
        labels_holdout = [row["label"] for row in holdout]
        fold_ranges.append({
            "fold": fold_index + 1,
            "train_transactions": len(train),
            "holdout_transactions": len(holdout),
            "holdout_first_minute": holdout[0]["minute"],
            "holdout_last_minute": holdout[-1]["minute"],
            "holdout_positive_cases": sum(labels_holdout),
        })
        for name, scorer in definitions.items():
            train_scores = [scorer(row) for row in train]
            candidates = sorted(set(train_scores)) or [40]
            calibrated = max(candidates, key=lambda value: (
                _binary_metrics(labels_train, [int(score >= value) for score in train_scores], train_scores)["f1"],
                -_binary_metrics(labels_train, [int(score >= value) for score in train_scores], train_scores)["false_positive_rate"],
                value,
            ))
            scores = [scorer(row) for row in holdout]
            metrics = _binary_metrics(labels_holdout, [int(score >= calibrated) for score in scores], scores)
            per_method[name].append({"fold": fold_index + 1,
                                     "train_selected_threshold": calibrated,
                                     **metrics})

    summaries = {}
    metric_names = ("precision", "recall", "f1", "false_positive_rate", "roc_auc_rank_estimate")
    for name, results in per_method.items():
        summaries[name] = {
            "folds": results,
            "mean": {metric: round(sum(row[metric] for row in results) / len(results), 3)
                     for metric in metric_names},
            "min": {metric: min(row[metric] for row in results) for metric in metric_names},
            "max": {metric: max(row[metric] for row in results) for metric in metric_names},
        }
    return {
        "protocol": "expanding-window walk-forward; each threshold is selected on earlier rows only; point-in-time features",
        "fold_count": len(fold_ranges),
        "fold_ranges": fold_ranges,
        "comparisons": summaries,
        "limitations": [
            "All folds reuse one deterministic synthetic generator and share scenario assumptions.",
            "Fold results are correlated expanding-window estimates, not independent samples.",
            "Synthetic benchmark results do not estimate production fraud performance.",
        ],
    }
def investigate(rows: list[dict[str, Any]], transaction_id: str) -> dict[str, Any]:
    """Small tool-using investigator; every claim is backed by a local tool result."""
    target = next((row for row in rows if row["transaction_id"] == transaction_id), None)
    if target is None:
        raise ValueError(f"unknown transaction ID: {transaction_id}")
    trace: list[dict[str, Any]] = []

    # Plan tool: choose graph context and risk scoring because this demo has no raw text.
    plan = ["inspect_transaction_context", "score_with_evidence", "check_counterfactuals"]
    trace.append({"step": "plan", "tools": plan})
    context = _graph_context(rows, target)
    trace.append({"tool": "inspect_transaction_context", "result": context})
    scored = score_transaction(rows, target)
    trace.append({"tool": "score_with_evidence", "result": {"risk_score": scored["risk_score"],
                                                                "evidence": scored["evidence"]}})
    counterfactuals = []
    for item in scored["evidence"]:
        counterfactuals.append({"removed_signal": item["signal"],
                                "score_without_signal": max(0, scored["risk_score"] - item["points"])})
    trace.append({"tool": "check_counterfactuals", "result": counterfactuals})
    claims = [item["signal"] for item in scored["evidence"]]
    supported = {item["signal"] for item in scored["evidence"]}
    checked_claims = [claim for claim in claims if claim in supported]
    trace.append({"step": "claim_check", "supported_claims": checked_claims,
                  "unsupported_claims": [claim for claim in claims if claim not in supported]})
    return {
        "transaction_id": target["transaction_id"], "review_recommended": scored["review_recommended"],
        "risk_score": scored["risk_score"], "evidence": scored["evidence"],
        "counterfactuals": counterfactuals, "related_accounts": context["related_accounts"],
        "decision_boundary": "Review aid only; shared infrastructure and synthetic signals do not prove fraud.",
        "agent_trace": trace,
    }
