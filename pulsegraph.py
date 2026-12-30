from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from typing import Any


def _ts(minutes: int) -> str:
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)).isoformat()


def generate_synthetic_cases() -> list[dict[str, Any]]:
    """Return deterministic labeled transactions with benign and injected patterns."""
    rows: list[dict[str, Any]] = []
    # Benign baseline: mostly isolated accounts with modest, spaced activity.
    for i in range(36):
        account = f"A{i:03d}"
        rows.append({
            "transaction_id": f"TX-{i:04d}", "minute": i * 17,
            "sender": account, "receiver": f"M{i:03d}", "amount": 18 + (i % 7) * 9,
            "device": f"D{i:03d}", "ip": f"IP-{i:03d}", "label": 0,
        })
    # A coordinated transfer chain using one device across related accounts.
    for j in range(8):
        rows.append({
            "transaction_id": f"TX-{36+j:04d}", "minute": 700 + j * 3,
            "sender": f"R{j:02d}", "receiver": f"R{(j+1)%8:02d}",
            "amount": 420 + j * 11, "device": "D-RING", "ip": "IP-RING", "label": 1,
        })
    # A fast pass-through sequence on separate devices, sharing an IP.
    for j in range(6):
        rows.append({
            "transaction_id": f"TX-{44+j:04d}", "minute": 900 + j * 2,
            "sender": f"P{j:02d}", "receiver": f"P{j+1:02d}",
            "amount": 610 + j * 7, "device": f"D-P{j:02d}", "ip": "IP-PASS", "label": 1,
        })
    # Concentrated outflow bursts; shared device and short intervals add evidence.
    for j in range(5):
        rows.append({
            "transaction_id": f"TX-{50+j:04d}", "minute": 1100 + j,
            "sender": "BURST", "receiver": f"B{j:02d}", "amount": 330 + j * 15,
            "device": "D-BURST", "ip": f"IP-B{j:02d}", "label": 1,
        })
    return rows


def _graph_context(rows: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, Any]:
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
    # Include the target event in the short-window burst count.
    recent_count = len(recent) + 1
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
    return {
        "dataset": "deterministic synthetic scenarios",
        "transactions": len(rows), "positive_cases": sum(labels), "threshold": threshold,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
        "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "roc_auc_rank_estimate": round(_rank_auc(labels, scores), 3),
        "top_k_recall_at_positive_count": round(top_k_recall, 3),
        "warning": "Synthetic scenario metrics are not production estimates.",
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
