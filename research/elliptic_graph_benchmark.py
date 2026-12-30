"""Leakage-aware, chronological graph feature benchmark for Elliptic++ CSVs.

The three source CSV files are user-downloaded and stay local. The graph model
adds mean local features from direct incoming neighbors whose time step is no
later than the target's. Elliptic++ time steps are coarse buckets; many edges
connect transactions in the same bucket. Labels are never neighbor features.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def _best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(.01, .99, 99)
    return float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/elliptic/txs_features.csv")
    parser.add_argument("--classes", default="data/elliptic/txs_classes.csv")
    parser.add_argument("--edges", default="data/elliptic/txs_edgelist.csv")
    parser.add_argument("--output", default="research/elliptic_graph_results.json")
    args = parser.parse_args()

    features = pd.read_csv(args.features)
    classes = pd.read_csv(args.classes)
    edges = pd.read_csv(args.edges)
    id_col = next((c for c in features if c.lower() in {"txid", "transaction_id", "id"}), features.columns[0])
    time_col = next((c for c in features if "time" in c.lower() and "step" in c.lower()), None)
    if time_col is None:
        raise SystemExit("Features CSV needs a Time step column.")
    class_id = next((c for c in classes if c.lower() in {"txid", "transaction_id", "id"}), classes.columns[0])
    label_col = next((c for c in classes if c != class_id), None)
    if label_col is None:
        raise SystemExit("Classes CSV needs an ID column and a class column.")
    source_col = next((c for c in edges if c.lower() in {"txid1", "source", "src"}), edges.columns[0])
    target_col = next((c for c in edges if c.lower() in {"txid2", "target", "dst"}),
                      next((c for c in edges if c != source_col), None))
    if target_col is None:
        raise SystemExit("Edge CSV needs source and target transaction IDs.")

    # Elliptic++ lists its 93 local features before aggregate/augmented fields.
    # Keep this column selection explicit so graph-derived fields are not reused
    # as if they were independent node attributes.
    numeric_cols = [c for c in features.select_dtypes(include=[np.number]).columns
                    if c not in {time_col, id_col}]
    local_named = [c for c in numeric_cols if c.lower().startswith(("lf_", "local_", "localfeat"))]
    local_cols = local_named[:93] if len(local_named) >= 93 else numeric_cols[:93]
    if len(local_cols) < 1:
        raise SystemExit("Could not identify local numeric transaction features.")

    merged = features[[id_col, time_col, *local_cols]].merge(
        classes[[class_id, label_col]], left_on=id_col, right_on=class_id, how="left", validate="one_to_one")
    label_map = {"1": 1, "1.0": 1, "2": 0, "2.0": 0, "illicit": 1, "licit": 0}
    raw_labels = merged[label_col].astype(str).str.strip().str.lower()
    merged["label"] = raw_labels.map(label_map)
    merged["time"] = pd.to_numeric(merged[time_col], errors="coerce")
    merged = merged.dropna(subset=["time"]).reset_index(drop=True)
    ids = merged[id_col].to_numpy()
    times = merged["time"].to_numpy()
    x = merged[local_cols].to_numpy(dtype=np.float32)

    id_to_row = {value: index for index, value in enumerate(ids)}
    predecessor_rows: list[list[int]] = [[] for _ in range(len(ids))]
    src_ids = edges[source_col].to_numpy()
    dst_ids = edges[target_col].to_numpy()
    for src_id, dst_id in zip(src_ids, dst_ids):
        src, dst = id_to_row.get(src_id), id_to_row.get(dst_id)
        if src is not None and dst is not None and times[src] <= times[dst]:
            predecessor_rows[dst].append(src)
    neighbor_x = np.zeros_like(x)
    for row, neighbors in enumerate(predecessor_rows):
        if neighbors:
            neighbor_x[row] = np.mean(x[neighbors], axis=0, dtype=np.float64).astype(np.float32)

    labeled = merged["label"].notna().to_numpy()
    y = merged.loc[labeled, "label"].to_numpy(dtype=np.int64)
    labeled_times = times[labeled]
    unique_steps = np.sort(np.unique(labeled_times))
    train_cut, val_cut = max(1, int(len(unique_steps) * .60)), max(2, int(len(unique_steps) * .80))
    if train_cut >= val_cut or val_cut >= len(unique_steps):
        raise SystemExit("Not enough labeled time steps for chronological train/validation/test splits.")
    train_steps, val_steps = set(unique_steps[:train_cut]), set(unique_steps[train_cut:val_cut])
    test_steps = set(unique_steps[val_cut:])
    train = labeled & np.isin(times, list(train_steps))
    validation = labeled & np.isin(times, list(val_steps))
    test = labeled & np.isin(times, list(test_steps))
    if any(len(np.unique(merged.loc[mask, "label"].to_numpy())) < 2 for mask in (train, validation, test)):
        raise SystemExit("A time split lacks both known classes; inspect available class/time coverage.")

    outputs = {}
    for name, matrix in (("local_features", x), ("local_plus_same_or_prior_neighbor_mean", np.concatenate([x, neighbor_x], axis=1))):
        model = make_pipeline(SimpleImputer(), StandardScaler(),
                              LogisticRegression(class_weight="balanced", max_iter=1000, random_state=17))
        started = time.perf_counter()
        model.fit(matrix[train], merged.loc[train, "label"].to_numpy(dtype=np.int64))
        fit_ms = (time.perf_counter() - started) * 1000
        val_p = model.predict_proba(matrix[validation])[:, 1]
        threshold = _best_threshold(merged.loc[validation, "label"].to_numpy(dtype=np.int64), val_p)
        test_p = model.predict_proba(matrix[test])[:, 1]
        outputs[name] = {"validation_f1": float(f1_score(merged.loc[validation, "label"].to_numpy(dtype=np.int64),
                                                         val_p >= threshold, zero_division=0)),
                         "test": _metrics(merged.loc[test, "label"].to_numpy(dtype=np.int64), test_p, threshold),
                         "fit_ms": round(fit_ms, 2), "features": int(matrix.shape[1])}

    result = {"dataset": "Elliptic++ transaction graph; public labeled blockchain research dataset",
              "rows": len(merged), "known_labeled_rows": int(labeled.sum()),
              "unknown_unlabeled_rows": int((~labeled).sum()), "positive_class": "class 1 (illicit label in source)",
              "local_feature_count": len(local_cols), "same_or_prior_directed_edges_used": sum(map(len, predecessor_rows)),
              "split": {"policy": "chronological time-step 60/20/20; validation threshold only",
                        "train_time_steps": train_cut, "validation_time_steps": val_cut-train_cut,
                        "test_time_steps": len(unique_steps)-val_cut,
                        "train_rows": int(train.sum()), "validation_rows": int(validation.sum()), "test_rows": int(test.sum())},
              "models": outputs,
              "caveat": "Public Bitcoin graph is real-world blockchain data, not PayPal/customer data. Labels are source annotations, unknown labels are excluded, and results do not transfer to card payments. The local-plus-same-or-prior-neighbor mean is a graph feature baseline, not a GNN. Time steps are coarse buckets, so same-step neighbors are included; this uses unlabeled features only and is not a strict within-step online evaluation."}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
