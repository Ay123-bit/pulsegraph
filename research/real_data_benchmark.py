"""Compare a sklearn baseline with a PyTorch MLP on a locally supplied ULB CSV.

Expected columns: Time, Amount, V1..V28, Class. Raw data is deliberately not
downloaded or committed by this script. The final 20% is held out by source
order; the preceding 20% selects the F1 threshold. No test labels tune models.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


def metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "pr_auc": float(average_precision_score(y, probability)), "roc_auc": float(roc_auc_score(y, probability)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.01, 0.99, 99)
    return float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))


class FraudMLP(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/creditcard.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--group-column", help="optional approved group column for local test-split diagnostics")
    parser.add_argument("--time-bucket-diagnostics", action="store_true",
                        help="report test metrics across six-hour elapsed-time buckets (not protected groups)")
    parser.add_argument("--output", default="research/real_data_results.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    required = {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"CSV missing required columns: {', '.join(missing)}")
    x = frame[["Time", "Amount", *(f"V{i}" for i in range(1, 29))]].to_numpy(dtype=np.float32)
    y = frame["Class"].to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise SystemExit("Class must contain binary labels 0/1.")
    if args.group_column and args.group_column not in frame.columns:
        raise SystemExit(f"Group column not found: {args.group_column}")
    if args.group_column and args.time_bucket_diagnostics:
        raise SystemExit("Choose either --group-column or --time-bucket-diagnostics.")
    group_values = (frame[args.group_column].fillna("unknown").astype(str).to_numpy()
                    if args.group_column else None)
    if args.time_bucket_diagnostics:
        elapsed_time = pd.to_numeric(frame["Time"], errors="coerce").fillna(-1).to_numpy()
        group_values = np.floor_divide(np.maximum(elapsed_time, 0), 6 * 60 * 60).astype(str)
    n = len(y)
    train_end, val_end = int(n * .60), int(n * .80)
    if min(y[:train_end].sum(), y[train_end:val_end].sum(), y[val_end:].sum()) == 0:
        raise SystemExit("A chronological split has no positive cases; inspect source ordering or choose another dataset.")
    x_train, x_val, x_test = x[:train_end], x[train_end:val_end], x[val_end:]
    y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]

    sklearn_model = make_pipeline(SimpleImputer(), StandardScaler(),
                                  LogisticRegression(class_weight="balanced", max_iter=1000, random_state=7))
    started = time.perf_counter(); sklearn_model.fit(x_train, y_train)
    sklearn_fit_ms = (time.perf_counter() - started) * 1000
    p_val = sklearn_model.predict_proba(x_val)[:, 1]
    threshold = choose_threshold(y_val, p_val)
    started = time.perf_counter(); p_test = sklearn_model.predict_proba(x_test)[:, 1]
    sklearn_infer_ms = (time.perf_counter() - started) * 1000 / len(x_test)
    results = {"logistic_regression": {"validation_f1": float(f1_score(y_val, p_val >= threshold, zero_division=0)),
                 "test": metrics(y_test, p_test, threshold), "fit_ms": round(sklearn_fit_ms, 2),
                 "mean_inference_ms_per_row": round(sklearn_infer_ms, 4)}}

    # Imputation/scaling are fitted on train only and reused for validation/test.
    prep = make_pipeline(SimpleImputer(), StandardScaler())
    xt = prep.fit_transform(x_train).astype(np.float32)
    xv = prep.transform(x_val).astype(np.float32)
    xe = prep.transform(x_test).astype(np.float32)
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudMLP(xt.shape[1]).to(device)
    positive_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(1, y_train.sum())], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tx = torch.tensor(xt, device=device); ty = torch.tensor(y_train, dtype=torch.float32, device=device)
    batch_size = 2048
    started = time.perf_counter()
    model.train()
    for _ in range(args.epochs):
        order = torch.randperm(len(tx), device=device)
        for ids in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[ids]), ty[ids]); loss.backward(); optimizer.step()
    torch_fit_ms = (time.perf_counter() - started) * 1000
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(torch.tensor(xv, device=device))).cpu().numpy()
        threshold = choose_threshold(y_val, pv)
        started = time.perf_counter()
        pe = torch.sigmoid(model(torch.tensor(xe, device=device))).cpu().numpy()
        if device.type == "cuda": torch.cuda.synchronize()
        torch_infer_ms = (time.perf_counter() - started) * 1000 / len(x_test)
    results["pytorch_mlp"] = {"validation_f1": float(f1_score(y_val, pv >= threshold, zero_division=0)),
                              "test": metrics(y_test, pe, threshold), "fit_ms": round(torch_fit_ms, 2),
                              "mean_inference_ms_per_row": round(torch_infer_ms, 4), "device": str(device),
                              "epochs": args.epochs}
    if group_values is not None:
        def group_report(probabilities: np.ndarray, y_part: np.ndarray, groups: np.ndarray,
                         cutoff: float) -> dict:
            pred = probabilities >= cutoff
            report = {}

            def wilson(successes: int, trials: int, z: float = 1.96) -> list[float] | None:
                if trials == 0:
                    return None
                rate = successes / trials
                denominator = 1 + z * z / trials
                center = (rate + z * z / (2 * trials)) / denominator
                margin = z * np.sqrt((rate * (1 - rate) / trials) + z * z / (4 * trials * trials)) / denominator
                return [float(max(0.0, center - margin)), float(min(1.0, center + margin))]

            for value in sorted(set(groups.tolist())):
                mask = groups == value
                tn_g, fp_g, fn_g, tp_g = confusion_matrix(y_part[mask], pred[mask], labels=[0, 1]).ravel()
                positive_support, negative_support = int(tp_g + fn_g), int(tn_g + fp_g)
                report[value] = {"count": int(mask.sum()), "positive_rate": float(y_part[mask].mean()),
                                 "precision": float(precision_score(y_part[mask], pred[mask], zero_division=0)),
                                 "recall": float(recall_score(y_part[mask], pred[mask], zero_division=0)),
                                 "false_positive_rate": float(fp_g / max(1, fp_g + tn_g)),
                                 "predicted_positive_rate": float(pred[mask].mean()),
                                 "positive_support": positive_support,
                                 "recall_wilson_95": wilson(int(tp_g), positive_support),
                                 "false_positive_rate_wilson_95": wilson(int(fp_g), negative_support),
                                 "small_sample_warning": bool(mask.sum() < 30 or min(positive_support, negative_support) < 10)}
            return report
        groups_test = group_values[val_end:]
        results["logistic_regression"]["test_group_diagnostics"] = group_report(
            p_test, y_test, groups_test, results["logistic_regression"]["test"]["threshold"])
        results["pytorch_mlp"]["test_group_diagnostics"] = group_report(
            pe, y_test, groups_test, results["pytorch_mlp"]["test"]["threshold"])
    report = {"dataset_file": Path(args.csv).name, "rows": n, "fraud_count": int(y.sum()),
              "fraud_rate": float(y.mean()), "split": {"train": train_end, "validation": val_end-train_end,
              "test": n-val_end, "policy": "chronological source-order 60/20/20"},
              "feature_note": "V1-V28 are anonymized PCA components; real merchant/account/device identifiers are absent.",
              "group_diagnostics_note": (
                  "Exploratory test-split group metrics only; group column is excluded from model features. Not a fairness certification."
                  if args.group_column else
                  "Six-hour elapsed-time cohort metrics only; this is an operational slice, not protected-group fairness."
                  if args.time_bucket_diagnostics else
                  "Not run: no approved group column or time-bucket option was supplied."),
              "models": results, "caveat": "Public benchmark research only; not representative of current PayPal traffic or an operational threshold."}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
