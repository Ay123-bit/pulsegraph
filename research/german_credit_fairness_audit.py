"""Exploratory protected-group audit on the public UCI German Credit dataset.

This historical 1,000-row credit dataset is a methodology demonstration only.
It is not PayPal data, a current population, or a legally valid fairness test.
The combined personal-status/sex field is used only to form coarse groups and
is excluded from model inputs. Other features can still act as proxies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NAMES = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age_years", "other_installment_plans", "housing", "existing_credits",
    "job", "dependents", "telephone", "foreign_worker", "class",
]
NUMERIC = ["duration_months", "credit_amount", "installment_rate",
           "residence_since", "age_years", "existing_credits", "dependents"]


def wilson(successes: int, count: int, z: float = 1.96) -> list[float] | None:
    if count == 0:
        return None
    p = successes / count
    den = 1 + z * z / count
    center = (p + z * z / (2 * count)) / den
    radius = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / den
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def rate(mask: np.ndarray, event: np.ndarray) -> dict:
    count = int(mask.sum())
    successes = int((mask & event).sum())
    return {"value": successes / count if count else None,
            "numerator": successes, "denominator": count,
            "wilson_95_ci": wilson(successes, count)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/german-credit/archive/german.data")
    parser.add_argument("--output", default="research/german_credit_fairness_results.json")
    args = parser.parse_args()

    frame = pd.read_csv(args.data, sep=r"\s+", header=None, names=NAMES)
    # UCI class 1 = good risk, 2 = bad risk. Prediction-positive means good risk.
    y = (frame["class"].astype(int) == 1).astype(int).to_numpy()
    status = frame["personal_status_sex"].astype(str)
    group = np.where(status.isin(["A92", "A95"]), "female-coded", "male-coded")
    x = frame.drop(columns=["personal_status_sex", "class"]).copy()
    for column in NUMERIC:
        x[column] = pd.to_numeric(x[column], errors="raise")
    categorical = [column for column in x.columns if column not in NUMERIC]

    stratifier = np.char.add(y.astype(str), group.astype(str))
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = make_pipeline(transform, LogisticRegression(max_iter=1000, random_state=17))
    repeat_probabilities = []
    for seed in range(17, 22):
        fold_probability = np.full(len(frame), np.nan, dtype=float)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, test_idx in splitter.split(x, stratifier):
            model.fit(x.iloc[train_idx], y[train_idx])
            fold_probability[test_idx] = model.predict_proba(x.iloc[test_idx])[:, 1]
        if np.isnan(fold_probability).any():
            raise RuntimeError("Every row must receive exactly one out-of-fold prediction per repeat.")
        repeat_probabilities.append(fold_probability)
    repeat_probabilities = np.asarray(repeat_probabilities)
    probabilities = repeat_probabilities.mean(axis=0)
    predicted_good = probabilities >= 0.5
    y_test = y
    group_test = group

    group_metrics = {}
    for name in ("female-coded", "male-coded"):
        in_group = group_test == name
        good = in_group & (y_test == 1)
        bad = in_group & (y_test == 0)
        group_metrics[name] = {
            "support": int(in_group.sum()),
            "good_credit_support": int(good.sum()),
            "bad_credit_support": int(bad.sum()),
            "predicted_good_selection_rate": rate(in_group, predicted_good),
            "true_positive_rate_good_credit_approved": rate(good, predicted_good),
            "false_positive_rate_bad_credit_predicted_good": rate(bad, predicted_good),
        }

    female = group_metrics["female-coded"]
    male = group_metrics["male-coded"]
    fs = female["predicted_good_selection_rate"]["value"]
    ms = male["predicted_good_selection_rate"]["value"]
    ft = female["true_positive_rate_good_credit_approved"]["value"]
    mt = male["true_positive_rate_good_credit_approved"]["value"]
    ff = female["false_positive_rate_bad_credit_predicted_good"]["value"]
    mf = male["false_positive_rate_bad_credit_predicted_good"]["value"]
    result = {
        "dataset": "UCI Statlog German Credit Data (historical public dataset)",
        "source": "https://archive.ics.uci.edu/dataset/144/statloggermancreditdata",
        "rows": int(len(frame)), "out_of_fold_rows_per_repeat": int(len(frame)),
        "cross_validation": "5-fold stratified by outcome and coarse sex-coded group, repeated 5 times (seeds 17-21); each row is scored only by fold models that excluded it",
        "target": "good credit risk (UCI class 1); class 2 is bad credit risk",
        "sensitive_group": "A92/A95 female-coded; A91/A93/A94 male-coded; combined UCI personal-status/sex field excluded from model features",
        "model": "standardized numeric + one-hot categorical logistic regression; fixed probability threshold 0.5",
        "overall": {"accuracy": float(accuracy_score(y_test, predicted_good)),
                    "roc_auc": float(roc_auc_score(y_test, probabilities))},
        "repeat_variation": {
            "accuracy_each_repeat": [float(accuracy_score(y, p >= 0.5)) for p in repeat_probabilities],
            "roc_auc_each_repeat": [float(roc_auc_score(y, p)) for p in repeat_probabilities],
            "female_minus_male_selection_rate_each_repeat": [],
            "female_minus_male_true_positive_rate_each_repeat": [],
            "female_minus_male_bad_credit_fpr_each_repeat": [],
        },
        "groups": group_metrics,
        "female_minus_male_gaps": {
            "selection_rate_difference": float(fs - ms),
            "selection_rate_ratio": float(fs / ms) if ms else None,
            "equal_opportunity_tpr_difference": float(ft - mt),
            "bad_credit_fpr_difference": float(ff - mf),
        },
    }
    for p in repeat_probabilities:
        pred = p >= 0.5
        female_mask = group == "female-coded"
        male_mask = group == "male-coded"
        female_good = female_mask & (y == 1)
        male_good = male_mask & (y == 1)
        result["repeat_variation"]["female_minus_male_selection_rate_each_repeat"].append(
            float(pred[female_mask].mean() - pred[male_mask].mean()))
        result["repeat_variation"]["female_minus_male_true_positive_rate_each_repeat"].append(
            float(pred[female_good].mean() - pred[male_good].mean()))
        female_bad = female_mask & (y == 0)
        male_bad = male_mask & (y == 0)
        result["repeat_variation"]["female_minus_male_bad_credit_fpr_each_repeat"].append(
            float(pred[female_bad].mean() - pred[male_bad].mean()))
    result["limitations"] = [
        "This 1,000-row historical German credit dataset is not PayPal data and does not represent a current applicant population.",
        "The group variable combines sex and marital-status categories; the coarse mapping is an imperfect proxy.",
        "Removing the group column does not remove proxy effects from other features.",
        "Repeated cross-validation reduces dependence on one split, but the sample remains small and intervals do not capture all model-training uncertainty; this is not a fairness certification or legal conclusion.",
        "Metrics depend on the chosen target, threshold, sample composition, and error costs.",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
