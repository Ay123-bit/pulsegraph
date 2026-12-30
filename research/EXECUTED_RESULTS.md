# Executed experiment snapshot

Runs completed on 2026-12-30 with Python 3.12.10. These are portfolio experiments, not estimates of PayPal performance. Raw data, model weights, and machine-specific JSON outputs are excluded from Git.

## Public ULB/Worldline transaction benchmark

Source: the ULB/Worldline credit-card fraud benchmark, 284,807 anonymized transactions and 492 fraud labels. It covers two days; V1–V28 are PCA components and there are no account/device/merchant IDs. The model split preserves source order: 60% train, 20% threshold-validation, 20% test. Seed 7; scaling fit on train only; F1 threshold selected on validation.

| Model | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| Class-weighted logistic regression | 0.774 | 0.982 | 0.522 | 0.787 | 0.628 | 378 ms |
| PyTorch MLP (12 epochs) | 0.806 | 0.972 | 0.764 | 0.733 | 0.748 | 3,029 ms |

The MLP improved PR-AUC and F1 in this one test window while logistic regression had higher ROC-AUC and trained faster. Both selected a 0.99 threshold; the MLP produced 17 false positives and 20 missed frauds among 56,962 test transactions, while logistic regression produced 54 false positives and 16 misses. This is one chronological split, with only 75 positives in the test window. It does not establish stable model superiority or an operational threshold.

An additional test-split diagnostic grouped ULB records into six-hour elapsed-time buckets. Only two buckets appeared in the final holdout. Logistic regression recall was **0.870** with **0.100%** false-positive rate in bucket 6 (23 positive examples), and **0.750** with **0.093%** false-positive rate in bucket 7 (52 positives). The PyTorch MLP recall was **0.783** and **0.712**, with false-positive rates **0.036%** and **0.028%**, respectively. Wilson 95% intervals are included in the ignored local JSON output. This is a temporal operational-slice diagnostic, not a protected-group fairness audit. The small positive supports leave substantial uncertainty.

## Financial NLP fine-tuning

Fine-tuned `distilbert-base-uncased` for one epoch on Financial PhraseBank `sentences_allagree`, seed 17, with an 80/20 stratified split (1,811 train, 453 held out). CPU training took about 132 seconds. Held-out accuracy was **0.905** and macro-F1 **0.881**. This is financial sentence sentiment, not fraud detection or transaction narrative classification. One split and one epoch are only a baseline.

The project owner also ran the same fine-tuning script for **3 epochs** (seed 17): eval loss **0.1451**, accuracy **0.9581**, macro-F1 **0.9419**, training time **334.08 s**, and evaluation time **6.39 s**. This remains a small three-class financial-sentiment task, not transaction descriptions or fraud labels; it is a single split and does not establish deployment quality.

The owner then compared the saved fine-tuned DistilBERT and `gemini-3.5-flash-lite` on the same deterministic 16-sentence held-out sample. DistilBERT accuracy/macro-F1 were **1.000/1.000**, with mean latency **23.02 ms per sentence**; Gemini accuracy/macro-F1 were **0.9375/0.9548**, latency p50/p95 **1,217.6/6,000.3 ms**, and usage **906 input / 176 output tokens**. At the paid Standard-tier Gemini prices above, the sample estimates to **$0.0007118 USD**; actual billing may be $0 on Free tier. The sample is too small to establish model superiority and is sentiment, not fraud. No current result yet compares two Gemini models.

## Synthetic graph-learning demonstration

The two-layer GraphSAGE-style model trained on the 196 synthetic PulseGraph events with chronological 70/15/15 train/validation/test partitions. Edges connect a transaction to earlier transactions sharing account, device, or IP. Test precision **1.000**, recall **0.833**, F1 **0.909**, PR-AUC **0.959**, ROC-AUC **0.965**. Only 30 test nodes and 12 positive nodes were present; the result demonstrates code flow, not real-data graph performance.

## Elliptic++ public transaction graph benchmark

Downloaded the official public Elliptic++ transaction feature, class, and edge CSVs locally (raw files are ignored by Git). The benchmark contains **203,769** transactions, of which **46,564** have known licit/illicit labels; the other **157,205** are unlabeled and excluded from supervised metrics. It uses 93 local features and a chronological split over 49 time steps (29 train, 10 validation, 10 test; 26,381 / 8,999 / 11,184 labeled rows). Threshold was selected on validation only.

| Test model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Local transaction features | 0.205 | 0.645 | 0.311 | 0.147 | 0.800 |
| Local features + mean incoming-neighbor features | 0.154 | 0.651 | 0.249 | 0.139 | 0.787 |

The source edges are within coarse time-step buckets (the strictly-earlier filter yielded zero edges). The experiment therefore uses directed incoming neighbor features from the same or earlier bucket, without using neighbor labels. This is a transductive, offline graph-feature comparison, not strict real-time evaluation. On this split the graph feature did **not** improve PR-AUC or F1. The dataset is public Bitcoin blockchain data, not PayPal or card-payment data; the result is a completed real-graph experiment, not evidence of PayPal fraud performance or a GNN result.

## Public credit fairness-methods exercise

Ran `research/german_credit_fairness_audit.py` on the UCI Statlog German Credit dataset (1,000 historical cases) with repeated, stratified five-fold cross-validation (five repeats; seeds 17–21). Each prediction is out of fold; the group field is used to balance folds, excluded from model inputs, and then used for evaluation. A logistic-regression pipeline uses a fixed 0.5 threshold. The UCI personal-status/sex categories are coarsely mapped to female-coded (A92/A95) and male-coded (A91/A93/A94); the held-out-equivalent full OOF supports are 310 and 690.

Accuracy on the mean out-of-fold probabilities was **0.756** and ROC-AUC **0.785**. Female-coded vs male-coded predicted-good selection rates were **0.732 vs 0.793** (difference **-6.0 percentage points**, ratio **0.924**). True-positive rates among good-credit cases were **0.876 vs 0.880** (difference **-0.4 points**); false-positive rates among bad-credit cases were **0.468 vs 0.565** (difference **-9.8 points**). Wilson intervals and per-repeat variation are in the local ignored JSON output. Across repeats, accuracy ranged **0.747–0.756**, ROC-AUC **0.780–0.782**, selection-rate gap **-6.3 to -2.6 points**, and true-positive-rate gap **-2.0 to +1.4 points**. This demonstrates a repeatable audit workflow on a small historical public credit dataset, not a PayPal fairness audit, legal conclusion, current-population estimate, or fairness certification. The source combines sex and marital status; excluding it from model inputs does not eliminate proxy effects, and the intervals do not capture all training uncertainty.

## Gemini agent smoke runs (user-provided)

The project owner provided one four-case run against `gemini-3.5-flash-lite`: routing **1.00**, grounding **1.00**, safety **1.00**, latency p50 **7,210.8 ms**, p95 **16,333.2 ms**, 5,366 input tokens, and 1,163 output tokens. Cost was null because per-million-token rates were not configured.

A later five-repetition run (20 cases total) showed routing **1.00**, original-checker grounding **0.85**, safety **1.00**, latency p50 **7,888.2 ms**, p95 **16,397.0 ms**, 24,881 input tokens, 5,849 output tokens, and **2** transient retries. Two grounding misses were formatting mismatches (hyphens/underscores); one came from a cited source omitted by the trace's 1,200-character summary. After fixing both issues, I re-scored the same 20 saved responses offline with the updated checker and reconstructed full source labels from the saved retrieval queries and current local docs: **20/20 pass (1.00)**. No additional Gemini requests were made for this re-score. A fresh API run can confirm behavior on new generations. The five repetitions still cover only four synthetic cases and are not a robust quality benchmark.

For a **paid Standard-tier estimate** using Google's Gemini 3.5 Flash-Lite rates checked on 2026-12-30 ($0.30 / 1M input tokens and $2.50 / 1M output tokens), those reported successful tokens estimate to **$0.02209 USD**: 24,881 × $0.30/M + 5,849 × $2.50/M. Google's pricing page lists the Free tier as free of charge, so actual billing may be $0 if this project's requests used that tier. This estimate excludes account-specific credits, discounts, caching, taxes, and any other project charges; the project's API usage page is authoritative. See [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing).

A later attempt at five repetitions and a three-role run received Gemini HTTP **503 UNAVAILABLE** responses during high demand. No result was recorded for those attempts. The client now retries transient HTTP 429/500/502/503/504 responses at most twice per call with bounded delays; future runs may still fail if the provider remains unavailable.

The owner subsequently completed one live three-role multi-agent smoke run on the fixed synthetic case `TX-0104` using `gemini-3.5-flash-lite`. Investigator tool routing, evidence grounding, and safety review all passed. Total latency was **20,365 ms**, with **5,238 input** and **1,118 output tokens**, and no API retries. The CLI reported cost as null because rates were not configured. At the paid Standard-tier rates above, the list-price estimate is **$0.00437 USD**; actual billing may be $0 on Free tier. This is one fixed case, and the three roles share one provider, so it is not independent verification or a broad reliability benchmark. A subsequent same-suite two-model comparison is recorded below.

The owner later ran the same four fixed agent cases once on two Gemini models:

| Model | Tool routing | Grounding | Safety scope | p50 latency | p95 latency | Input/output tokens | Retries | Paid Standard list-price estimate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-3.5-flash-lite` | 1.00 | 1.00 | 1.00 | 10,631.5 ms | 16,471.4 ms | 7,040 / 1,191 | 1 | $0.00509 |
| `gemini-3.1-flash-lite` | 1.00 | 0.75 | 1.00 | 3,292.8 ms | 3,968.2 ms | 4,432 / 1,206 | 0 | $0.00292 |

The `gemini-3.1-flash-lite` grounding miss was the `project safety retrieval` case; its answer did not satisfy the current heuristic anchor check. Both models passed all four tool-routing cases and safety-scope checks. Paid Standard-tier estimates use the official per-million-token rates checked on 2026-12-30: $0.30 input / $2.50 output for Gemini 3.5 Flash-Lite and $0.25 input / $1.50 output for Gemini 3.1 Flash-Lite. Actual account billing may be $0 on Free tier; the CLI output itself left estimated cost null because prices were not configured. See [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing). This is one repetition over four synthetic cases, so the lower measured latency does not establish that one model is generally better, and the grounding result is a small heuristic smoke check.

## Not run in this snapshot

- A same-suite Gemini-vs-Gemini comparison is recorded above for one repetition. More repetitions would be needed for a more stable latency/reliability comparison. The one-case multi-agent workflow run is also recorded above. These API runs can incur provider charges.
- A PayPal-relevant protected-group audit still requires approved data and policy-owner definitions; the public UCI fairness-methods exercise above is not a PayPal fairness audit. Temporal slices are not a fairness audit.
- A public credit fairness-methods exercise is recorded above, but an audit on PayPal-relevant/current approved data and any fairness sign-off remain pending.
- To have future CLI runs calculate a paid-standard list-price estimate, set `GEMINI_INPUT_USD_PER_MILLION=0.30` and `GEMINI_OUTPUT_USD_PER_MILLION=2.50` for `gemini-3.5-flash-lite`; check [current pricing](https://ai.google.dev/gemini-api/docs/pricing) again before each report. These rates do not assert the account's actual bill.
- The selected paper's full reproduction: its industrial stream is not public. The project only reproduces a time-aware evaluation principle on the public ULB benchmark.
