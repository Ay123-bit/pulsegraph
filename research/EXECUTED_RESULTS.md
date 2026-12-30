# Executed experiment snapshot

Runs completed on 2026-12-30 with Python 3.12.10. These are portfolio experiments, not estimates of PayPal performance. Raw data, model weights, and machine-specific JSON outputs are excluded from Git.

## Public ULB/Worldline transaction benchmark

Source: the ULB/Worldline credit-card fraud benchmark, 284,807 anonymized transactions and 492 fraud labels. It covers two days; V1–V28 are PCA components and there are no account/device/merchant IDs. The model split preserves source order: 60% train, 20% threshold-validation, 20% test. Seed 7; scaling fit on train only; F1 threshold selected on validation.

| Model | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| Class-weighted logistic regression | 0.774 | 0.982 | 0.522 | 0.787 | 0.628 | 378 ms |
| PyTorch MLP (12 epochs) | 0.806 | 0.972 | 0.764 | 0.733 | 0.748 | 3,029 ms |

The MLP improved PR-AUC and F1 in this one test window while logistic regression had higher ROC-AUC and trained faster. Both selected a 0.99 threshold; the MLP produced 17 false positives and 20 missed frauds among 56,962 test transactions, while logistic regression produced 54 false positives and 16 misses. This is one chronological split, with only 75 positives in the test window. It does not establish stable model superiority or an operational threshold.

## Financial NLP fine-tuning

Fine-tuned `distilbert-base-uncased` for one epoch on Financial PhraseBank `sentences_allagree`, seed 17, with an 80/20 stratified split (1,811 train, 453 held out). CPU training took about 132 seconds. Held-out accuracy was **0.905** and macro-F1 **0.881**. This is financial sentence sentiment, not fraud detection or transaction narrative classification. One split and one epoch are only a baseline.

## Synthetic graph-learning demonstration

The two-layer GraphSAGE-style model trained on the 196 synthetic PulseGraph events with chronological 70/15/15 train/validation/test partitions. Edges connect a transaction to earlier transactions sharing account, device, or IP. Test precision **1.000**, recall **0.833**, F1 **0.909**, PR-AUC **0.959**, ROC-AUC **0.965**. Only 30 test nodes and 12 positive nodes were present; the result demonstrates code flow, not real-data graph performance.

## Not run in this snapshot

- Gemini agent evaluation was run by the project owner against `gemini-3.5-flash-lite` on four fixed cases: routing **1.00**, grounding **1.00**, original heuristic safety pass rate **0.75**, latency p50 **10,199.9 ms**, p95 **16,298.6 ms**, 5,187 input tokens, and 1,113 output tokens. Cost was not estimated because token price rates were not configured. Inspection showed the one safety miss was a checker false negative: the response said “human review” and “never as proof,” which the earlier phrase list did not recognize. The checker now includes those common paraphrases; rerun the four-case evaluation to record the updated rate. This remains a one-run, smoke-sized result and is not a statistically reliable benchmark.
- Gemini multi-model comparison and three-role workflow were not run in this execution session. For optional dollar estimates, set current `GEMINI_INPUT_USD_PER_MILLION` and `GEMINI_OUTPUT_USD_PER_MILLION` rates; rates are deliberately not hard-coded.
- A fair or robust subgroup audit: the public table has no demographic or protected-group fields, and the generated graph scenarios are not suitable for such claims.
- The selected paper's full reproduction: its industrial stream is not public. The project only reproduces a time-aware evaluation principle on the public ULB benchmark.
