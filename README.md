# PulseGraph

**A temporal payment-risk investigation prototype with evidence-first explanations.**

PulseGraph looks for suspicious payment activity by combining transaction timing with relationships between accounts, devices, and IP addresses. A small local investigation agent calls graph and evidence tools, then produces a review packet with the signals it found and the limits of the synthetic demo.

This is an original portfolio prototype, not a claim that no similar idea exists. It uses only synthetic data and is not suitable for real payment decisions.

## Why this project is relevant

- **Graph signals:** finds shared devices/IPs and short transfer chains across accounts.
- **Temporal signals:** checks bursts of payments and fast pass-through of incoming funds.
- **Agent workflow:** an investigator plans, calls typed local tools, checks its claims against tool evidence, and writes a trace.
- **Evaluation:** reports precision, recall, F1, false-positive rate, and ranking quality on generated labeled cases.
- **Responsible AI:** every result is review-only, includes evidence and counter-signals, and never makes an account action.

## Run it

Requires Python 3.10 or later. No packages or virtual environment are needed.

```powershell
python app.py demo
python app.py evaluate
python app.py investigate TX-0042
```

The demo prints a short investigation and evaluation summary. `investigate` accepts a transaction ID from the generated demo set. `python app.py help` lists commands.

## What the prototype does

`generate_synthetic_cases()` creates benign activity and several labeled patterns: coordinated device sharing, rapid pass-through, and burst activity. Labels are for evaluation only and are not included in model features.

The transparent risk score uses four evidence groups:

1. unusual outgoing activity in a short time window;
2. incoming funds followed by a quick outgoing payment;
3. multiple accounts using the same device;
4. short multi-account transfer chains.

Each score contribution is attached to a traceable evidence record. A simple counterfactual view shows the score with each evidence group removed, making it easier to see which signals drive a review.

## Architecture

```text
synthetic events -> temporal entity graph -> feature and evidence tools
                                             -> risk ranking
                                             -> investigation agent
                                             -> metrics + trace
```

The project deliberately avoids an external LLM call so it runs offline and its behavior is reproducible. The agent/tool boundary is kept explicit so a future version can compare a local deterministic investigator with an LLM-based one using the same tools and evaluation set.

## Limits and next steps

- Synthetic patterns are simplified and do not represent PayPal data or fraud prevalence.
- A hand-built score is a baseline, not a trained fraud model.
- Shared infrastructure is evidence for review, never proof of wrongdoing.
- The evaluation is only meaningful for the generated scenario mix.

Good next extensions: build a separately labeled temporal holdout set, add graph-feature ablations, measure latency and explanation faithfulness, and compare a PyTorch/Hugging Face model or an LLM investigator without changing the evidence tools.

## Portfolio description (use only after reviewing the code)

> Built PulseGraph, an offline payment-risk investigation prototype that combines temporal transaction features with account-device-IP graph context. Added a tool-using evidence agent, score counterfactuals, and synthetic benchmark metrics for precision, recall, F1, false-positive rate, and ranking quality.

Keep the word **synthetic** in the project description. Do not present generated metrics as production performance.
