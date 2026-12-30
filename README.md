# PulseGraph

**A payment-risk research prototype with temporal and graph evidence, LLM tools, and optional supervised-learning research tracks.**

PulseGraph looks for suspicious payment activity by combining transaction timing with relationships between accounts, devices, and IP addresses. A small local investigation agent calls graph and evidence tools, then produces a review packet with the signals it found and the limits of the synthetic demo.

The offline demo uses synthetic data. The optional research track adds experiments on public transaction and financial-language datasets; those datasets are not PayPal data and do not qualify this prototype for real payment decisions.

## Why this project is relevant

- **Graph signals:** finds shared devices/IPs and short transfer chains across accounts.
- **Temporal signals:** checks bursts of payments and fast pass-through of incoming funds.
- **Agent workflow:** an investigator plans, calls typed local tools, checks its claims against tool evidence, and writes a trace.
- **Graph-augmented retrieval:** the Gemini tool set can retrieve local account/device/IP relationship evidence alongside lexical README RAG passages.
- **Evaluation:** reports precision, recall, F1, false-positive rate, and ranking quality on generated labeled cases.
- **PyTorch and deep learning:** optional MLP benchmark on a public, anonymized transaction dataset.
- **NLP and Hugging Face:** optional DistilBERT fine-tuning on a public financial-sentence sentiment benchmark.
- **Model trade-offs:** compare a class-weighted logistic baseline with an MLP using PR-AUC, ROC-AUC, recall, F1, fit time, and inference time.
- **Paper reproduction:** documented time-aware evaluation protocol reproduction, with deviations and unavailable proprietary data called out.
- **Multi-agent workflow:** three Gemini roles for investigation, evidence review, and safety review, with token/latency totals.
- **Responsible AI:** every result is review-only, includes evidence and counter-signals, and never makes an account action.

## Run it

Requires Python 3.10 or later. No packages or virtual environment are needed.

```powershell
python app.py demo
python app.py evaluate
python app.py benchmark
python app.py walk-forward
python app.py agent-evaluate --repeat 5
python app.py agent-compare --models MODEL_A MODEL_B --repeat 5
python app.py multi-agent-evaluate
python app.py sql-report --account BURST-00
python app.py investigate TX-0042
python app.py multi-agent --question "Investigate TX-0104 and review the evidence limits"
```

The demo prints an investigation and full synthetic-set summary. `benchmark` reports a chronological 70/30 holdout comparison of the combined evidence score, temporal-only ablation, graph-only ablation, and a simple amount-only baseline. Each method's threshold is selected on training data only. `walk-forward` adds five expanding-window temporal folds, reports per-fold and mean/min/max metrics, and calibrates every fold's threshold on earlier transactions only. `evaluate` also reports scenario slices (isolated benign activity, coordinated rings, rapid pass-through, and outflow bursts), so aggregate scores cannot hide a missed generated pattern. `agent-evaluate` runs four fixed Gemini cases and reports tool routing, heuristic grounding/safety checks, latency, token totals, and transient API retry counts. Use `--repeat N` to repeat the four-case suite; each repetition makes four API calls. `agent-compare` applies the same suite to multiple Gemini model IDs. `multi-agent-evaluate` measures one three-role Gemini workflow on a fixed synthetic investigation. The Gemini client retries transient HTTP 429/500/502/503/504 responses at most twice per API call, honoring a numeric `Retry-After` header when available. API usage may incur provider charges; results remain a small smoke benchmark, not a rigorous quality benchmark or project score. `sql-report` demonstrates parameterized SQLite aggregate queries. `investigate` accepts a transaction ID from the generated demo set.

## Gemini function-calling + RAG demo

The optional `ask` command uses Gemini's REST `generateContent` function-calling API, a local lexical retriever over README/evidence passages, and an allowlisted SQLite account summary tool. It caps the tool loop at five rounds and returns a trace, end-to-end latency, and input/output token usage (a cost proxy; dollar cost varies by model and current pricing). The offline benchmark reports p50/p95 local scorer latency separately from networked LLM latency. No key is stored in project files. To use it, set `GEMINI_API_KEY` in the current PowerShell session, then run:

```powershell
$env:GEMINI_API_KEY = "YOUR_KEY"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
python app.py ask --question "Investigate TX-0104 and explain the evidence and limits"
```

You can override the model with `GEMINI_MODEL`. Keep the key out of source files, screenshots, and Git commits. This sends the question and synthetic tool results to Google's Gemini API; don't put private/customer data in the prompt. The `demo`, `evaluate`, `benchmark`, `sql-report`, and `investigate` commands remain offline.

API references: [Gemini API getting started](https://ai.google.dev/gemini-api/docs/get-started) and [function calling guide](https://ai.google.dev/gemini-api/docs/function-calling).

## Optional real-data, PyTorch, Hugging Face, and NLP research

The optional dependencies and reproducible commands are in [research/README.md](research/README.md). This includes a public ULB/Worldline transaction benchmark, PyTorch MLP vs logistic-regression trade-offs, Hugging Face DistilBERT financial NLP fine-tuning, a point-in-time GraphSAGE-style synthetic demonstration, an Elliptic++ public Bitcoin graph comparison, and a public UCI German Credit fairness-methods exercise. Raw data, result JSON, and fine-tuned weights stay local and are ignored by Git. The NLP dataset is financial sentiment rather than fraud text; Elliptic++ and German Credit are not PayPal data. The fairness exercise demonstrates group metrics with confidence intervals but is not a PayPal audit or fairness certification. See [research/PROJECT_STATUS.md](research/PROJECT_STATUS.md) for requirement-by-requirement status and run steps, [research/PRODUCTION_READINESS.md](research/PRODUCTION_READINESS.md) for data, deployment, and stakeholder gates, and [research/INTERVIEW_TALK_TRACK.md](research/INTERVIEW_TALK_TRACK.md) for an accurate project explanation.

The selected paper and scope of the reproduction are documented in [research/PAPER_REPRODUCTION.md](research/PAPER_REPRODUCTION.md). It reproduces a time-aware evaluation idea on a public benchmark, not the authors' proprietary industrial data or their reported numeric results.

Executed results and experimental limits are in [research/EXECUTED_RESULTS.md](research/EXECUTED_RESULTS.md). Gemini model comparison and agent evaluation commands are implemented, but require a locally set `GEMINI_API_KEY`; optional dollar-cost estimates require current rates supplied through `GEMINI_INPUT_USD_PER_MILLION` and `GEMINI_OUTPUT_USD_PER_MILLION`.

## What the prototype does

`generate_synthetic_cases()` creates benign activity and several labeled patterns: coordinated device sharing, rapid pass-through, and burst activity. Labels are for evaluation only and are not included in model features.

The transparent risk score uses four evidence groups:

1. unusual outgoing activity in a short time window;
2. incoming funds followed by a quick outgoing payment;
3. multiple accounts using the same device;
4. short multi-account transfer chains.

Each score contribution is attached to a traceable evidence record. A counterfactual view shows the score with each evidence group removed. Feature construction is point-in-time: transactions later than the target (including same-minute events ordered after it) are excluded from graph context.

## Evaluation discipline

- The benchmark orders events by timestamp and transaction ID, then evaluates only the final 30% as a holdout.
- It compares the combined score against temporal-only and graph-only ablations and an amount-only baseline.
- Each method's threshold is selected on the chronological training portion, then frozen for holdout evaluation. The report includes confusion matrices, precision, recall, F1, false-positive rate, and a rank AUC estimate.
- This is a single split on generated scenarios, not cross-validation and not a claim about real fraud performance. The baseline score is intentionally transparent rather than a trained production model.
- Labels are used only in metric computation, never by feature extraction or scoring.

The five-fold walk-forward output is summarized in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). It is still based on the same deterministic synthetic generator, so it is not a real-world performance estimate.

## Architecture

```text
synthetic events -> temporal entity graph -> feature and evidence tools
                                             -> risk ranking
                                             -> investigation agent
                                             -> metrics + trace
```

The deterministic review path runs offline and remains reproducible. The optional Gemini path uses the same local evidence, retrieval, and SQL tools, with the model restricted to choosing among an explicit allowlist. Offline benchmark metrics evaluate the risk scorer. `agent-evaluate` separately measures a small set of Gemini tool-use and answer checks; it does not certify answer quality or assign a hiring/project-readiness score.

## Limits and next steps

- Synthetic patterns are simplified and do not represent PayPal data or fraud prevalence.
- A hand-built score is a baseline, not a trained fraud model.
- Shared infrastructure is evidence for review, never proof of wrongdoing.
- The evaluation is only meaningful for the generated scenario mix.

The walk-forward report still uses one deterministic synthetic generator and correlated folds. Optional public-data experiments add trained baselines and NLP fine-tuning, but they do not validate the synthetic graph signals or establish performance on PayPal traffic. Paper reproduction is partial because the selected paper's industrial stream is not public. Model timing depends on the machine and should only be compared from recorded runs on the same hardware.

## Portfolio description (use only after reviewing the code)

> Built PulseGraph, a payment-risk research prototype with point-in-time temporal/graph evidence, a Gemini function-calling investigator with local RAG and allowlisted SQLite tools, and a chronological synthetic benchmark with train-selected thresholds, ablations, and baseline metrics.

Keep the word **synthetic** in the project description. Do not present generated metrics as production performance.
