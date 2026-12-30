# PayPal internship requirements: PulseGraph status

This is a traceability guide for a portfolio prototype, not a hiring score or evidence of PayPal performance. “Implemented” describes code in this repository; “needs run/data/people” describes work that cannot be truthfully completed from the current local materials.

| Requirement | Project status | Evidence and boundary |
|---|---|---|
| LLM application, multi-step tool use, function calling, RAG | Implemented | Gemini agent calls local investigation, graph-evidence, SQL, and project-context tools. The document retriever is lexical RAG, not vector retrieval. |
| Multi-agent workflow | Implemented; one live smoke run completed | Three sequential investigator, evidence-reviewer, and safety-reviewer roles. The owner completed one fixed-case run: tool routing, grounding, and safety all passed; latency 20.4 s; 5,238 input / 1,118 output tokens; no retries. One case is only a smoke check, and all roles use the same provider, so they are not independent reviewers. |
| Quality, reliability, safety, latency, and cost evaluation | Implemented; corrected checker verified on saved run | Four fixed cases, repeats, per-repeat and aggregate metrics, latency/tokens/retry counts, and optional estimated cost. The owner’s 5-repeat run measured routing 1.00, safety 1.00, grounding 0.85 with the earlier checker. I re-scored the same 20 saved answers offline after fixing two formatting misses and full-source trace truncation: 20/20 grounding passes. This uses saved generations plus source labels reconstructed from their queries/current README; it is not a fresh model run. A paid Standard-tier estimate from the run's tokens is **$0.02209** at the official Gemini 3.5 Flash-Lite list rates checked 2026-12-30; actual billing may be $0 on Free tier. |
| Applied research, paper reproduction, experiments, ablations, write-up | Partial | Public-data time-aware evaluation and written deviations/results are included. Full reproduction is blocked by the selected paper’s unavailable industrial stream. No publication or patent is claimed. |
| Prompt/model trade-offs and fine-tuning | Several comparisons recorded; still exploratory | Public ULB data: logistic regression vs PyTorch MLP; owner also ran a three-epoch Financial PhraseBank DistilBERT fine-tune (accuracy 0.9581, macro-F1 0.9419). A same-16-sentence DistilBERT-vs-Gemini comparison and one four-case Gemini-vs-Gemini run are recorded in `EXECUTED_RESULTS.md`, including paid list-price estimates. Four cases and one repetition do not establish model superiority; more repeats are needed for stable latency/reliability trade-offs. |
| Structured/unstructured data with Python and SQL | Implemented | Python scripts train/evaluate on a public transaction CSV and Financial PhraseBank; SQLite tools provide parameterized aggregates. No private payment data is included. |
| Graph, GraphRAG, graph ML | Implemented as prototype; public real-graph experiment completed | Synthetic GraphSAGE-style experiment and graph-augmented retrieval are present. The official Elliptic++ benchmark ran on 203,769 blockchain transactions. The 93-feature baseline beat the same-or-prior-neighbor feature baseline (F1 0.311 vs 0.249; PR-AUC 0.147 vs 0.139) on the chronological test split. Edges are within coarse time buckets, so this is transductive/offline, not strict real-time; Bitcoin is not PayPal/card traffic. |
| Stakeholder partnership and production path | Not demonstrated | A production-readiness handoff lists required data, privacy, monitoring, safety, and stakeholder gates. No PayPal stakeholder review or deployment has occurred. |
| Clear communication of methods/results | Partly demonstrated | README, experiment snapshot, paper-reproduction notes, this traceability matrix, and [INTERVIEW_TALK_TRACK.md](INTERVIEW_TALK_TRACK.md) explain methods and limits. Personal presentation or influence cannot be established by repository files alone. |
| ML/NLP/deep learning, PyTorch/Hugging Face, SQL | Project evidence included | PyTorch MLP, Hugging Face DistilBERT fine-tuning, scikit-learn baselines, SQL tools. This demonstrates project implementation, not a complete knowledge assessment. |
| Statistics, experimental design, transformers/attention, core math, RL | Partly represented | Temporal splits, validation-only threshold selection, ablations, and a synthetic contextual-bandit teaching demo exist. Mathematical depth and interview-level understanding still need personal demonstration. |
| Responsible AI, robustness, fairness, privacy | Partial; public fairness-methods run completed | Safety checks and human-review boundary are implemented. ULB six-hour slices are temporal diagnostics only. A separate UCI German Credit methods exercise reports holdout selection, true-positive, and false-positive rates for coarse sex-coded groups, with Wilson intervals. This old 1,000-row dataset is not PayPal data; no current PayPal-relevant protected-group audit or sign-off is available. |
| AI coding agents and code review | Repository evidence only | Code and CLI were inspected and locally checked. The candidate’s independent review judgment should be explained with concrete examples in an interview. |

## Owner-run steps for the pending measurements

For a more stable live evaluation after the recorded one-repeat Gemini-vs-Gemini comparison, run from `outputs/pulsegraph` after setting the replacement key in PowerShell (never paste it into chat or commit it):

```powershell
$env:GEMINI_INPUT_USD_PER_MILLION = "0.30"
$env:GEMINI_OUTPUT_USD_PER_MILLION = "2.50"
python app.py agent-evaluate --model $env:GEMINI_MODEL --repeat 5
python app.py agent-compare --models MODEL_A MODEL_B --repeat 5
```

The one-case `multi-agent-evaluate` smoke run and one-repeat two-model comparison are complete. `agent-evaluate --repeat 5` makes 20 model calls. `agent-compare --repeat 5` makes 20 per model. These may incur API charges. Use two currently available Gemini model IDs.

The shown prices are Gemini 3.5 Flash-Lite paid Standard-tier list rates only. Check [Google's current pricing](https://ai.google.dev/gemini-api/docs/pricing) and change them when comparing another model; the estimate is not the account invoice and is not a claim that a Free-tier run was charged.

For the local/open-weight versus Gemini sentiment comparison, the owner already ran `python research/compare_financial_nlp_models.py --samples 16`; the result is in [EXECUTED_RESULTS.md](EXECUTED_RESULTS.md). The Elliptic++ run is complete and its metrics are also in that report. To reproduce it, download the three official transaction CSVs described in [research/README.md](README.md) and run `python research/elliptic_graph_benchmark.py`. The public fairness-methods exercise uses UCI Statlog German Credit; fetch its source file into `data/german-credit/archive/german.data` and run `python research/german_credit_fairness_audit.py`. It excludes the combined sex/status field from model features and reports group rates with Wilson intervals. This is not a PayPal audit. A genuinely relevant audit still requires approved data and stakeholder review.

Actual PayPal-data validation, a full paper reproduction, fairness sign-off, stakeholder acceptance, and production deployment remain external gates; this repository cannot manufacture those results.
