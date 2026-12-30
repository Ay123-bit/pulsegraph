# Production, fairness, and stakeholder readiness

PulseGraph is a portfolio research prototype. The repository contains repeatable local experiments and a Gemini-backed tool-use demo; it is not an approved payment-risk service. This page separates implemented engineering work from work that requires a data owner, reviewers, or a production environment.

## Implemented locally

- A deterministic synthetic investigation path with human-review-only boundaries.
- Gemini tool use, lexical retrieval, SQL aggregation, and a three-role investigator/evidence/safety workflow.
- Four-case agent checks for tool routing, evidence anchors, safety wording, latency, token counts, and optional cost estimation. Repetition and model comparison are configurable; heuristic scores are smoke checks.
- Public-data model experiments, chronological splits, validation-only threshold choice, model comparisons, and local result snapshots.
- Optional group-disaggregated diagnostics for a user-supplied approved dataset column. It excludes the group column from model features.
- A completed public fairness-methods exercise on UCI Statlog German Credit, with group rate intervals. This is an old, small credit dataset and is not a PayPal or current-population audit.
- A public Bitcoin graph experiment adapter, explicitly scoped away from PayPal/card payments.

## Gates before any operational use

1. **Data and privacy approval:** obtain an authorized, documented dataset and data dictionary; define retention, access, redaction, and permitted-use controls. Do not feed customer information to Gemini without explicit organizational approval.
2. **Representative evaluation:** agree with risk, compliance, and data owners on labels, time windows, leakage checks, class prevalence, review capacity, and business costs. Build a sufficiently large temporal holdout and repeated runs. Current public/synthetic experiments do not validate PayPal traffic.
3. **Safety and fairness review:** establish group definitions and minimum sample sizes with policy owners; report confidence intervals and error gaps; investigate disparities; document mitigations and an appeal path. The UCI exercise demonstrates one workflow only. Group metrics alone do not certify fairness, and it does not establish PayPal-relevant fairness.
4. **Production engineering:** add authenticated service boundaries, least-privilege access, secret management, audit logs, monitoring, rate limits, rollback, incident response, model/version registry, drift checks, and human approval. The current CLI is not a deployed service.
5. **Human review and decision governance:** define who reviews evidence, what decisions they may take, and how explanations, uncertainty, and overrides are recorded. Never use a prototype score alone to freeze, block, or restrict an account.
6. **Stakeholder validation and communication:** present the experiment and its limitations to actual engineers, researchers, risk, legal, and operations stakeholders; collect feedback and record acceptance criteria. Repository documentation is preparation for those conversations, not proof that they occurred.

## Research claims

The selected paper reproduction is partial: the prototype reproduces a time-aware evaluation principle on public data, while the paper's industrial stream and full setting are unavailable. Do not claim a full reproduction, publication, patent, PayPal collaboration, or production readiness based on this repository. The project can demonstrate implementation and written experiment reporting; it cannot establish an individual candidate's mathematics, collaboration, or communication performance by itself.
