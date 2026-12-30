# PulseGraph interview talk track

Use this to explain the work accurately. Replace the bracketed parts with what you personally implemented or learned; do not claim PayPal data, production impact, or stakeholder work that did not happen.

## 60-second overview

“I built PulseGraph as a payment-risk research prototype. It combines transaction timing and synthetic account/device/IP links into an evidence packet, then exposes local investigation, SQL, graph-evidence, and documentation-retrieval tools to a Gemini function-calling agent. I added a three-role investigator/evidence/safety workflow and a small evaluation suite for tool routing, grounding, safety wording, latency, and token use. For model work, I compared logistic regression with a PyTorch MLP on the public ULB/Worldline transaction dataset and fine-tuned DistilBERT on Financial PhraseBank. The strongest result is that I can build the end-to-end research path and report its limits. It is not a PayPal fraud model: the graph demo is synthetic, the public card dataset is anonymized, and the paper reproduction is partial.”

## Evidence to explain

- Why chronological splits matter for fraud and how validation-only threshold selection avoids tuning on the final test partition.
- Why PR-AUC, precision, recall, false-positive rate, and review capacity matter under class imbalance.
- What the MLP changed versus logistic regression in the recorded ULB run, including its higher fit time and different false-positive/miss trade-off.
- How function calling constrains the agent to allowlisted local tools, and why retrieved evidence does not prove fraud.
- Why phrase-based grounding/safety checks are smoke tests and can produce false negatives; distinguish the corrected offline re-score (20/20 saved cases) from a fresh live rerun.
- Why the NLP experiment measures financial sentence sentiment, not fraud detection.
- What must change before deployment: approved data, human review, monitoring, privacy controls, fairness evaluation, and stakeholder acceptance.

## Short answers to likely follow-ups

**Why not call it a PayPal fraud detector?** “The available data are public research data and generated examples, not PayPal transactions. I use the payment-risk domain to frame the prototype, but I do not claim company-level accuracy or production suitability.”

**What did you reproduce from the paper?** “I reproduced the time-aware evaluation principle on an available public benchmark. The original industrial stream and full experiment setting are not public, so this is partial reproduction, not a full replication.”

**How did you evaluate the agent?** “I used four fixed synthetic cases, measured required-tool calls, evidence anchors and safety wording, and recorded latency/tokens. One five-repeat run had routing and safety at 1.00. The original grounding score included checker false negatives, so I corrected punctuation normalization and source tracking, then re-scored the same 20 saved generations offline: 20/20 passed. That is not a fresh live-generation rerun. I also completed one three-role live smoke run, with all three checks passing.”

**What did you learn about fairness?** “The ULB dataset has no demographic fields, so its time-slice metrics are not protected-group fairness. I ran a separate methods exercise on the historical UCI German Credit data: the sex/status field was kept out of the model inputs and used to report selection, true-positive, and false-positive rates with Wilson intervals. That is not a PayPal fairness audit; it uses a small, old public sample and does not remove proxy effects.”

**What would you do next with a real team?** “Agree on approved data and labels with risk/compliance, define temporal holdouts and review costs, validate subgroup and safety behavior with sufficient support, then add monitoring, human approval, rollback, and an audit trail before any production path.”
