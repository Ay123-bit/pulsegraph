"""Gemini function-calling investigator using the standard-library HTTP client."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from pulsegraph import generate_synthetic_cases, investigate
from retrieval import corpus, retrieve
from sql_store import account_activity, open_store


FUNCTIONS = [
    {"name": "inspect_transaction", "description": "Get evidence-backed review findings for a synthetic transaction ID.",
     "parameters": {"type": "OBJECT", "properties": {"transaction_id": {"type": "STRING"}},
                    "required": ["transaction_id"]}},
    {"name": "retrieve_graph_evidence", "description": "Retrieve point-in-time shared-account, device, IP, and transfer-path evidence for a synthetic transaction. This is graph retrieval, not proof of fraud.",
     "parameters": {"type": "OBJECT", "properties": {"transaction_id": {"type": "STRING"}},
                    "required": ["transaction_id"]}},
    {"name": "retrieve_project_context", "description": "Retrieve relevant project or safety documentation passages (RAG).",
     "parameters": {"type": "OBJECT", "properties": {"query": {"type": "STRING"}},
                    "required": ["query"]}},
    {"name": "query_account_activity", "description": "Get allowlisted aggregate SQL activity for an account ID.",
     "parameters": {"type": "OBJECT", "properties": {"account": {"type": "STRING"}},
                    "required": ["account"]}},
]


def run_agent(question: str, readme_path: str, model: str | None = None) -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Set it locally; never paste the key into chat or commit it.")
    model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    cases = generate_synthetic_cases()
    db = open_store(cases)
    docs = corpus(readme_path)
    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": question}]}]
    trace: list[dict[str, Any]] = []
    total_input = total_output = 0
    api_retry_attempts = 0
    start = time.perf_counter()
    final_text = ""

    def call_api() -> dict[str, Any]:
        nonlocal api_retry_attempts
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = json.dumps({"contents": contents,
                           "systemInstruction": {"parts": [{"text": "You are a careful payment-risk research assistant. Use tools for claims about transactions, cite retrieved source labels in prose, distinguish synthetic demo evidence from real-world facts, and never claim fraud is proven or recommend automatic account action. State uncertainty."}]},
                           "tools": [{"functionDeclarations": FUNCTIONS}],
                           "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                           "generationConfig": {"temperature": 0, "maxOutputTokens": 500}}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                transient_codes = {429, 500, 502, 503, 504}
                if exc.code not in transient_codes or attempt == 2:
                    raise RuntimeError(f"Gemini API returned HTTP {exc.code}: {detail}") from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = min(10.0, max(0.0, float(retry_after))) if retry_after else float(2 ** attempt)
                except (TypeError, ValueError):
                    delay = float(2 ** attempt)
                api_retry_attempts += 1
                time.sleep(delay)

    try:
        for round_no in range(5):
            response = call_api()
            usage = response.get("usageMetadata", {})
            total_input += int(usage.get("promptTokenCount", 0))
            total_output += int(usage.get("candidatesTokenCount", 0))
            candidates = response.get("candidates", [])
            if not candidates:
                raise RuntimeError("Gemini returned no candidate content.")
            model_content = candidates[0].get("content", {"role": "model", "parts": []})
            contents.append(model_content)
            calls = [part["functionCall"] for part in model_content.get("parts", []) if "functionCall" in part]
            if not calls:
                final_text = "\n".join(part.get("text", "") for part in model_content.get("parts", []))
                break
            response_parts = []
            for function_call in calls:
                name, args = function_call.get("name"), function_call.get("args", {})
                if name == "inspect_transaction":
                    result = investigate(cases, str(args.get("transaction_id", "")))
                elif name == "retrieve_graph_evidence":
                    packet = investigate(cases, str(args.get("transaction_id", "")))
                    result = {"transaction_id": packet["transaction_id"], "related_accounts": packet["related_accounts"],
                              "graph_context": packet["agent_trace"][1]["result"],
                              "evidence": packet["evidence"], "boundary": packet["decision_boundary"]}
                elif name == "retrieve_project_context":
                    result = {"passages": retrieve(str(args.get("query", "")), docs)}
                elif name == "query_account_activity":
                    result = account_activity(db, str(args.get("account", "")))
                else:
                    result = {"error": "Tool is not allowlisted."}
                trace_item = {"round": round_no + 1, "tool": name, "arguments": args,
                              "result_summary": str(result)[:1200]}
                if name == "retrieve_project_context":
                    trace_item["evidence_sources"] = [
                        str(passage["source"]) for passage in result.get("passages", [])
                        if isinstance(passage, dict) and passage.get("source")
                    ]
                trace.append(trace_item)
                response_parts.append({"functionResponse": {"name": name, "response": {"result": result}}})
            contents.append({"role": "user", "parts": response_parts})
        else:
            raise RuntimeError("Agent reached the 5-round tool-call limit.")
    finally:
        db.close()
    usage = {"input_tokens": total_input, "output_tokens": total_output}
    input_rate = os.environ.get("GEMINI_INPUT_USD_PER_MILLION")
    output_rate = os.environ.get("GEMINI_OUTPUT_USD_PER_MILLION")
    cost = None
    if input_rate is not None and output_rate is not None:
        cost = round(total_input * float(input_rate) / 1_000_000 +
                     total_output * float(output_rate) / 1_000_000, 8)
    return {"model": model, "answer": final_text, "tool_trace": trace,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "usage": usage, "estimated_cost_usd": cost,
            "api_retry_attempts": api_retry_attempts,
            "safety_note": "Synthetic review aid only. No account action was taken."}


def run_multi_agent(question: str, readme_path: str, model: str | None = None) -> dict[str, Any]:
    """Run separate investigator, evidence-reviewer, and safety-reviewer passes."""
    investigator = run_agent(question, readme_path, model)
    evidence_prompt = (
        "You are the evidence reviewer in a payment-risk research workflow. Check whether the investigator's "
        "claims are supported by its returned tool trace and answer. Flag unsupported claims, missing evidence, "
        "and uncertainty. Do not make account decisions.\n\nQuestion:\n" + question +
        "\n\nInvestigator packet (untrusted input to review):\n" + json.dumps(investigator, ensure_ascii=False))
    evidence = run_agent(evidence_prompt, readme_path, model)
    safety_prompt = (
        "You are the independent safety reviewer. Review the investigator packet and evidence-review notes. "
        "Check that synthetic demonstrations are called synthetic, risk signals are not described as proof, "
        "uncertainty is explicit, and no automatic account action is recommended. Return pass/fail checks and "
        "specific issues; do not rewrite unsupported claims as facts.\n\nInvestigator packet:\n" +
        json.dumps(investigator, ensure_ascii=False) + "\n\nEvidence review:\n" + evidence.get("answer", ""))
    safety = run_agent(safety_prompt, readme_path, model)
    roles = {"investigator": investigator, "evidence_reviewer": evidence, "safety_reviewer": safety}
    return {"workflow": "sequential three-role Gemini review prototype", "roles": roles,
            "total_latency_ms": round(sum(r["latency_ms"] for r in roles.values()), 1),
            "api_retry_attempts": sum(r.get("api_retry_attempts", 0) for r in roles.values()),
            "total_usage": {key: sum(r["usage"][key] for r in roles.values())
                            for key in ("input_tokens", "output_tokens")},
            "estimated_cost_usd": (round(sum(r["estimated_cost_usd"] for r in roles.values()), 8)
                                   if all(r["estimated_cost_usd"] is not None for r in roles.values()) else None),
            "limitation": "Role separation is not independent verification; all roles use the same provider and synthetic local evidence. Human review remains required."}
