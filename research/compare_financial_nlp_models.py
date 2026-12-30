"""Compare local fine-tuned DistilBERT with a Gemini model on the same text set.

Uses a small deterministic slice of the Financial PhraseBank held-out split.
The local model is open-weight; Gemini is a commercial API. Supply current
per-million-token prices yourself because provider pricing/model availability
changes. Never send private transaction text to the remote model.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# This is a PyTorch-only comparison. Avoid importing an installed TensorFlow
# backend through Transformers, which can emit irrelevant oneDNN startup logs.
os.environ.setdefault("USE_TF", "0")

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", default="research/financial_nlp_model")
    parser.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    parser.add_argument("--output", default="research/nlp_model_comparison.json")
    args = parser.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in this PowerShell session; never save it in a file or Git.")
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")
    heldout = load_dataset("takala/financial_phrasebank", "sentences_allagree",
                           trust_remote_code=True)["train"].train_test_split(
        test_size=.2, seed=17, stratify_by_column="label")["test"]
    indices = np.random.default_rng(17).choice(len(heldout), size=min(args.samples, len(heldout)), replace=False)
    examples = [heldout[int(i)] for i in indices]
    tokenizer = AutoTokenizer.from_pretrained(args.local_model)
    local = AutoModelForSequenceClassification.from_pretrained(args.local_model)
    local.eval()
    texts = [row["sentence"] for row in examples]
    batch = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    started = time.perf_counter()
    with torch.no_grad(): local_pred = local(**batch).logits.argmax(dim=-1).tolist()
    local_latency = (time.perf_counter() - started) * 1000

    remote_pred: list[int] = []
    latencies: list[float] = []
    input_tokens = output_tokens = 0
    for sentence in texts:
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text":
            "Classify this financial news sentence sentiment. Return only JSON with one key label and a value of negative, neutral, or positive. Sentence: " + sentence}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 40}}).encode()
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{args.gemini_model}:generateContent",
            data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=60) as response: payload = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise SystemExit(f"Gemini HTTP {exc.code}: {detail}") from exc
        latencies.append((time.perf_counter() - started) * 1000)
        usage = payload.get("usageMetadata", {})
        input_tokens += int(usage.get("promptTokenCount", 0)); output_tokens += int(usage.get("candidatesTokenCount", 0))
        text = "".join(part.get("text", "") for part in payload["candidates"][0]["content"].get("parts", []))
        label = json.loads(text).get("label", "").strip().lower()
        if label not in {"negative", "neutral", "positive"}:
            raise SystemExit(f"Unexpected label response: {text[:100]}")
        remote_pred.append({"negative": 0, "neutral": 1, "positive": 2}[label])

    truth = [int(row["label"]) for row in examples]
    local_metrics = {"accuracy": float(accuracy_score(truth, local_pred)),
                     "macro_f1": float(f1_score(truth, local_pred, average="macro")),
                     "total_inference_ms": round(local_latency, 2),
                     "mean_inference_ms_per_sentence": round(local_latency / len(examples), 2)}
    remote_metrics = {"accuracy": float(accuracy_score(truth, remote_pred)),
                      "macro_f1": float(f1_score(truth, remote_pred, average="macro")),
                      "latency_ms_p50": round(float(np.median(latencies)), 1),
                      "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1),
                      "input_tokens": input_tokens, "output_tokens": output_tokens}
    if args.input_usd_per_million is not None and args.output_usd_per_million is not None:
        remote_metrics["estimated_cost_usd"] = round(input_tokens * args.input_usd_per_million / 1_000_000 +
                                                      output_tokens * args.output_usd_per_million / 1_000_000, 8)
        remote_metrics["price_rates_usd_per_million"] = {"input": args.input_usd_per_million,
                                                          "output": args.output_usd_per_million}
    result = {"dataset": "Financial PhraseBank sentences_allagree held-out split; seed 17",
              "samples": len(examples), "classes": ["negative", "neutral", "positive"],
              "open_weight_model": {"path": args.local_model, **local_metrics},
              "commercial_model": {"provider": "Gemini API", "model": args.gemini_model, **remote_metrics},
              "caveat": "Small financial-sentiment comparison, not a fraud task. Latency is measured on one machine/network. Dollar cost is omitted unless current rates are explicitly supplied."}
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
