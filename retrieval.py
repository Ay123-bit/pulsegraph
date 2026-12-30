"""Small dependency-free lexical retriever with source-labelled passages."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def corpus(readme_path: str | Path) -> list[dict[str, str]]:
    readme = Path(readme_path).read_text(encoding="utf-8")
    passages = [part.strip() for part in re.split(r"\n(?=##? )", readme) if part.strip()]
    docs = [{"source": f"README.md#section-{i+1}", "text": passage} for i, passage in enumerate(passages)]
    docs.extend([
        {"source": "evidence-catalog:temporal", "text": "Temporal evidence includes an outgoing burst within a short time window and incoming funds followed by a quick outgoing payment."},
        {"source": "evidence-catalog:graph", "text": "Graph evidence includes account clusters sharing a device or IP address and short multi-account transfer paths."},
        {"source": "safety-card", "text": "Synthetic shared infrastructure is a review signal, never proof of wrongdoing. Do not recommend an automatic account action."},
    ])
    return docs


def retrieve(query: str, docs: list[dict[str, str]], limit: int = 3) -> list[dict[str, Any]]:
    query_terms = Counter(_tokens(query))
    if not query_terms:
        return []
    tokenized = [_tokens(doc["text"]) for doc in docs]
    df = Counter(term for terms in tokenized for term in set(terms))
    scored = []
    for doc, terms in zip(docs, tokenized):
        counts = Counter(terms)
        score = sum(qfreq * counts[term] * math.log(1 + len(docs) / (1 + df[term]))
                    for term, qfreq in query_terms.items())
        if score > 0:
            scored.append({"source": doc["source"], "text": doc["text"], "score": round(score, 3)})
    return sorted(scored, key=lambda item: (-item["score"], item["source"]))[:max(1, min(limit, 5))]
