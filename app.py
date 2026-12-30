from __future__ import annotations

import argparse
import json
from pathlib import Path

from pulsegraph import (benchmark, evaluate, generate_synthetic_cases, investigate,
                        score_transaction, walk_forward_benchmark)
from sql_store import account_activity, dataset_profile, open_store


def main() -> None:
    parser = argparse.ArgumentParser(description="PulseGraph payment-risk research prototype")
    parser.add_argument("command", choices=("demo", "evaluate", "benchmark", "walk-forward", "agent-evaluate", "agent-compare", "multi-agent-evaluate", "sql-report", "ask", "multi-agent", "investigate", "help"))
    parser.add_argument("transaction_id", nargs="?", help="transaction ID for investigate")
    parser.add_argument("--question", nargs="+", help="question for the Gemini tool-using RAG agent")
    parser.add_argument("--account", help="account ID for the SQL report")
    parser.add_argument("--model", help="Gemini model ID for ask, agent-evaluate, or multi-agent")
    parser.add_argument("--models", nargs="+", help="Gemini model IDs for a same-suite comparison")
    parser.add_argument("--repeat", type=int, default=1,
                        help="number of repetitions for agent-evaluate/agent-compare (each repetition makes four API calls)")
    args = parser.parse_args()

    if args.command == "help":
        parser.print_help()
        return

    cases = generate_synthetic_cases()
    if args.command == "evaluate":
        print(json.dumps(evaluate(cases), indent=2))
        return

    if args.command == "benchmark":
        print(json.dumps(benchmark(cases), indent=2))
        return

    if args.command == "walk-forward":
        print(json.dumps(walk_forward_benchmark(cases), indent=2))
        return

    if args.command == "agent-evaluate":
        from agent_evaluate import evaluate_agent
        if args.repeat < 1:
            parser.error("--repeat must be at least 1")
        try:
            print(json.dumps(evaluate_agent(str(Path(__file__).with_name("README.md")),
                                            model=args.model, repeat=args.repeat), indent=2))
        except RuntimeError as exc:
            parser.error(str(exc))
        return

    if args.command == "agent-compare":
        if not args.models or len(args.models) < 2:
            parser.error("agent-compare requires --models followed by at least two Gemini model IDs")
        if args.repeat < 1:
            parser.error("--repeat must be at least 1")
        from agent_evaluate import evaluate_agent
        try:
            comparison = {model: evaluate_agent(str(Path(__file__).with_name("README.md")),
                                                model=model, repeat=args.repeat)
                          for model in args.models}
        except RuntimeError as exc:
            parser.error(str(exc))
        print(json.dumps(comparison, indent=2))
        return

    if args.command == "multi-agent-evaluate":
        from agent_evaluate import evaluate_multi_agent
        try:
            print(json.dumps(evaluate_multi_agent(str(Path(__file__).with_name("README.md")),
                                                  model=args.model), indent=2))
        except RuntimeError as exc:
            parser.error(str(exc))
        return

    if args.command == "sql-report":
        db = open_store(cases)
        try:
            report = {"dataset": dataset_profile(db)}
            if args.account:
                report["account_activity"] = account_activity(db, args.account)
            print(json.dumps(report, indent=2))
        finally:
            db.close()
        return

    if args.command == "ask":
        if not args.question:
            parser.error("ask requires --question followed by your question")
        from gemini_agent import run_agent
        try:
            result = run_agent(" ".join(args.question), str(Path(__file__).with_name("README.md")), model=args.model)
        except RuntimeError as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return

    if args.command == "multi-agent":
        if not args.question:
            parser.error("multi-agent requires --question followed by your question")
        from gemini_agent import run_multi_agent
        try:
            result = run_multi_agent(" ".join(args.question), str(Path(__file__).with_name("README.md")), model=args.model)
        except RuntimeError as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return

    if args.command == "investigate":
        if not args.transaction_id:
            parser.error("investigate requires a transaction ID, for example TX-0042")
        result = investigate(cases, args.transaction_id)
        print(json.dumps(result, indent=2))
        return

    report = evaluate(cases)
    sample = max((row for row in cases if row["label"] == 1),
                 key=lambda row: score_transaction(cases, row)["risk_score"])
    packet = investigate(cases, sample["transaction_id"])
    print("PulseGraph | synthetic demo only\n")
    print("Evaluation")
    print(json.dumps(report, indent=2))
    print("\nExample investigation")
    print(json.dumps(packet, indent=2))


if __name__ == "__main__":
    main()
