from __future__ import annotations

import argparse
import json

from pulsegraph import evaluate, generate_synthetic_cases, investigate, score_transaction


def main() -> None:
    parser = argparse.ArgumentParser(description="PulseGraph synthetic payment-risk demo")
    parser.add_argument("command", choices=("demo", "evaluate", "investigate", "help"))
    parser.add_argument("transaction_id", nargs="?", help="transaction ID for investigate")
    args = parser.parse_args()

    if args.command == "help":
        parser.print_help()
        return

    cases = generate_synthetic_cases()
    if args.command == "evaluate":
        print(json.dumps(evaluate(cases), indent=2))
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
