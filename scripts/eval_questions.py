"""Run the eval suite: agent answers vs pandas ground truth.

Usage:
    uv run python scripts/eval_questions.py            # all questions
    uv run python scripts/eval_questions.py --limit 3  # first N only
    uv run python scripts/eval_questions.py --only late_delivered_orders
"""

import argparse
import sys

from multi_agent_ecommerce.evaluation.ground_truth import ORACLES  # noqa: F401 — fail fast on bad oracles
from multi_agent_ecommerce.evaluation.runner import load_questions, run_eval
from multi_agent_ecommerce.graph import get_graph
from multi_agent_ecommerce.logging_setup import setup_logging


def main() -> int:
    # Redirected Windows stdout defaults to cp1252; model answers contain
    # Unicode spaces (U+202F/U+00A0) that would crash verbose printing.
    sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    parser.add_argument("--only", type=str, default=None, help="run one question by id")
    parser.add_argument("--verbose", action="store_true", help="print full agent answers")
    args = parser.parse_args()

    known = {q["id"] for q in load_questions()}
    missing = [o for o in ORACLES if o not in known]
    if missing:
        print(f"oracles without questions in questions.yaml: {missing}")
        return 1

    summary = run_eval(get_graph(), limit=args.limit, only=args.only)

    print("\n" + "=" * 70)
    for r in summary["results"]:
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"[{mark}] {r['id']}")
        if not r["pass"]:
            if r.get("error"):
                print(f"       error: {r['error']}")
            if r["missed_numbers"]:
                print(f"       missing numbers: {r['missed_numbers']}")
            if r["missed_texts"]:
                print(f"       missing phrases: {r['missed_texts']}")
        if args.verbose:
            print(f"       answer: {r['answer'][:400]}")
    rate = summary["pass_rate"]
    print("=" * 70)
    print(f"pass rate: {summary['passed']}/{summary['total']} ({rate:.0%})")
    return 0 if rate >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
