"""CLI for Agent Eval Inter-Rater Kappa."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import InterRaterAgreementAnalyzer


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Cohen's & Fleiss' kappa across LLM judges and human raters")
    parser.add_argument("--input-json", help="Path to JSON object mapping rater names to annotation arrays")
    parser.add_argument("--weights", choices=["linear", "quadratic"], help="Optional ordinal weight scheme")
    args = parser.parse_args(argv)

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            annotations = json.load(fh)
    else:
        annotations = {
            "gpt4o_judge": ["pass", "pass", "fail", "pass", "fail", "pass", "fail", "pass"],
            "claude_judge": ["pass", "pass", "fail", "fail", "fail", "pass", "fail", "pass"],
            "human_expert": ["pass", "pass", "fail", "pass", "fail", "pass", "fail", "pass"],
        }

    report = InterRaterAgreementAnalyzer().analyze_judges(annotations, weights=args.weights)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
