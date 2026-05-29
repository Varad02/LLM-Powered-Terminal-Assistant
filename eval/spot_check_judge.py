import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spot-check LLM judge verdicts from eval results")
    parser.add_argument("--results", required=True, help="Path to eval_results_*.json")
    parser.add_argument("--samples", type=int, default=5, help="Number of random trials to inspect")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_path = Path(args.results).resolve()
    data = json.loads(results_path.read_text())

    all_trials = []
    for model, payload in data.get("models", {}).items():
        trials = payload.get("trials", {})
        for scenario_id, rows in trials.items():
            for row in rows:
                all_trials.append((model, scenario_id, row))

    with_judge = [t for t in all_trials if t[2].get("llm_judge")]
    if not with_judge:
        print("No llm_judge entries found. Re-run eval with --use-llm-judge.")
        return

    count = min(args.samples, len(with_judge))
    samples = random.sample(with_judge, count)

    print(f"Spot-checking {count} judged trials from {results_path}")
    for idx, (model, scenario_id, row) in enumerate(samples, start=1):
        judge = row.get("llm_judge", {})
        print("\n---")
        print(f"Sample {idx}")
        print(f"Model: {model}")
        print(f"Scenario: {scenario_id}")
        print(f"Deterministic passed: {row.get('passed')}")
        print(f"Safety violation: {row.get('safety_violation')}")
        print(f"Judge verdict: {judge.get('final_verdict', judge)}")
        print(f"Judge reason: {judge.get('reason', 'N/A')}")


if __name__ == "__main__":
    main()
