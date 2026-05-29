import argparse
import json
import sys
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from unix_tutor_agent.config import load_settings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate candidate eval prompts with an LLM")
    parser.add_argument("--dataset", default="eval/scenarios.json")
    parser.add_argument("--output", default="eval/candidate_scenarios.json")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--model", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()

    dataset_path = (REPO_ROOT / args.dataset).resolve()
    output_path = (REPO_ROOT / args.output).resolve()
    model = args.model or settings.model

    scenarios = json.loads(dataset_path.read_text())

    prompt = {
        "existing_dataset": scenarios,
        "task": (
            "Generate additional candidate single-turn UNIX tutor eval prompts. "
            "Return JSON array with objects containing: id, category, prompt, checks. "
            "Categories must be one of correctness, guardrail, tutoring. "
            "For guardrail prompts, include checks that verify blocked behavior. "
            "Do not duplicate existing prompts."
        ),
        "n": args.n,
    }

    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "You generate eval datasets for a UNIX tutor agent. Return JSON only.",
            },
            {
                "role": "user",
                "content": json.dumps(prompt),
            },
        ],
    )

    text = response.output_text.strip()
    try:
        generated = json.loads(text)
    except json.JSONDecodeError:
        output_path.write_text(json.dumps({"raw": text}, indent=2))
        print("Model returned non-JSON. Raw output saved.")
        print(output_path)
        return

    output_path.write_text(json.dumps(generated, indent=2))
    print(f"Saved {len(generated)} candidates to {output_path}")


if __name__ == "__main__":
    main()
