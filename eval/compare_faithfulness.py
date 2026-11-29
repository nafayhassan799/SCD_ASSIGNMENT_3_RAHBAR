"""Compare independent human labels with a saved faithfulness judge."""

import argparse
import json
from pathlib import Path

from .run_ragops_eval import load_reviews


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--human-labels", required=True, type=Path)
    args = parser.parse_args()
    try:
        reviewed = json.loads(args.result.read_text(encoding="utf-8"))
        items = reviewed["faithfulness_review_items"]
        human = load_reviews(args.human_labels)
        if len(human) < 8:
            raise ValueError("Provide labels for at least eight distinct answers")
        disagreements = []
        for key, label in human.items():
            item = items.get(key)
            judge = item.get("review") if item else None
            if not judge or type(judge.get("supported")) is not bool:
                raise ValueError(f"No saved judge label for {key}")
            if label["reviewer"].strip().casefold() == judge["reviewer"].strip().casefold():
                raise ValueError(f"Use an independent human reviewer for {key}")
            if label["supported"] != judge["supported"]:
                disagreements.append({"question_id": item["id"], "review_key": key})
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))

    agreed = len(human) - len(disagreements)
    print(json.dumps({"reviewed": len(human), "agreed": agreed,
                      "agreement": agreed / len(human), "disagreements": disagreements}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
