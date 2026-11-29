"""Label answers whose full text is a verbatim quotation from cited evidence."""

import argparse
import json
from pathlib import Path

from .run_ragops_eval import answer_review_key


def verify(report: dict) -> dict:
    if report["configuration"].get("prompt_template") != "evidence-proof":
        raise ValueError("Use an evidence-proof evaluation report")
    labels = {}
    for run in report["runs"]:
        for row in run["questions"]:
            answer = row["response"]
            if not answer["answered_from_context"]:
                continue
            citations = {(item["source"], item["section"], item["page"]) for item in answer["citations"]}
            quote = " ".join(answer["answer"].split())
            for passage in row["evidence"]["passages"]:
                ref = (passage["source"], passage["section"], passage["page"])
                if quote and ref in citations and quote in " ".join(passage["text"].split()):
                    labels[answer_review_key(row)] = {
                        "supported": True,
                        "reviewer": "Verbatim evidence verifier",
                        "reason": f"The full answer appears in the cited passage {ref[0]}, page {ref[2]}.",
                    }
                    break
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.out.resolve() == args.report.resolve():
            raise ValueError("Choose an output path separate from the report")
        report = json.loads(args.report.read_text(encoding="utf-8"))
        labels = verify(report)
        expected = report["faithfulness_review_items"]
        args.out.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Verified {len(labels)} of {len(expected)} distinct claim-bearing answers.")
    for key in sorted(expected.keys() - labels.keys()):
        print(f"Review required: {expected[key]['id']} {key}")
    return int(labels.keys() != expected.keys())


if __name__ == "__main__":
    raise SystemExit(main())
