"""Compare the same Part B suite before and after ingesting Batch B."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from .ragops_metrics import numeric_delta


def compare(before: dict, after: dict) -> dict:
    for field in ("golden_sha256", "pairs_sha256", "seed"):
        if before[field] != after[field]:
            raise ValueError(f"Evaluation inputs differ in {field}")
    for report in (before, after):
        if len(report["runs"]) != 2:
            raise ValueError("Both inputs must have two completed runs")
    revisions = [report["corpus_manifest_sha256"] for report in (before, after)]
    if not all(revisions) or revisions[0] == revisions[1]:
        raise ValueError("Pass different --corpus-manifest inputs for Batch A and Batch A plus Batch B")
    configuration = [{key: value for key, value in report["configuration"].items()
                      if key != "collection"} for report in (before, after)]
    if configuration[0] != configuration[1]:
        raise ValueError("Keep runtime configuration fixed for the data drift experiment")
    comparisons = []
    for base, changed in zip(before["runs"], after["runs"], strict=True):
        rows = []
        for b, c in zip(base["questions"], changed["questions"], strict=True):
            if b["id"] != c["id"]:
                raise ValueError("Question IDs differ between corresponding runs")
            baseline_refs = [f"{ref['source']}:{ref['page']}" for ref in b["response"]["retrieved"]]
            changed_refs = [f"{ref['source']}:{ref['page']}" for ref in c["response"]["retrieved"]]
            if (baseline_refs != changed_refs or b["response"]["answer"] != c["response"]["answer"]
                    or b["response"]["answered_from_context"] != c["response"]["answered_from_context"]):
                rows.append({"id": b["id"], "before_pages": baseline_refs, "after_pages": changed_refs,
                             "before_answered": b["response"]["answered_from_context"],
                             "after_answered": c["response"]["answered_from_context"],
                             "before_request_id": b["response"]["request_id"],
                             "after_request_id": c["response"]["request_id"],
                             "retrieval_delta": numeric_delta(b.get("retrieval"), c.get("retrieval"))})
        comparisons.append({"before": base["metrics"], "after": changed["metrics"],
                            "delta": numeric_delta(base["metrics"], changed["metrics"]),
                            "changed_questions": rows})
    return {"before_corpus_sha256": revisions[0], "after_corpus_sha256": revisions[1],
            "pilot": any(report["pilot"] for report in (before, after)), "runs": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    now = datetime.now(UTC)
    out = args.out or (Path(__file__).resolve().parent / "results"
                       / f"drift-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
    try:
        if out.resolve() in {args.before.resolve(), args.after.resolve()}:
            raise ValueError("Output must be separate from the inputs")
        report = compare(*(json.loads(path.read_text(encoding="utf-8"))
                           for path in (args.before, args.after)))
        report["compared_at"] = now.isoformat()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Drift error: {error}", file=sys.stderr)
        return 2
    for number, run in enumerate(report["runs"], 1):
        print(f"Run {number}: {len(run['changed_questions'])} questions changed")
        for metric, value in run["delta"]["retrieval"]["clean"].items():
            print(f"  {metric} change: {value:+.4f}")
    print(f"Drift report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
