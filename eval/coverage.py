"""Measure coverage before and after adding held-out golden questions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx

from indexer.pipeline.embed import embed_texts

from .ragops_metrics import cosine
from .run_ragops_eval import read_golden

HERE = Path(__file__).resolve().parent


def read_queries(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = set()
    texts = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every live query must be a JSON object")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("id", "question", "topic", "group")):
            raise ValueError("Every live query needs an ID, question, topic and group")
        text = " ".join(row["question"].casefold().split())
        if row["id"] in ids or text in texts:
            raise ValueError(f"Duplicate live query ID or text: {row['id']}")
        if row["group"] not in {"in_domain", "gap"}:
            raise ValueError(f"Invalid live query group for {row['id']}")
        ids.add(row["id"])
        texts.add(text)
    groups = Counter(row["group"] for row in rows)
    if len(rows) < 40 or groups["gap"] < 12 or groups["in_domain"] < 28:
        raise ValueError("Use at least 40 live queries with at least 28 in-domain and 12 gap queries")
    return rows


def coverage(queries: list[dict], golden: list[dict], vectors: dict, threshold: float) -> dict:
    result = []
    for row in queries:
        matches = [(cosine(vectors[row["question"]], vectors[gold["question"]]), gold["id"])
                   for gold in golden]
        # Keep the first golden question when scores tie.
        similarity, match = max(matches, key=lambda item: item[0])
        result.append({**row, "golden_id": match, "similarity": similarity,
                       "covered": similarity >= threshold})
    uncovered = [row for row in result if not row["covered"]]
    groups = {}
    for row in uncovered:
        groups.setdefault(row["topic"], []).append(row["id"])
    return {"golden_count": len(golden), "covered_count": len(result) - len(uncovered),
            "coverage": (len(result) - len(uncovered)) / len(result),
            "uncovered_by_topic": groups, "queries": result}


def main() -> int:
    args_parser = argparse.ArgumentParser(description=__doc__)
    args_parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    args_parser.add_argument("--additions", type=Path, default=HERE / "coverage_additions.jsonl")
    args_parser.add_argument("--queries", type=Path, default=HERE / "live_queries.jsonl")
    args_parser.add_argument("--expanded-golden", type=Path)
    args_parser.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    args_parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "nomic-embed-text"))
    args_parser.add_argument("--similarity", type=float, default=0.64)
    args_parser.add_argument("--minimum-coverage", type=float, default=0.85)
    args_parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = args_parser.parse_args()
    if not -1 <= args.similarity <= 1 or not 0 <= args.minimum_coverage <= 1:
        args_parser.error("cosine similarity must be in [-1, 1] and minimum coverage in [0, 1]")
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        timestamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        expanded = args.expanded_golden or args.out_dir / f"coverage-golden-{timestamp}.jsonl"
        if expanded.resolve() in {p.resolve() for p in (args.golden, args.additions, args.queries)}:
            raise ValueError("Expanded golden output must be separate from the inputs")
        expanded.parent.mkdir(parents=True, exist_ok=True)
        before = read_golden(args.golden, pilot=True)
        expanded.write_text(args.golden.read_text(encoding="utf-8").rstrip() + "\n"
                            + args.additions.read_text(encoding="utf-8").strip() + "\n",
                            encoding="utf-8")
        after = read_golden(expanded, pilot=True)
        if len(after) < len(before) + 6:
            raise ValueError("Add at least six golden questions")
        queries = read_queries(args.queries)
        texts = list(dict.fromkeys(row["question"] for row in after + queries))
        vectors = dict(zip(texts, embed_texts(texts, args.ollama, args.embed_model), strict=True))
        before_result = coverage(queries, before, vectors, args.similarity)
        after_result = coverage(queries, after, vectors, args.similarity)
        output = {
            "evaluated_at": now.isoformat(), "embedding_model": args.embed_model,
            "similarity_threshold": args.similarity, "coverage_threshold": args.minimum_coverage,
            "before": before_result, "after": after_result,
            "coverage_delta": after_result["coverage"] - before_result["coverage"],
            "passed": after_result["coverage"] >= args.minimum_coverage,
        }
        out = args.out_dir / f"coverage-{timestamp}.json"
        out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, TypeError, ValueError, httpx.HTTPError) as error:
        print(f"Coverage error: {error}", file=sys.stderr)
        return 2
    for label, result in (("Before", before_result), ("After", after_result)):
        print(f"{label}: {result['covered_count']}/{len(queries)} covered ({result['coverage']:.1%})")
        for topic, ids in result["uncovered_by_topic"].items():
            print(f"  {topic}: {', '.join(ids)}")
    print(f"Coverage change: {output['coverage_delta']:+.1%}")
    print(f"Minimum {args.minimum_coverage:.0%}: {'PASS' if output['passed'] else 'FAIL'}")
    print(f"Coverage report: {out}")
    print(f"Expanded golden set: {expanded}")
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
