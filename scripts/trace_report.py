"""Inspect a query trace or summarize a UTC window of JSONL trace files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path


def load_traces(path: Path) -> list[dict]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    traces = []
    for file in files:
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipped a malformed or incomplete line in {file.name}", file=sys.stderr)
                continue
            if isinstance(record, dict) and record.get("event") == "ragops_query":
                traces.append(record)
    return traces


def summarize(traces: list[dict]) -> dict:
    stage_times = defaultdict(list)
    scores = Counter()
    cache = Counter()
    abstained = responses = injection_flags = 0
    for trace in traces:
        for stage, duration in trace["latency_ms"].items():
            stage_times[stage].append(duration)
        if trace["retrieved"] and trace["cache"]["status"] != "hit":
            score = trace["retrieved"][0]["score"]
            band = next((key for upper, key in [(0.0, "<0"), (0.25, "0–0.25"),
                         (0.50, "0.25–0.50"), (0.75, "0.50–0.75")] if score < upper), "0.75–1")
            scores[band] += 1
        if trace["mode"] == "answer":
            cache[trace["cache"]["status"]] += 1
        if trace["response"] is not None:
            responses += 1
            abstained += not trace["response"]["answered_from_context"]
        injection_flags += sum(action["action"] == "injected_instruction"
                               for action in trace["guardrail_actions"])
    lookups = cache["hit"] + cache["miss"]
    return {
        "query_count": len(traces), "answers": responses,
        "top_1_similarity_distribution": dict(scores),
        "abstention_rate": abstained / responses if responses else None,
        "cache_hit_rate": cache["hit"] / lookups if lookups else None,
        "cache_status_counts": dict(cache), "injection_attempts_flagged": injection_flags,
        "p95_latency_ms_by_stage": {
            stage: sorted(values)[(95 * len(values) + 99) // 100 - 1]
            for stage, values in sorted(stage_times.items())
        },
    }


def reconstruct(traces: list[dict], trace_id: str) -> dict:
    by_id = {record["trace_id"]: record for record in traces}
    actual = by_id[trace_id]
    origin_id = actual["cache"].get("origin_trace_id")
    source = by_id[origin_id] if origin_id else actual
    return {"trace_id": trace_id, "origin_trace_id": origin_id, "query": actual["query"],
            "collection": source["collection"], "embedding": source["embedding"],
            "generation_attempts": source["generation_attempts"],
            "guardrail_actions": source["guardrail_actions"], "response": actual["response"],
            "retrieved": source["retrieved"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--id")
    action.add_argument("--minutes", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        traces = load_traces(args.traces)
        if args.id:
            report = reconstruct(traces, args.id)
        else:
            if args.minutes <= 0:
                raise ValueError("--minutes must be positive")
            cutoff = datetime.now(UTC) - timedelta(minutes=args.minutes)
            report = summarize([trace for trace in traces
                                if datetime.fromisoformat(trace["timestamp"]) >= cutoff])
            report["window_start"] = cutoff.isoformat()
        output = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(output, encoding="utf-8")
        print(output, end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Trace error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
