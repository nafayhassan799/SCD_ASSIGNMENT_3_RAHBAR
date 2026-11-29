"""Compare two Assignment 3 evaluations for the top-k experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from .ragops_metrics import numeric_delta

HERE = Path(__file__).resolve().parent
DEFAULT_THRESHOLDS = HERE.parent / "k8s" / "release-gate" / "release_thresholds.json"
FRACTION_THRESHOLDS = {
    "max_recall_at_5_drop",
    "min_faithfulness",
    "max_abstention_correctness_drop",
    "max_answerable_response_rate_drop",
    "min_citation_validity",
}
LATENCY_THRESHOLD = "max_p95_latency_multiplier"
INPUT_HASHES = ("golden_sha256", "pairs_sha256", "corpus_manifest_sha256", "timing_chunks_sha256")
RUNTIME_FIELDS = {
    "collection", "retriever", "provider", "embedding_model", "generator_model",
    "generator_seed", "temperature", "top_k", "relevance_floor",
}
EMBEDDING_BOUNDS = {
    "paraphrase_mean_cosine": (-1, 1),
    "unrelated_mean_cosine": (-1, 1),
    "cosine_gap": (-2, 2),
    "embedding_ms_per_chunk": (0, math.inf),
    "repeat_max_absolute_difference": (0, math.inf),
}
RANKING_FIELDS = ("recall_at_3", "recall_at_5", "mrr", "ndcg_at_5")
ANSWER_FIELDS = ("abstention_correctness", "answerable_response_rate", "citation_validity", "faithfulness")
COUNT_FIELDS = ("answers_with_claims", "faithfulness_reviewed", "pipeline_errors")


def read_object(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return obj, hashlib.sha256(raw).hexdigest()


def number(value: object, name: str, minimum: float = 0.0,
           maximum: float = math.inf) -> float:
    if (type(value) not in (float, int) or not math.isfinite(value)
            or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return value


def validate_thresholds(thresholds: dict) -> None:
    expected = FRACTION_THRESHOLDS | {LATENCY_THRESHOLD}
    if thresholds.keys() != expected:
        raise ValueError("Threshold keys differ from the schema. "
                         f"Missing: {sorted(expected - thresholds.keys())}; "
                         f"unknown: {sorted(thresholds.keys() - expected)}")
    for key in sorted(FRACTION_THRESHOLDS):
        number(thresholds[key], key, maximum=1.0)
    if number(thresholds[LATENCY_THRESHOLD], LATENCY_THRESHOLD) == 0:
        raise ValueError(f"{LATENCY_THRESHOLD} must be positive")


def validate_report(report: dict, label: str) -> None:
    if (report.get("schema_version") != 1 or report.get("pilot") is not False
            or report.get("status") != "complete"):
        raise ValueError(f"{label} must be a completed, non-pilot Part B report")
    if report.get("golden_review_pending"):
        raise ValueError(f"{label} still needs the manual golden question reviews")
    if type(report.get("seed")) is not int:
        raise ValueError(f"{label} is missing the seed")
    for key in INPUT_HASHES:
        value = report.get(key)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"{label} is missing {key}")

    config = report["configuration"]
    if not isinstance(config, dict) or RUNTIME_FIELDS - config.keys():
        raise ValueError(f"{label} is missing runtime configuration")
    if (config["provider"] != "ollama" or config["retriever"] != "chroma"
            or config["generator_seed"] != report["seed"]):
        raise ValueError(f"{label} must use Chroma and Ollama with the recorded seed")
    if type(config["top_k"]) is not int or config["top_k"] < 1:
        raise ValueError(f"{label} must have a positive integer top_k")
    for key in ("collection", "embedding_model", "generator_model"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{label} has no {key}")
    number(config["temperature"], f"{label} temperature")
    number(config["relevance_floor"], f"{label} relevance_floor", -1, 1)

    runs = report["runs"]
    if not isinstance(runs, list) or len(runs) != 2:
        raise ValueError(f"{label} must have two runs")
    for index, run in enumerate(runs, start=1):
        metrics = run["metrics"]
        prefix = f"{label} run {index}"
        for key, (low, high) in EMBEDDING_BOUNDS.items():
            number(metrics["embedding"][key], f"{prefix} {key}", low, high)
        for group in ("clean", "noisy", "noise_delta"):
            for key in RANKING_FIELDS:
                number(metrics["retrieval"][group][key], f"{prefix} {group} {key}",
                       -1 if group == "noise_delta" else 0, 1)
        answers = metrics["answers"]
        for key in ANSWER_FIELDS:
            if answers[key] is None and key in ("citation_validity", "faithfulness"):
                continue
            number(answers[key], f"{prefix} {key}", maximum=1.0)
        for key in COUNT_FIELDS:
            if type(answers[key]) is not int or answers[key] < 0:
                raise ValueError(f"{prefix} {key} must be a nonnegative integer")
        p50 = number(answers["latency_p50_ms"], f"{prefix} latency_p50_ms")
        p95 = number(answers["latency_p95_ms"], f"{prefix} latency_p95_ms")
        if p95 == 0 or p95 < p50:
            raise ValueError(f"{prefix} has invalid latency percentiles")


def compare_inputs(baseline: dict, candidate: dict) -> str:
    for key in (*INPUT_HASHES, "seed"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Baseline and candidate differ in {key}")
    base_config = {"prompt_template": "standard", **baseline["configuration"]}
    candidate_config = {"prompt_template": "standard", **candidate["configuration"]}
    changes = [field for field in ("top_k", "prompt_template")
               if base_config[field] != candidate_config[field]]
    if len(changes) != 1:
        raise ValueError("Candidate must change exactly one of top_k or prompt_template")
    if base_config["collection"] == candidate_config["collection"]:
        raise ValueError("Candidate must have a separate collection")
    fields = (base_config.keys() | candidate_config.keys()) - {changes[0], "collection"}
    unexpected = sorted(key for key in fields
                        if key not in base_config or key not in candidate_config
                        or base_config[key] != candidate_config[key])
    if unexpected:
        raise ValueError(f"Unexpected runtime differences beyond top_k and collection: {unexpected}")
    return changes[0]


def minimum(metric: str, observed: float | None, required: float) -> dict:
    return {"metric": metric, "comparison": "at_least", "value": observed, "threshold": required,
            "pass": observed is not None and observed >= required - 1e-12}


def review_complete(answers: dict) -> bool:
    return (answers["faithfulness"] is not None
            and answers["faithfulness_reviewed"] == answers["answers_with_claims"] > 0)


def compare_run(baseline: dict, candidate: dict, thresholds: dict) -> dict:
    base = baseline["answers"]
    test = candidate["answers"]
    baseline_recall = baseline["retrieval"]["clean"]["recall_at_5"]
    latency_limit = base["latency_p95_ms"] * thresholds[LATENCY_THRESHOLD]
    checks = [
        minimum("recall_at_5", candidate["retrieval"]["clean"]["recall_at_5"],
                max(0, baseline_recall - thresholds["max_recall_at_5_drop"])),
        minimum("faithfulness", test["faithfulness"], thresholds["min_faithfulness"]),
        minimum("abstention_correctness", test["abstention_correctness"],
                max(0, base["abstention_correctness"] - thresholds["max_abstention_correctness_drop"])),
        minimum("answerable_response_rate", test["answerable_response_rate"],
                max(0, base["answerable_response_rate"] - thresholds["max_answerable_response_rate_drop"])),
        minimum("citation_validity", test["citation_validity"], thresholds["min_citation_validity"]),
        {"metric": "latency_p95_ms", "comparison": "at_most", "value": test["latency_p95_ms"],
         "threshold": latency_limit, "pass": test["latency_p95_ms"] <= latency_limit + 1e-12},
    ]
    for run_label, answers in (("baseline", base), ("candidate", test)):
        checks.extend([
            {"metric": f"{run_label}_faithfulness_review", "comparison": "complete",
             "value": answers["faithfulness_reviewed"], "threshold": answers["answers_with_claims"],
             "pass": review_complete(answers)},
            {"metric": f"{run_label}_pipeline_errors", "comparison": "at_most",
             "value": answers["pipeline_errors"], "threshold": 0, "pass": answers["pipeline_errors"] == 0},
        ])
    return {"baseline": baseline, "candidate": candidate, "delta": numeric_delta(baseline, candidate),
            "checks": checks, "pass": all(check["pass"] for check in checks)}


def evaluate_gate(baseline: dict, candidate: dict, thresholds: dict) -> dict:
    validate_thresholds(thresholds)
    validate_report(baseline, "Baseline")
    validate_report(candidate, "Candidate")
    changed_parameter = compare_inputs(baseline, candidate)
    comparisons = [
        compare_run(base["metrics"], test["metrics"], thresholds)
        for base, test in zip(baseline["runs"], candidate["runs"], strict=True)
    ]
    return {
        "schema_version": 1,
        "decision": "release" if all(run["pass"] for run in comparisons) else "reject",
        "changed_parameter": changed_parameter,
        "baseline_configuration": baseline["configuration"],
        "candidate_configuration": candidate["configuration"],
        "input_hashes": {key: baseline[key] for key in INPUT_HASHES},
        "seed": baseline["seed"],
        "thresholds": thresholds,
        "runs": comparisons,
    }


def print_decision(result: dict, path: Path) -> None:
    passed = result["decision"] == "release"
    print("GATE PASSED: release candidate" if passed else "GATE FAILED: reject candidate")
    parameter = result["changed_parameter"]
    print(f"{parameter.upper()} {result['baseline_configuration'].get(parameter, 'standard')} -> "
          f"{result['candidate_configuration'].get(parameter, 'standard')}")
    for index, run in enumerate(result["runs"], start=1):
        checks = run["checks"]
        passed_checks = sum(check["pass"] for check in checks)
        print(f"Run {index}: {passed_checks}/{len(checks)} checks passed")
        for check in checks:
            if not check["pass"]:
                print(f"  {check['metric']}: {check['value']} ({check['comparison']} {check['threshold']})")
    print(f"All three evaluation levels and metric deltas saved to {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    now = datetime.now(UTC)
    out = args.out or HERE / "results" / f"release-gate-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    try:
        inputs = (args.baseline, args.candidate, args.thresholds)
        if out.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("--out must not overwrite a gate input")
        baseline, baseline_digest = read_object(args.baseline)
        candidate, candidate_digest = read_object(args.candidate)
        thresholds, threshold_digest = read_object(args.thresholds)
        result = evaluate_gate(baseline, candidate, thresholds)
        result["evaluated_at"] = now.isoformat()
        result["artifacts"] = {
            "baseline": {"file": args.baseline.name, "sha256": baseline_digest},
            "candidate": {"file": args.candidate.name, "sha256": candidate_digest},
            "thresholds": {"file": args.thresholds.name, "sha256": threshold_digest},
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, TypeError, ValueError, KeyError) as error:
        print(f"GATE ERROR: {error}", file=sys.stderr)
        return 2
    print_decision(result, out)
    return 0 if result["decision"] == "release" else 1


if __name__ == "__main__":
    sys.exit(main())
