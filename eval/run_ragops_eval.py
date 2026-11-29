"""Run the Assignment 3 evaluation with python -m eval.run_ragops_eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

import httpx

from indexer.pipeline.embed import embed_texts

from .ragops_metrics import (
    add_typo,
    average_metrics,
    cosine,
    numeric_delta,
    percentile,
    ranking,
)
from .run_eval import _citation_counts

HERE = Path(__file__).resolve().parent
PAIR_GROUPS = ("paraphrase_pairs", "unrelated_pairs")
CONFIG_KEYS = ("collection", "retriever", "embedding_model", "generator_model", "generator_seed",
               "temperature", "top_k", "relevance_floor")


def read_golden(path: Path, *, pilot: bool = False, allow_synthetic_authorship: bool = False,
                defer_question_review: bool = False) -> list[dict]:
    questions = []
    ids = set()
    question_texts = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"Golden line {number} must be an object")
        identifier, question = row.get("id"), row.get("question")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
            raise ValueError(f"Missing or duplicate ID on golden line {number}")
        if not isinstance(question, str) or not 3 <= len(question.strip()) <= 500:
            raise ValueError(f"{identifier}: question must have 3 to 500 characters")
        normalized = " ".join(question.casefold().split())
        if normalized in question_texts:
            raise ValueError(f"{identifier}: duplicate question text")
        row["question"] = question.strip()
        ids.add(identifier)
        question_texts.add(normalized)
        if row.get("origin") not in ("human", "synthetic"):
            raise ValueError(f"{identifier}: origin must be human or synthetic")
        if type(row.get("must_abstain")) is not bool or type(row.get("hard")) is not bool:
            raise ValueError(f"{identifier}: must_abstain and hard must be booleans")
        refs = row.get("relevant")
        if not isinstance(refs, list) or bool(refs) == row["must_abstain"]:
            raise ValueError(f"{identifier}: provide evidence pages for answerable questions only")
        for ref in refs:
            if (not isinstance(ref, dict) or set(ref) != {"source", "page"}
                    or not isinstance(ref["source"], str) or not ref["source"].strip()
                    or type(ref["page"]) is not int or ref["page"] < 1):
                raise ValueError(f"{identifier}: each evidence page needs a source and a 1-based page")
        if len({(ref["source"], ref["page"]) for ref in refs}) != len(refs):
            raise ValueError(f"{identifier}: duplicate evidence pages")
        questions.append(row)

    abstain = sum(row["must_abstain"] for row in questions)
    counts = {"questions": (len(questions), 25), "answerable": (len(questions) - abstain, 15),
              "unanswerable": (abstain, 5), "hard": (sum(row["hard"] for row in questions), 5)}
    if not pilot and not allow_synthetic_authorship:
        counts["human-written"] = (sum(row["origin"] == "human" and named(row.get("authored_by"))
                                       for row in questions), 8)
    if not pilot and not defer_question_review:
        counts["human-reviewed synthetic"] = (
            sum(row["origin"] == "synthetic" and named(row.get("reviewed_by"))
                for row in questions), 8)
    missing = [f"{name} {actual}/{minimum}" for name, (actual, minimum) in counts.items()
               if actual < minimum]
    if missing:
        raise ValueError("Golden set minimums missing: " + ", ".join(missing))
    return questions


def golden_content_hash(questions: list[dict]) -> str:
    content = [{key: value for key, value in row.items() if key != "reviewed_by"}
               for row in questions]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def named(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def read_pairs(path: Path) -> dict:
    pairs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pairs, dict):
        raise TypeError("Expected an object containing both embedding pair groups")
    for group in PAIR_GROUPS:
        items = pairs.get(group)
        if (not isinstance(items, list) or len(items) < 15
                or any(not isinstance(pair, list) or len(pair) != 2
                       or not all(named(value) for value in pair) or pair[0] == pair[1]
                       for pair in items)):
            raise ValueError(f"{group} must contain at least 15 pairs of distinct texts")
        if len({tuple(sorted(pair)) for pair in items}) != len(items):
            raise ValueError(f"{group} contains duplicate pairs")
    return pairs


def measure_embeddings(ollama: str, model: str, pairs: dict, sample: dict[str, str]) -> dict:
    texts = list(dict.fromkeys(text for group in PAIR_GROUPS for pair in pairs[group] for text in pair))
    vectors = dict(zip(texts, embed_texts(texts, ollama, model), strict=True))
    similarities = {group: [cosine(vectors[left], vectors[right]) for left, right in pairs[group]]
                    for group in PAIR_GROUPS}
    paraphrase = mean(similarities["paraphrase_pairs"])
    unrelated = mean(similarities["unrelated_pairs"])
    chunk_ids = sorted(sample)[:16]
    if not chunk_ids:
        raise ValueError("No retrieved chunk text was available for embedding timing")
    start = time.perf_counter()
    embed_texts([sample[chunk_id] for chunk_id in chunk_ids], ollama, model)
    ms_per_chunk = 1000 * (time.perf_counter() - start) / len(chunk_ids)
    text = sample[chunk_ids[0]]
    first = embed_texts([text], ollama, model)[0]
    second = embed_texts([text], ollama, model)[0]
    return {
        "metrics": {
            "paraphrase_mean_cosine": paraphrase,
            "unrelated_mean_cosine": unrelated,
            "cosine_gap": paraphrase - unrelated,
            "embedding_ms_per_chunk": ms_per_chunk,
            "repeat_max_absolute_difference": max(abs(a - b) for a, b in zip(first, second, strict=True)),
        },
        "pair_scores": similarities,
        "timed_chunk_ids": chunk_ids,
        "repeated_chunk_id": chunk_ids[0],
    }


def timing_sample(report: dict) -> dict[str, str]:
    first = report["runs"][0]
    passages = {p["chunk_id"]: p["text"] for row in first["questions"]
                for p in row["evidence"]["passages"]}
    return {key: passages[key] for key in first["embedding_details"]["timed_chunk_ids"]}


def measure_answers(client: httpx.Client, api: str, questions: list[dict], seed: int,
                    pilot: bool) -> tuple[list[dict], dict, dict[str, str]]:
    random_source = random.Random(seed)
    rows = []
    configuration = None
    sample = {}
    for question in questions:
        body = {"question": question["question"]}
        row = {**question}
        start = time.perf_counter()
        response = client.post(f"{api}/api/eval/ask", json=body)
        row["latency_ms"] = 1000 * (time.perf_counter() - start)
        if response.status_code == 404:
            raise ValueError("Evaluation endpoint is disabled. Set RAGOPS_EVALUATION=1 on the target API.")
        response.raise_for_status()
        payload = response.json()
        settings = {key: payload[key] for key in CONFIG_KEYS}
        if payload.get("prompt_template", "standard") != "standard":
            settings["prompt_template"] = payload["prompt_template"]
        settings["provider"] = payload["response"]["provider"]
        if configuration is None:
            configuration = settings
        elif configuration != settings:
            raise ValueError("API configuration changed during evaluation")
        if not pilot and (settings["retriever"] != "chroma" or settings["provider"] != "ollama"
                          or settings["generator_seed"] != seed):
            raise ValueError(f"Evaluation requires Chroma and Ollama with LLM_SEED={seed}")
        if payload["response"]["cached"]:
            raise ValueError("Evaluation received a cached answer")
        row["response"] = payload["response"]
        row["evidence"] = payload["evidence"]
        for passage in row["evidence"]["passages"]:
            sample[passage["chunk_id"]] = passage["text"]
        if question["relevant"]:
            noisy_question = add_typo(question["question"], random_source)
            noisy = client.post(f"{api}/api/eval/retrieve", json={"question": noisy_question})
            noisy.raise_for_status()
            noisy_refs = noisy.json()
            row["retrieval"] = ranking(question["relevant"], row["response"]["retrieved"])
            row["noise"] = {
                "question": noisy_question,
                "retrieved": noisy_refs,
                "metrics": ranking(question["relevant"], noisy_refs),
            }
        rows.append(row)
    assert configuration is not None
    return rows, configuration, sample


def answer_review_key(row: dict) -> str:
    response = row["response"]
    evidence = [{key: passage[key] for key in ("chunk_id", "source", "section", "page", "text")}
                for passage in row["evidence"]["passages"]]
    content = [row["question"], response["answer"], response["citations"], evidence]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def score_answers(rows: list[dict], reviews: dict) -> dict:
    claim_rows = [row for row in rows if row["response"]["answered_from_context"]]
    faithfulness_keys = [answer_review_key(row) for row in claim_rows]
    labels = [reviews[key]["supported"] for key in faithfulness_keys if key in reviews]
    abstention_rows = [row for row in rows if row["must_abstain"]]
    abstentions = sum(
        row["response"]["answered_from_context"] is False and not row["response"]["citations"]
        and not row["evidence"]["pipeline_error"] for row in abstention_rows
    )
    valid = total = 0
    for row in rows:
        valid_citations, total_citations = _citation_counts(row["response"])
        valid += valid_citations
        total += total_citations
    latencies = [row["latency_ms"] for row in rows]
    return {
        "faithfulness": mean(labels) if labels and len(labels) == len(claim_rows) else None,
        "faithfulness_reviewed": len(labels),
        "answers_with_claims": len(claim_rows),
        "answerable_response_rate": sum(
            row["response"]["answered_from_context"] for row in rows if not row["must_abstain"]
        ) / (len(rows) - len(abstention_rows)),
        "abstention_correctness": abstentions / len(abstention_rows),
        "citation_validity": valid / total if total else None,
        "pipeline_errors": sum(bool(row["evidence"]["pipeline_error"]) for row in rows),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
    }


def score_run(rows: list[dict], module: dict, reviews: dict) -> dict:
    clean = average_metrics([row["retrieval"] for row in rows if "retrieval" in row])
    noisy = average_metrics([row["noise"]["metrics"] for row in rows if "noise" in row])
    return {
        "embedding": module["metrics"],
        "retrieval": {"clean": clean, "noisy": noisy, "noise_delta": numeric_delta(clean, noisy)},
        "answers": score_answers(rows, reviews),
    }


def load_reviews(path: Path | None) -> dict:
    if path is None:
        return {}
    reviews = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(reviews, dict):
        raise TypeError("Expected an object mapping answer review keys to labels")
    for key, entry in reviews.items():
        if (not isinstance(entry, dict) or type(entry.get("supported")) is not bool
                or not named(entry.get("reviewer")) or not named(entry.get("reason"))):
            raise ValueError(f"Review {key} needs a boolean supported, reviewer, and reason")
    return reviews


def update_summary(report: dict, reviews: dict) -> None:
    review_items = {}
    for run in report["runs"]:
        run["metrics"] = score_run(run["questions"], run["embedding_details"], reviews)
        for row in run["questions"]:
            if row["response"]["answered_from_context"]:
                key = answer_review_key(row)
                review_items[key] = {"id": row["id"], "question": row["question"],
                                     "answer": row["response"]["answer"],
                                     "citations": row["response"]["citations"],
                                     "passages": row["evidence"]["passages"],
                                     "review": reviews.get(key)}
    first, second = (run["metrics"] for run in report["runs"])
    report["run_delta"] = numeric_delta(first, second)
    report["faithfulness_review_items"] = review_items


def print_summary(first: dict, second: dict, depth: int = 0) -> None:
    def format_score(value: float | None) -> str:
        return "pending" if value is None else f"{value:.5g}"

    for name, value in first.items():
        other = second[name]
        label = "  " * depth + name
        if isinstance(value, dict):
            print(label)
            print_summary(value, other, depth + 1)
        else:
            print(f"{label:<38} {format_score(value):>12} {format_score(other):>12} "
                  f"{format_score(numeric_delta(value, other)):>12}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", help="Base URL of the evaluation-enabled RAHBAR target")
    parser.add_argument("--ollama", help="URL of the same Ollama instance the target API uses")
    parser.add_argument("--host", help="Optional Ingress Host header")
    parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    parser.add_argument("--pairs", type=Path, default=HERE / "embedding_pairs.json")
    parser.add_argument("--corpus-manifest", type=Path,
                        help="Manifest identifying the corpus snapshot indexed for this run")
    parser.add_argument("--seed", type=int, default=4032)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, help="Use an explicit path for the resulting JSON")
    parser.add_argument("--timing-from", type=Path, help="Time the same chunks as this baseline report")
    parser.add_argument("--resume-from", type=Path,
                        help="Reuse a completed first run from an incomplete evaluation")
    parser.add_argument("--timeout", type=float, default=390)
    parser.add_argument("--validate-golden", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Allow unreviewed draft questions")
    parser.add_argument("--allow-synthetic-authorship", action="store_true",
                        help="Accept synthetic authorship when permitted by the instructor")
    parser.add_argument("--defer-question-review", action="store_true",
                        help="Measure now and require question reviews before release scoring")
    parser.add_argument("--review-result", type=Path, help="Score a saved run without replaying it")
    parser.add_argument("--reviewed-golden", type=Path,
                        help="Golden set with manual question reviews added after measurement")
    parser.add_argument("--reviews", type=Path, help="Human review labels keyed by answer review hash")
    args = parser.parse_args()
    if args.reviewed_golden and not args.review_result:
        parser.error("--reviewed-golden requires --review-result")
    if args.resume_from and (args.review_result or args.validate_golden):
        parser.error("--resume-from requires a live evaluation")
    if args.defer_question_review and (args.pilot or args.review_result):
        parser.error("--defer-question-review applies to a non-pilot measurement")
    report = None
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    try:
        reviews = load_reviews(args.reviews)
        if args.review_result:
            if not args.reviews:
                parser.error("--review-result requires --reviews")
            report = json.loads(args.review_result.read_text(encoding="utf-8"))
            if args.reviewed_golden:
                reviewed = read_golden(
                    args.reviewed_golden,
                    allow_synthetic_authorship=report.get("allow_synthetic_authorship") is True,
                )
                if golden_content_hash(reviewed) != report.get("golden_content_sha256"):
                    raise ValueError("Reviewed golden questions must match the measured questions")
                report["golden_review_pending"] = False
                report["golden_reviewed_sha256"] = hashlib.sha256(
                    args.reviewed_golden.read_bytes()
                ).hexdigest()
        else:
            questions = read_golden(
                args.golden, pilot=args.pilot, allow_synthetic_authorship=args.allow_synthetic_authorship,
                defer_question_review=args.defer_question_review,
            )
            pairs = read_pairs(args.pairs)
            if args.validate_golden:
                print(f"Validated {len(questions)} {'draft ' if args.pilot else ''}questions "
                      f"and {sum(len(pairs[group]) for group in PAIR_GROUPS)} embedding pairs.")
                return 0
            if not (args.api and args.ollama):
                parser.error("--api and --ollama are required for a live evaluation")
            fixed_sample = (timing_sample(json.loads(args.timing_from.read_text(encoding="utf-8")))
                            if args.timing_from else None)
            report = {
                "schema_version": 1,
                "pilot": args.pilot,
                "seed": args.seed,
                "golden_sha256": hashlib.sha256(args.golden.read_bytes()).hexdigest(),
                "golden_content_sha256": golden_content_hash(questions),
                "allow_synthetic_authorship": args.allow_synthetic_authorship,
                "golden_review_pending": args.defer_question_review,
                "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
                "corpus_manifest_sha256": (
                    hashlib.sha256(args.corpus_manifest.read_bytes()).hexdigest()
                    if args.corpus_manifest else None
                ),
                "evaluated_at": datetime.now(UTC).isoformat(),
                "runs": [],
            }
            if args.resume_from:
                partial = json.loads(args.resume_from.read_text(encoding="utf-8"))
                same_keys = ("schema_version", "pilot", "seed", "golden_sha256", "pairs_sha256",
                             "corpus_manifest_sha256", "allow_synthetic_authorship", "golden_review_pending")
                if (partial.get("status") != "incomplete" or len(partial.get("runs", [])) != 1
                        or any(partial.get(key) != report[key] for key in same_keys)):
                    raise ValueError("Resume requires one completed run with the same evaluation inputs")
                if fixed_sample is None:
                    fixed_sample = timing_sample(partial)
                sample_hash = hashlib.sha256(json.dumps(fixed_sample, sort_keys=True).encode()).hexdigest()
                if sample_hash != partial.get("timing_chunks_sha256"):
                    raise ValueError("Resume requires the same embedding timing sample")
                report.update(runs=partial["runs"], configuration=partial["configuration"],
                              timing_chunks_sha256=sample_hash, evaluated_at=partial["evaluated_at"],
                              resumed_at=datetime.now(UTC).isoformat())
            headers = {"Host": args.host} if args.host else {}
            with httpx.Client(timeout=httpx.Timeout(args.timeout, connect=15), headers=headers) as client:
                for number in range(len(report["runs"]) + 1, 3):
                    print(f"Run {number}/2: {len(questions)} questions", flush=True)
                    rows, config, sample = measure_answers(
                        client, args.api.rstrip("/"), questions, args.seed, args.pilot
                    )
                    if number == 2 and config != report["configuration"]:
                        raise ValueError("API configuration changed between runs")
                    report["configuration"] = config
                    if fixed_sample is None:
                        fixed_sample = {key: sample[key] for key in sorted(sample)[:16]}
                    module = measure_embeddings(args.ollama, config["embedding_model"], pairs, fixed_sample)
                    report["timing_chunks_sha256"] = hashlib.sha256(
                        json.dumps(fixed_sample, sort_keys=True).encode()
                    ).hexdigest()
                    report["runs"].append({"questions": rows, "embedding_details": module})
        update_summary(report, reviews)
        report["status"] = "complete"
    except (OSError, TypeError, ValueError, KeyError, httpx.HTTPError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        if report and report.get("runs") and not args.review_result:
            report.update(status="incomplete", error=str(error))
            args.out_dir.mkdir(parents=True, exist_ok=True)
            partial = args.out_dir / f"incomplete-{timestamp}.json"
            partial.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Completed runs preserved in {partial}", file=sys.stderr)
        return 2

    prefix = "pilot" if report["pilot"] else "ragops-eval"
    out = args.out or args.out_dir / f"{prefix}-{timestamp}.json"
    if args.review_result and out.resolve() == args.review_result.resolve():
        parser.error("--out must not overwrite the input evaluation")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    first, second = (run["metrics"] for run in report["runs"])
    print(f"\n{'Metric':<38} {'Run 1':>12} {'Run 2':>12} {'Run 2 - Run 1':>12}")
    print_summary(first, second)
    print(f"\nResults saved to {out}")
    return int(any(run["metrics"]["answers"]["pipeline_errors"] for run in report["runs"]))


if __name__ == "__main__":
    sys.exit(main())
