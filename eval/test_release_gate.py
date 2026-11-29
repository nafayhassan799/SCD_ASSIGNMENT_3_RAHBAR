"""Exercise release decisions with artificial metric reports."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from eval.release_gate import DEFAULT_THRESHOLDS, evaluate_gate

ROOT = Path(__file__).resolve().parent.parent


def report(top_k: int, collection: str, recall: float = 0.9, p95: float = 100.0) -> dict:
    ranking = {"recall_at_3": recall, "recall_at_5": recall, "mrr": recall, "ndcg_at_5": recall}
    metrics = {
        "embedding": {"paraphrase_mean_cosine": 0.85, "unrelated_mean_cosine": 0.15,
                      "cosine_gap": 0.7, "embedding_ms_per_chunk": 3.0,
                      "repeat_max_absolute_difference": 0.0},
        "retrieval": {"clean": ranking, "noisy": ranking,
                      "noise_delta": dict.fromkeys(ranking, 0.0)},
        "answers": {"abstention_correctness": 1.0, "answerable_response_rate": 0.95,
                    "citation_validity": 1.0, "faithfulness": 0.95,
                    "answers_with_claims": 19, "faithfulness_reviewed": 19,
                    "pipeline_errors": 0, "latency_p50_ms": 50.0, "latency_p95_ms": p95},
    }
    return {
        "schema_version": 1, "pilot": False, "seed": 4032, "status": "complete",
        "golden_sha256": "a" * 64, "pairs_sha256": "b" * 64, "corpus_manifest_sha256": "c" * 64,
        "timing_chunks_sha256": "e" * 64,
        "configuration": {"top_k": top_k, "collection": collection, "retriever": "chroma",
                          "provider": "ollama", "embedding_model": "fixture-embed",
                          "generator_model": "fixture-generator", "generator_seed": 4032,
                          "temperature": 0.2, "relevance_floor": 0.3},
        "runs": [{"metrics": deepcopy(metrics)} for _ in range(2)],
    }


def test_cli_pass_fail_and_threshold_edit(tmp_path):
    baseline = tmp_path / "fixture-baseline.json"
    good = tmp_path / "fixture-top-k-6.json"
    bad = tmp_path / "fixture-top-k-1.json"
    thresholds_path = tmp_path / "release_thresholds.json"
    decision_path = tmp_path / "decision.json"
    for path, stats in [(baseline, report(5, "baseline")), (good, report(6, "candidate", p95=110)),
                        (bad, report(1, "candidate", recall=0.6))]:
        path.write_text(json.dumps(stats), encoding="utf-8")
    thresholds = json.loads(DEFAULT_THRESHOLDS.read_text(encoding="utf-8"))
    thresholds_path.write_text(json.dumps(thresholds), encoding="utf-8")

    def run(candidate: Path) -> tuple[subprocess.CompletedProcess, dict]:
        process = subprocess.run(
            [sys.executable, "-m", "eval.release_gate", "--baseline", str(baseline),
             "--candidate", str(candidate), "--thresholds", str(thresholds_path),
             "--out", str(decision_path)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        return process, json.loads(decision_path.read_text(encoding="utf-8"))

    process, decision = run(good)
    assert process.returncode == 0 and "GATE PASSED" in process.stdout
    assert decision["decision"] == "release"
    assert set(decision["runs"][0]["delta"]) == {"embedding", "retrieval", "answers"}
    process, decision = run(bad)
    assert process.returncode == 1 and "GATE FAILED" in process.stdout
    assert decision["decision"] == "reject"
    assert "recall_at_5" in process.stdout

    thresholds["max_p95_latency_multiplier"] = 1.05
    thresholds_path.write_text(json.dumps(thresholds), encoding="utf-8")
    process, decision = run(good)
    assert process.returncode == 1 and "latency_p95_ms" in process.stdout
    assert decision["decision"] == "reject"


def test_unreviewed_answer_in_second_run_blocks_release():
    thresholds = json.loads(DEFAULT_THRESHOLDS.read_text(encoding="utf-8"))
    candidate = report(6, "candidate")
    candidate["runs"][1]["metrics"]["answers"].update(faithfulness=None, faithfulness_reviewed=18)
    decision = evaluate_gate(report(5, "baseline"), candidate, thresholds)
    assert decision["runs"][0]["pass"]
    assert decision["decision"] == "reject"
    assert {check["metric"] for check in decision["runs"][1]["checks"] if not check["pass"]} == {
        "faithfulness", "candidate_faithfulness_review",
    }


def test_prompt_only_change_is_compared_with_legacy_baseline():
    thresholds = json.loads(DEFAULT_THRESHOLDS.read_text(encoding="utf-8"))
    baseline = report(5, "baseline")
    candidate = report(5, "candidate")
    candidate["configuration"]["prompt_template"] = "extractive"
    decision = evaluate_gate(baseline, candidate, thresholds)
    assert decision["decision"] == "release"
    assert decision["changed_parameter"] == "prompt_template"
    candidate["configuration"]["top_k"] = 6
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_gate(baseline, candidate, thresholds)


def test_mismatched_inputs_and_pilots_cannot_be_compared():
    thresholds = json.loads(DEFAULT_THRESHOLDS.read_text(encoding="utf-8"))
    baseline = report(5, "baseline")
    candidate = report(6, "candidate")
    with pytest.raises(ValueError, match="non-pilot"):
        evaluate_gate(baseline, {**candidate, "pilot": True}, thresholds)
    with pytest.raises(ValueError, match="manual golden question reviews"):
        evaluate_gate(baseline, {**candidate, "golden_review_pending": True}, thresholds)
    with pytest.raises(ValueError, match="corpus_manifest_sha256"):
        evaluate_gate(baseline, {**candidate, "corpus_manifest_sha256": "d" * 64}, thresholds)
    candidate["configuration"]["temperature"] = 0.3
    with pytest.raises(ValueError, match="runtime differences.*temperature"):
        evaluate_gate(baseline, candidate, thresholds)
