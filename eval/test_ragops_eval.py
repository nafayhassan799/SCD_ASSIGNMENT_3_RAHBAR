"""Regression tests for A3 evaluation scoring."""

import json
from pathlib import Path

import pytest

from eval.ragops_metrics import ranking
from eval.run_ragops_eval import answer_review_key, golden_content_hash, read_golden, score_answers


def test_repeated_chunks_from_one_page_only_earn_gain_once():
    first = {"source": "policy.pdf", "page": 2}
    second = {"source": "policy.pdf", "page": 3}
    result = ranking([first, second], [first, first, first, second])
    assert result["recall_at_3"] == 0.5
    assert result["recall_at_5"] == 1.0
    assert result["mrr"] == 1.0
    assert 0 < result["ndcg_at_5"] < 1


def test_draft_golden_does_not_pass_submission_validation(tmp_path):
    questions = read_golden(Path(__file__).with_name("golden.jsonl"), pilot=True)
    for row in questions:
        row["origin"] = "synthetic"
        row.pop("authored_by", None)
        row.pop("reviewed_by", None)
    path = tmp_path / "draft.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in questions), encoding="utf-8")
    with pytest.raises(ValueError, match="human-written 0/8, human-reviewed synthetic 0/8"):
        read_golden(path)
    with pytest.raises(ValueError, match="human-reviewed synthetic 0/8"):
        read_golden(path, allow_synthetic_authorship=True)
    measured = read_golden(path, allow_synthetic_authorship=True, defer_question_review=True)
    for row in questions[:8]:
        row["reviewed_by"] = "Test reviewer"
    path.write_text("\n".join(json.dumps(row) for row in questions), encoding="utf-8")
    reviewed = read_golden(path, allow_synthetic_authorship=True)
    assert golden_content_hash(measured) == golden_content_hash(reviewed)
    reviewed[0]["relevant"][0]["page"] += 1
    assert golden_content_hash(measured) != golden_content_hash(reviewed)


def test_abstention_during_service_failure_does_not_count_as_correct():
    answer = {
        "question": "What does this clause require?",
        "must_abstain": False,
        "latency_ms": 100,
        "evidence": {"pipeline_error": None, "passages": []},
        "response": {"answer": "A claim", "citations": [], "answered_from_context": True},
    }
    abstention = {
        "must_abstain": True,
        "latency_ms": 200,
        "evidence": {"pipeline_error": "retrieval", "passages": []},
        "response": {"citations": [], "answered_from_context": False},
    }
    rows = [answer, abstention]
    assert score_answers(rows, {})["faithfulness"] is None
    reviews = {answer_review_key(answer): {"supported": False}}
    metrics = score_answers(rows, reviews)
    assert metrics["faithfulness"] == 0.0
    assert metrics["abstention_correctness"] == 0.0
    assert metrics["pipeline_errors"] == 1
    assert metrics["latency_p95_ms"] == 195
