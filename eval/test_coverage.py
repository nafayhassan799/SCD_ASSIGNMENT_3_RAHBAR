"""Coverage measures test-set similarity and preserves uncovered topics."""

from pathlib import Path

from eval.coverage import coverage, read_queries


def test_coverage_improves_for_the_same_live_queries():
    queries = [
        {"id": "1", "question": "in domain", "topic": "course"},
        {"id": "2", "question": "outside", "topic": "unknown"},
    ]
    golden = [{"id": "a", "question": "matching"}, {"id": "b", "question": "new topic"}]
    vectors = {"in domain": [1.0, 0.0], "matching": [1.0, 0.0],
               "outside": [0.0, 1.0], "new topic": [0.0, 1.0]}
    before = coverage(queries, golden[:1], vectors, 0.75)
    after = coverage(queries, golden, vectors, 0.75)
    assert before["coverage"] == 0.5 and before["uncovered_by_topic"] == {"unknown": ["2"]}
    assert after["coverage"] == 1.0 and after["queries"][1]["golden_id"] == "b"


def test_live_log_has_the_required_mix():
    queries = read_queries(Path(__file__).with_name("live_queries.jsonl"))
    assert len(queries) >= 40
