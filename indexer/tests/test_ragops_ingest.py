"""Reconcile the index through changes, deletion, quarantine and rollback."""

import json
from types import SimpleNamespace

from pipeline import ragops
from pipeline.config import IndexerSettings


class MemoryCollection:
    metadata = {"embed_model": "fixture", "dimension": 2}

    def __init__(self):
        self.records = {}

    def get(self, include):
        return {"ids": list(self.records), "metadatas": list(self.records.values())}

    def upsert(self, ids, documents, embeddings, metadatas):
        self.records.update(zip(ids, metadatas, strict=True))

    def update(self, ids, metadatas):
        self.records.update(zip(ids, metadatas, strict=True))

    def delete(self, ids):
        for key in ids:
            del self.records[key]


def test_change_delete_quarantine_restore(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    store = MemoryCollection()
    client = SimpleNamespace(list_collections=lambda: [SimpleNamespace(name="test")],
                             get_collection=lambda name: store)
    monkeypatch.setattr(ragops, "get_client", lambda _: client)
    monkeypatch.setattr(ragops, "invalidate_cache", lambda _: None)
    monkeypatch.setattr(ragops, "embed", lambda texts, _: [
        [1.0, 0.0] if "policy" in text.lower() else [0.0, 1.0] for text in texts
    ])
    output = tmp_path / "reports"
    settings = IndexerSettings("fixture", "local", 8000, "test", str(inbox), 100, 10,
                               "localhost", ragops_state_dir=str(tmp_path / "lake"),
                               ragops_report_dir=str(output))

    def document(name, text, **extra):
        (inbox / name).write_text(text, encoding="utf-8")
        return {"file": name, "title": name, "url": f"fixture:{name}",
                "page_count": 1, "doc_version": "2026-06", **extra}

    def put_manifest(entries):
        (inbox / "_index.json").write_text(json.dumps(entries), encoding="utf-8")

    def latest():
        return json.loads(sorted(output.glob("*.json"))[-1].read_text(encoding="utf-8"))

    old = document("rules.md", "Fixture policy sets the original load to two courses.",
                   logical_id="rules")
    other = document("desk.md", "The test equipment desk records the inventory number at checkout.")
    put_manifest([old, other])
    assert ragops.ingest(settings) == 2
    assert latest()["chunks_embedded"] == 2
    assert ragops.ingest(settings) == 2
    assert latest()["chunks_embedded"] == 0

    (inbox / "desk.md").unlink()
    revised = document("revised.md", "Fixture policy sets the updated load to three courses.",
                       logical_id="rules")
    revised["doc_version"] = "2026-11"
    duplicate = document("duplicate.md", (inbox / "revised.md").read_text(encoding="utf-8"))
    broken = document("broken.pdf", "%PDF-1.0")
    put_manifest([old, revised, duplicate, broken])
    assert ragops.ingest(settings) == 2
    report = latest()
    assert report["chunks_embedded"] == 1
    assert report["chunks_removed"] == 1
    assert report["counts_by_document_id"]["desk.md"] == 0
    dispositions = {row["file"]: row["disposition"] for row in report["documents"]}
    assert dispositions == {"rules.md": "archived", "revised.md": "active",
                            "duplicate.md": "quarantined", "broken.pdf": "quarantined"}

    (inbox / "rules.md").unlink()
    put_manifest([revised, duplicate, broken])
    assert ragops.ingest(settings) == 1
    assert ragops.ingest(settings, restore="rules.md") == 2
    assert {meta["source"]: meta["superseded"] for meta in store.records.values()} == {
        "revised.md": True, "rules.md": False,
    }
