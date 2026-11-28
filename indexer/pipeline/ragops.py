"""Verify the incoming snapshot, publish the data lake and update Chroma incrementally."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .chunk import chunk
from .clean import clean
from .config import IndexerSettings
from .embed import embed
from .extract import extract
from .run import log
from .store import get_client, invalidate_cache

LEGACY_VERSIONS = {
    "undergraduate-academic-rules-aug-2023.pdf": "academic-rules",
    "academic-rules-handbook-jun-2026.pdf": "academic-rules",
}
INPUT_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".txt"}


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def incoming(root: Path) -> dict[str, dict]:
    manifest = root / "_index.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("_index.json must contain a list of document records")
    documents = {}
    for row in rows:
        name = row["file"]
        if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid file in manifest: {name!r}")
        if name in documents:
            raise ValueError(f"Duplicate filename in manifest: {name}")
        documents[name] = row
    for path in root.iterdir():
        if (path.is_file() and path.suffix.lower() in INPUT_EXTENSIONS
                and not path.name.lower().startswith(("_", "readme", "downloaded-manifest"))):
            documents.setdefault(path.name, {"file": path.name})
    return documents


def similarity(a: list[float], b: list[float]) -> float:
    scale = math.hypot(*a) * math.hypot(*b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / scale if scale else 0.0


def verification(path: Path, meta: dict, settings: IndexerSettings,
                 previous: dict) -> tuple[dict, Any]:
    record = {"file": path.name,
              "logical_id": meta.get("logical_id") or LEGACY_VERSIONS.get(path.name) or path.stem,
              "doc_id": path.name,
              "source": meta.get("source") or meta.get("url"),
              "title": meta.get("title") or meta.get("name"),
              "version": str(meta.get("doc_version") or meta.get("date") or ""),
              "declared_superseded": meta.get("superseded") is True}
    data = path.read_bytes()
    sha = digest(data)
    record["sha256"] = sha
    fingerprint = digest(json.dumps(meta, sort_keys=True).encode("utf-8") + sha.encode("ascii"))
    record["fingerprint"] = fingerprint
    if previous and previous["fingerprint"] == fingerprint:
        record.update({key: previous[key] for key in ("page_count", "checks", "doc_vector")
                       if key in previous})
        record["checks"] = dict(record["checks"])
        return record, None
    doc = None
    quality = None
    try:
        if path.suffix.lower() == ".pdf" and (not data.startswith(b"%PDF-") or b"%%EOF" not in data[-4096:]):
            raise ValueError("PDF signature or end-of-file marker is missing")
        doc = clean(extract(str(path), record["version"], False))
        content = "\n".join(page.text for page in doc.pages).strip()
        if len(content) < 30 or sum(char.isalnum() for char in content) < 20:
            quality = "extraction contains too little readable text"
        elif content.count("\ufffd") / len(content) > 0.05:
            quality = "extracted text contains excessive replacement characters"
    except (OSError, RuntimeError, ValueError) as error:
        quality = f"extraction failed: {error}"
    record["page_count"] = len(doc.pages) if doc else None
    missing = [key for key in ("source", "title", "version", "page_count")
               if not record[key] or str(record[key]).strip().lower() in {"", "unknown"}]
    completeness = f"missing {', '.join(missing)}" if missing else None
    if meta.get("page_count") is not None and meta["page_count"] != record["page_count"]:
        completeness = f"expected {meta['page_count']} pages, extracted {record['page_count']}"
    if isinstance(meta.get("expected_bytes"), int) and len(data) < meta["expected_bytes"]:
        completeness = f"truncated: {len(data)} bytes; expected at least {meta['expected_bytes']}"
    record["checks"] = {"quality": check(quality, "readable extraction"),
                        "completeness": check(completeness, "metadata and page count verified")}
    return record, doc


def check(error: str | None, success: str) -> dict:
    return {"pass": error is None, "reason": error or success}


def document_vector(doc: Any, settings: IndexerSettings) -> list[float]:
    words = " ".join(page.text for page in doc.pages).split()
    if len(words) > 450:
        middle = len(words) // 2
        words = words[:150] + words[middle - 75:middle + 75] + words[-150:]
    return embed([" ".join(words)], settings)[0]


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(piece) for piece in re.findall(r"\d+", version))


def verify_snapshot(settings: IndexerSettings, state: dict, lake: Path, restore: str
                    ) -> tuple[dict[str, dict], dict, dict]:
    root = Path(settings.corpus_dir)
    sources = incoming(root)
    previous = state.get("documents", {})
    archives = state.get("archives", {})
    existing = {**archives, **previous}
    restores = dict(state.get("restores", {}))
    if restore == "latest":
        restores.clear()
    elif restore:
        archived = existing.get(restore)
        if not archived or archived["disposition"] != "archived":
            raise ValueError(f"Archive has no version named {restore!r}")
        restores[archived["logical_id"]] = restore
    for preferred in restores.values():
        sources.setdefault(preferred, existing[preferred]["metadata"])
    records = {}
    extracted = {}
    for name, meta in sources.items():
        path = root / name
        if not path.is_file() and name in restores.values():
            path = lake / "objects" / existing[name]["sha256"] / name
        if not path.is_file():
            continue
        prior = existing.get(name, {}) if state.get("embedding_model") == settings.embed_model else {}
        record, doc = verification(path, meta, settings, prior)
        record["metadata"] = meta
        records[name] = record
        if doc is not None:
            extracted[name] = doc
        record["checks"]["recency"] = check(None, "no eligible newer version selected")
        record["checks"]["uniqueness"] = check(None, "no duplicate found")
        valid = all(record["checks"][field]["pass"] for field in ("quality", "completeness"))
        record["disposition"] = "active" if valid else "quarantined"
        snapshot = lake / "objects" / record["sha256"] / name
        if not snapshot.exists():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            target = snapshot.with_suffix(snapshot.suffix + ".tmp")
            shutil.copyfile(path, target)
            if digest(target.read_bytes()) != record["sha256"]:
                raise ValueError(f"Incoming file changed during verification: {name}")
            target.replace(snapshot)
    accepted = []
    for name, record in records.items():
        if record["disposition"] == "quarantined":
            record["checks"]["uniqueness"] = check("cannot compare an invalid document", "")
            record["checks"]["recency"] = check("invalid document is ineligible for version selection", "")
            continue
        duplicate = next((ref for ref in accepted if ref["sha256"] == record["sha256"]), None)
        if duplicate:
            reason = f"exact SHA-256 duplicate of {duplicate['file']}"
        else:
            if "doc_vector" not in record:
                record["doc_vector"] = document_vector(extracted[name], settings)
            reason = None
            for ref in accepted:
                if ref["logical_id"] == record["logical_id"]:
                    continue
                score = similarity(ref["doc_vector"], record["doc_vector"])
                if score >= settings.near_duplicate_threshold:
                    reason = f"near duplicate of {ref['file']} (cosine {score:.4f})"
                    break
        if reason:
            record["checks"]["uniqueness"] = check(reason, "")
            record["disposition"] = "quarantined"
        else:
            accepted.append(record)
    families = {}
    for record in accepted:
        families.setdefault(record["logical_id"], []).append(record)
    for logical_id, versions in families.items():
        preferred = restores.get(logical_id)
        eligible = [row for row in versions if not row["declared_superseded"]]
        latest = max(eligible or versions, key=lambda row: (version_key(row["version"]), row["version"]))
        if preferred:
            latest = next((row for row in versions if row["file"] == preferred), latest)
        for row in versions:
            if row is not latest or (not preferred and row["declared_superseded"]):
                row["disposition"] = "archived"
                row["checks"]["recency"] = check(None, f"archived; selected version is {latest['file']}")
            else:
                row["checks"]["recency"] = check(None, "restored from archive" if preferred else "current version")
    return records, restores, extracted


def update_index(settings: IndexerSettings, records: dict, lake: Path,
                 previous: dict, extracted: dict) -> tuple[dict, int, int]:
    client = get_client(settings)
    collections = {item if isinstance(item, str) else item.name for item in client.list_collections()}
    col = client.get_collection(settings.collection) if settings.collection in collections else None
    if col is not None and (col.metadata or {}).get("embed_model") != settings.embed_model:
        raise ValueError("Use a new collection when changing the embedding model")
    actual = col.get(include=["metadatas"]) if col is not None else {"ids": [], "metadatas": []}
    indexed = dict(zip(actual["ids"], actual["metadatas"] or [], strict=True))
    pending = []
    updates = []
    wanted = set()
    for name, record in records.items():
        record["chunk_ids"] = []
        if record["disposition"] == "quarantined":
            continue
        old = previous.get(name, {})
        superseded = record["disposition"] == "archived"
        same = old.get("fingerprint") == record["fingerprint"]
        old_ids = old.get("chunk_ids") or []
        if same and old_ids and all(chunk_id in indexed for chunk_id in old_ids):
            record["chunk_ids"] = old_ids
            for chunk_id in old_ids:
                metadata = indexed[chunk_id]
                if metadata.get("superseded") != superseded:
                    updates.append((chunk_id, {**metadata, "superseded": superseded}))
        else:
            document = extracted.get(name)
            if document is None:
                path = lake / "objects" / record["sha256"] / name
                document = clean(extract(str(path), record["version"], superseded))
            document.superseded = superseded
            chunks = chunk(document, settings.chunk_size, settings.chunk_overlap)
            record["chunk_ids"] = [piece.id for piece in chunks]
            pending.extend(chunks)
        wanted.update(record["chunk_ids"])
    vectors = embed([piece.text for piece in pending], settings) if pending else []
    if col is None:
        if not vectors:
            raise ValueError("No verified chunks to initialize the collection")
        col = client.create_collection(settings.collection, metadata={
            "hnsw:space": "cosine", "embed_model": settings.embed_model, "dimension": len(vectors[0]),
        })
    for start in range(0, len(pending), 100):
        batch = pending[start:start + 100]
        col.upsert(ids=[piece.id for piece in batch], documents=[piece.text for piece in batch],
                   embeddings=vectors[start:start + 100],
                   metadatas=[{**piece.metadata(), "doc_id": piece.source} for piece in batch])
    for start in range(0, len(updates), 100):
        batch = updates[start:start + 100]
        col.update(ids=[item[0] for item in batch], metadatas=[item[1] for item in batch])
    stale = sorted(indexed.keys() - wanted)
    for start in range(0, len(stale), 100):
        col.delete(ids=stale[start:start + 100])
    final = col.get(include=["metadatas"])
    if set(final["ids"]) != wanted:
        raise RuntimeError("Collection IDs do not match the verified data lake")
    counts = Counter(meta.get("doc_id") or meta.get("source") for meta in final["metadatas"])
    if pending or updates or stale:
        invalidate_cache(settings)
    return dict(counts), len(pending), len(stale)


def ingest(settings: IndexerSettings, *, restore: str = "") -> int:
    if not 0 <= settings.near_duplicate_threshold <= 1:
        raise ValueError("NEAR_DUPLICATE_THRESHOLD must be between 0 and 1")
    lake = Path(settings.ragops_state_dir) / digest(settings.collection.encode())[:16]
    lake.mkdir(parents=True, exist_ok=True)
    state_path = lake / "state.json"
    now = datetime.now(UTC)
    report_dir = Path(settings.ragops_report_dir) if settings.ragops_report_dir else lake / "reports"
    timestamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    report = {"timestamp": now.isoformat(), "collection": settings.collection, "restored": restore}
    with sqlite3.connect(lake / "writer.sqlite", timeout=120) as lock:
        lock.execute("BEGIN IMMEDIATE")
        try:
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
            if not state and not incoming(Path(settings.corpus_dir)):
                raise ValueError("No documents in the initial incoming snapshot")
            records, restores, extracted = verify_snapshot(settings, state, lake, restore)
            report["documents"] = [{key: value for key, value in row.items()
                                    if key not in {"fingerprint", "doc_vector", "metadata", "chunk_ids"}}
                                   for row in records.values()]
            for name, record in records.items():
                dest = lake / record["disposition"] / record["sha256"] / name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    temporary = dest.with_suffix(dest.suffix + ".tmp")
                    shutil.copyfile(lake / "objects" / record["sha256"] / name, temporary)
                    temporary.replace(dest)
            previous = state.get("documents", {})
            chunking = [settings.chunk_size, settings.chunk_overlap]
            baseline = previous if state.get("chunking") == chunking else {}
            counts, embedded, removed = update_index(settings, records, lake, baseline, extracted)
            report.update(status="complete", chunks_embedded=embedded, chunks_removed=removed,
                          counts_by_document_id={key: counts.get(key, 0)
                                                 for key in sorted(records.keys() | previous.keys())})
            archives = dict(state.get("archives", {}))
            archives.update({name: row for name, row in records.items()
                             if row["disposition"] == "archived"})
            write_json(state_path, {"embedding_model": settings.embed_model, "chunking": chunking,
                                    "restores": restores, "documents": records, "archives": archives})
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            path = report_dir / f"ingestion-{timestamp}.json"
            write_json(path, report)
            log("ingestion verification", report=str(path), status=report["status"],
                chunks_embedded=report.get("chunks_embedded"), chunks_removed=report.get("chunks_removed"))
    return sum(counts.values())
