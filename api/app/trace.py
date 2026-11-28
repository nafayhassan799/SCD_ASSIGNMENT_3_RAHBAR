"""Per-query RAGOps traces emitted to stdout and a shared trace directory."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .logjson import request_id_var

log = logging.getLogger("rahbar.trace")
_current: ContextVar[dict | None] = ContextVar("trace_current", default=None)
_writer = threading.Lock()


def current_trace() -> dict | None:
    return _current.get()


def event(key: str, value: Any) -> None:
    trace = current_trace()
    if trace is not None:
        trace[key] = value


def guard(action: str, **details: Any) -> None:
    trace = current_trace()
    if trace is not None:
        trace["guardrail_actions"].append({"action": action, **details})


def record_retrieval(passages: list) -> None:
    if current_trace() is not None:
        event("retrieved", [p.model_dump(exclude={"text"}) for p in passages])
        event("reranked_order", [p.chunk_id for p in passages])


def duration(stage: str, start: float) -> None:
    trace = current_trace()
    if trace is not None:
        latencies = trace["latency_ms"]
        latencies[stage] = latencies.get(stage, 0) + (time.perf_counter() - start) * 1000


def attempt(messages: list[dict], passages: list, parameters: dict) -> None:
    trace = current_trace()
    if trace is None:
        return
    prompt = [dict(message) for message in messages]
    prompt_hash = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
    trace["generation_attempts"].append(
        {"prompt_hash": prompt_hash, "messages": prompt, "parameters": dict(parameters),
         "context": [passage.model_dump() for passage in passages]}
    )


@contextmanager
def query_trace(settings: Settings, question: str, provider: str, mode: str):
    if not settings.trace_dir:
        yield
        return
    trace: dict = {
        "event": "ragops_query", "trace_id": request_id_var.get(),
        "timestamp": datetime.now(UTC).isoformat(), "query": question, "rewritten_query": None,
        "mode": mode, "collection": settings.collection,
        "embedding": {"model": settings.embed_model,
                      "version": settings.embed_model_version or settings.embed_model},
        "generator": {"provider": provider, "model": settings.llm_model, "seed": settings.llm_seed,
                      "temperature": settings.temperature},
        "retrieved": [], "reranked_order": [], "filters": {}, "guardrail_actions": [],
        "generation_attempts": [], "latency_ms": {},
        "cache": {"status": "skip"}, "response": None, "citations": [],
    }
    start = time.perf_counter()
    token = _current.set(trace)
    try:
        yield
    except Exception as error:
        trace["error"] = type(error).__name__
        raise
    finally:
        duration("total", start)
        _current.reset(token)
        line = json.dumps(trace, ensure_ascii=True) + "\n"
        directory = Path(settings.trace_dir)
        pod = os.environ.get("HOSTNAME") or "local"
        with _writer:
            sys.stdout.write(line)
            sys.stdout.flush()
            try:
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / f"{pod}-{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line)
            except OSError:
                log.exception("Could not persist RAGOps trace")
