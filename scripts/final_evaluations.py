"""Run the four reviewed evaluation targets and collect their Kubernetes output."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from eval.run_ragops_eval import read_golden

CASES = {
    "baseline": ("rahbar", 5, "/corpus/_index.json"),
    "top-k-1": ("rahbar-release", 1, "/corpus/_index.json"),
    "top-k-6": ("rahbar-release", 6, "/corpus/_index.json"),
    "extractive": ("rahbar-release", 5, "/corpus/_index.json"),
    "evidence-proof": ("rahbar-release", 5, "/corpus/_index.json"),
    "batch-b": ("rahbar-b-preview", 5, "/corpus/batch-b/_index.json"),
}


def kubectl(context: str, *args: str, payload: str | None = None) -> str:
    process = subprocess.run(["kubectl", "--context", context, "-n", "rahbar", *args],
                             input=payload, capture_output=True, text=True, check=False)
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip())
    return process.stdout.strip()


def evaluation_status(context: str, name: str) -> dict:
    transient = ("timeout", "timed out", "connection lost", "context deadline exceeded",
                 "unable to connect to the server")
    for attempt in range(6):
        try:
            output = kubectl(context, "--request-timeout=15s", "get", f"job/{name}", "-o", "json")
            return json.loads(output)["status"]
        except RuntimeError as error:
            if attempt == 5 or not any(message in str(error).lower() for message in transient):
                raise
            time.sleep(5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--context", default="rahbar-a3")
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--allow-synthetic-authorship", action="store_true")
    parser.add_argument("--defer-question-review", action="store_true")
    parser.add_argument("--timing-from", type=Path, help="Downloaded baseline result for non-baseline cases")
    parser.add_argument("--resume-from", type=Path,
                        help="Downloaded incomplete report with the completed first run")
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    args = parser.parse_args()
    ctx = args.context
    try:
        read_golden(args.golden, allow_synthetic_authorship=args.allow_synthetic_authorship,
                    defer_question_review=args.defer_question_review)
        if args.case != "baseline" and args.timing_from is None:
            parser.error("pass --timing-from with the real baseline result")
        if args.timing_from:
            baseline = json.loads(args.timing_from.read_text(encoding="utf-8"))
            if baseline.get("pilot") is not False or baseline.get("status") != "complete":
                raise ValueError("Use a completed, non-pilot baseline result")
            if baseline["golden_sha256"] != hashlib.sha256(args.golden.read_bytes()).hexdigest():
                raise ValueError("Baseline must use the same golden file")

        active = json.loads(kubectl(ctx, "get", "jobs", "-l", "app=ragops-final-eval", "-o", "json"))
        if any(not job["status"].get("completionTime")
               and not any(c["status"] == "True" and c["type"] == "Failed"
                           for c in job["status"].get("conditions", []))
               for job in active["items"]):
            raise ValueError("Wait for the current final evaluation before switching the candidate Service")

        stamp = datetime.now(UTC).strftime("%y%m%d%H%M%S")
        name = f"final-{args.case}-{stamp}"
        remote = f"/artifacts/{name}"
        collection, top_k, manifest = CASES[args.case]
        template = (f"RAHBAR_PROMPT_TEMPLATE={args.case}" if args.case in ("extractive", "evidence-proof")
                    else "RAHBAR_PROMPT_TEMPLATE-")
        kubectl(ctx, "exec", "corpus-loader", "--", "mkdir", "-p", remote)
        kubectl(ctx, "cp", os.path.relpath(args.golden), f"corpus-loader:{remote}/golden.jsonl")
        overrides = [f"EVAL_GOLDEN={remote}/golden.jsonl", f"EVAL_CORPUS_MANIFEST={manifest}"]
        if args.allow_synthetic_authorship:
            overrides.append("EVAL_ALLOW_SYNTHETIC_AUTHORSHIP=1")
        if args.defer_question_review:
            overrides.append("EVAL_DEFER_QUESTION_REVIEW=1")
        if args.timing_from:
            kubectl(ctx, "cp", os.path.relpath(args.timing_from), f"corpus-loader:{remote}/baseline.json")
            overrides.append(f"EVAL_TIMING_FROM={remote}/baseline.json")
        if args.resume_from:
            kubectl(ctx, "cp", os.path.relpath(args.resume_from), f"corpus-loader:{remote}/partial.json")
            overrides.append(f"EVAL_RESUME_FROM={remote}/partial.json")
        rendered = subprocess.check_output([sys.executable, "scripts/render_eval_job.py", name,
                                            *[part for setting in overrides for part in ("--set", setting)]],
                                           text=True)
        job = yaml.safe_load(rendered)
        job["metadata"]["labels"] = {"app": "ragops-final-eval"}
        kubectl(ctx, "set", "env", "deployment/api-candidate", f"CHROMA_COLLECTION={collection}",
                f"TOP_K={top_k}", "RELEVANCE_FLOOR-", template)
        print(kubectl(ctx, "rollout", "status", "deployment/api-candidate", "--timeout=180s"), flush=True)
        print(kubectl(ctx, "apply", "-f", "-", payload=json.dumps(job)), flush=True)
        # Wait in short intervals so a failed Job can be collected promptly.
        while True:
            status = evaluation_status(ctx, name)
            conditions = {item["type"] for item in status.get("conditions", []) if item["status"] == "True"}
            if conditions & {"Complete", "Failed"}:
                break
            time.sleep(5)
        output = kubectl(ctx, "logs", f"job/{name}")
        args.out.mkdir(parents=True, exist_ok=True)
        transcript = args.out / f"{name}.txt"
        transcript.write_text(output + "\n", encoding="utf-8")
        found = re.search(r"(?:Results saved to|Completed runs preserved in) (/artifacts/[^\s]+)", output)
        if found:
            destination = args.out / f"{name}.json"
            kubectl(ctx, "cp", f"corpus-loader:{found[1]}", os.path.relpath(destination))
            print(f"Saved {destination}")
        print(f"Job transcript saved to {transcript}")
        return int("Complete" not in conditions)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Final evaluation could not proceed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
