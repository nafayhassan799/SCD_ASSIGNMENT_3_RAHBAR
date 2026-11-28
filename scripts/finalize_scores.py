"""Apply human labels, run the release gates on Kubernetes and compare drift."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .final_evaluations import kubectl

CASES = ("baseline", "top-k-1", "top-k-6", "batch-b")


def run_module(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def gate(context: str, stamp: str, remote: str, case: str, out: Path) -> dict:
    name = f"grade-{case}-{stamp}"
    rendered = subprocess.check_output(
        [sys.executable, "scripts/render_eval_job.py", name,
         "--set", f"EVAL_BASELINE={remote}/baseline.json",
         "--set", f"EVAL_EXISTING_RESULT={remote}/{case}.json"], text=True
    )
    print(kubectl(context, "apply", "-f", "-", payload=rendered), flush=True)
    for _ in range(90):
        status = json.loads(kubectl(context, "get", f"job/{name}", "-o", "json"))["status"]
        if any(condition["type"] in ("Complete", "Failed") and condition["status"] == "True"
               for condition in status.get("conditions", [])):
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"Gate Job {name} timed out")
    output = kubectl(context, "logs", f"job/{name}")
    print(output)
    (out / f"{name}.txt").write_text(output + "\n", encoding="utf-8")
    matched = re.search(r"saved to (/artifacts/[^\s]+)", output)
    if not matched:
        raise RuntimeError(f"Gate Job {name} did not produce a report")
    destination = out / f"{name}.json"
    kubectl(context, "cp", f"corpus-loader:{matched[1]}", os.path.relpath(destination))
    return json.loads(destination.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for case in CASES:
        parser.add_argument(f"--{case}", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--reviewed-golden", type=Path,
                        help="Required when golden question reviews were deferred")
    parser.add_argument("--context", default="rahbar-a3")
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    parser.add_argument("--promote", action="store_true", help="Roll out the passing top-k 6 candidate")
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%y%m%d%H%M%S")
    remote = f"/artifacts/scored-{stamp}"
    outputs = {case: args.out / f"scored-{case}-{stamp}.json" for case in CASES}
    try:
        for case in CASES:
            source = getattr(args, case.replace("-", "_"))
            raw = json.loads(source.read_text(encoding="utf-8"))
            if raw.get("pilot") is not False or raw.get("status") != "complete":
                raise ValueError(f"{source} must be a complete graded evaluation")
            if raw.get("golden_review_pending") and not args.reviewed_golden:
                raise ValueError("Provide --reviewed-golden for the deferred question reviews")
            golden_args = (["--reviewed-golden", str(args.reviewed_golden)]
                           if raw.get("golden_review_pending") else [])
            run_module("eval.run_ragops_eval", "--review-result", str(source), "--reviews",
                       str(args.reviews), "--out", str(outputs[case]), *golden_args)
            reviewed = json.loads(outputs[case].read_text(encoding="utf-8"))
            if any(run["metrics"]["answers"]["faithfulness"] is None for run in reviewed["runs"]):
                raise ValueError(f"{case} still needs human labels for one or more answers")
        run_module("eval.compare_drift", "--before", str(outputs["baseline"]), "--after",
                   str(outputs["batch-b"]), "--out", str(args.out / f"final-drift-{stamp}.json"))

        ctx = args.context
        kubectl(ctx, "exec", "corpus-loader", "--", "mkdir", "-p", remote)
        for case in ("baseline", "top-k-1", "top-k-6"):
            kubectl(ctx, "cp", os.path.relpath(outputs[case]), f"corpus-loader:{remote}/{case}.json")
        restrictive = gate(ctx, stamp, remote, "top-k-1", args.out)
        candidate = gate(ctx, stamp, remote, "top-k-6", args.out)
        if restrictive["decision"] != "reject" or candidate["decision"] != "release":
            print("Recorded both measured decisions. The expected reject/pass pair was not observed.")
            return 1
        if args.promote:
            config = candidate["candidate_configuration"]
            if config["collection"] != "rahbar-release" or config["top_k"] != 6:
                raise ValueError("Unexpected candidate configuration in the gate decision")
            print(kubectl(ctx, "set", "env", "deployment/api", "CHROMA_COLLECTION=rahbar-release", "TOP_K=6"))
            rollout = kubectl(ctx, "rollout", "status", "deployment/api", "--timeout=300s")
            (args.out / f"promotion-{stamp}.txt").write_text(rollout + "\n", encoding="utf-8")
            print(rollout)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Could not finalize scores: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
