"""Render a uniquely named evaluation Job with explicit environment overrides."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,55}[a-z0-9])?", args.name):
        parser.error("Use a lowercase Kubernetes Job name up to 57 characters")
    template = Path(__file__).resolve().parents[1] / "k8s" / "eval-job.yaml"
    job = yaml.safe_load(template.read_text(encoding="utf-8"))
    job["metadata"]["name"] = args.name
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {entry["name"]: entry["value"] for entry in container["env"]}
    for setting in args.set:
        key, equals, value = setting.partition("=")
        if not equals or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            parser.error(f"Invalid setting {setting!r}")
        env[key] = value
    container["env"] = [{"name": key, "value": value} for key, value in env.items()]
    print(yaml.safe_dump(job, sort_keys=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
