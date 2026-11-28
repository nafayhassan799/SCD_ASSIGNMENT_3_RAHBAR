"""Copy the verified Batch A index into a separate release collection using a Job."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .final_evaluations import kubectl

SNAPSHOT = """
import json
from pipeline.config import get_settings
from pipeline.store import get_client

client = get_client(get_settings())
baseline = client.get_collection('rahbar')
rows = baseline.get(include=['embeddings', 'documents', 'metadatas'])
if not rows['ids']:
    raise RuntimeError('The Batch A collection is empty')
if any(m.get('source', '').startswith('batch-b-') for m in rows['metadatas']):
    raise RuntimeError('The baseline already includes Batch B')
destination = client.get_or_create_collection('rahbar-release', metadata=baseline.metadata)
existing = set(destination.get(include=[])['ids'])
if existing - set(rows['ids']) or destination.metadata != baseline.metadata:
    raise RuntimeError('The existing release collection is incompatible with this snapshot')
for start in range(0, len(rows['ids']), 100):
    cut = slice(start, start + 100)
    destination.upsert(ids=rows['ids'][cut], embeddings=rows['embeddings'][cut].tolist(),
                       documents=rows['documents'][cut], metadatas=rows['metadatas'][cut])
if set(destination.get(include=[])['ids']) != set(rows['ids']):
    raise RuntimeError('Source and snapshot IDs differ after copying')
print(json.dumps({'source': 'rahbar', 'destination': destination.name, 'chunks': destination.count()}))
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="rahbar-a3")
    args = parser.parse_args()
    context = args.context
    name = f"release-snapshot-{datetime.now(UTC):%y%m%d%H%M%S}"
    try:
        job = json.loads(kubectl(context, "create", "job", name, "--from=cronjob/reindex",
                                 "--dry-run=client", "-o", "json"))
        job["spec"]["backoffLimit"] = 0
        container = job["spec"]["template"]["spec"]["containers"][0]
        container.update(command=["python", "-c", SNAPSHOT], args=[])
        print(kubectl(context, "apply", "-f", "-", payload=json.dumps(job)), flush=True)
        for _ in range(75):
            status = json.loads(kubectl(context, "get", f"job/{name}", "-o", "json"))["status"]
            if any(row["status"] == "True" and row["type"] in ("Complete", "Failed")
                   for row in status.get("conditions", [])):
                output = kubectl(context, "logs", f"job/{name}", "-c", "indexer")
                print(output)
                if not status.get("succeeded"):
                    return 1
                destination = Path("eval/results") / f"{name}.json"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(json.loads(output), indent=2) + "\n",
                                       encoding="utf-8")
                return 0
            time.sleep(2)
        raise RuntimeError(f"Snapshot Job {name} timed out")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Could not snapshot Batch A: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
