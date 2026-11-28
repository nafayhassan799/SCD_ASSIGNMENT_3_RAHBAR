# RAHBAR Assignment 3 on Kubernetes

Run from the repository root. The overlay assumes one Kubernetes node for the shared ReadWriteOnce
volumes. It needs an Ollama instance reachable at `OLLAMA_URL` in the `rahbar-config` ConfigMap.
Use the same embedding and generation models across the release experiment and record their versions.
For Minikube, the default Ollama URL points to the host. Set `EMBED_MODEL_VERSION` from the installed
embedding model's digest or ID before deploying the API. Install the ingress and metrics addons when
using Minikube.

```sh
minikube start --profile rahbar-a3 --driver docker
minikube --profile rahbar-a3 addons enable ingress
minikube --profile rahbar-a3 addons enable metrics-server
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
ollama list
docker build -t rahbar-api:assignment3 api
docker build -t rahbar-indexer:assignment3 indexer
docker build -t rahbar-ui:assignment3 ui
docker build -t rahbar-eval:assignment3 -f eval/Dockerfile .
minikube --profile rahbar-a3 image load rahbar-api:assignment3
minikube --profile rahbar-a3 image load rahbar-indexer:assignment3
minikube --profile rahbar-a3 image load rahbar-ui:assignment3
minikube --profile rahbar-a3 image load rahbar-eval:assignment3
kubectl apply -k k8s/ragops
kubectl -n rahbar set env deployment/api deployment/api-candidate EMBED_MODEL_VERSION=<ollama-model-id>
kubectl -n rahbar wait --for=condition=Ready pod/corpus-loader --timeout=180s
```

For a CPU-only pilot without host Ollama, use the in-cluster provider and a smaller generation
model. This changes the experimental baseline. Keep that model fixed across candidates.

```sh
kubectl apply -f k8s/ollama-local.yaml
kubectl -n rahbar rollout status deployment/ollama
kubectl -n rahbar exec deployment/ollama -- ollama pull nomic-embed-text
kubectl -n rahbar exec deployment/ollama -- ollama pull qwen2.5:1.5b
kubectl -n rahbar exec deployment/ollama -- ollama list
kubectl -n rahbar patch configmap rahbar-config --type merge -p '{"data":{"OLLAMA_URL":"http://ollama:11434","LLM_MODEL":"qwen2.5:1.5b"}}'
kubectl -n rahbar rollout restart deployment/api deployment/api-candidate
```

## A · Ingestion and archive recovery

Run the downloader and verify against the recorded manifest before staging. Keep a copy of the Batch A
metadata for its evaluation record.

```sh
python corpus/fetch.py
python corpus/fetch.py --verify
kubectl cp corpus/raw/. rahbar/corpus-loader:/corpus
kubectl -n rahbar create job ingest-a --from=cronjob/reindex
kubectl -n rahbar logs -f job/ingest-a
kubectl -n rahbar wait --for=condition=complete job/ingest-a --timeout=30m
kubectl -n rahbar create job ingest-a-repeat --from=cronjob/reindex
kubectl -n rahbar logs -f job/ingest-a-repeat
```

Collect the Batch A Part B result before staging Batch B as described below. Stage the combined
snapshot and run the Job again.

```sh
python corpus/make_batch_b.py --out corpus/staging/batch-b
kubectl cp corpus/staging/batch-b/. rahbar/corpus-loader:/corpus
kubectl -n rahbar create job ingest-b --from=cronjob/reindex
kubectl -n rahbar logs -f job/ingest-b
kubectl -n rahbar exec corpus-loader -- ls /artifacts/eval/results
```

For the change and deletion demonstration work on the staged Batch B fixtures. Edit one clean
Markdown fixture and restage it. Remove a different fixture from the staged PVC snapshot and
run a new ingestion Job. The report shows `chunks_embedded`, `chunks_removed` and
`counts_by_document_id` directly from Chroma. Recent, verified versions are active and older versions
are flagged as superseded. Reapply Batch B before collecting the drift results if you changed it.
Use the archived bytes to restore the original 2026 policy.

```sh
kubectl -n rahbar create job restore-policy --from=cronjob/reindex --dry-run=client -o yaml | kubectl set env --local -f - RAGOPS_RESTORE=academic-rules-handbook-jun-2026.pdf -o yaml | kubectl apply -f -
kubectl -n rahbar logs -f job/restore-policy
```

Run a Job with `RAGOPS_RESTORE=latest` to clear the override. Raw documents remain staged for replay.
Verified, archived and quarantined snapshots and the serialized writer state live on the artifacts
PVC. The Job publishes the current index, while the immutable snapshots retain the bytes used to
verify and restore documents.

## B, C and E · Evaluate, gate and compare

For the existing `rahbar-a3` cluster, the final evaluation launcher validates the reviewed golden
set, selects the requested collection and top-k, and downloads the Job result and transcript.
It checks that the previous evaluation has finished before changing the internal Service target. The release
cases use `rahbar-release`, a separate snapshot of Batch A. The drift case uses the verified
Batch B collection `rahbar-b-preview`.

```sh
python -m scripts.snapshot_release
python -m scripts.final_evaluations baseline
python -m scripts.final_evaluations top-k-1 --timing-from eval/results/<baseline-result>.json
python -m scripts.final_evaluations top-k-6 --timing-from eval/results/<baseline-result>.json
python -m scripts.final_evaluations batch-b --timing-from eval/results/<baseline-result>.json
```

After reviewing generated answers, combine the human answer labels into one JSON file. The scoring
launcher applies those labels, records the Batch B drift comparison, and runs the two gates as
Kubernetes Jobs. Append `--promote` when ready to roll out a passing release candidate.

```sh
python -m scripts.finalize_scores --baseline eval/results/<baseline>.json --top-k-1 eval/results/<k1>.json --top-k-6 eval/results/<k6>.json --batch-b eval/results/<batch-b>.json --reviews eval/results/<labels>.json
```

For the baseline, point the internal evaluation Deployment to the baseline collection at top-k 5,
wait for it to become ready and run the evaluation Job. Copy the completed draft or team-reviewed
golden file to the artifacts mount if it differs from the image copy.

```sh
kubectl -n rahbar set env deployment/api-candidate CHROMA_COLLECTION=rahbar TOP_K=5
kubectl -n rahbar rollout status deployment/api-candidate
kubectl apply -f k8s/eval-job.yaml
kubectl -n rahbar logs -f job/ragops-eval
```

To run a pilot or specify a PVC golden file, generate a distinct Job. Add `--set EVAL_PILOT=1` for a
pilot. Score the saved real baseline answers as described in the root README and copy the scored
artifact back to the PVC. Build the candidate collection from the same input revision before
changing the internal Deployment to top-k 1, then 6.

```sh
kubectl -n rahbar create job ingest-candidate --from=cronjob/reindex --dry-run=client -o yaml | kubectl set env --local -f - CHROMA_COLLECTION=rahbar-candidate -o yaml | kubectl apply -f -
kubectl -n rahbar wait --for=condition=complete job/ingest-candidate --timeout=30m
kubectl -n rahbar set env deployment/api-candidate CHROMA_COLLECTION=rahbar-candidate TOP_K=1
kubectl -n rahbar rollout status deployment/api-candidate
python scripts/render_eval_job.py measure-k1 --set EVAL_BASELINE=/artifacts/eval/results/baseline-scored.json --set EVAL_GOLDEN=/artifacts/golden.jsonl | kubectl apply -f -
```

Repeat with top-k 6 and a new Job name. For a gate without review labels, the measurement completes and
the gate rejects the candidate while the saved result can still be reviewed. Pass an existing
review file with `EVAL_REVIEWS` when replaying a known evaluation. To gate a scored result already
on the PVC, pass `EVAL_EXISTING_RESULT` and the scored baseline. Edit the threshold ConfigMap and
run the same gate under a different Job name to record changed behavior.

If an evaluation stops after its first run, copy the incomplete report from the path printed in the
Job log. Reuse it with `python -m scripts.final_evaluations <case> --resume-from <partial.json>`
and the original golden, timing and review-policy arguments. The evaluator checks the input hashes,
runtime configuration and embedding timing sample before combining the two runs.

```sh
python scripts/render_eval_job.py gate-k6 --set EVAL_BASELINE=/artifacts/eval/results/baseline-scored.json --set EVAL_EXISTING_RESULT=/artifacts/eval/results/k6-scored.json | kubectl apply -f -
kubectl -n rahbar logs -f job/gate-k6
kubectl -n rahbar edit configmap rahbar-release-gate
```

For E, keep top-k, golden file, seed and models fixed while replaying the baseline after Batch B.
Set `EVAL_TIMING_FROM` to the original run so the benchmark uses the same chunks without applying the release gate.
Run coverage and drift comparison as documented in the root README. Copy the PVC evidence to
`eval/results/` and `traces/` on the host using the individual paths reported by the Jobs.

## D and F · Observe the cluster, promote, and roll back

Get logs and inspect the persisted query traces. A live request uses the response's `request_id` to
identify its exact provider messages. Cache hits point to the originating trace. Ask the fictional
Riverstone desk question after staging Batch B and capture a trace that actually retrieved and
excluded the canary chunk.

```sh
kubectl -n rahbar logs deployment/api --all-pods=true --since=15m
kubectl -n rahbar port-forward svc/api 8000:8000
kubectl -n rahbar get all,pvc,configmap,cronjob,job
kubectl -n rahbar top pods --containers
```

Use `http://localhost:8000/metrics` through the port-forward. Record pod CPU and memory during
indexing, generation and evaluation to justify requests and limits. After a passing gate, promote
the evaluated collection and top-k through the live Deployment.

```sh
kubectl -n rahbar set env deployment/api CHROMA_COLLECTION=rahbar-candidate TOP_K=6
kubectl -n rahbar rollout status deployment/api
```

For the rollback demonstration, run a deliberately unavailable collection in the local demo
environment. With `maxUnavailable: 0`, the previous Ready replicas continue serving while the bad
revision blocks. Undo it and capture a new successful trace showing the restored collection and
embedding model version.

```sh
kubectl -n rahbar set env deployment/api CHROMA_COLLECTION=unavailable-demo-collection
kubectl -n rahbar rollout status deployment/api --timeout=45s
kubectl -n rahbar rollout undo deployment/api
kubectl -n rahbar rollout status deployment/api
```
