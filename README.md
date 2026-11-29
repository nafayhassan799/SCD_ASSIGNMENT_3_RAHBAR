# RAHBAR Assignment 3 — RAGOps on Kubernetes

[![CI](https://github.com/nafayhassan799/SCD_ASSIGNMENT_3_RAHBAR/actions/workflows/ci.yml/badge.svg)](https://github.com/nafayhassan799/SCD_ASSIGNMENT_3_RAHBAR/actions/workflows/ci.yml)

The recorded Kubernetes runs and traces are available in [evaluation results](eval/results/) and
[traces](traces/). The [report](docs/ASSIGNMENT_3_REPORT.md) gives the seeded baseline, both
measured release experiments, the evidence-proof rollout and the Batch B comparison. It identifies the fixture gate pass and
the agreement between the judge and eight user-confirmed, AI-suggested labels.

RAHBAR is a question-answering service for the publicly available FAST-NUCES corpus. The Python **indexer** extracts/OCRs official PDF documents and HTML pages, chunks the text by document structure, embeds it with a pinned model, and writes versioned evidence to ChromaDB. The **API** retrieves evidence, uses Ollama/Qwen2.5 to answer under a structured schema, checks citation metadata and numeric evidence, and abstains when support is missing. **Redis** caches suitable grounded responses. **nginx** serves the chat UI through Ingress.

**Observed local result, 8 November 2026:** nine university documents were indexed into **597 chunks**; the student's live `extract1` application returned a healthy `/readyz`. The final evaluation on the student's machine reported **15/15 automated answer checks, recall@3 = 1.0, recall@5 = 1.0, citation metadata validity = 1.0, abstention correctness = 1.0, and 0 errors**. This was partly a warm-cache test; the grading report should distinguish retrieved-evidence checks from an independent manual factuality assessment. Commit the **newest** `eval/results.json` and `eval/baseline.json` from your own machine (an older ZIP may contain older results).

## Assignment 3 · Part B offline evaluation

The Assignment 3 suite is separate from the Assignment 2 evaluator used by the inherited CI workflow.
Run these commands from the repository root with Python 3.12 or newer. See the
[Assignment 3 Kubernetes runbook](k8s/README.md) for cluster commands from a clean checkout.

```text
python -m pip install httpx==0.28.1 PyYAML
python -m eval.run_ragops_eval --validate-golden --pilot
```

`eval/golden.jsonl` contains 25 questions with 20 answerable, five unanswerable and nine hard
cases. Ground-truth references use 1-based PDF viewer pages. Review at least eight synthetic
questions by checking the expected answers against the sources. Set `reviewed_by` to the person who
checked each question. The evaluator's default follows the written brief. Use
`--allow-synthetic-authorship` when the instructor permits synthetic authorship.

```text
python -m eval.run_ragops_eval --validate-golden --allow-synthetic-authorship
```

To record cluster measurements while those reviews are underway, run
`python -m scripts.final_evaluations baseline --allow-synthetic-authorship --defer-question-review`.
Use the same frozen golden file and the baseline report for the two candidates and Batch B.
Add the reviewed golden file with `--reviewed-golden` when running `scripts.finalize_scores`.
Adding reviewer names preserves the measurement. Changes to question content or evidence require a
fresh measurement.

On the internal evaluation Deployment, set `RAGOPS_EVALUATION=1` and `LLM_SEED=4032` before startup.
Use the Ollama provider and an indexed corpus. The evaluation routes use the same answer and retrieval
services, bypass the semantic cache, and make evidence available for review. Access the evaluation
API over the internal Service or through port forwarding. Use the same Ollama instance as the API.

```text
python -m eval.run_ragops_eval --api http://127.0.0.1:8000 --ollama http://127.0.0.1:11434
```

One invocation runs the suite twice and writes a timestamped JSON result under `eval/results/`.
A seeded, single-character typo per answerable question provides a retrieval-only noise test.
Retrieval scores are macro-averaged by answerable question. A relevant document-page pair earns
ranked gain once, even if several chunks match it. Embedding time includes the Ollama HTTP
round trip and batching for a sample of up to 16 distinct retrieved chunks. Latency percentiles
measure the uncached end-to-end HTTP response. The result includes the per-metric differences between
the two runs. Timing can vary with model warm-up, host load, and network overhead.

For faithfulness, check whether every claim in each item in `faithfulness_review_items` is supported
by the supplied passages. Save a JSON object keyed by the displayed hashes, with `supported` (boolean),
`reviewer`, and `reason` for each item. Identify the actual reviewer or judge. If using an LLM judge,
the brief also calls for at least eight independent human labels and a reported agreement rate.
Apply the evaluation labels to the saved run:

For the human agreement check, record at least eight independent labels using the same answer
hashes and label format. Compare them with the scored report using
`python -m eval.compare_faithfulness --result <scored.json> --human-labels <human.json>`.
The command prints the agreement rate and identifies the answers where the labels differ.

```text
python -m eval.run_ragops_eval --review-result eval/results/<run>.json --reviews eval/results/<labels>.json
```

The score stays pending until all answers carrying claims are reviewed. Identical answers and evidence
across the two runs share a label. Run with `--pilot` while the questions are still a draft. Pilot files
are marked in the filename and JSON so they can be identified before reporting results.

## Assignment 3 · Part C top-k release experiment

The top-k experiments rejected both measured candidates. The follow-up experiment keeps
top-k at 5 and uses the optional `RAHBAR_PROMPT_TEMPLATE=extractive` prompt on the candidate
Deployment. It asks the same generator for short evidence quotations and preserves the
release thresholds. The evaluator records the prompt template so the gate can verify it is
the only pipeline setting that changed.

The evidence-proof follow-up selects verbatim excerpts and uses the same release thresholds.
Score a completed evidence-proof report with `python -m eval.verify_evidence_quotes --report <report.json>
--out <labels.json>`, then apply the labels using the standard review command. This verifies
the citation and quotation against the retrieved context. Relevance and completeness are
discussed in the report. See the recorded Kubernetes gate and rollout output before promoting.

Use the existing `TOP_K=5` as the baseline, `TOP_K=6` as the release candidate and `TOP_K=1` as
the deliberately restrictive candidate. These are experiment settings. The gate decides the outcome
from measured results.

Prepare the baseline and a separate candidate collection with the same corpus snapshot, chunking
settings and embedding model. Use the same API image, host, Ollama configuration and gold set. Run
the candidate on an internal Deployment and Service. Evaluate its two top-k settings in separate runs,
waiting for the target Deployment to finish rolling between them. Evaluate each target with the same
`--corpus-manifest` file verified against the indexed input so the gate can record its SHA-256.

```text
python -m eval.run_ragops_eval --api http://127.0.0.1:8000 --ollama http://127.0.0.1:11434 --corpus-manifest corpus/MANIFEST.md
```

Evaluate the baseline and both candidates with the Part B command, switching the API URL or
port-forward to the appropriate Service each time. Pass `--timing-from <baseline result>` for both
candidates so all runs time the same embedding inputs. Finish human faithfulness scoring for each
result using the Part B review command. Use those scored result paths below.

```text
python -m eval.release_gate --baseline eval/results/<baseline>.json --candidate eval/results/<top-k-1>.json
python -m eval.release_gate --baseline eval/results/<baseline>.json --candidate eval/results/<top-k-6>.json
```

The gate writes a timestamped decision to `eval/results/`, with baseline, candidate and delta metrics
for embedding, retrieval and answers in each seeded run. Exit 0 means release, 1 means reject,
and 2 means the experiment inputs could not be compared. Both candidate runs must pass.

The initial settings allow a two-percentage-point recall@5 loss and a 25% increase over the
corresponding baseline p95 to limit the cost of the extra passage. The faithfulness floor is 90% on
fully reviewed claim-bearing answers, and the citation validity floor is 95%, carried over from
Assignment 2. Correct abstention and answerable response rates must stay at least as high as the
baseline. Any pipeline error fails the gate. Use the measured baseline to review these thresholds
before recording the release decision.

The same JSON supplies a standalone ConfigMap for the evaluation Job. Apply it in the RAHBAR
namespace. Mount its `release_thresholds.json` key as a file and pass its path with `--thresholds`.
Edit the ConfigMap and rerun the gate against the same saved results to show the effect of a
threshold change. Part F handles candidate promotion and rollback after the evaluation.

```text
kubectl apply -k k8s/release-gate -n rahbar
```

## Assignment 3 · Parts A, D, E and F

- **A · Verify and update.** `python corpus/make_batch_b.py --out corpus/staging/batch-b` makes the
  ten planted fixtures alongside a copy of Batch A. The [Kubernetes runbook](k8s/README.md)
  gives the ingestion, repeat, deletion and archive restoration commands.
- **D · Trace and monitor.** `python scripts/trace_report.py --traces traces --id <trace-id>`
  reconstructs the provider messages. `python scripts/trace_report.py --traces traces --minutes 60`
  summarizes the time window. Trace stdout and the persistent directory capture the same records.
- **E · Measure coverage and drift.** Run `python -m eval.coverage --ollama http://127.0.0.1:11434`
  to report the nearest golden question for each of 40 simulated queries before and after adding
  six held-out questions. The 0.64 cosine floor is calibrated on the baseline simulated queries:
  it is the lowest of the tested settings to allow at most one match among the 12 held-out queries.
  The coverage target is 85%, following the assignment example. Re-run the same Part B set after
  Batch B and compare with
  `python -m eval.compare_drift --before <scored-a.json> --after <scored-a-plus-b.json>`.
  Evaluate the expanded golden set separately to track the effect of changing test coverage.
- **F · Deploy and release.** `kubectl apply -k k8s/ragops` provisions the resources.
  `kubectl apply -f k8s/eval-job.yaml` starts the default evaluation Job after corpus staging.
  The [Kubernetes runbook](k8s/README.md) includes the gate and rollout sequence.

## Architecture

```mermaid
flowchart LR
    Documents[FAST-NUCES documents] --> PVC[corpus-data PVC]
    PVC --> Job[Indexer Job and CronJob]
    Job --> Embed[Ollama embeddings]
    Embed --> Chroma[(Chroma StatefulSet PVC)]
    User[Browser] --> Ingress[Ingress]
    Ingress --> UI[nginx UI]
    Ingress --> API[FastAPI replicas]
    API --> Chroma
    API --> Redis[(Redis persistent cache)]
    API --> LLM[Ollama Qwen 2.5 on host]
```

```text
Official PDFs / HTML -> corpus/fetch.py -> corpus-data PVC
                                            |
                              standalone Indexer Job / CronJob
                                            |
                           Extract -> OCR -> clean -> structure-aware chunks
                                            |
                        pinned Ollama nomic-embed-text -> Chroma StatefulSet
                                                               |
Browser -> nginx UI -> Ingress -> FastAPI (3 replicas / HPA) ------+
                                         |       |               |
                                         |       +-> Redis cache |
                                         +-> Windows-host Ollama qwen2.5:7b
```

**Key invariant:** the API never indexes on startup. Chroma is a StatefulSet with one persistent writer. `/healthz` proves the API process is alive; `/readyz` checks Chroma availability, nonempty data, embedding-model metadata and Redis. This separation makes restarts and re-indexing safe.

## Windows CMD — clean clone / first installation

Prerequisites: Windows 10, Docker Desktop (Linux containers), Minikube with Docker driver and Calico, kubectl through Minikube, Python 3.12 with dependencies, and **Ollama on the Windows host** with `nomic-embed-text` and `qwen2.5:7b` downloaded. Make Ollama reachable at `host.minikube.internal:11434` from pods; keep it off the public internet.

```cmd
minikube start --driver=docker --cni=calico --memory=6144 --cpus=4
minikube addons enable ingress
minikube addons enable metrics-server
ollama list
docker build -t rahbar-api:extract1 api
docker build -t rahbar-indexer:lowmem1 indexer
docker build -t rahbar-ui:dev ui
minikube image load rahbar-api:extract1
minikube image load rahbar-indexer:lowmem1
minikube image load rahbar-ui:dev
minikube kubectl -- apply -k k8s/overlays/dev
```

At this point the API is **expected to be unready**, because the corpus has not been indexed. This is intentional, not a broken readiness probe.

Download the nine real sources once (ensure the `httpx` and `pyyaml` packages are installed in the selected Python environment):

```cmd
"C:\msys64\ucrt64\bin\python.exe" corpus\fetch.py
"C:\msys64\ucrt64\bin\python.exe" corpus\fetch.py --verify
```

The fetcher creates `corpus/raw/` and `_index.json`. With a standalone kubectl configured for the same context, `minikube kubectl -- apply -k` is equivalent to `kubectl apply -k`. The exact apply order is: (1) Kubernetes base resources and PVCs, (2) corpus fetch/verification, (3) upload the corpus to the PVC, (4) **real indexing Job**, (5) readiness/evaluation. Upload the *contents* of that folder to the persistent `corpus-data` PVC, mounted into `corpus-loader`:

```cmd
minikube kubectl -- get pod corpus-loader -n rahbar
minikube kubectl -- cp corpus/raw/. rahbar/corpus-loader:/corpus
minikube kubectl -- exec -n rahbar corpus-loader -- ls -l /corpus
```

**Only now** start the real, one-shot indexer. The Job is deliberately **not** in the automatic Kustomize application: blindly starting it against an empty PVC would fail. It runs the **real** pipeline (`args: []`, never `--dummy`) using the same Docker image and corpus mount as the CronJob.

```cmd
minikube kubectl -- apply -f k8s/base/indexer-job.yaml -n rahbar
minikube kubectl -- wait --for=condition=complete job/indexer-initial -n rahbar --timeout=900s
minikube kubectl -- logs job/indexer-initial -n rahbar
minikube kubectl -- port-forward -n rahbar service/api 8000:8000
```

Keep the port-forward command running in its **own** CMD window. In a different CMD:

```cmd
curl.exe --max-time 20 http://127.0.0.1:8000/readyz
"C:\msys64\ucrt64\bin\python.exe" eval\run_eval.py --api http://127.0.0.1:8000 --golden eval\golden.yaml --require-mix --out eval\results.json
"C:\msys64\ucrt64\bin\python.exe" eval\audit_saved_results.py eval\results.json
```

Re-index the real documents *without an API redeploy* (use a new Job name each time):

```cmd
minikube kubectl -- create job --from=cronjob/reindex manual-reindex-1 -n rahbar
```

**For an already working installation** (the student's current Minikube cluster), do **not** delete PVCs, reinstall the cluster, or run indexing again just to apply documentation or GitHub Actions files. The clean-clone procedure above is for a fresh environment.

## API and security checks

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Process liveness, no dependency checks |
| GET | `/readyz` | Chroma, nonempty collection, embedding pin, Redis readiness |
| POST | `/api/ask` | A 3–500-character question, grounded answer and retrieved citations |
| GET | `/metrics` | Prometheus request, latency, cache and fallback signals |

The latest numerical-fallback tests verify that a split official rule (e.g., the **two-semester freeze** on 2026 PDF page 22) can be reconstructed only from genuinely retrieved same-page text. The provider's output and citations are independently checked. Old policies are tagged `superseded`, and the retriever filters them out unless a historical version is explicitly requested.

## CI/CD and reproducibility

- `.github/workflows/ci.yml`: PR to `main` or push to `dev` — lint, API test coverage gate, indexer/evaluator tests, strict Kustomize manifests, Docker builds, Trivy checks and fixture-backed kind e2e evaluation.
- `.github/workflows/cd.yml`: push to protected `main` — tests, Docker Hub images tagged with the **full Git commit SHA**, ephemeral kind deployment and a smoke test through the **Ingress**.
- `eval/fixtures/`: small fictional documents used **only in CI**; a deterministic fixture-only HTTP embedding service is provided because GitHub runners cannot access the student's Windows-host Ollama. Its numbers do **not** replace real-corpus evaluation.
- `docs/CI-CD.md`: GitHub variable/secret names, branch protection, and link/evidence checklist.
- `corpus/MANIFEST.md`: real public document URLs and SHA256 checksums. PDFs/HTML themselves are not committed under `corpus/raw/`.

**No credentials or raw university documents belong in Git.** Never publish the Windows-host Ollama port to the internet. A green CI/CD run, Docker Hub tags, protected `main`, PR approval and evidence screenshots still require the owner to connect a GitHub remote and run the workflows; a local ZIP cannot prove them.

## Submission checklist

Before submitting, run `scripts/check_submission.py`, commit the real 15-question evaluation files, capture the GitHub CI and successful CD URLs, show SHA-tagged Docker Hub images, and confirm branch protection with one reviewer approval and a demonstrated blocked PR. Complete measured chunking/cache experiments and honest breakage analysis in `docs/` where their actual measurements are currently pending.

AI assistance is documented in `docs/AI-USAGE.md` and should be reviewed and amended by the submitting team.

## Real evidence capture

From the working Windows project, execute `scripts\capture_evidence.cmd` after updating HPA maxReplicas to 8 and while the API port-forward on 8000 is active. Inspect each created `docs/evidence/` file. Capture GitHub/PR/Docker Hub screenshots separately; the script cannot invent those external results. The optional hosted-LLM Secret manifest in `k8s/examples/` contains **only `REPLACE_ME`** and must not be applied to an Ollama-host installation.
