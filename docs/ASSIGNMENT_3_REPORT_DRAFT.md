# RAHBAR RAGOps

Nafay Hassan (i243095) and Irtaza Abid (24i-3085).

Assignment 3 report draft. Populate the remaining evaluation and release evidence before exporting
the final report and terminal screenshot appendix.

## RAGOps lifecycle

| Figure 3 stage | RAHBAR implementation | Evidence for the final PDF |
| --- | --- | --- |
| Ingest | The corpus loader stages a manifest and source files. The ingestion Job extracts readable text. `corpus/fetch.py`, `indexer/pipeline/ragops.py` | Batch A and Batch B Job logs |
| Verify | The Job records quality, completeness, recency and uniqueness per document. `indexer/pipeline/ragops.py` | Batch B verification report, including quarantine reasons |
| Update data lake | The artifacts PVC stores verified, quarantined and archived snapshots. `k8s/ragops/artifacts.yaml` | A deleted document's count and one archived version restored |
| Update retrieval sources | The Job embeds only changed or missing chunks, updates version flags and removes stale IDs. `indexer/pipeline/ragops.py` | First run, unchanged rerun, changed document, deletion and restore |
| Offline testing | The evaluator measures embedding, retrieval and answer behavior twice with a fixed seed. `eval/run_ragops_eval.py` | Both complete runs with human faithfulness labels and metric differences |
| Live testing | The candidate runs on a separate Service and collection. The live API captures a per-query trace. `k8s/ragops/candidate.yaml`, `api/app/trace.py` | Release gate, promotion and rollback traces |
| Check coverage | The coverage command matches live queries against the original and expanded golden sets. `eval/coverage.py` | Coverage before and after, uncovered topics, and Batch B drift comparison |

## Quality attributes

| Quality | Measurement and threshold | Evidence |
| --- | --- | --- |
| Adaptability | Chunk embeddings on unchanged data must be zero. Deleted IDs must have zero live chunks. | Ingestion reports |
| Monitorability | The gate limits recall@5 and p95 latency changes. The coverage gate uses the documented similarity and coverage thresholds. | Gate JSON and coverage JSON |
| Observability | Look for the intentionally placed canary and answer or abstention guard actions. | Windowed metrics and the canary trace |
| Traceability | Reconstruct the messages and context for a selected trace ID. Verify the collection and embedding version after rollback. | Full trace and reconstruction output |
| Reliability | Use a zero-unavailable rolling update. Size the workload from observed CPU and memory. | Rollout status, rollback and resource measurements |

## Results and interpretation

### Observed ingestion

| Kubernetes run | Chunks embedded | Chunks removed | Result |
| --- | ---: | ---: | --- |
| Batch A initial calibration | 515 | 0 | One false near-duplicate |
| Batch A after correcting the threshold | 82 | 0 | 597 total, no quarantined original documents |
| Verified Batch A unchanged | 0 | 0 | 597 total |
| Batch B preview from the same 597 stored vectors | 5 | 0 | 602 total, five quarantines and a new current version |
| Controlled change and deletion | 2 | 2 | Deleted seeds fixture has zero chunks |
| Controlled restore | 0 | 0 | Archived rules restored by changing version metadata |

The initial 0.98 near-duplicate floor classified the Student Handbook as a near-duplicate of the
Academic Rules Handbook at cosine 0.9866. The planted fixture scored 0.9990. The selected 0.995 floor
preserved both official handbooks and quarantined the planted near-duplicate.
Uniqueness found two exact copies and one near copy. Quality and completeness caught the corrupt PDF
and missing title. The instruction canary passed these document checks. Retrieval guardrails handle
the instruction separately.
[Batch A verification](../eval/results/cluster-ingest-a-verified.json) ·
[Unchanged run](../eval/results/cluster-ingest-a-verified-repeat.json) ·
[Batch B verification](../eval/results/cluster-batch-b-preview-ingestion.json) ·
[Change and deletion](../eval/results/cluster-proof-after.json) ·
[Restoration](../eval/results/cluster-proof-restore.json)

### Observed query coverage

| Cosine floor | Original golden set | Expanded set | 85% coverage gate |
| --- | ---: | ---: | --- |
| 0.75, starting point | 19 of 40 | 27 of 40 | Reject |
| 0.64, calibrated on baseline simulated queries | 27 of 40 | 36 of 40 | Pass |

Both runs used the same 40 simulated queries and the deployment's `nomic-embed-text` model.
The selected floor is the lowest setting on the tested grid with at most one baseline match
among the 12 held-out queries. Treat the calibration as specific to this simulated query set.
The four remaining gaps include two lost-property queries, one registration query and one
campus rules query.
[Starting run](../eval/results/coverage-20261126T090713826742Z.json) ·
[Calibrated run](../eval/results/coverage-20261126T090828016099Z.json)

### Observed retrieval drift

| Retrieval metric | Batch A | Batch A with Batch B |
| --- | ---: | ---: |
| Recall@3 | 0.850 | 0.150 |
| Recall@5 | 0.900 | 0.150 |
| MRR | 0.763 | 0.125 |
| nDCG@5 | 0.798 | 0.132 |

The component diagnostic used the same embeddings and ranked the same 20 answerable questions.
The planted policy revision archived the June 2026 Academic Rules Handbook. The active-version
filter then excluded the original handbook pages that answer most of those test questions. The
diagnostic also records the embedding metrics and the typo comparison. Full answer-level drift
requires both complete, team-reviewed evaluation runs.
[Diagnostic result](../eval/results/cluster-component-drift-diagnostic.json)

### Observed cluster behavior

An intentionally unavailable collection stopped the local API rollout. Kubernetes restored the
previous Deployment revision, and the next recorded trace identified collection `rahbar` and
embedding version `0a109f422b47`. That query abstained after the citation validator rejected one
model citation. Its captured provider messages and retrieved chunk metadata are available for
inspection. The fixture gate passed with its saved thresholds and failed after tightening the
ConfigMap's p95 latency multiplier on the same fixture reports. Its numeric inputs are synthetic.
[Rollback transcript](../eval/results/kubernetes-rollback-pilot.txt) ·
[Trace and prompt](../eval/results/cluster-rollback-prompt.json) ·
[ConfigMap fixture run](../eval/results/cluster-gate-fixture-smoke.txt)

The resource samples include 561 MiB for Chroma after multiple collections were loaded, 167 MiB for
an evaluation API pod, and 589.20 millicores for the indexer during ingestion. The overlay sets
Chroma's memory request to 640 MiB to allow room above the observed sample. Collect peak Job and
serving measurements before finalizing the remaining resource decisions.
[Post-ingestion sample](../eval/results/kubernetes-resources-after-b-pilot.txt) ·
[Indexer sample](../eval/results/resources-20261126T090908Z.json)

### Trace diagnosis for Part B question a3-01

The trace records collection `rahbar` with the superseded-document filter applied.

The highest-ranked passages came from page 2 of the prospectus.

The retrieved handbook chunk was from page 20, and the trace contains no handbook chunk from page 9.

The citation validator rejected one model citation.

The API consequently abstained. In the separate Batch B canary trace, the retrieval guard also
flagged and excluded the planted instruction.
[Question trace](../traces/part-b-abstention-pilot.jsonl) ·
[Canary trace](../traces/injection-canary-pilot.jsonl)

### Evidence still to add

Include both team-reviewed Part B runs, the measured C release decision and a successful promotion
if the gate passes. Compare all three Part B levels across Batch A and Batch B while keeping the
golden set fixed. Explain remaining run-to-run variation and include the trace diagnosis in the
final report.

Answer the six brief prompts from the assignment using your measurements and implementation.
Discuss which verification check caught the most issues and what slipped through. Contrast the
three testing levels in one measured example. Explain how archived bytes support rollback,
which metric is least dependable and why, and which RAGOps design choice was hardest to apply.
Map ownership of persistence, scheduling, release thresholds and serving to the Kubernetes objects.

## Contributions and AI statement

Fill the contribution table with each member's verified commits and actual work. Add the team's
two- or three-line AI statement. Verify that both members can explain the whole system.

## Screenshot appendix

Capture A verification and zero re-embedding, B three-level summary, C gate fail and pass,
D full trace and reconstruction, E coverage before and after, and F cluster inventory, Job logs,
the ConfigMap threshold change, rollout status, undo and the trace after undo. Include each terminal
command and all relevant output in the corresponding screenshot.
