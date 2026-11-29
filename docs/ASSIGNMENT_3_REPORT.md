# RAHBAR RAGOps

Nafay Hassan (i243095) and Irtaza Abid (24i-3085).

Software Construction and Development, Assignment 3. The experiments ran on the group's local
Kubernetes cluster. The appendix reproduces captured command output.

## RAGOps lifecycle

| Figure 3 stage | RAHBAR implementation | Evidence for the final PDF |
| --- | --- | --- |
| Ingest | The corpus loader stages a manifest and source files. The ingestion Job extracts readable text. `corpus/fetch.py`, `indexer/pipeline/ragops.py` | Batch A and Batch B Job logs |
| Verify | The Job records quality, completeness, recency and uniqueness per document. `indexer/pipeline/ragops.py` | Batch B verification report, including quarantine reasons |
| Update data lake | The artifacts PVC stores verified, quarantined and archived snapshots. `k8s/ragops/artifacts.yaml` | A deleted document's count and one archived version restored |
| Update retrieval sources | The Job embeds only changed or missing chunks, updates version flags and removes stale IDs. `indexer/pipeline/ragops.py` | First run, unchanged rerun, changed document, deletion and restore |
| Offline testing | The evaluator measures embedding, retrieval and answer behavior twice with a fixed seed. `eval/run_ragops_eval.py` | Seeded results, judge labels, and eight user-confirmed labels |
| Live testing | The candidate runs on a separate Service and collection. The live API captures a per-query trace. `k8s/ragops/candidate.yaml`, `api/app/trace.py` | Release gate, promotion and rollback traces |
| Check coverage | The coverage command matches live queries against the original and expanded golden sets. `eval/coverage.py` | Coverage before and after, uncovered topics, and Batch B drift comparison |

## Quality attributes

| Quality | Measurement and threshold | Evidence |
| --- | --- | --- |
| Adaptability | Chunk embeddings on unchanged data must be zero. Deleted IDs must have zero live chunks. | Ingestion reports |
| Monitorability | Allow a recall@5 drop of at most 0.02 and p95 latency of at most 1.25 times baseline. Require coverage of at least 85% at a cosine floor of 0.64. | Release thresholds and measured pilot coverage |
| Observability | Require at least one flag on the deliberate instruction canary and a corresponding guard action. Report similarity, abstention, cache behavior and p95 stage latency. | Windowed metrics and the canary trace |
| Traceability | Reconstruct the messages and context for a selected trace ID. Require the previous collection and embedding version after rollback. | Full trace and reconstruction output |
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

| Reviewed golden set | Queries covered | 85% coverage gate |
| --- | ---: | --- |
| Original 25 questions | 22 of 40 (55.0%) | Reject |
| With six topic additions | 31 of 40 (77.5%) | Reject |
| With twelve topic additions | 40 of 40 (100.0%) | Pass |

Every run used the same 40 simulated queries and the deployment's `nomic-embed-text` model at
the pilot-calibrated cosine floor of 0.64. The initial six additions targeted emerging topics.
Afterward, the uncovered queries grouped into course registration, attendance, academic standing,
campus rules and lost property. Six more questions addressed those topics. The full expansion
increased coverage by 45 percentage points on this log. The additions were chosen from observed
gaps, so the 100% score measures coverage on the simulated log used to guide the expansion.
[Six additions](../eval/results/coverage-20261128T145900974901Z.json) ·
[Twelve additions](../eval/results/coverage-20261128T145937260072Z.json)

### Pilot retrieval drift

| Retrieval metric | Batch A | Batch A with Batch B |
| --- | ---: | ---: |
| Recall@3 | 0.850 | 0.150 |
| Recall@5 | 0.900 | 0.150 |
| MRR | 0.763 | 0.125 |
| nDCG@5 | 0.798 | 0.132 |

The component diagnostic used the same embeddings and ranked the same 20 answerable questions.
The planted policy revision archived the June 2026 Academic Rules Handbook. The active-version
filter then excluded the original handbook pages that answer most of those test questions. The
diagnostic also records the embedding metrics and the typo comparison. The measured Batch B
section reports the full three-level comparison on the reviewed golden set.
[Diagnostic result](../eval/results/cluster-component-drift-diagnostic.json)

## Measured offline evaluation

| Baseline metric | Run 1 | Run 2 |
| --- | ---: | ---: |
| Embedding cosine gap | 0.34870 | 0.34870 |
| Embedding time per chunk | 252.05 ms | 234.88 ms |
| Maximum repeated-embedding difference | 0 | 0 |
| Retrieval recall@3 | 0.85 | 0.85 |
| Retrieval recall@5 | 0.90 | 0.90 |
| Retrieval MRR | 0.71250 | 0.71250 |
| Retrieval nDCG@5 | 0.76081 | 0.76081 |
| Faithfulness, Codex judge | 9 of 13 | 9 of 13 |
| Correct abstentions | 4 of 5 | 4 of 5 |
| Answerable questions answered | 12 of 20 | 12 of 20 |
| Citation validity | 1.00 | 1.00 |
| Latency p50 | 20.70 s | 20.88 s |
| Latency p95 | 38.04 s | 34.72 s |
| Pipeline errors | 0 | 0 |

Both runs used seed 4032 and the same 25 questions. Typos left recall unchanged but reduced MRR
by 0.05250 and nDCG@5 by 0.03910 in both runs. Embedding time fell by 17.17 ms per chunk and
answer p95 fell by 3.32 s in the second run. The measured rankings and answer scores stayed
the same. The fixed seed controls sampling. Host load and model readiness can still affect latency.

Codex checked the claims against the retrieved passages. That review found factual errors even
when the citation metadata matched the retrieved pages. The eight user-confirmed, AI-suggested
labels matched the judge on all eight baseline answers (100%). The sample included six supported
and two unsupported answers. The supplied review records confirmation of suggested labels, so
an independent human agreement rate remains unverified.
[Baseline results](../eval/results/scored-baseline-261128142102.json) ·
[Faithfulness labels](../eval/results/assignment3-baseline-faithfulness-labels.json) ·
[User-confirmed labels](../eval/results/assignment3-human-faithfulness-labels.json) ·
[Agreement result](../eval/results/assignment3-faithfulness-agreement.json)

## Measured release decision

| Metric | Baseline top-k 5 | Restrictive top-k 1 | Expanded top-k 6 |
| --- | --- | --- | --- |
| Embedding cosine gap, both runs | 0.3487 | 0.3487 | 0.3487 |
| Recall@5, both runs | 90% | 55% | 90% |
| Recall@5 after typos, both runs | 90% | 45% | 90% |
| Faithfulness, both runs | 69.2% | 64.7% | 64.3% |
| Correct abstention, both runs | 80% | 80% | 80% |
| Answerable response rate, both runs | 60% | 80% | 65% |
| Citation validity, both runs | 100% | 100% | 100% |
| p95 latency, runs 1 and 2 | 38.04 s and 34.72 s | 24.30 s and 18.10 s | 23.38 s and 23.16 s |

Kubernetes rejected top-k 1 in both seeded runs. It fell below the 88% minimum recall@5 and
90% minimum faithfulness despite improving latency and producing more answers. Kubernetes
also rejected top-k 6 in both runs. It passed the retrieval, latency and abstention thresholds
while missing the faithfulness floor. The live deployment remained on top-k 5, collection
`rahbar` and embedding version `0a109f422b47`. The passing gate example uses saved fixture scores.
Host conditions changed during the sequence, including a memory resize and the top-k 1 recovery.
These conditions can affect the latency comparison.
[Measured top-k 1 gate](../eval/results/grade-top-k-1-261128152003.json) ·
[Scored top-k 1 runs](../eval/results/scored-top-k-1-261128151018.json) ·
[Measured top-k 6 gate](../eval/results/grade-top-k-6-261128153944.json) ·
[Scored top-k 6 runs](../eval/results/scored-top-k-6-261128151915.json)

A follow-up held top-k at 5 and changed only the prompt, asking the model to quote the
shortest relevant evidence. Both runs held recall@5 at 90% and improved judged faithfulness
from 69.2% to 81.0%, below the 90% threshold. Correct abstention fell from 80% to 20% because
the model sometimes quoted a passage that did not answer the question. Run 1 also missed the
p95 latency limit (49.32 s against 47.54 s). The gate rejected the prompt, and the live
deployment stayed on the baseline.
[Extractive gate result](../eval/results/grade-extractive-261129133523.json) ·
[Scored prompt runs](../eval/results/scored-extractive-261129130420.json)

The evidence-proof candidate ranks retrieved quotations and returns a verbatim excerpt with
its source. It asks the model to choose when the leading excerpt has weaker lexical overlap,
and abstains when it cannot select admissible evidence. It kept top-k at 5. Both seeded runs
passed all 10 release checks at the existing thresholds. Recall@5 held at 90%, correct
abstention was 5 of 5, and the candidate returned answers for 19 of 20 answerable questions.
All 19 distinct emitted answers matched their cited retrieved passages verbatim. p95 latency
was 6.24 s and 6.08 s. The configured faithfulness gate checks source support. Some matches
were off-topic or incomplete, including an unrelated withdrawal quote for the FYP-I approval
question and an earlier annual-report excerpt for the 2023–24 publications question.
After the passing gate, Kubernetes rolled the evaluated image out to all three live API
replicas. A new uncached library query confirmed collection `rahbar-release` and embedding
version `0a109f422b47`. The trace cites the handbook's student ID rule.
[Passing gate](../eval/results/grade-evidence-proof-261129140827.json) ·
[Scored evidence-proof runs](../eval/results/scored-evidence-proof-261129140600.json) ·
[Rollout log](../eval/results/promotion-evidence-proof-261129140827.txt) ·
[Live trace](../traces/assignment3-evidence-proof-live.jsonl)

## Measured Batch B drift

| Metric | Batch A | Batch A with Batch B |
| --- | --- | --- |
| Embedding cosine gap, both runs | 0.34870 | 0.34870 |
| Embedding time per chunk, runs 1 and 2 | 252.05 ms and 234.88 ms | 252.83 ms and 226.18 ms |
| Maximum repeated-embedding difference | 0 | 0 |
| Retrieval recall@3 | 0.85 | 0.50 |
| Retrieval recall@5 | 0.90 | 0.55 |
| Retrieval MRR | 0.71250 | 0.43500 |
| Retrieval nDCG@5 | 0.76081 | 0.46398 |
| Retrieval recall@5 with typos | 0.90 | 0.55 |
| Faithfulness, Codex judge | 9 of 13 | 7 of 13 |
| Correct abstentions | 4 of 5 | 4 of 5 |
| Answerable questions answered | 12 of 20 | 12 of 20 |
| Citation validity | 1.00 | 1.00 |
| p50 latency, runs 1 and 2 | 20.70 s and 20.88 s | 17.61 s and 17.44 s |
| p95 latency, runs 1 and 2 | 38.04 s and 34.72 s | 28.56 s and 24.05 s |

Unless shown separately, each value held in both runs. The two experiments used top-k 5 and
the same 25 questions, random seed, models and embedding timing sample. In each run 16 questions
changed in retrieved pages or answer behavior. The manifest archived the previous academic
rules handbooks when it selected the planted policy proposal. The withdrawal deadline question
`a3-12` lost its reference to Rule 4.25 on page 23 of the June handbook. With only the remaining
passages, the answer gave an unspecified last date. Overall response and abstention rates held,
while fewer of the returned answers were grounded.
[Scored Batch B runs](../eval/results/scored-batch-b-261128153909.json) ·
[Metric and per-question deltas](../eval/results/final-batch-b-drift.json)

### Observed cluster behavior

An intentionally unavailable collection stopped the local API rollout. Kubernetes restored the
previous Deployment revision, and the next recorded trace identified collection `rahbar` and
embedding version `0a109f422b47`. That query abstained after the citation validator rejected one
model citation. Its captured provider messages and retrieved chunk metadata are available for
inspection. The fixture gate passed with its saved thresholds and failed after tightening the
ConfigMap's p95 latency multiplier on the same fixture reports. The failing limit was 105 ms
against a fixture score of 110 ms. Both seeded runs must pass the actual gate. It requires at
least 90% faithfulness and 95% citation validity, with no drop in correct abstentions or in the
share of answerable questions answered. The fixture result checks the release mechanism.
[Rollback transcript](../eval/results/kubernetes-rollback-pilot.txt) ·
[Trace and prompt](../eval/results/cluster-rollback-prompt.json) ·
[ConfigMap fixture run](../eval/results/cluster-gate-fixture-smoke.txt)

| Workload | Pilot observation | Requests and limits |
| --- | --- | --- |
| Evaluation API | Up to 138 mCPU and 552 MiB across the graded runs. | Request 250 mCPU and 256 MiB. Limit 500 mCPU and 768 MiB. |
| Chroma | Up to 189 mCPU and 1,406 MiB across the graded runs. | Request 100 mCPU and 1 GiB. Limit 1 CPU and 2 GiB. |
| Ingestion Job | 589.20 mCPU in one sample and 222 MiB in another. | Request 100 mCPU and 256 MiB. Limit 700 mCPU and 1,200 MiB. |
| Evaluation Job | Up to 65 mCPU and 30 MiB across the graded runs. | Request 100 mCPU and 128 MiB. Limit 500 mCPU and 512 MiB. |

The baseline brought Chroma close to its initial 1 GiB limit. The cluster resized the running
container to a 1 GiB request and 2 GiB limit without a restart. The ingestion Job can burst above
its CPU request during indexing. These samples measure usage at discrete moments during the run.
During top-k 1, the Minikube node reached about 95% of its enclosing container limit and the API
became unreachable. Raising that limit from 4.69 to 5.44 GiB restored access. The first seeded
run was recovered from the artifacts PVC. The interrupted second run was restarted with verified
input hashes and the original embedding sample. Its latency reflects the recovered cluster.
[Post-ingestion sample](../eval/results/kubernetes-resources-after-b-pilot.txt) ·
[Graded run samples](../eval/results/assignment3-resource-samples.jsonl) ·
[Ingestion sample](../eval/results/kubernetes-resources-ingest-pilot.txt) ·
[Indexer sample](../eval/results/resources-20261126T090908Z.json) ·
[Preserved first run](../eval/results/incomplete-top-k-1-261128144619.json)

### Trace diagnosis for Part B question a3-06

The graded baseline trace records collection `rahbar` and the query about entering FYP-I with two courses missing.

The Academic Rules Handbook page 21 mentions general approval by the Head of Department under Rule 4.12.

The same passage distinguishes the one-course exception in Rule 4.13 from the campus director's two-course exception in Rule 4.14.

The retrieved prospectus page 2 also gives two-course approval to the campus director.

The answer used the general approval language for the two-course case despite retrieving the specific exception.
[Question trace](../traces/assignment3-baseline-fyp-approver.jsonl) ·
[Canary trace](../traces/injection-canary-pilot.jsonl)

### Short answers

**a. Verification.** Uniqueness caught three planted problems, two exact copies and one near copy.
The injected instruction passed document verification. The retrieval guard flagged and excluded
that instruction when the passage reached the query pipeline.

**b. Testing levels.** The pilot embedding gap stayed at 0.349, and repeating the embedding
produced a maximum difference of 0. After Batch B, retrieval recall@5 fell from 0.90 to 0.15
because the current-version filter excluded the handbook pages referenced by the test questions.
The embedding metric cannot reveal a document excluded by a retrieval filter.

**c. Version history.** Superseded documents are archived and excluded from current retrieval.
The restore demonstration reinstated the earlier rules by switching version metadata with zero
new embeddings. Permanent deletion would remove the archived source and, if its chunks were
also deleted, would require recovering and re-embedding that document before serving it again.

**d. Metric confidence.** In the pilot, absolute p95 latency has the most uncertainty.
A few slow requests can move the percentile in a small run. Model warm-up and CPU contention
on the local cluster can also change it between runs with identical seeds.

**e. Design choice.** Query coverage was the hardest to translate into a local threshold.
The report applies the paper's coverage idea using the deployment's own embedding model.
Calibrating on the simulated baseline and the 12 held-out queries moved the cosine floor from
0.75 to 0.64. The coverage gate remains at 85 percent.

**f. Kubernetes ownership.** The artifacts PVC persists documents, archived versions and reports.
Chroma's StatefulSet and storage persist the index. A CronJob schedules the ingestion Job,
whose indexer writes to the vector store. The release-gate ConfigMap supplies thresholds to the
evaluation Job. Separate API Deployments and Services serve live and candidate traffic.

### Assessment limits

Eight golden questions were manually reviewed. The LLM judge scored 52 distinct answer and
evidence records across the original four evaluation configurations. Eight baseline answer
labels were user-confirmed after AI suggestions. The evidence-proof run uses a separate
verbatim check. Its passing gate records source support, abstention and retrieval thresholds.
The answerable response rate records whether the API returned an answer. It does not measure
whether the answer fully addressed the question.
[Evaluation labels](../eval/results/assignment3-llm-faithfulness-labels.json)

## Contributions and AI statement

| Member | Assigned parts | Assigned responsibilities |
| --- | --- | --- |
| Irtaza Abid (24i-3085) | A, D and F | Verify and incrementally index documents, validate traces and guardrail evidence, and demonstrate Kubernetes Jobs and rollback. |
| Nafay Hassan (i243095) | B, C, E and G | Own the offline evaluation, release-gate comparison, drift and coverage analysis, and report assembly. |

The group is responsible for checking the golden questions and the generated answers against their evidence.
GitHub repository [SCD_ASSIGNMENT_3_RAHBAR](https://github.com/nafayhassan799/SCD_ASSIGNMENT_3_RAHBAR).

**AI statement.** Codex assisted with implementation, evaluation, test execution and report
drafting. The screenshots display captured cluster output. Eight golden questions were manually
reviewed.

## Screenshot appendix

The appendix includes Batch B verification and zero re-embedding, the three-level evaluation
summaries, measured and fixture gate logs, the canary trace and prompt reconstruction, the
coverage and Batch B comparisons, Kubernetes Job logs and resource samples, and rollback evidence.
It records the live deployment after the measured rejections and after the evidence-proof promotion.
