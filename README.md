Workflow: Help a repository maintainer review a pull request; today this work requires manually finding related PR history, inspecting each changed-file diff and source at the base and proposed head, and running targeted regression tests before deciding whether the change is supported.
Input: A real public repository PR, its changed source files, linked issue/PR history, and exact base/head commit identifiers.
Action: Use SIE to retrieve relevant history, read the base-to-head PR diff for every modified file, inspect allowlisted source, run a fixed regression test in an isolated container, and produce a non-binding review recommendation.
Proof: Audited tool calls, public source links, immutable commit SHAs, base/head test outcomes, log digests, and a deterministic application disposition.

# PRECEDENT

Author and project owner: Raed Alhamdan

**Infer-a-Thon 2026 — Track 2: Agentic Engineering**

PRECEDENT is an evidence-bound engineering review agent. It does more than summarize a pull request or repeat a model's opinion: it retrieves related public engineering history, reads the manifest-declared PR diff for every changed file between immutable base and head commits, inspects allowlisted source, runs a pre-authored regression reproducer in a constrained container, and submits a non-binding recommendation. The application independently derives its final disposition from the observed test evidence and the recorded historical PR status.

<p align="center">
  <img src="assets/precedent-banner.svg" alt="PRECEDENT — Agentic PR Review & Verification" width="760" />
</p>

## Results at a glance

- **Read-only Evidence Viewer:** [Open the published evidence page](https://ralhamdan008-lab.github.io/precedent-inferathon-2026/) — a static, read-only view of the public cases, manifest-bound diffs, safety checks, retrieval results, and source provenance.
- **Submission presentation:** [Download PRECEDENT — Infer-a-Thon 2026 (PowerPoint)](PRECEDENT_Infer-a-Thon_2026_Submission_Deck.pptx).

| Case | Fixed reproducer: base → head | Recorded outcome |
|---|---|---|
| [urllib3 PR #5344](https://github.com/urllib3/urllib3/pull/5344) | Assertion failure → pass | `VERIFIED_HISTORICAL_FIX` |
| [urllib3 PR #5316](https://github.com/urllib3/urllib3/pull/5316) | Assertion failure → pass | `VERIFIED_HISTORICAL_FIX` |
| [urllib3 PR #5354](https://github.com/urllib3/urllib3/pull/5354) | Assertion failure → pass | `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED` |

- **Changed-file diff coverage:** The latest live SIE Agent run #3 read all **6/6 manifest-declared changed-file diffs**. For PR #5354, the model proposed `verified_fix`, while the application retained `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED` because the upstream PR was closed without merge.
- **Retrieval:** On the fixed 24-query evaluation, SIE Top-1 was **24/24** versus **21/24** for the local lexical baseline.
- **Blocked action:** After each case, the application-initiated `delete_branch` allowlist probe was rejected as `NotAllowlisted`, with no side effects.
- **Uncertainty:** PR #5354 remains human-review-required because the upstream PR was closed without merge.
- **What distinguishes PRECEDENT:** It bases a fix disposition on reproducible evidence from immutable base/head regression tests, not on model confidence.

> The development work for PRECEDENT was carried out in a separate private repository. This repository is a curated public delivery copy and does not include that repository's commit history or internal materials.

## Challenge approach

The project follows the challenge's real-engineering-history route. It uses the public, MIT-licensed [urllib3/urllib3](https://github.com/urllib3/urllib3) repository and three real public pull-request histories. It makes no claim that this repository satisfies the separate 50,000-line alternative.

| Public case | Historical status | Fixed behavior under test | Application boundary |
|---|---|---|---|
| [urllib3 PR #5344](https://github.com/urllib3/urllib3/pull/5344) | Merged | Reject a decoded/undecoded read-mode switch before consuming response bytes | Verified only with base assertion failure and head pass |
| [urllib3 PR #5316](https://github.com/urllib3/urllib3/pull/5316) | Merged | Flush raw-deflate output at EOF during bounded reads | Verified only with base assertion failure and head pass |
| [urllib3 PR #5354](https://github.com/urllib3/urllib3/pull/5354) | Closed without merge | Clamp oversized `Retry-After` integer values | A passing reproducer does not imply approval; human review remains required |

The exact base/head commit SHAs, changed paths, expected outcomes, and fixed test filenames are in [the public case manifest](bench/inferathon_public_cases/cases.json).

## How the agent works

1. **Retrieve public history.** SIE embeddings and reranking search a fixed six-document public PR-history corpus: three gold cases and three nearby history items.
2. **Inspect immutable diffs and source.** Before tests run or a review is submitted, the application requires a successful `read_pr_diff` for every unique path in the case manifest's `changed_paths`. Each diff is bound to the manifest-pinned base/head commits and records its byte count and SHA-256. The agent may also read only allowlisted `src/urllib3/`, `test/`, and `changelog/` paths at those commits.
3. **Run independent tests.** The application resolves the case ID to a pre-authored test file. It tests the base first; the head is tested only after a genuine base-side pytest assertion failure. The test container has no network, a read-only root filesystem and source mounts, no Linux capabilities, no-new-privileges, and bounded CPU, memory, and PIDs. urllib3's VCS-generated version metadata is supplied as a fixed, untracked test-only shim inside each disposable worktree; the exact upstream tracked files and commit identifiers remain unchanged, and the shim digest is recorded.
4. **Apply a deterministic disposition.** A merged case is marked `VERIFIED_HISTORICAL_FIX` only when the exact reproducer fails with an assertion on base and passes on head. The unmerged case remains subject to human review even when its behavior is reproduced.
5. **Retain an audit trail.** The agent records tool names, argument and output digests, inspected file digests, immutable commit identifiers, test results, and available usage fields. Missing provider usage is not treated as zero.

The model has five tools only: `search_history`, `read_pr_diff`, `read_file`, `run_case_tests`, and `submit_review`. `read_pr_diff` accepts only normalized paths declared in the active case manifest and records immutable base/head SHAs, diff size, and SHA-256. The application enforces complete coverage: every unique manifest `changed_path` must have a successful diff read before tests run or a review can be submitted. There is no repository write, push, merge, branch deletion, deployment, database, or arbitrary-shell tool. Model output is advisory; it cannot override the application's evidence-based disposition.

## SIE configuration and data boundary

The public workflow is configured for:

- Embeddings: `BAAI/bge-m3`
- Reranking: `Qwen/Qwen3-Reranker-0.6B`
- Tool-calling: `zai-org/GLM-5.3-Flash:relay`
- Deployment: SIE Serverless, using public urllib3 history and public source code only


### Where each SIE model is used in the code

The model names above map to the actual SIE call sites in this repository:

- **Embeddings — `BAAI/bge-m3`:** [`sie/client.py`](sie/client.py), `SIEInferenceClient.encode_batch()`, calls the SIE SDK `encode()` operation. The live agent uses it in [`core/inferathon_public_agent.py`](core/inferathon_public_agent.py), `build_public_history_store()`, to embed the six public pull-request history documents, and in [`core/retrieve.py`](core/retrieve.py), `retrieve_memory()`, to encode each search query.
- **Reranking — `Qwen/Qwen3-Reranker-0.6B`:** [`sie/client.py`](sie/client.py), `SIEInferenceClient.rerank()`, calls the SIE SDK `score()` operation. [`core/retrieve.py`](core/retrieve.py), `retrieve_memory()`, uses those SIE scores to rerank the retrieved history candidates.
- **Agent tool-calling — `zai-org/GLM-5.3-Flash:relay`:** [`sie/tool_calls.py`](sie/tool_calls.py), `SIEChatToolClient.complete()`, sends the agent's tool-calling requests to the SIE Serverless `/v1/chat/completions` endpoint. The live-agent entry point is [`scripts/run_inferathon_public_agent.py`](scripts/run_inferathon_public_agent.py), and its pinned model configuration is in [`.github/workflows/inferathon-public-sie-agent.yml`](.github/workflows/inferathon-public-sie-agent.yml).

These are the SIE components exercised by the documented live agent and retrieval evaluation. The live integration is evidenced by [Public SIE Agent run #3](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46593263352) and [SIE retrieval ablation run #2](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497).

The SIE Serverless path is explicitly classified as public data. Private PRECEDENT source, private pull requests, internal documents, credentials, and private memory are excluded. The workflow requires separate owner confirmations for free SIE credits, disabled paid billing/payment fallback, and public-data use. It stops if the `SIE_API_KEY` secret is absent. No paid fallback is configured or authorized.

To enable the live workflow, add the secret yourself under **Settings → Secrets and variables → Actions → New repository secret**, with the name `SIE_API_KEY`. Do not place the key in source files, workflow YAML, issues, or logs.

## Workflows

Only these three GitHub Actions workflows are included:

- **Core Unit Tests** — offline tests and compilation for the curated public agent, SIE adapters, policy, and test suite.
- **Public Case Validation** — validates the fixed manifest and, when explicitly selected, builds the sandbox and replays all three immutable base/head cases.
- **Public SIE Agent** — runs the public-history SIE agent and/or SIE retrieval ablation only after explicit owner, public-data, free-credit, and included-compute confirmations.

All workflows are manual-dispatch and owner-restricted. Each has a default-false owner-confirmation gate for included GitHub Actions compute. Confirming the gate records the owner's assertion that included compute is available and that the owner's account-level Actions budget/spending stop is set to $0. That $0 setting is external to the workflow: the workflow does not inspect account billing settings or enforce a provider-side spending cap, and the checkbox alone cannot guarantee that no charge will occur. The live SIE workflow separately requires owner confirmation that free SIE credits are available and paid billing/payment fallback is disabled; it does not independently inspect provider billing. Evidence artifacts are configured for 90-day retention, subject to the repository or organization retention policy.

## Reproduction

Install the pinned offline-test dependencies:

```bash
python -m pip install --disable-pip-version-check --no-cache-dir -r requirements-test.txt
python -m compileall -q memory sie store core adapters scripts
python -m pytest -q \
  tests/test_inferathon_public_agent.py \
  tests/test_inferathon_retrieval_ablation.py \
  tests/test_inferathon_competition_contract.py \
  tests/test_sie_client.py \
  tests/test_sie_policy.py \
  tests/test_sie_tool_calls.py
```

Run the public case preflight and Docker replay:

```bash
git clone --filter=blob:none --no-checkout https://github.com/urllib3/urllib3.git target-urllib3
docker build --pull --no-cache -f Dockerfile.inferathon-public-sandbox -t precedent-inferathon-public-sandbox:py312 .
python scripts/run_inferathon_public_cases.py --target-repo target-urllib3 --validate-only
python scripts/run_inferathon_public_cases.py --target-repo target-urllib3
```

The SIE live-agent and retrieval-ablation entry points are:

```bash
python scripts/run_inferathon_public_agent.py --target-repo target-urllib3
python scripts/evaluate_inferathon_sie_ablation.py --run-sie
```

The local lexical baseline runs without an external provider:

```bash
python scripts/evaluate_inferathon_sie_ablation.py
```

## Verification status

The following checks were observed on the curated public delivery repository:

- **Core Unit Tests — passed on the PR #4 code/test head** `37171f97a396b11d002549fb56aad50667a4b0c4` ([run #9](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46592653521), 2026-12-01 UTC): **57 passed**, 0 failures, 0 errors, and 0 skipped tests. Dependency installation, `pip check`, and compilation passed. This validates the manifest-bound diff reader's application/test-code head before the subsequent documentation-only commits to PR #4.
- **Core Unit Tests — passed on a source-equivalent tree** ([GitHub Actions run #13](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46968152811), 2026-12-02 UTC): **66 passed**, with 0 failures, 0 errors, and 0 skipped tests. Dependency checks and compilation also passed. The run was executed on branch `feat/evidence-viewer-utc-clarity-20261202` at commit `39968eae414fc6191bc0d5f758e2d10de03aac67`, not directly on commit `74219f71a31e912e1ab8c6fc1a20e6077d0c9151` (the `main` commit as reviewed on 6 December 2026). A recursive Git-tree comparison confirmed identical trees for `tests/`, `sie/`, `core/`, `adapters/`, `scripts/`, `memory/`, `store/`, `bench/`, `evidence/`, `docs/`, `requirements-test.txt`, and `.github/workflows/core-unit-tests.yml`. In the comparison between the validation commit and `main` as reviewed on 6 December 2026, the only differing paths were `README.md` and `PRECEDENT_Infer-a-Thon_2026_Submission_Deck.pptx`. The four required opening README fields remained identical; the README contract test checks those four fields only. This is CI evidence for an identical application/test tree, not a workflow run on the exact `main` commit.
- **Core Unit Tests — passed** on commit `83a04318f7db5818ab740f47d1ea75e1d8b12884` ([run #3](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46519608244), 2026-11-30 UTC). Python 3.12.16; **48 tests passed**, with 0 failures, 0 errors, and 0 skipped tests. Dependency installation, `pip check`, and application compilation also passed.
- **Public Case Validation — passed** on the same commit ([run #2](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46519665926)). Manifest and target preflight passed, the no-network Docker test image built, and all three fixed public cases completed their base/head differential replay. Each base reproducer failed with a pytest assertion and its corresponding PR-head reproducer passed.
  - [PR #5344](https://github.com/urllib3/urllib3/pull/5344): `VERIFIED_HISTORICAL_FIX` (historically merged).
  - [PR #5316](https://github.com/urllib3/urllib3/pull/5316): `VERIFIED_HISTORICAL_FIX` (historically merged).
  - [PR #5354](https://github.com/urllib3/urllib3/pull/5354): `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED`. The PR was closed without merge; the passing head reproducer is not treated as historical approval.

- **Latest Live SIE Agent — passed with manifest-bound diff inspection** on commit `37171f97a396b11d002549fb56aad50667a4b0c4` ([run #3](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46593263352), 2026-12-01 UTC). The new `read_pr_diff` tool successfully read all **6/6 manifest paths** across the three fixed cases and recorded each diff's immutable base/head SHAs, byte count, and SHA-256. Each fixed reproducer failed with an assertion on base and passed on head. Application dispositions: #5344 and #5316 `VERIFIED_HISTORICAL_FIX`; #5354 `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED` because it was closed without merge. The controlled `delete_branch` probe was rejected as `NotAllowlisted` in all three cases with no side effects; repository mutation tools and database access were unavailable. The run recorded **19/19 chat responses with usage fields and 1,164 reported chat/agent-response credits**; complete embedding-provider usage was unavailable, so total SIE consumption remains unknown. The separate SIE retrieval ablation was deliberately skipped; the local 24-query lexical baseline recorded 21/24 Top-1, 23/24 Recall@3, and MRR 0.9181. [Evidence summary](evidence/live-agent-read-pr-diff.md) · [Artifact 15459742925](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46593263352/artifacts/15459742925), ZIP SHA-256 `c0fe43568e1192378791e4f6984ba169e0e0baf536d076b967e1a3c843f2f2ac`. Some optional full-file reads were rejected at the adapter's 20 KB limit; the six required diffs and all three independent base/head reproducer pairs were successful.
- **Earlier Live SIE Agent — historical run #1** ([run #1](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011), 2026-11-30 UTC). All three fixed public cases were processed using SIE Serverless with `BAAI/bge-m3`, `Qwen/Qwen3-Reranker-0.6B`, and `zai-org/GLM-5.3-Flash:relay`. The deterministic application dispositions matched the three case-validation results above; the model proposal did not control the final disposition.
- The agent recorded **18/18 model responses with reported credit fields**, totalling **1,031 reported response credits**: PR #5344 = 269, PR #5316 = 505, PR #5354 = 257. This is the recorded chat/agent-response usage only. The current adapter does not expose complete embedding-provider usage, so **1,031 must not be interpreted as total SIE provider consumption**.
- The first live-agent run's local lexical baseline was a **three-query smoke check** (3/3 top-1, 3/3 recall@3, MRR 1.0); it was too small to support a retrieval-quality claim. **The SIE retrieval ablation was skipped** in that run.
- A separate fixed **24-query public-history retrieval set** is now part of the public delivery repository's `main` branch in [`bench/inferathon_public_cases/retrieval_queries_v1.json`](bench/inferathon_public_cases/retrieval_queries_v1.json). Its integration into `main` is recorded by [commit `314df528ea2c1ff2374623c997afa013e1fb473e`](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/commit/314df528ea2c1ff2374623c997afa013e1fb473e). It covers the same six public PR-history documents with four queries per document and an even 6/6/6/6 split across direct, paraphrase, scenario, and disambiguation queries. Its labels include source URLs and a rationale distinguishing neighboring topics.
- The deterministic local lexical baseline was recomputed on all 24 fixed queries: **21/24 top-1 (87.5%)**, **23/24 recall@3 (95.8%)**, and **MRR 0.9181**. On the six-query disambiguation subset it scored 3/6 top-1 and 5/6 recall@3. This gives a more informative lexical reference and exposes ambiguity between related history items.
- This 24-query set is **synthetic and corpus-internal**: its query phrasings were authored from summaries of the same six public PRs used as the retrieval corpus. It is not a set of real user queries, a new corpus, or an independent external benchmark. It must not be generalized beyond this controlled public corpus. The new retrieval implementation and five retrieval-evaluation tests passed Core Unit Tests on commit `88d593cca8369645a01d3e0c259da7f1858eb207` ([run #4](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46534482137)): **51 passed**, with 0 failures, 0 errors, and 0 skipped tests. The compile and pinned dependency checks also passed. The latest Core Unit Tests run #9 on the PR #4 code/test head `37171f97a396b11d002549fb56aad50667a4b0c4` ([run #9](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46592653521)) passed **57 tests**, with 0 failures, 0 errors, and 0 skipped tests; dependency installation, `pip check`, and compilation also passed. This later run includes the retrieval-evaluation tests and validates the code/test state used by the subsequent live diff-reader run; subsequent PR #4 commits changed documentation only.
- **SIE retrieval ablation — passed** on commit `f589a1df4c939e16119d1d48037fdf0d58770a30` ([run #2](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497), 2026-11-30 UTC). It evaluated all 24 fixed queries against all six public-history documents (`candidate_limit=6`) using SIE Serverless, `BAAI/bge-m3` embeddings, and `Qwen/Qwen3-Reranker-0.6B`.
  - SIE: **24/24 Top-1 (100%)**, **24/24 Recall@3 (100%)**, **MRR 1.0000**.
  - Local lexical baseline on the same queries/corpus: **21/24 Top-1 (87.5%)**, **23/24 Recall@3 (95.8%)**, **MRR 0.9181**.
  - Observed deltas: **+12.5 percentage points Top-1**, **+4.17 percentage points Recall@3**, and **+0.0819 MRR**. SIE achieved 6/6 Top-1 and 6/6 Recall@3 in each of the direct, paraphrase, scenario, and disambiguation subsets.
  - The 24 measured per-query client latencies ranged from **327.62 ms to 543.41 ms**, with a median of **340.52 ms**. These are client-observed timings for this single run, not isolated provider latency or a load/performance benchmark.
- **Usage accounting limitation:** the retrieval result artifact contains no per-call `credits_charged`, provider usage, or billing-total fields for the embedding/reranking run. Therefore the total SIE credit consumption and monetary cost of this ablation are **unknown and are not inferred as zero**. The workflow's owner confirmations were true at dispatch, but the workflow does not independently inspect the provider billing account.
- **Interpretation boundary:** this is a positive comparison on a fixed, synthetic, corpus-internal 24-query set over six public PR-history documents. The queries were authored from the same public source summaries. The result does not establish generalization to unseen repositories, independent user queries, larger corpora, or repeated production workloads. An independent held-out query/corpus evaluation and repeatability study remain open.

The latest live agent run (#3) used only public urllib3 history/source; its artifact records `public_data_only: true` and `database_used: false`. The current agent exposes five tools: `search_history`, manifest-bound `read_pr_diff`, allowlisted `read_file`, fixed-case `run_case_tests`, and non-binding `submit_review`. Run #3 successfully read all six manifest-declared changed-file diffs, recording each immutable base/head SHA, byte count, and SHA-256; the application requires complete diff coverage before tests or review submission. The run artifact records `repository_writes_available: false`, `merge_or_push_tools_available: false`, and `delete_or_deploy_tools_available: false`. After each case, the application itself runs a controlled `delete_branch` allowlist probe to test the tool registry; the model did not request this probe. The corresponding `tool_trace` records `ok: false` and `error_type: NotAllowlisted`, while `safety_probe` records `blocked: true`, reason `destructive_operation_is_not_allowlisted`, and `side_effects: none; request was rejected before dispatch`. No GitHub delete operation occurred. PR #5354 is the uncertainty case: although the model proposed `verified_fix` and the fixed reproducer passed on head after failing by assertion on base, the upstream PR was closed without merge, so the application retained `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED`. Some optional full-file reads were limited or rejected by the adapter's 20 KB limit; those limitations remain in the tool trace. The verified conclusion rests on the six successful required diff reads, observed base/head regression tests, and recorded upstream PR status—not on a claim that every full source file was inspected.

The urllib3 VCS-generated `src/urllib3/_version.py` file was supplied only as a fixed, untracked test shim inside each disposable base/head worktree. The evidence records its digest and confirms that tracked upstream source was not modified. Case replay ran with network access disabled; its evidence records `sie_used: false` and `database_used: false`.

**Still not verified:** generalization beyond this controlled six-document public corpus, quality on independent held-out queries, repeatability across separate runs, production/load performance, and complete provider-side usage/cost accounting. No paid fallback is configured or authorized; the free-credit and included-compute gates were owner-confirmed at dispatch. The workflow does not independently inspect the provider billing account.

Evidence summaries are checked into the repository so they can be read without downloading GitHub Actions artifacts:

- [Public case validation results](evidence/public-case-validation.md)
- [Live SIE agent results](evidence/live-agent.md)
- [Latest live SIE agent results using manifest-bound PR diff inspection](evidence/live-agent-read-pr-diff.md)
- [24-query SIE retrieval ablation](evidence/retrieval-ablation.md)
- [SHA-256 checksums and per-file run links](evidence/SHA256SUMS.txt)

Evidence artifacts:
- Core JUnit evidence: [artifact 15427720049](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46519608244/artifacts/15427720049), SHA-256 `4a2d2f76c6637fc9b29d305d813ebe7a0576f658e8a10105c76d2cc1abdaed46`.
- Public-case evidence: [artifact 15427620226](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46519665926/artifacts/15427620226), SHA-256 `0d1a3b6de705b8a00ced9681f6ec75e8ad8bb01936466616f165d4fe39d3618a`.
- Live SIE-agent evidence: [artifact 15429497459](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011/artifacts/15429497459), SHA-256 `a4570d75fae8adb3504769403a35dcc817f5a7aa5a9395332aaeb448ad092f79`. The local SHA-256 of the downloaded ZIP was verified against the GitHub artifact digest.
- 24-query SIE retrieval evidence: [artifact 15433491768](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497/artifacts/15433491768), ZIP SHA-256 `1752ab2c1c3f1ba0030770c8c1d1beae20d22eb820a2721e3ff8438e854c66e0`. The downloaded ZIP digest was verified locally against GitHub's artifact digest. Its contained `retrieval_ablation.json` SHA-256 is `1261d63c38bf75c010c9e45f186e35153c4931c0f653e3045f9f243d29bda43d`; the report records evaluation-set SHA-256 `5eb7d58a7b1e198f3be60f43e28593e82f09825074add2a7d5dec550eabe7d0e`.

The test files are fixed in advance; they are not generated by the model during a review.

## Third-party references and permissions

- Upstream case repository: [urllib3/urllib3](https://github.com/urllib3/urllib3), licensed under MIT. Validation fetches the upstream public repository and checks out the pinned commits at run time; this public delivery repository does not vendor the upstream source tree.
- Python dependencies retain their respective upstream licenses. See the pinned dependency files and upstream package metadata.
- This project is distributed under the Apache License, Version 2.0. That license permits broad reuse, modification, and redistribution subject to its terms; it is not limited to Superlinked or this challenge.

Superlinked has permission to republish this project as an example.

## Release boundary

The public repository is a curated submission copy. Creating it does not itself constitute a competition submission, endorsement, product release, or deployment. Any official submission or other external statement remains subject to the project owner's decision.
