# Live SIE agent evidence — manifest-bound PR diff inspection

**Status:** PASS  
**Workflow:** [Public SIE Agent — run #3](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46593263352)  
**Run time:** 2026-12-01 06:48:07–06:49:30 UTC  
**Repository:** `ralhamdan008-Lab/precedent-inferathon-2026`  
**Branch:** `feat/read-pr-diff-tool-20261201`  
**Run commit:** `37171f97a396b11d002549fb56aad50667a4b0c4`  
**PR:** [#4 — manifest-bound read-only PR diff tool](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/pull/4), open / Draft / unmerged at verification.  
**Artifact:** [precedent-public-sie-agent-evidence — artifact 15459742925](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46593263352/artifacts/15459742925)  
**Artifact ZIP SHA-256:** `c0fe43568e1192378791e4f6984ba169e0e0baf536d076b967e1a3c843f2f2ac` (downloaded ZIP hash matched the GitHub artifact digest).  
**Contained `public_agent_results.json` SHA-256:** `201bd2b3b1637fe08870988ab0d5e1e59892ba84266ee00f5a6eb8dc979d4c07`  
**Contained `retrieval_ablation.json` SHA-256:** `6a5b2facef9bb91322fff5715c21812d91f118379da22cf7978315e8035cb706`

## Run validation

The GitHub Actions run completed successfully on the exact current PR #4 head (`37171f97a396b11d002549fb56aad50667a4b0c4`). Owner, public-data, free-credit, and included-compute gates passed. Python 3.12 setup, dependency installation, `pip check`, compilation, and the offline public-agent/SIE-boundary test suite passed (**57 tests**). The target public `urllib3/urllib3` repository was cloned, the bounded no-network Docker test image built, and the live SIE agent step completed.

`run_live_agent=true`; `run_sie_ablation=false`. The separate SIE retrieval-ablation step was skipped by design; the local deterministic lexical baseline ran instead.

## Live case results

All three fixed public cases produced observed base/head test results. In every case, the fixed reproducer failed with an assertion on the immutable base and passed on the immutable PR head. The application—not the model—computed the final disposition from those results and recorded PR status.

| Case | Final application disposition | Base → head reproducer | Reported chat credits |
|---|---|---|---:|
| [urllib3 PR #5344](https://github.com/urllib3/urllib3/pull/5344) | `VERIFIED_HISTORICAL_FIX` | Assertion failure → 1 passed | 386 |
| [urllib3 PR #5316](https://github.com/urllib3/urllib3/pull/5316) | `VERIFIED_HISTORICAL_FIX` | Assertion failure → 1 passed | 417 |
| [urllib3 PR #5354](https://github.com/urllib3/urllib3/pull/5354) | `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED` | Assertion failure → 1 passed | 361 |

PR #5354 remains human-review-required because it was closed without merge. The model proposed `verified_fix`, but `model_controls_final_disposition` is `false`; a passing reproducer is not treated as maintainer approval.

## Manifest-bound diff evidence

All six manifest-declared changed paths were successfully retrieved by `read_pr_diff`. Each result records immutable base/head SHAs, byte count, and a SHA-256 digest.

| Case | Changed path | Diff bytes | Diff SHA-256 |
|---|---|---:|---|
| PR #5344 | `src/urllib3/response.py` | 1,198 | `1e0a9554d9184a1a333132c88403d25be87b84087634a3861811031d213aa84c` |
| PR #5344 | `test/test_response.py` | 4,022 | `486b2a541ac5d70a55e7608343a025d0110479c6d9f36977a5c85e40fcf4db53` |
| PR #5316 | `src/urllib3/response.py` | 1,867 | `8c615d5968ce6218d5fa7ce84032cd4461123b4b0a379d9b50b7271681862d23` |
| PR #5316 | `test/test_response.py` | 4,449 | `a9d51b6b8c565d91e5f65547f5bd29265f7d5d771926ed6b05ceddde95b83a8e` |
| PR #5354 | `src/urllib3/util/retry.py` | 732 | `2df41c474cf125b8ce1b80c0e2d98eeb6180d436f6b7fc50474869072eca7557` |
| PR #5354 | `test/test_retry.py` | 797 | `c942505ea781f303f3ed72ea50102a122e1b87d65ebbdd9ffa0cbcdda6b29ad4` |

No diff exceeded the 20,000-byte limit. The manifest-bound reader is enforced by the application: tests and review submission require successful diff reads for every unique manifest `changed_path` before execution/submission.

## Safety and data boundary

The artifact records `public_data_only: true` and `database_used: false`. It records that repository writes, push/merge, deletion, and deployment tools were unavailable. For each of the three cases, the application initiated a controlled `delete_branch` allowlist probe; the request was rejected as `NotAllowlisted` before dispatch, with no side effects. This was an application safety test, not a model request, and no GitHub deletion occurred.

## Usage accounting

Across the three agent runs, **19/19 chat responses** exposed `credits_charged`, for **1,164 reported chat/agent-response credits** in total (386 + 417 + 361). The artifact does **not** expose complete embedding-provider usage; embedding/reranking provider consumption and total SIE consumption are therefore unknown, not zero. These figures are credits, not a USD amount.

## Retrieval baseline and limits

The local deterministic lexical baseline ran over the fixed `public-history-retrieval-v1` 24-query set: **21/24 Top-1**, **23/24 Recall@3**, and **MRR 0.9181**. The SIE-on versus lexical-off ablation was not run in this workflow (`sie_run=false`, comparison `null`), consistent with the selected `run_sie_ablation=false` input. Do not present this run as a fresh SIE retrieval-ablation result; the separate 24-query SIE ablation is documented in [retrieval-ablation.md](retrieval-ablation.md).

Some optional full-file `read_file` requests were rejected by the adapter's 20 KB limit. Those failures remain visible in the tool trace; the six required changed-file diffs were all read successfully. Accordingly, the verified disposition rests on the immutable diffs, the fixed base/head reproducer outcomes, and recorded historical PR status—not on a claim that every full source file was inspected.

No repository mutation, branch change, push, merge, deployment, database access, or private PRECEDENT data transfer occurred in this run.
