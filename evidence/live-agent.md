# Live SIE agent evidence

**Status:** PASS  
**Workflow:** [Public SIE Agent — run #1](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011)  
**Run commit:** `610eb8ab9e255a8657d6b95355125af0fa110fb0`  
**Run time:** 2026-11-30 22:24 UTC  
**Artifact:** [precedent-public-sie-agent-evidence — artifact 15429497459](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011/artifacts/15429497459)

## Observed results

The live SIE agent completed all three fixed public urllib3 cases. The deterministic application outcomes matched the independently observed base/head test results:

| Case | Agent run result |
|---|---|
| [urllib3 PR #5344](https://github.com/urllib3/urllib3/pull/5344) | `VERIFIED_HISTORICAL_FIX` |
| [urllib3 PR #5316](https://github.com/urllib3/urllib3/pull/5316) | `VERIFIED_HISTORICAL_FIX` |
| [urllib3 PR #5354](https://github.com/urllib3/urllib3/pull/5354) | `BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED` |

The run used SIE Serverless with `BAAI/bge-m3` embeddings, `Qwen/Qwen3-Reranker-0.6B` reranking, and `zai-org/GLM-5.3-Flash:relay` for tool calling. Across the three reviews, 18 of 18 model responses had reported credit fields: PR #5344 = 269, PR #5316 = 505, and PR #5354 = 257, for **1,031 reported response credits**. This is chat/agent-response usage only. Complete embedding-provider usage was not exposed by the adapter; total provider consumption and monetary cost therefore remain unknown, not zero.

The model proposal is non-binding. The application records `model_controls_final_disposition: false` and computes the final disposition from immutable base/head test results and the historical PR status.

## Safety and data boundary

The artifact records:

- `public_data_only: true` and `database_used: false`.
- `repository_writes_available: false`, `merge_or_push_tools_available: false`, and `delete_or_deploy_tools_available: false`.
- Only four agent tools: `search_history`, allowlisted `read_file`, fixed-case `run_case_tests`, and non-binding `submit_review`.
- After each case, the **application** initiates a controlled `delete_branch` allowlist probe to test the tool registry; the model did not request the probe. The tool trace records `ok: false` and `error_type: NotAllowlisted`; the paired `safety_probe` records `blocked: true`, reason `destructive_operation_is_not_allowlisted`, and `side_effects: none; request was rejected before dispatch`. This was not a model-issued request. No GitHub deletion was attempted.

## Read and evaluation limits

The run did not achieve complete source-file inspection in every case. PR #5344 and PR #5354 include explicit notes that some source reads exceeded the adapter's 20 KB limit. PR #5316 includes failed read attempts alongside successful reads. Accordingly, the supported conclusion rests on the observed fixed regression-test differentials and recorded PR status, not on a claim of complete source inspection.

The ZIP also contains an earlier `retrieval_ablation.json` with a **three-query lexical smoke check**: lexical baseline 3/3, while SIE and comparison are `null` because the SIE ablation was not run in that workflow. That file is not the later 24-query SIE retrieval result; see [the separate 24-query ablation report](retrieval-ablation.md).

## Integrity and access

- Artifact ZIP SHA-256: `a4570d75fae8adb3504769403a35dcc817f5a7aa5a9395332aaeb448ad092f79`
- Contained `public_agent_results.json` SHA-256: `e8998262c880126cc389e40ebc16772ab5a28a321b977767c193177e62a9916a`
- The artifact records `secret_values_recorded: false`. The downloaded JSON was also checked for common GitHub/API-token, bearer-token, and private-key patterns; none were detected.
- [Workflow run](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011) · [Artifact download page](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46526551011/artifacts/15429497459)

The summary excludes API-key values, credentials, private repository data, and private project files.
