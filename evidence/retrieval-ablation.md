# SIE retrieval ablation — fixed 24-query evaluation

**Status:** PASS  
**Workflow:** [Public SIE Agent — retrieval ablation run #2](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497)  
**Run commit:** `f589a1df4c939e16119d1d48037fdf0d58770a30`  
**Run branch at dispatch:** `feat/public-retrieval-eval-v1-20261201`  
**Artifact:** [precedent-public-sie-agent-evidence — artifact 15433491768](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497/artifacts/15433491768)

## Evaluation design

The run evaluated 24 fixed, synthetic public-history queries against six public PR-history documents from `urllib3/urllib3` (`candidate_limit=6`). The query set has four six-query groups: direct, paraphrase, scenario, and disambiguation. Evaluation-set SHA-256: `5eb7d58a7b1e198f3be60f43e28593e82f09825074add2a7d5dec550eabe7d0e`.

The query file is now part of the public repository's `main` branch in [`bench/inferathon_public_cases/retrieval_queries_v1.json`](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/bench/inferathon_public_cases/retrieval_queries_v1.json). Its integration into `main` is recorded by [commit `314df528ea2c1ff2374623c997afa013e1fb473e`](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/commit/314df528ea2c1ff2374623c997afa013e1fb473e).

## Results

| Metric | SIE encode + rerank | Local lexical baseline |
|---|---:|---:|
| Top-1 | **24/24 (100%)** | 21/24 (87.5%) |
| Recall@3 | **24/24 (100%)** | 23/24 (95.8%) |
| Mean reciprocal rank | **1.0000** | 0.9181 |

Observed SIE-minus-lexical deltas were +12.5 percentage points Top-1, +4.17 percentage points Recall@3, and +0.0819 MRR. SIE scored 6/6 Top-1 and 6/6 Recall@3 in each of the four query groups.

SIE used `BAAI/bge-m3` embeddings and `Qwen/Qwen3-Reranker-0.6B` reranking through SIE Serverless. The local lexical baseline is deterministic and ran without an external provider.

## Interpretation and limits

This is a positive result on a fixed, synthetic, corpus-internal query set: query phrasings were authored from summaries of the same six public PR histories used as the corpus. It is not a set of real user queries or an independent held-out benchmark, and it does not establish generalization to unseen repositories, larger corpora, or production workloads.

The 24 client-observed query latencies ranged from 327.62 ms to 543.41 ms, with a median of 340.52 ms. These are timings from this single client-side run, not isolated provider latency or a load/performance benchmark.

The artifact exposes no per-call embedding/reranking `credits_charged`, provider usage, or billing-total fields. Total SIE credit consumption and monetary cost for this ablation are **unknown and are not inferred as zero**.

## Integrity and access

- Artifact ZIP SHA-256: `1752ab2c1c3f1ba0030770c8c1d1beae20d22eb820a2721e3ff8438e854c66e0`
- Contained `retrieval_ablation.json` SHA-256: `1261d63c38bf75c010c9e45f186e35153c4931c0f653e3045f9f243d29bda43d`
- [Workflow run](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497) · [Artifact download page](https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/46535123497/artifacts/15433491768)

The downloaded artifact was checked for common GitHub/API-token, bearer-token, and private-key patterns; none were detected. The published summary includes only public query/corpus references, measured results, and digests.
