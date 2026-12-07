# Architecture

`psearch` is one process with four stages. The CLI and the web app share them
through `pipeline.py`, so there is exactly one orchestration path.

```
browser History (SQLite)  →  top-100 domains (JSON cache)
        ↓
Parallel.ai /v1/search  (1 call, or 2 buckets + RRF)
        ↓
local cross-encoder rerank (flashrank / ONNX, CPU)
        ↓
log-scaled visit prior + per-domain decay
        ↓
CLI (rich)  or  web UI (FastAPI + one HTML file)
```

## 1. History → domain cache

`psearch sync` discovers the SQLite history databases of Chrome, Chromium, Edge,
Brave and Firefox, copies each one (plus its `-wal` / `-shm` siblings) into a
temp directory, and only then opens it. That copy step is why syncing is safe
while a browser is running.

URLs are reduced to a **host** with `tldextract`: scheme, port, path and `www.`
are dropped, everything else is kept, so `old.reddit.com` and `reddit.com` are
two separate entries. Host granularity lets the exclusion list target a single
subdomain, at the cost of occasionally spending two of the 100 slots on one
site.

Visit counts are summed per host, exclusions are applied (see
[configuration](configuration.md#domain-exclusions)), and the top *N* hosts are
written to `~/.cache/psearch/top_domains.json`. The cache is the only thing the
search path reads — a query never touches browser history.

## 2. Retrieval

A single `POST /v1/search` to Parallel.ai with
`advanced_settings.source_policy.include_domains` set to the cached domains.
The payload is validated before it leaves the process: no schemes, ports or
paths, no duplicates, and `include_domains + exclude_domains` never exceeds
Parallel's 200-entry cap. Anything that would trip a `422` is dropped locally
first.

### Two-bucket split + RRF

When `retrieval.split` is on (the default), the domain list is cut in two:

| Bucket | Contents | `max_results` |
| --- | --- | --- |
| A | the 25 most-visited domains | 20 |
| B | everything else | 20 |

Two calls, two result lists, fused with reciprocal rank fusion:

```
score(d) = Σ_buckets 1 / (k + rank_bucket(d)),  k = 60
```

RRF only needs ranks, so it does not matter that the two buckets return
different numbers of results or differently calibrated scores. Its practical
effect is that a handful of high-traffic sites cannot eat every slot: bucket A
contributes at most half the fused list.

`--no-split` sends one request instead, which is faster and slightly worse.

## 3. Local rerank

`ms-marco-MultiBERT-L-12` runs through flashrank on ONNX Runtime, CPU only. Each
candidate is flattened into `title | url_path | excerpt`, truncated to
`rerank.max_length` tokens per (query, passage) pair, and scored against the
query. Raw logits are squashed through a sigmoid to `[0, 1]`.

`--no-rerank`, or the toggle in the UI, returns Parallel's native order so the
two can be compared side by side.

If the ONNX model cannot be loaded or downloaded, psearch falls back to a
script-aware BM25-style lexical scorer and says so in `warnings`. That fallback
tokenises CJK into unigrams *and* bigrams; the reasoning is in
[languages](languages.md).

## 4. Personalisation

```
score = (1 - α) · rerank + α · log(1 + visits) / max(log(1 + visits))
α = 0.08
```

Relevance dominates; the visit prior only breaks ties, which is what makes the
result list feel "yours" without turning it into a bookmark list.

Ordering is then adjusted by a per-domain decay and a hard cap:

- the *n*-th result from the same domain is multiplied by `γ^(n-1)`, `γ = 0.85`;
- at most `max_per_domain = 3` results per domain survive inside the top `top_k = 10`.

## Latency

Measured on this machine, `mode: fast`, `split: true`, `max_length: 192`:

| Stage | Latin query | CJK query |
| --- | --- | --- |
| retrieval (2 calls + RRF) | 0.9–1.6 s | 0.9–1.6 s |
| rerank | ~0.6 s | ~1.2 s |
| post-processing | < 10 ms | < 10 ms |
| **total** | **2.5–3.2 s** | **2.5–3.2 s** |

The web UI preloads the reranker at startup, so the first query does not pay the
model-load cost. `GET /api/search` returns `latency_ms` with a per-stage
breakdown.

## Code map

| Module | Responsibility |
| --- | --- |
| `history.py` | database discovery, URL → host, exclusions, cache I/O |
| `parallel.py` | payload validation, API calls, RRF fusion |
| `rerank.py` | model loading, tokenizer repair, scoring, lexical fallback |
| `pipeline.py` | the four stages above, shared by CLI and web |
| `config.py` | `config.yaml` / `.env` loading, defaults |
| `cli.py` | `sync`, `query`, `serve` |
| `web/app.py` | FastAPI routes and app state |
| `web/static/index.html` | the entire UI: one file, inline CSS, no CDN |
