# HTTP API and UI

`psearch serve` starts a FastAPI app on `127.0.0.1:8000` by default. Interactive
schema at `/api/docs`.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/` | Single-page UI |
| `GET` | `/api/search?q=&top=&mode=&split=&rerank=` | Returns `results`, `latency_ms`, `scoring` |
| `GET` | `/api/domains` | Cached domains, visit counts, last sync, runtime status |
| `POST` | `/api/sync` | Re-reads browser history; optional `{"browser": "firefox"}`. Reloads `config.yaml` first |
| `POST` | `/api/domains/exclude` | `{"domain": "x.com"}` — appends to `config.yaml` and prunes the cache |

`/api/search` returns the query, the ranked results and the bookkeeping for the
request:

```jsonc
{
  "query": "rust async",
  "results": [
    {
      "rank": 1,
      "url": "https://…",
      "title": "…",
      "domain": "example.com",
      "path": "/blog/async",
      "excerpt": "…",
      "bucket": "A",
      "rrf_score": 0.0484,
      "rerank_score": 0.8731,
      "visit_prior": 0.6214,
      "visit_count": 42,
      "base_score": 0.8530,
      "decay": 1.0,
      "final_score": 0.8530,
      "domain_position": 1
    }
  ],
  "latency_ms": {"retrieval": 1180, "rerank": 612, "postprocess": 4, "total": 1796},
  "mode": "fast",
  "split": true,
  "rerank": true,
  "scoring": "reranker",
  "reranker_backend": "ms-marco-MultiBERT-L-12",
  "domains_used": 44,
  "requests": 2,
  "candidates": 38,
  "warnings": []
}
```

`scoring` is `reranker` or `bm25` (the lexical fallback). `warnings` is where a
uniform-score rerank, a missing model or a pruned selection shows up; it is
almost never empty when something feels wrong.

Errors:

| Status | When |
| --- | --- |
| `400` | empty query, unknown `mode`, or `PARALLEL_API_KEY` unset |
| `409` | no domains indexed yet — sync first |
| `502` | Parallel rejected the request or the network failed |
| `503` | the app could not start at all |

## UI

The whole interface is one hand-written HTML file with inline CSS — no CDN, no
build step, so it renders offline.

| Key | Action |
| --- | --- |
| `/` | Focus the search box |
| `j` / `k`, `↓` / `↑` | Move between results |
| `Enter` | Open the focused result |
| `d` | Toggle the top-100 drawer |
| `Esc` | Close the drawer |

Each result row has an exclude button that calls `/api/domains/exclude`, which
is the fastest way to prune a domain you never want to see again.

## Running it

```bash
psearch serve --open            # bind 127.0.0.1:8000 and open a browser
psearch serve --port 8100
psearch serve --host 0.0.0.0    # only if you really want that
psearch serve --reload          # dev loop
```

The reranker is warmed during startup, so the first query does not pay the
model-load cost; the trade-off is a slightly slower `serve`.

The server is bound to loopback on purpose. It has no authentication, because it
assumes only you can reach it.
