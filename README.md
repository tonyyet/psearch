# psearch

English | [简体中文](README.zh-CN.md)

Search only the sites **you** actually visit. `psearch` reads your browser
history, keeps your top 100 domains, and scopes every query to that list —
retrieval via Parallel.ai, reranked locally by a cross-encoder, then
personalised by how often you actually go to each site.

![psearch landing page](docs/img/ui.png)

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

## Install

```bash
python -m venv .venv
source .venv/bin/activate      # Windows:  .venv\Scripts\activate
pip install -e .               # or: pip install -e ".[dev]"

cp config.example.yaml config.yaml   # exclusions, index size, rerank model
cp .env.example .env                 # then add PARALLEL_API_KEY=...
```

`config.yaml` and `.env` are git-ignored, because one describes *your* browsing
habits and the other holds a credential. Neither is required — the defaults in
`src/psearch/config.py` work on their own.

### Or hand it to an agent

Paste this into Claude Code, Codex, Cursor, or anything else with a shell:

```text
Clone https://github.com/tonyyet/psearch, create a Python 3.11+ venv, pip install -e ., copy config.example.yaml to config.yaml and .env.example to .env, ask me for my Parallel.ai API key (I can get one at platform.parallel.ai) and save it as PARALLEL_API_KEY in .env, then run psearch sync, psearch query "rust async" and psearch serve --open, and tell me the URL — read docs/ if a step fails.
```

## Use

```bash
psearch sync                 # read browser history → ~/.cache/psearch/top_domains.json
psearch query "rust async"    # search, pretty output
psearch serve --open          # local UI at http://127.0.0.1:8000
```

`sync` copies the browser's SQLite file into a temp directory before reading it,
so it is safe while Chrome or Firefox is open.

```bash
psearch sync -b firefox -n 100          # explicit browser, index size
psearch sync --db-path "…/Default/History"
psearch query "…" -k 5 --no-split --no-rerank --json
psearch serve --port 8100
```

## How it works

Four stages, one process, shared by the CLI and the web app:

1. **Retrieve.** `POST /v1/search` with `source_policy.include_domains` set to the
   cached domains; the payload is validated and kept under Parallel's 200-entry cap.
2. **Split + fuse.** Your 25 most-visited domains go in bucket A, the rest in
   bucket B; both are merged with reciprocal rank fusion (`k = 60`), so a few
   high-traffic sites cannot eat every slot.
3. **Rerank.** `ms-marco-MultiBERT-L-12` (flashrank/ONNX, CPU) scores
   `title | url_path | excerpt` against the query and sigmoid-normalises to `[0, 1]`.
4. **Personalise.** `score = (1-α)·rerank + α·log(1+visits)`, `α = 0.08`, then
   per-domain decay `γ^(n-1)` with at most 3 results per domain in the top 10.

Reranking is the only language-sensitive stage. Chinese, Japanese and Korean
queries used to rank almost randomly on an English-only checkpoint; the
multilingual default fixes that, at ~2.4× the latency.

Exclusions match by **domain family**, so `google.com` also drops
`mail.google.com` and `google.com.hk`.

## Documentation

| Doc | Covers |
| --- | --- |
| [architecture](docs/architecture.md) | the four stages, scoring, latency, code map |
| [configuration](docs/configuration.md) | every `config.yaml` key, domain-family exclusions |
| [API & UI](docs/api.md) | HTTP endpoints, response shape, keyboard shortcuts |
| [languages](docs/languages.md) | why CJK queries failed, tokenizer repair, Korean |
| [development](docs/development.md) | tests, layout, deviations from the spec |
| [troubleshooting](docs/troubleshooting.md) | common errors and how to diagnose a bad result list |

Interactive API schema: `http://127.0.0.1:8000/api/docs`.

## Tests

```bash
pytest              # 114 tests, no network needed
```

## License

[MIT](LICENSE) © 2026 Tony Yet.

`psearch` sends your query text to Parallel.ai, but your browsing history and
domain list never leave the machine: history is read from a local SQLite copy,
and only the derived domain names are used to scope the API request.
