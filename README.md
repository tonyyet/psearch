# psearch

English | [简体中文](README.zh-CN.md)

Search only the sites **you** actually visit. `psearch` reads your browser
history, keeps your top 100 domains, and scopes every query to that list —
retrieval via Parallel.ai, reranked locally by a cross-encoder, then
personalised by how often you actually go to each site.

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

cp config.example.yaml config.yaml   # tune exclusions, history limit, rerank model
cp .env.example .env                 # then put your Parallel key in .env
```

`.env`:

```
PARALLEL_API_KEY=...
```

Both files are git-ignored, because `config.yaml` describes *your* browsing
habits and `.env` holds a credential. With neither present, `psearch` still runs
on the defaults baked into `src/psearch/config.py`.

## Use

```bash
psearch sync                  # read browser history → ~/.cache/psearch/top_domains.json
psearch query "rust async"    # search, pretty output
psearch serve --open          # local UI at http://127.0.0.1:8000
```

`psearch sync` copies the browser's SQLite file into a temp directory before
reading it, so it is safe to run while Chrome or Firefox is open.

Useful flags:

```bash
psearch sync -b firefox -n 100          # explicit browser
psearch sync --db-path "…/Default/History"
psearch query "…" -k 5 --no-split --no-rerank --json
psearch serve --port 8100
```

## How ranking works

1. **Retrieval.** `POST /v1/search` with `advanced_settings.source_policy.include_domains`
   set to your cached domains. Payload is validated: no schemes, ports or paths,
   and `include_domains + exclude_domains` never exceeds Parallel's 200-entry cap.
2. **Two-bucket split + RRF** (default on). Bucket A is your 25 most-visited
   domains, bucket B the rest, each with `max_results: 20`. Results are fused with
   reciprocal rank fusion (`k = 60`), which stops a handful of high-traffic sites
   from eating every slot.
3. **Local rerank.** `ms-marco-MultiBERT-L-12` via flashrank/ONNX scores
   `title | url_path | excerpt` against the query, sigmoid-normalised to `[0, 1]`.
   `--no-rerank` / the UI toggle bypasses it so you can compare against the native order.
4. **Personalisation.** `score = (1-α)·rerank + α·log(1+visits)/max(log(1+visits))`
   with `α = 0.08`, then per-domain decay `γ^(n-1)` (`γ = 0.85`) with a hard cap of
   3 results per domain inside the top *K*.

## Configuration (`config.yaml`)

| Key | Default | Meaning |
| --- | --- | --- |
| `exclude_domains` | google, gmail, docs, slack… | Domain-family matched: `google.com` also drops `mail.google.com` and `google.com.hk` |
| `history.limit` | `100` | Domains kept in the index |
| `retrieval.mode` | `fast` | `fast` \| `turbo` \| `basic` |
| `retrieval.split` | `true` | Two-bucket split + RRF |
| `retrieval.bucket_a_size` | `25` | Size of the "most visited" bucket |
| `rerank.enabled` | `true` | Local cross-encoder |
| `rerank.model` | `ms-marco-MultiBERT-L-12` | Multilingual (105k vocab). `ms-marco-MiniLM-L-12-v2` is English-only but ~2.4× faster |
| `rerank.max_length` | `192` | Tokens per (query, passage) pair |
| `personalization.alpha` / `gamma` / `max_per_domain` / `top_k` | `.08` / `.85` / `3` / `10` | Post-processing knobs |

## Web API

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/` | Single-page UI |
| `GET` | `/api/search?q=&top=&mode=&split=&rerank=` | Returns `results`, `latency_ms`, `scoring` |
| `GET` | `/api/domains` | Cached domains, visit counts, last sync, runtime status |
| `POST` | `/api/sync` | Re-reads browser history (optional `{"browser": "firefox"}`); reloads `config.yaml` first, so hand edits to `exclude_domains` apply here |
| `POST` | `/api/domains/exclude` | `{"domain": "x.com"}` — appends to `config.yaml` and prunes the cache |

> Exclusions match by **domain family**, not by exact host:
>
> - an entry that is itself a registrable domain (`google.com`) removes that host,
>   every subdomain (`mail.google.com`, `scholar.google.com`) **and** its regional
>   variants (`google.com.hk`, `google.co.jp`, `google.co.uk`);
> - an entry that is a subdomain (`book.douban.com`) removes only that subtree —
>   the parent `douban.com` stays in the index;
> - IPs, `localhost` and single-letter brands (`t.co`) match only themselves, so
>   `t.co` never swallows `t.me`.
>
> Matching keys off the brand label, so a generic name can over-match
> (`time.is` also drops `time.com`); narrow such entries to a subdomain if that
> bites. Every exclusion still occupies no slot in the top-100, but a very long
> list is a sign that a single broader entry would do the job.

Interactive docs: `http://127.0.0.1:8000/api/docs`.

UI: `/` focuses the search box, `j`/`k` or `↑`/`↓` move through results, `Enter`
opens the focused result, `d` toggles the top-100 drawer, `Esc` closes it.

## Tests

```bash
pytest              # 114 tests, no network needed
```

Coverage highlights: locked/WAL SQLite copies, domain normalisation and
domain-family exclusions, 200-entry payload cap, RRF ordering, 422/401/503
handling, decay + cap ordering, cross-encoder fallback and tokenizer repair,
FastAPI routes via `TestClient`.

## Publishing to GitHub

The repository is published as **`psearch`** at
`https://github.com/tonyyet/psearch`, using the [GitHub CLI](https://cli.github.com/).

### One-time: create the remote and push

```bash
gh auth status                 # must be logged in with the `repo` scope
git init -b main               # skip if you already have a checkout
git add -A
git commit -m "Initial commit"

gh repo create psearch --public --source=. --remote=origin --push
```

`--source=.` builds the repo from the current directory, `--remote=origin` wires
up the remote, and `--push` pushes `main` in the same step. Useful variants:

```bash
gh repo create psearch --private  --source=. --remote=origin --push   # private
gh repo create psearch --public   --source=. --remote=origin --push \
  --description "Personal top-100 search engine" --add-topic search,privacy
```

If the remote already exists, skip `gh repo create` and just point git at it:

```bash
git remote add origin https://github.com/tonyyet/psearch.git
git push -u origin main
```

### Everyday pushes

```bash
git add -A
git commit -m "…"
git push
```

### What must not be published

`gh repo create --source=.` uploads whatever is not in `.gitignore`, so check the
list before the first push:

| Path | Why it stays local |
| --- | --- |
| `.env` | Parallel API key |
| `config.yaml` | your personal domain index and exclusions — ship `config.example.yaml` instead |
| `~/.cache/psearch/` | the derived top-100 cache (outside the repo by default) |

Verify with `git status --short` (should list nothing unexpected) or
`git ls-files | grep -E '\.env$|config\.yaml$'` (should print nothing).

### Releasing

```bash
gh release create v0.1.0 --generate-notes
```

> `gh auth status` needs the `repo` scope for all of the above, plus `workflow`
> if you later push a GitHub Actions workflow. Re-authenticate with
> `gh auth login --scopes repo,workflow`.

## Languages

The reranker is the only language-sensitive stage, and it was the reason Chinese,
Japanese and Korean queries used to rank almost randomly.

An English checkpoint (`ms-marco-MiniLM-L-12-v2`) carries a 30,522-token
*English* vocabulary. Feed it Chinese and most characters become `[UNK]`, Korean
syllables get shredded into hangul jamo (`러` → `ᄅ ##ᅥ`), and every candidate
scores ~0.99. The scores stay flat, so the final order is decided by the visit
prior instead of relevance — results look like your bookmarks.

Measured on three candidates (relevant / unrelated / unrelated), before → after:

| Query | Old spread | New spread |
| --- | --- | --- |
| English | 0.983 | 0.991 |
| Chinese | **0.003** | 0.999 |
| Japanese | 0.999 (wrong order) | 0.999 |
| Korean | **0.011** (wrong order) | 0.016 (right order) |

The default is now `ms-marco-MultiBERT-L-12`: mMARCO-trained, 105,879-token
vocabulary across Latin, CJK, Cyrillic and Arabic. It costs ~0.6 s per query for
Latin text and ~1.2 s for CJK at `max_length: 192` — roughly 2.4× the old
English model, which is why `ms-marco-MiniLM-L-12-v2` is still selectable.

Two other things had to change to make CJK work:

- **The lexical fallback was blind to CJK.** Its tokenizer was
  `re.findall(r"[a-z0-9]+")`, which returns nothing for Chinese, so every
  candidate scored 0.0 whenever the ONNX model was unavailable. It now emits
  CJK unigrams *and* bigrams (`取消` carries the meaning, unigrams catch short
  queries).
- **flashrank's own multilingual bundle is broken.** Its
  `ms-marco-MultiBERT-L-12.zip` pairs a 105,879-token model with the 30,522-token
  *English* tokenizer, so simply renaming the model changes nothing. `psearch`
  detects the mismatch against `config.json` and rebuilds `tokenizer.json` from
  the `vocab.txt` that ships in the archive (the original is kept as
  `tokenizer.json.orig`).

Korean is the weakest of the four: mBERT's vocabulary decomposes hangul into jamo,
so scores are low in absolute terms (0.02 vs 0.99) although the ordering is
correct. If Korean matters more than latency, a XLM-R-based reranker
(`bge-reranker-v2-m3`) is the next step; it is not in flashrank's zoo and would
need a custom ONNX loader.

Queries whose rerank scores are nearly uniform (spread < 0.02) now surface a
warning instead of silently degrading — that is the signature of a vocabulary or
script mismatch.

## Notes on the spec

Three deliberate deviations from [`implementation_plan.md`](implementation_plan.md),
all documented in code:

- **Reranker checkpoint.** flashrank does not ship `ms-marco-MiniLM-L6-v2`. The
  spec's value, plus `ms-marco-MiniLM-L-6-v2` and `minilm-l6`, are aliased to the
  English `ms-marco-MiniLM-L-12-v2`; the shipped default is the multilingual
  `ms-marco-MultiBERT-L-12` so non-English queries rank correctly (see
  [Languages](#languages)). If the model cannot be downloaded, psearch degrades
  to the script-aware BM25-style scorer and says so in `warnings`.
- **Styling.** The UI is one hand-written HTML file with inline CSS rather than
  Tailwind via CDN, so the local UI still renders offline.
- **Pipeline module.** `pipeline.py` holds the shared orchestration so the CLI and
  the web app do not duplicate it.

Also worth knowing: domains are kept at **host** granularity (minus `www.`), so
`old.reddit.com` and `reddit.com` are separate index entries. That keeps the
exclusion list able to target subdomains, at the cost of occasionally spending
two of your 100 slots on one site.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No browser history database found` | Pass `--db-path` to your profile's `History` / `places.sqlite` |
| `PARALLEL_API_KEY is not set` | Create `.env` next to `config.yaml` |
| `422` from Parallel | A domain reached the payload malformed — check `/api/domains` |
| First query is slow | The reranker is downloading ONNX weights (~99 MB for the multilingual model); the web UI preloads at startup |
| CJK results look random, or `warnings` mention uniform scores | The reranker is scoring a script its vocabulary cannot represent — check `rerank.model` is the multilingual default |

## License

[MIT](LICENSE) © 2026 Tony Yet.

`psearch` sends your query text to Parallel.ai, but your browsing history and
domain list never leave the machine: history is read from a local SQLite copy,
and only the derived domain names are used to scope the API request.
