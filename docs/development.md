# Development

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp config.example.yaml config.yaml
```

## Tests

```bash
pytest              # 114 tests, no network needed
```

The suite runs offline: `tests/conftest.py` clears `PARALLEL_API_KEY` for every
test, and HTTP is stubbed with `respx` so a missing key or a flaky network can
never change the outcome.

Coverage highlights:

- locked / WAL-mode SQLite copies and history database discovery;
- host normalisation and domain-family exclusions;
- the 200-entry payload cap, malformed-domain rejection, RRF ordering;
- `422` / `401` / `503` handling and the lexical fallback;
- decay + per-domain cap ordering;
- tokenizer repair against a deliberately mismatched vocabulary;
- FastAPI routes through `TestClient`.

## Layout

```
src/psearch/
  cli.py          sync / query / serve
  config.py       config.yaml + .env loading
  history.py      browser discovery, host aggregation, exclusions
  parallel.py     payload validation, API calls, RRF
  rerank.py       flashrank/ONNX, tokenizer repair, lexical fallback
  pipeline.py     stage orchestration shared by CLI and web
  web/app.py      FastAPI routes
  web/static/index.html
tests/
docs/
```

## Deviations from the spec

Three deliberate departures from the original implementation plan, which is kept
out of this repository, each annotated in code:

- **Reranker checkpoint.** flashrank does not ship `ms-marco-MiniLM-L6-v2`. The
  spec's value, plus `ms-marco-MiniLM-L-6-v2` and `minilm-l6`, are aliased to the
  English `ms-marco-MiniLM-L-12-v2`; the shipped default is the multilingual
  `ms-marco-MultiBERT-L-12` so non-English queries rank correctly (see
  [languages](languages.md)). If the model cannot be downloaded, psearch degrades
  to the script-aware BM25-style scorer and says so in `warnings`.
- **Styling.** The UI is one hand-written HTML file with inline CSS rather than
  Tailwind via CDN, so the local UI still renders offline.
- **Pipeline module.** `pipeline.py` holds the shared orchestration so the CLI and
  the web app do not duplicate it.

## Notes

- Domains are kept at **host** granularity (minus `www.`), so `old.reddit.com` and
  `reddit.com` are separate index entries. That lets the exclusion list target
  subdomains, at the cost of occasionally spending two of the 100 slots on one
  site.
- The cache is written atomically (temp file + `os.replace`) so a killed `sync`
  cannot leave a half-written JSON file behind.
- There is no CI workflow yet. `pytest` is the whole gate; a workflow would need
  the `workflow` scope on the `gh` token.
