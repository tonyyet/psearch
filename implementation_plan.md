# Personal Top-100 Search Engine — Implementation Plan

## 1. Objective

Build a fast, local search tool (CLI + Web UI) in Python that queries **only the user's top 100 most-visited websites** (extracted from local browser history, excluding productivity/utility domains like Gmail, Google Search, and Google Docs).

The pipeline uses **Parallel.ai's Search API** (`/v1/search`) for retrieval, an optional **Reciprocal Rank Fusion (RRF)** step, a local lightweight **cross-encoder** for niche relevance reranking, and a **personalization + domain diversification** post-processor.

## 2. Architecture & Data Flow

```
[Browser History SQLite DB]
        │  (1. History Extractor & Domain Normalizer)
        ▼
[Top 100 Domains + Visit Counts] (cached locally in JSON)
        │  (2. Parallel.ai /v1/search - 1 call or 2-bucket split)
        ▼
[Candidate URLs + Excerpts] (20–40 candidates)
        │  (3. Optional RRF Fusion if 2-bucket split is used)
        ▼
[Local Cross-Encoder Reranker] (ms-marco-MiniLM-L6-v2 via ONNX/FlashRank)
        │  (4. Personal Visit Prior + Per-Domain Decay)
        ▼
[Final Top-10 Ranked Results] ──► CLI (Rich)  OR  Local Web UI (FastAPI)
```

## 3. Tech Stack & Dependencies

* **Language:** Python 3.11+
* **HTTP Client:** `httpx` (async support for parallel API calls)
* **Domain Parsing:** `tldextract` (cleanly extract registrable domains/subdomains)
* **Local Reranker:** `flashrank` (wraps `ms-marco-MiniLM-L6-v2` ONNX for fast CPU inference)
* **Web Backend:** `fastapi`, `uvicorn`
* **Web Frontend:** Zero-build single-page HTML + Vanilla JS + Tailwind CSS (via CDN)
* **CLI & Formatting:** `typer`, `rich`
* **Config / Validation:** `pydantic`, `python-dotenv`, `pyyaml`
* **Testing:** `pytest`, `pytest-asyncio`, `respx` (for mocking Parallel API calls)

## 4. Proposed Repository Structure

```
personal-search/
├── pyproject.toml
├── .env.example              # PARALLEL_API_KEY=<your key>
├── config.yaml               # Default exclusions, tuning params
├── src/
│   └── psearch/
│       ├── __init__.py
│       ├── cli.py            # Entrypoint: `psearch sync`, `psearch query`, `psearch serve`
│       ├── config.py         # Load/save config.yaml + env vars
│       ├── history.py        # Browser SQLite reader, domain cleaner, cache manager
│       ├── retrieval.py      # Parallel.ai /v1/search client + optional 2-bucket RRF
│       ├── rerank.py         # Cross-encoder scoring + sigmoid normalization
│       ├── postprocess.py    # Log-scaled visit prior + per-domain decay
│       └── web/
│           ├── __init__.py
│           ├── app.py        # FastAPI routes & lifecycle (preloads reranker on startup)
│           └── static/
│               └── index.html # Single-page search UI
└── tests/
    ├── test_history.py
    ├── test_retrieval.py
    ├── test_rerank.py
    ├── test_postprocess.py
    └── test_web.py
```

## 5. Module Specifications

### 5.1. History Extractor (`history.py`)

* **Supported Browsers (MVP):** Chrome/Chromium (macOS, Linux, Windows default paths) and Firefox (`places.sqlite`). Allow overriding the DB path via CLI flag or config.
* **SQLite Lock Handling:** Browsers lock their history SQLite file while open. Always copy the DB to a temporary file (`shutil.copy2` into `tempfile.TemporaryDirectory`) before querying.
* **Domain Normalization (Critical for Parallel API):**
  * Strip schemes (`http://`, `https://`), ports, paths, and query strings.
  * Lowercase all domains; strip leading `www.`.
  * Aggregate visit counts per normalized domain.
* **Exclusion Filtering:** Filter out any domain matching `exclude_domains` in `config.yaml`. Default exclusions must include:
  * `google.com`, `mail.google.com`, `docs.google.com`, `drive.google.com`, `calendar.google.com`, `meet.google.com`
  * `localhost`, `127.0.0.1`, internal IP addresses
  * Common auth/utility domains (`accounts.google.com`, `login.microsoftonline.com`, `slack.com`, `notion.so`)
* **Output / Cache:** Save the top 100 domains and their visit counts to `~/.cache/psearch/top_domains.json` with a timestamp so searches don't re-read browser history on every query. Provide a `psearch sync` command to refresh the cache.

### 5.2. Retrieval Client (`retrieval.py`)

* **Endpoint:** `POST https://api.parallel.ai/v1/search`
* **Auth Header:** `x-api-key: <PARALLEL_API_KEY>`
* **Request Payload:**
  ```json
  {
    "objective": "Find niche, accurate answers for: <user_query>",
    "search_queries": ["<user_query>"],
    "mode": "fast",
    "max_chars_total": 15000,
    "advanced_settings": {
      "max_results": 20,
      "source_policy": {
        "include_domains": ["..."],
        "exclude_domains": ["..."]
      }
    }
  }
  ```
* **API Constraints to Enforce:**
  * Combined `include_domains` + `exclude_domains` must not exceed **200** entries.
  * `max_results` is capped at **20** per request.
  * `mode` defaults to `"fast"` (~700ms, supports path filters). Allow `"turbo"` (English/Japanese only, no path filters) or `"basic"` via config.
* **Two-Bucket Split + RRF (Configurable, default ON):**
  * To prevent high-volume sites (e.g., Reddit, GitHub, Wikipedia) from crowding out niche blogs within the 20-result cap, support splitting the top 100 domains into two concurrent async calls:
    * **Bucket A:** Top 25 most-visited domains (`max_results: 20`)
    * **Bucket B:** Ranks 26–100 (`max_results: 20`)
  * Deduplicate by canonical URL and fuse ranks using Reciprocal Rank Fusion:
    $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### 5.3. Local Neural Reranker (`rerank.py`)

* **Model:** `ms-marco-MiniLM-L6-v2` via `flashrank` (runs locally on CPU via ONNX).
* **Input Construction:** For each candidate returned by Retrieval, build the passage string as:
  `f"{title} | {url_path} | {excerpt}"`
* **Scoring:** Score `(user_query, passage)` pairs and normalize raw logits to $[0, 1]$ using the sigmoid function (if not already normalized by `flashrank`).
* **Bypass Flag:** Support `--no-rerank` in the CLI and `rerank=false` in the Web UI to allow comparing Parallel's native ranking against the local cross-encoder.

### 5.4. Personalization & Diversification (`postprocess.py`)

1. **Log-Scaled Visit Prior (Tie-Breaker):**
   Blend the normalized reranker score $S_{\text{rerank}}(q, d)$ with the domain's visit frequency:
   $$\text{Score}(d) = (1 - \alpha) \cdot S_{\text{rerank}}(q, d) + \alpha \cdot \frac{\log(1 + \text{visits}_{\text{domain}})}{\max \log(1 + \text{visits})}$$
   * Default $\alpha = 0.08$ (configurable in `config.yaml`).
2. **Per-Domain Decay:**
   * Sort results descending by $\text{Score}(d)$.
   * Track occurrence count $n \ge 1$ per domain in the sorted list.
   * Multiply the $n$-th result from the same domain by $\gamma^{n-1}$ (default $\gamma = 0.85$), and optionally enforce a hard cap of `max_per_domain = 3` in the top 10.
   * Re-sort by the decayed score and return the top $K$ results (default $K = 10$).

### 5.5. Local Web UI (`web/app.py` & `web/static/index.html`)

* **Startup Optimization:** Preload the `flashrank` cross-encoder model once during FastAPI's `lifespan` startup event so queries do not pay model-loading latency.
* **API Endpoints:**
  * `GET /`: Serves `static/index.html`.
  * `GET /api/search`: Query params `q` (required), `top` (default 10), `mode` (`fast|turbo|basic`), `split` (bool), `rerank` (bool). Returns JSON with `results`, `latency_ms` (broken down by retrieval, rerank, total), and `query`.
  * `GET /api/domains`: Returns the cached top 100 domains, visit counts, and last sync timestamp.
  * `POST /api/sync`: Triggers browser history extraction and returns updated domain count + timestamp.
  * `POST /api/domains/exclude`: Accepts `{"domain": "example.com"}`, appends it to `config.yaml`, removes it from the active cache, and returns the updated list.
* **Frontend Features (`index.html`):**
  * **Search Bar:** Clean, centered search box with `/` keyboard shortcut to focus and `Enter` to submit.
  * **Controls Bar:** Compact toggles for `Mode` (`fast`/`turbo`/`basic`), `2-Bucket Split`, and `Local Reranker`.
  * **Result Cards:** Display Title (clickable link opening in new tab), Domain badge, URL path, Excerpt, and a subtle metadata row showing latency and score breakdown (rerank score + visit prior).
  * **Quick Exclude:** Each result card includes a subtle "Exclude domain" button so the user can prune noisy sites in one click.
  * **Top-100 Drawer/Modal:** A toggleable panel listing the currently indexed top 100 domains, their visit counts, and a "Sync Browser History" button.

### 5.6. CLI Interface (`cli.py`)

* `psearch sync [--browser chrome|firefox] [--db-path PATH] [--limit 100]`
  * Extracts history, applies exclusions, saves `~/.cache/psearch/top_domains.json`, and prints a summary table of the top 20 domains.
* `psearch query "<query>" [--top 10] [--split/--no-split] [--no-rerank] [--mode fast|turbo|basic] [--json]`
  * Executes the full search pipeline and renders results cleanly with `rich`.
* `psearch serve [--host 127.0.0.1] [--port 8000] [--open]`
  * Launches the FastAPI Web UI via Uvicorn and optionally opens `http://127.0.0.1:8000` in the default browser.

## 6. Implementation Milestones

Execute in order, verifying each milestone with unit tests before moving to the next:

* [ ] **Phase 1: Project Scaffolding**
  * Initialize `pyproject.toml`, `config.yaml`, `.env.example`, and package layout.
* [ ] **Phase 2: History Extraction & Caching**
  * Implement `history.py` with safe SQLite temp-copying, `tldextract` normalization, exclusion filtering, and JSON caching.
  * Write unit tests using an in-memory/temp mock SQLite DB.
* [ ] **Phase 3: Parallel.ai Retrieval & RRF**
  * Implement async `retrieval.py` client with `httpx`, domain validation (no schemes/ports/queries), 2-bucket splitting, and RRF fusion.
  * Write unit tests with `respx` mocking `/v1/search` responses and `422` error handling.
* [ ] **Phase 4: Reranking & Post-Processing**
  * Implement `rerank.py` (`flashrank`) and `postprocess.py` (visit prior + domain decay).
  * Write deterministic unit tests verifying score math, tie-breaking, and domain decay ordering.
* [ ] **Phase 5: CLI Integration**
  * Wire `sync`, `query`, and `serve` into `cli.py` with `typer` and `rich`.
* [ ] **Phase 6: Local Web UI**
  * Implement `web/app.py` (FastAPI endpoints + model preloading) and `web/static/index.html` (search bar, controls, result cards, quick-exclude, top-100 drawer).
  * Write FastAPI `TestClient` tests in `test_web.py` covering `/api/search`, `/api/domains`, and `/api/domains/exclude`.

## 7. Verification & Evaluation Checklist

Before considering the implementation complete, verify:

1. **No Browser Lock Crashes:** `psearch sync` and `POST /api/sync` succeed while Chrome/Firefox is actively running.
2. **API Payload Hygiene:** Every domain sent to `source_policy.include_domains` passes Parallel's format rules (no `http://`, ports, or query strings; total allow+deny $\le 200$).
3. **Latency Target:** End-to-end query time is under **1.5 seconds** in `fast` mode on CPU (with the reranker preloaded in the Web UI).
4. **Web UI Flows:** Searching, toggling rerank/split, syncing history, and excluding a domain from a result card all work cleanly in the browser without page reloads.
5. **Long-Tail Coverage Check:** Run 10 niche queries targeting smaller blogs/forums in the top 100 list and verify they appear in the results (and are not drowned out by high-visit domains).