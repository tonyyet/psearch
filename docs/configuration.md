# Configuration

`config.yaml` lives next to the package root and is git-ignored, because it
describes your browsing habits. Copy `config.example.yaml` to start:

```bash
cp config.example.yaml config.yaml
```

If the file is missing entirely, the defaults baked into `src/psearch/config.py`
apply and `psearch` still runs.

## Keys

| Key | Default | Meaning |
| --- | --- | --- |
| `exclude_domains` | google, gmail, docs, slack… | Domain-family matched — see below |
| `history.limit` | `100` | Domains kept in the index |
| `retrieval.mode` | `fast` | `fast` \| `turbo` \| `basic` |
| `retrieval.split` | `true` | Two-bucket split + RRF |
| `retrieval.bucket_a_size` | `25` | Size of the "most visited" bucket |
| `retrieval.max_results` | `20` | Results per request |
| `rerank.enabled` | `true` | Local cross-encoder |
| `rerank.model` | `ms-marco-MultiBERT-L-12` | Multilingual (105k vocab). `ms-marco-MiniLM-L-12-v2` is English-only but ~2.4× faster |
| `rerank.max_length` | `192` | Tokens per (query, passage) pair |
| `personalization.alpha` | `0.08` | Weight of the visit prior |
| `personalization.gamma` | `0.85` | Per-domain decay per extra result |
| `personalization.max_per_domain` | `3` | Results per domain inside the top *K* |
| `personalization.top_k` | `10` | Window the cap applies to |

Model aliases are accepted for convenience: `ms-marco-MiniLM-L6-v2`,
`ms-marco-MiniLM-L-6-v2` and `minilm-l6` all resolve to
`ms-marco-MiniLM-L-12-v2`, because flashrank does not ship an L6 checkpoint.

## Domain exclusions

Exclusions are matched by **domain family**, not by exact host. The entry is
reduced to its registrable domain (via `tldextract`, suffix list vendored so no
network is needed), and then:

- an entry that is itself a registrable domain (`google.com`) drops that host,
  every subdomain (`mail.google.com`, `scholar.google.com`) **and** its regional
  variants (`google.com.hk`, `google.co.jp`, `google.co.uk`);
- an entry that is a subdomain (`book.douban.com`) drops only that subtree — the
  parent `douban.com` stays in the index;
- IPs, `localhost` and single-letter brands (`t.co`) match only themselves, so
  `t.co` never swallows `t.me`.

Matching keys off the brand label, which means a generic name can over-match:
`time.is` also drops `time.com`. If that bites, narrow the entry to a subdomain.
`psearch` never rejects a long list, but a very long list is usually a sign that
one broader entry would do the same job.

Every exclusion frees a slot in the top-100 rather than occupying one.

## API key

`.env` in the project root:

```
PARALLEL_API_KEY=...
```

Both `config.yaml` and `.env` are git-ignored. `python-dotenv` loads `.env` with
`override=False`, so an already-exported environment variable wins — handy in CI.

## Cache

`~/.cache/psearch/top_domains.json` holds the derived domain index and the last
sync timestamp. Deleting it is harmless: the next `psearch sync` recreates it.

## Editing at runtime

`POST /api/sync` re-reads `config.yaml` before touching history, so hand edits
to `exclude_domains` take effect through the UI without a restart.
`POST /api/domains/exclude` does the reverse: it appends the domain to
`config.yaml` and prunes the cache in one step.
