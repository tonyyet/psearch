# Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No browser history database found` | Pass `--db-path` pointing at your profile's `History` (Chromium) or `places.sqlite` (Firefox) |
| `No domains indexed yet` (`409`) | Run `psearch sync`, or `POST /api/sync` from the UI |
| `PARALLEL_API_KEY is not set` | Create `.env` next to `config.yaml`; it is not read from the package directory |
| `422` from Parallel | A domain reached the payload malformed — check `/api/domains`; `psearch sync` again usually cleans it |
| `502` on a query | Parallel rejected the request or the network failed; retry, then check the key's quota |
| First query is slow | The reranker is downloading ONNX weights (~99 MB for the multilingual model); the web UI preloads at startup, the CLI pays it once |
| CJK results look random, or `warnings` mention uniform scores | The reranker is scoring a script its vocabulary cannot represent — see [languages](languages.md) |
| Results are all from two or three sites | The visit prior is dominating because rerank scores are flat — same root cause as above |
| Everything is filtered out after editing `exclude_domains` | Domain-family matching: `google.com` also drops `google.com.hk` and every subdomain. Narrow the entry to a subdomain |
| `gh repo create --source=.` uploaded something private | `.env` and `config.yaml` must stay in `.gitignore` — check with `git ls-files` before the first push |

## Diagnosing a bad result list

1. `psearch query "…" --no-rerank --json` — if the native order is fine, the
   problem is in reranking, not retrieval.
2. Compare `candidates` and `domains_used` in the JSON with your top-100 list. A
   small `candidates` count means the domain scope is too narrow.
3. Look at `rerank_score` spread across the top 5. Below ~0.02, treat it as a
   script/vocabulary problem rather than a relevance problem.
4. `--no-split` tells you whether the two-bucket fusion is helping or hurting:
   with a broad query it usually helps, with a narrow one it can bury the one
   good hit in bucket B.

Logs go to stderr at `WARNING`; `psearch serve --reload` also surfaces tracebacks
in the terminal.
