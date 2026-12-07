# psearch documentation

Detailed docs live here; the [README](../README.md) stays short on purpose.

| Doc | Covers |
| --- | --- |
| [architecture](architecture.md) | history → cache, retrieval, two-bucket RRF, rerank, personalisation, latency, code map |
| [configuration](configuration.md) | every `config.yaml` key, domain-family exclusions, `.env`, cache |
| [api](api.md) | HTTP endpoints, response shape, error codes, UI shortcuts |
| [languages](languages.md) | why CJK queries used to rank randomly, tokenizer repair, the Korean caveat |
| [development](development.md) | setup, tests, layout, deviations from the original spec |
| [troubleshooting](troubleshooting.md) | error messages, and a procedure for diagnosing a bad result list |

## Design in one paragraph

`psearch` scopes retrieval to the sites you actually visit. Browser history is
reduced to your top 100 hosts, that list becomes the `include_domains` policy of
a Parallel.ai search, and the returned candidates are reranked locally by a
multilingual cross-encoder before a log-scaled visit count nudges ties. Nothing
about your history leaves the machine; only the derived domain names are sent.

中文读者：条目正文为英文，术语与代码保持一致；概览请看
[README.zh-CN.md](../README.zh-CN.md)。
