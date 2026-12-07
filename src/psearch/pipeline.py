"""The full search pipeline, shared by the CLI and the web UI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .config import Config, get_api_key, load_config
from .history import DomainCount, load_cache
from .postprocess import RankedResult, rank_candidates
from .rerank import Reranker, cjk_ratio
from .retrieval import Candidate, RetrievalClient

DEFAULT_RERANKER: Reranker | None = None

#: Below this spread the cross-encoder is not separating the candidates at all —
#: typically a vocabulary/script mismatch (an English checkpoint scoring CJK text).
MIN_RERANK_SPREAD = 0.02


@dataclass
class SearchResponse:
    query: str
    results: list[RankedResult] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    mode: str = "fast"
    split: bool = True
    rerank: bool = True
    scoring: str = "reranker"
    reranker_backend: str = "unloaded"
    domains_used: int = 0
    requests: int = 0
    candidate_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "results": [r.as_dict() for r in self.results],
            "latency_ms": self.latency_ms,
            "mode": self.mode,
            "split": self.split,
            "rerank": self.rerank,
            "scoring": self.scoring,
            "reranker_backend": self.reranker_backend,
            "domains_used": self.domains_used,
            "requests": self.requests,
            "candidates": self.candidate_count,
            "warnings": self.warnings,
        }


def shared_reranker(config: Config) -> Reranker:
    """Process-wide reranker so the model is loaded only once."""
    global DEFAULT_RERANKER
    if DEFAULT_RERANKER is None:
        DEFAULT_RERANKER = Reranker(
            config.rerank.model,
            max_length=config.rerank.max_length,
            allow_fallback=True,
        )
    return DEFAULT_RERANKER


def split_domains(
    domains: Sequence[DomainCount] | Sequence[str],
    visits: Mapping[str, int] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Accept DomainCount objects or plain strings; return names + visit map."""
    names: list[str] = []
    visit_map: dict[str, int] = dict(visits or {})
    for item in domains:
        if isinstance(item, DomainCount):
            names.append(item.domain)
            visit_map.setdefault(item.domain, item.visits)
        else:
            names.append(str(item))
    return names, visit_map


def cached_domains() -> tuple[list[DomainCount], str | None]:
    cache = load_cache()
    if cache is None:
        return [], None
    return cache.domains, cache.generated_at


def _native_scores(candidates: Sequence[Candidate]) -> list[float]:
    """Monotone score that preserves the native (RRF) ordering when reranking is off."""
    total = len(candidates)
    return [1.0 - (i / total) if total else 0.0 for i in range(total)]


async def run_search(
    query: str,
    *,
    domains: Sequence[DomainCount] | Sequence[str],
    visits: Mapping[str, int] | None = None,
    config: Config | None = None,
    api_key: str | None = None,
    top_k: int | None = None,
    mode: str | None = None,
    split: bool | None = None,
    rerank: bool | None = None,
    reranker: Reranker | None = None,
    client: RetrievalClient | None = None,
) -> SearchResponse:
    query = (query or "").strip()
    if not query:
        raise ValueError("A non-empty query is required")

    cfg = config or load_config()
    names, visit_map = split_domains(domains, visits)
    if not names:
        raise ValueError("No domains available — run `psearch sync` first.")

    use_mode = mode or cfg.retrieval.mode
    use_split = cfg.retrieval.split if split is None else bool(split)
    use_rerank = cfg.rerank.enabled if rerank is None else bool(rerank)
    limit = top_k or cfg.personalization.top_k

    started = time.perf_counter()

    owns_client = client is None
    if client is not None:
        active_client = client
    else:
        active_client = RetrievalClient(
            api_key or get_api_key() or "",
            base_url=cfg.retrieval.base_url,
            timeout_s=cfg.retrieval.timeout_s,
            max_retries=cfg.retrieval.max_retries,
        )
    try:
        retrieval = await active_client.search(
            query,
            names,
            exclude_domains=cfg.exclude_domains,
            mode=use_mode,
            split=use_split,
            max_results=cfg.retrieval.max_results,
            bucket_a_size=cfg.retrieval.bucket_a_size,
            rrf_k=cfg.retrieval.rrf_k,
            max_chars_total=cfg.retrieval.max_chars_total,
        )
    finally:
        if owns_client:
            await active_client.aclose()

    after_retrieval = time.perf_counter()

    candidates = retrieval.candidates
    backend = "disabled"
    model_ms = 0.0
    if use_rerank and candidates:
        active_reranker = reranker or shared_reranker(cfg)
        load_started = time.perf_counter()
        active_reranker.warm()  # no-op when the web server preloaded it
        model_ms = (time.perf_counter() - load_started) * 1000
        scores = active_reranker.score(query, candidates)
        backend = active_reranker.backend
        scoring = "reranker"
    else:
        scores = _native_scores(candidates)
        backend = "disabled"
        scoring = "native"

    after_rerank = time.perf_counter()

    results = rank_candidates(
        candidates,
        scores,
        visit_map,
        alpha=cfg.personalization.alpha,
        gamma=cfg.personalization.gamma,
        max_per_domain=cfg.personalization.max_per_domain,
        top_k=limit,
    )

    finished = time.perf_counter()

    warnings = list(retrieval.warnings)
    if use_rerank and backend == "lexical-fallback":
        warnings.append("cross-encoder unavailable — used the lexical fallback scorer")
    if scoring == "reranker" and len(scores) > 2:
        spread = max(scores) - min(scores)
        if spread < MIN_RERANK_SPREAD:
            hint = ""
            if cjk_ratio(query) >= 0.5:
                hint = " — an English checkpoint cannot represent CJK text, pick a multilingual rerank.model"
            warnings.append(
                f"rerank scores are nearly uniform (spread {spread:.3f}); "
                f"the cross-encoder is not discriminating for this query{hint}"
            )

    return SearchResponse(
        query=query,
        results=results,
        latency_ms={
            "retrieval": round((after_retrieval - started) * 1000, 1),
            "model": round(model_ms, 1),
            "rerank": round((after_rerank - after_retrieval - model_ms / 1000) * 1000, 1),
            "postprocess": round((finished - after_rerank) * 1000, 1),
            "total": round((finished - started) * 1000, 1),
        },
        mode=use_mode,
        split=use_split,
        rerank=use_rerank,
        scoring=scoring,
        reranker_backend=backend,
        domains_used=len(names),
        requests=retrieval.requests,
        candidate_count=len(candidates),
        warnings=warnings,
    )
