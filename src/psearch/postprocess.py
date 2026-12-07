"""Personalization (log-scaled visit prior) and per-domain diversification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .retrieval import Candidate


@dataclass
class RankedResult:
    candidate: Candidate
    rerank_score: float
    visit_prior: float
    base_score: float
    decay: float
    final_score: float
    domain_position: int
    visits: int
    rank: int = 0

    def as_dict(self) -> dict:
        c = self.candidate
        return {
            "rank": self.rank,
            "url": c.url,
            "title": c.title,
            "domain": c.domain,
            "path": c.path,
            "excerpt": c.excerpt,
            "bucket": c.bucket,
            "rrf_score": c.rrf_score,
            "rerank_score": round(self.rerank_score, 4),
            "visit_prior": round(self.visit_prior, 4),
            "visit_count": self.visits,
            "base_score": round(self.base_score, 4),
            "decay": round(self.decay, 4),
            "final_score": round(self.final_score, 4),
            "domain_position": self.domain_position,
        }


def lookup_visits(domain: str, visits_by_domain: Mapping[str, int]) -> int:
    """Exact host first, then walk up to parent domains."""
    host = (domain or "").lower()
    while host:
        if host in visits_by_domain:
            return int(visits_by_domain[host])
        if "." not in host:
            break
        host = host.split(".", 1)[1]
    return 0


def visit_priors(visits: Sequence[int]) -> list[float]:
    """``log(1 + visits) / max(log(1 + visits))`` over the candidate set."""
    logs = [math.log1p(max(int(v), 0)) for v in visits]
    peak = max(logs) if logs else 0.0
    if peak <= 0:
        return [0.0 for _ in logs]
    return [val / peak for val in logs]


def blend_scores(
    rerank_scores: Sequence[float],
    priors: Sequence[float],
    alpha: float,
) -> list[float]:
    """``(1 - alpha) * rerank + alpha * prior``."""
    if len(rerank_scores) != len(priors):
        raise ValueError("rerank_scores and priors must have the same length")
    alpha = min(max(float(alpha), 0.0), 1.0)
    return [(1.0 - alpha) * float(s) + alpha * float(p) for s, p in zip(rerank_scores, priors)]


def apply_domain_decay(
    base_scores: Sequence[float],
    domains: Sequence[str],
    *,
    gamma: float = 0.85,
) -> list[tuple[float, float, int]]:
    """Return ``(decayed_score, decay, nth_occurrence)`` aligned with the input.

    Decay is assigned on the base-ranked order, exactly as specified: the n-th
    result for a domain is multiplied by ``gamma ** (n - 1)``.
    """
    order = sorted(range(len(base_scores)), key=lambda i: (-base_scores[i], i))
    counts: dict[str, int] = {}
    out: list[tuple[float, float, int]] = [(0.0, 1.0, 0)] * len(base_scores)
    for index in order:
        domain = domains[index]
        counts[domain] = counts.get(domain, 0) + 1
        nth = counts[domain]
        decay = float(gamma) ** (nth - 1)
        out[index] = (base_scores[index] * decay, decay, nth)
    return out


def rank_candidates(
    candidates: Sequence[Candidate],
    rerank_scores: Sequence[float],
    visits_by_domain: Mapping[str, int],
    *,
    alpha: float = 0.08,
    gamma: float = 0.85,
    max_per_domain: int = 3,
    top_k: int = 10,
) -> list[RankedResult]:
    """Full post-processing chain: prior -> blend -> decay -> cap -> top K."""
    if not candidates:
        return []
    if len(candidates) != len(rerank_scores):
        raise ValueError("Need one rerank score per candidate")

    visits = [lookup_visits(c.domain, visits_by_domain) for c in candidates]
    priors = visit_priors(visits)
    base = blend_scores(rerank_scores, priors, alpha)

    domains = [c.domain for c in candidates]
    decayed = apply_domain_decay(base, domains, gamma=gamma)

    order = sorted(range(len(candidates)), key=lambda i: (-decayed[i][0], i))
    kept: list[RankedResult] = []
    per_domain: dict[str, int] = {}
    for index in order:
        domain = domains[index]
        if per_domain.get(domain, 0) >= max_per_domain:
            continue
        per_domain[domain] = per_domain.get(domain, 0) + 1
        decayed_score, decay, nth = decayed[index]
        kept.append(
            RankedResult(
                candidate=candidates[index],
                rerank_score=float(rerank_scores[index]),
                visit_prior=priors[index],
                base_score=base[index],
                decay=decay,
                final_score=decayed_score,
                domain_position=nth,
                visits=visits[index],
                rank=len(kept) + 1,
            )
        )
        if len(kept) >= top_k:
            break
    return kept
