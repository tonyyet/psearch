import math

import pytest

from psearch.postprocess import (
    apply_domain_decay,
    blend_scores,
    lookup_visits,
    rank_candidates,
    visit_priors,
)
from psearch.retrieval import Candidate


def _cand(domain: str, path: str = "/x") -> Candidate:
    return Candidate(url=f"https://{domain}{path}", title="t", excerpt="e", domain=domain, rank=1)


def test_visit_priors_log_scaled():
    priors = visit_priors([0, 9, 99])
    peak = math.log1p(99)
    assert priors == pytest.approx([0.0, math.log1p(9) / peak, 1.0])


def test_visit_priors_all_zero():
    assert visit_priors([0, 0]) == [0.0, 0.0]
    assert visit_priors([]) == []


def test_lookup_visits_walks_up_to_parent():
    visits = {"example.com": 40, "blog.example.com": 7}
    assert lookup_visits("blog.example.com", visits) == 7
    assert lookup_visits("docs.blog.example.com", visits) == 7
    assert lookup_visits("example.com", visits) == 40
    assert lookup_visits("unknown.org", visits) == 0


def test_blend_scores_math():
    blended = blend_scores([1.0, 0.0], [0.0, 1.0], 0.25)
    assert blended == pytest.approx([0.75, 0.25])


def test_blend_scores_rejects_mismatch():
    with pytest.raises(ValueError):
        blend_scores([1.0], [0.1, 0.2], 0.1)


def test_apply_domain_decay_assigns_nth_power():
    scores = [0.9, 0.8, 0.7]
    domains = ["a.com", "b.com", "a.com"]
    decayed = apply_domain_decay(scores, domains, gamma=0.5)
    assert decayed[0][0] == pytest.approx(0.9)
    assert decayed[0][2] == 1
    assert decayed[1][0] == pytest.approx(0.8)
    assert decayed[2][0] == pytest.approx(0.7 * 0.5)
    assert decayed[2][2] == 2


def test_rank_candidates_decays_and_caps_per_domain():
    candidates = [
        _cand("a.com", "/1"),
        _cand("a.com", "/2"),
        _cand("a.com", "/3"),
        _cand("b.com", "/1"),
        _cand("b.com", "/2"),
    ]
    results = rank_candidates(
        candidates,
        [0.9, 0.8, 0.7, 0.6, 0.5],
        visits_by_domain={},
        alpha=0.0,
        gamma=0.85,
        max_per_domain=2,
        top_k=3,
    )

    assert [r.candidate.domain for r in results] == ["a.com", "a.com", "b.com"]
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].final_score == pytest.approx(0.9)
    assert results[1].final_score == pytest.approx(0.8 * 0.85)
    assert results[2].final_score == pytest.approx(0.6)


def test_domain_decay_can_dethrone_a_dominant_domain():
    candidates = [_cand("a.com", f"/{i}") for i in range(4)] + [_cand("b.com")]
    results = rank_candidates(
        candidates,
        [0.9, 0.89, 0.88, 0.87, 0.86],
        visits_by_domain={},
        alpha=0.0,
        gamma=0.5,
        max_per_domain=5,
        top_k=5,
    )
    # a.com /1 keeps 0.9, /2 -> 0.445, /3 -> 0.22, /4 -> 0.10875; b.com 0.86 slides up
    assert [r.candidate.domain for r in results] == ["a.com", "b.com", "a.com", "a.com", "a.com"]


def test_visit_prior_breaks_ties():
    candidates = [_cand("small.com"), _cand("big.com")]
    results = rank_candidates(
        candidates,
        [0.5, 0.5],
        visits_by_domain={"small.com": 1, "big.com": 100},
        alpha=0.08,
        gamma=0.85,
        max_per_domain=3,
        top_k=2,
    )
    assert results[0].candidate.domain == "big.com"
    assert results[0].visit_prior == pytest.approx(1.0)
    assert 0 < results[1].visit_prior < 1


def test_alpha_zero_ignores_history():
    candidates = [_cand("small.com"), _cand("big.com")]
    results = rank_candidates(
        candidates,
        [0.5, 0.5],
        visits_by_domain={"small.com": 1, "big.com": 100},
        alpha=0.0,
        top_k=2,
    )
    assert [r.candidate.domain for r in results] == ["small.com", "big.com"]
    assert results[0].visit_prior == pytest.approx(math.log1p(1) / math.log1p(100))


def test_rank_candidates_top_k_and_empty():
    assert rank_candidates([], [], {}) == []
    results = rank_candidates(
        [_cand("a.com", f"/{i}") for i in range(5)],
        [0.9, 0.8, 0.7, 0.6, 0.5],
        {},
        max_per_domain=5,
        top_k=2,
    )
    assert len(results) == 2


def test_rank_candidates_requires_matching_scores():
    with pytest.raises(ValueError):
        rank_candidates([_cand("a.com")], [0.1, 0.2], {})


def test_result_serialisation_has_score_breakdown():
    results = rank_candidates([_cand("a.com")], [0.42], {"a.com": 10}, top_k=1)
    payload = results[0].as_dict()
    for key in ("rank", "url", "domain", "path", "rerank_score", "visit_prior", "final_score", "decay"):
        assert key in payload
    assert payload["rerank_score"] == 0.42
