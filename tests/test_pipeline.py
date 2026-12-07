import pytest

from psearch.config import load_config
from psearch.history import DomainCount
from psearch.pipeline import run_search
from psearch.retrieval import Candidate, RetrievalResult


class FakeClient:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []
        self.closed = False

    async def search(self, query, domains, **kwargs):
        self.calls.append({"query": query, "domains": list(domains), **kwargs})
        return RetrievalResult(candidates=list(self.candidates), requests=2, buckets=["A", "B"])

    async def aclose(self):
        self.closed = True


class StubReranker:
    backend = "stub"

    def __init__(self, scores):
        self.scores = scores
        self.seen = None
        self.warmed = False

    def warm(self):
        self.warmed = True
        return self.backend

    def score(self, query, candidates):
        self.seen = (query, len(candidates))
        return self.scores


def _cands():
    return [
        Candidate("https://github.com/a", "GitHub A", "alpha", "github.com", 1, "A", 0.03),
        Candidate("https://lobste.rs/b", "Lobsters B", "beta", "lobste.rs", 2, "A", 0.02),
        Candidate("https://old.reddit.com/c", "Reddit C", "gamma", "old.reddit.com", 1, "B", 0.01),
    ]


DOMAINS = [
    DomainCount("github.com", 50),
    DomainCount("lobste.rs", 10),
    DomainCount("old.reddit.com", 3),
]


async def test_run_search_without_rerank_keeps_native_order(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())

    response = await run_search(
        "alpha", domains=DOMAINS, config=config, client=client, rerank=False
    )

    assert response.scoring == "native"
    assert response.reranker_backend == "disabled"
    assert [r.candidate.domain for r in response.results] == [
        "github.com",
        "lobste.rs",
        "old.reddit.com",
    ]
    assert response.requests == 2
    assert response.candidate_count == 3
    assert set(response.latency_ms) == {"retrieval", "model", "rerank", "postprocess", "total"}
    assert response.latency_ms["total"] >= 0


async def test_run_search_uses_reranker_scores(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())
    reranker = StubReranker([0.1, 0.2, 0.9])

    response = await run_search(
        "gamma", domains=DOMAINS, config=config, client=client, reranker=reranker, rerank=True
    )

    assert reranker.seen == ("gamma", 3)
    assert response.scoring == "reranker"
    assert response.reranker_backend == "stub"
    assert [r.candidate.domain for r in response.results][0] == "old.reddit.com"


async def test_run_search_applies_visit_prior(config_file):
    config = load_config(config_file)
    candidates = [
        Candidate("https://small.com/a", "S", "s", "small.com", 1),
        Candidate("https://big.com/b", "B", "b", "big.com", 2),
    ]
    client = FakeClient(candidates)
    reranker = StubReranker([0.5, 0.5])

    response = await run_search(
        "q",
        domains=[DomainCount("small.com", 1), DomainCount("big.com", 100)],
        config=config,
        client=client,
        reranker=reranker,
        rerank=True,
    )

    assert response.results[0].candidate.domain == "big.com"
    assert response.results[0].visits == 100


async def test_run_search_forwards_settings(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())

    await run_search(
        "q",
        domains=DOMAINS,
        config=config,
        client=client,
        top_k=2,
        mode="turbo",
        split=False,
        rerank=False,
    )

    call = client.calls[0]
    assert call["mode"] == "turbo"
    assert call["split"] is False
    assert call["max_results"] == config.retrieval.max_results
    assert call["rrf_k"] == config.retrieval.rrf_k
    assert "google.com" in call["exclude_domains"]
    assert call["domains"] == ["github.com", "lobste.rs", "old.reddit.com"]


async def test_run_search_validates_input(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())

    with pytest.raises(ValueError):
        await run_search("   ", domains=DOMAINS, config=config, client=client)
    with pytest.raises(ValueError):
        await run_search("q", domains=[], config=config, client=client)


async def test_run_search_respects_top_k(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())

    response = await run_search(
        "q", domains=DOMAINS, config=config, client=client, top_k=1, rerank=False
    )
    assert len(response.results) == 1


async def test_run_search_warns_on_uniform_rerank_scores(config_file):
    """An English checkpoint scoring CJK text produces ~identical scores."""
    config = load_config(config_file)
    client = FakeClient(_cands())
    reranker = StubReranker([0.9991, 0.9988, 0.9993])

    response = await run_search(
        "取消异步任务",
        domains=DOMAINS,
        config=config,
        client=client,
        reranker=reranker,
        rerank=True,
    )

    assert any("nearly uniform" in w for w in response.warnings)
    # the query is CJK, so the warning names the likely cause
    assert any("English checkpoint" in w for w in response.warnings)


async def test_run_search_is_quiet_when_rerank_discriminates(config_file):
    config = load_config(config_file)
    client = FakeClient(_cands())
    reranker = StubReranker([0.1, 0.2, 0.9])

    response = await run_search(
        "q", domains=DOMAINS, config=config, client=client, reranker=reranker, rerank=True
    )

    assert not any("nearly uniform" in w for w in response.warnings)
