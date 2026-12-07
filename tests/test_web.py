from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from psearch.history import DomainCache, DomainCount, save_cache
from psearch.pipeline import SearchResponse
from psearch.postprocess import RankedResult
from psearch.retrieval import Candidate
from psearch.web.app import create_app


def _ranked(domain="github.com", rank=1) -> RankedResult:
    candidate = Candidate(
        url=f"https://{domain}/a",
        title="A result",
        excerpt="excerpt text",
        domain=domain,
        rank=rank,
    )
    return RankedResult(
        candidate=candidate,
        rerank_score=0.91,
        visit_prior=0.55,
        base_score=0.88,
        decay=1.0,
        final_score=0.88,
        domain_position=1,
        visits=50,
        rank=rank,
    )


def _fake_response(query="q", **extra) -> SearchResponse:
    return SearchResponse(
        query=query,
        results=[_ranked()],
        latency_ms={"retrieval": 120.0, "rerank": 30.0, "postprocess": 0.2, "total": 150.2},
        mode="fast",
        split=True,
        rerank=True,
        scoring="reranker",
        reranker_backend="test",
        domains_used=2,
        requests=2,
        candidate_count=3,
        warnings=[],
    )


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    path = tmp_path / "cache" / "top_domains.json"
    save_cache(
        DomainCache(
            generated_at="2026-12-01T08:00:00+00:00",
            domains=[DomainCount("github.com", 50), DomainCount("lobste.rs", 10)],
            total_urls=60,
            browser="chrome",
            sources=["C:/fake/History"],
        ),
        path,
    )
    return path


@pytest.fixture
def client(config_file, cache_path, monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "test-key")
    app = create_app(config_path=config_file, cache_path=cache_path)
    with TestClient(app) as test_client:
        yield test_client


def test_index_serves_single_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "psearch" in response.text
    assert "2-bucket split" in response.text


def test_domains_endpoint(client):
    payload = client.get("/api/domains").json()
    assert payload["count"] == 2
    assert payload["last_sync"] == "2026-12-01T08:00:00+00:00"
    assert [d["domain"] for d in payload["domains"]] == ["github.com", "lobste.rs"]
    assert payload["api_key"] is True
    assert payload["reranker"] == "disabled"


def test_search_round_trip(client, monkeypatch):
    captured = {}

    async def fake_run_search(q, **kwargs):
        captured.update(kwargs)
        captured["q"] = q
        return _fake_response(q)

    monkeypatch.setattr("psearch.web.app.run_search", fake_run_search)

    response = client.get(
        "/api/search",
        params={"q": "async rust", "top": 5, "mode": "turbo", "split": False, "rerank": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "async rust"
    assert body["results"][0]["domain"] == "github.com"
    assert body["results"][0]["rerank_score"] == 0.91
    assert body["latency_ms"]["total"] == 150.2
    assert captured["q"] == "async rust"
    assert captured["top_k"] == 5
    assert captured["mode"] == "turbo"
    assert captured["split"] is False
    assert captured["rerank"] is True


def test_search_requires_query(client):
    assert client.get("/api/search").status_code == 422
    assert client.get("/api/search", params={"q": ""}).status_code == 422


def test_search_rejects_unknown_mode(client):
    response = client.get("/api/search", params={"q": "x", "mode": "warp"})
    assert response.status_code == 400


def test_search_without_domains_returns_409(tmp_path, config_file, monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    app = create_app(config_path=config_file, cache_path=tmp_path / "empty.json")
    with TestClient(app) as empty_client:
        response = empty_client.get("/api/search", params={"q": "anything"})
    assert response.status_code == 409
    assert response.json()["code"] == "no_domains"


def test_search_without_api_key_returns_400(config_file, cache_path, monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "")  # blank, so a local .env cannot fill it in
    app = create_app(config_path=config_file, cache_path=cache_path)
    with TestClient(app) as keyless:
        response = keyless.get("/api/search", params={"q": "anything"})
    assert response.status_code == 400
    assert response.json()["code"] == "missing_key"


def test_search_maps_retrieval_errors_to_502(client, monkeypatch):
    from psearch.retrieval import RetrievalError

    async def boom(q, **kwargs):
        raise RetrievalError("Parallel API rejected the request (422): nope")

    monkeypatch.setattr("psearch.web.app.run_search", boom)
    response = client.get("/api/search", params={"q": "x"})
    assert response.status_code == 502
    assert response.json()["code"] == "retrieval_failed"


def test_exclude_domain_updates_config_and_cache(client, config_file, cache_path):
    response = client.post("/api/domains/exclude", json={"domain": "github.com"})
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 1
    assert [d["domain"] for d in body["domains"]] == ["lobste.rs"]

    config_text = config_file.read_text(encoding="utf-8")
    assert '# test config' in config_text
    assert '  - "google.com"' in config_text  # existing exclusions survive
    assert '  - "github.com"' in config_text

    from psearch.history import load_cache

    cached = load_cache(cache_path)
    assert [d.domain for d in cached.domains] == ["lobste.rs"]

    assert client.get("/api/domains").json()["count"] == 1


def test_exclude_is_idempotent(client, config_file):
    assert client.post("/api/domains/exclude", json={"domain": "slack.com"}).status_code == 200
    second = client.post("/api/domains/exclude", json={"domain": "slack.com"})
    assert second.status_code == 200
    assert second.json()["changed"] is False
    assert config_file.read_text(encoding="utf-8").count('  - "slack.com"') == 1


def test_exclude_rejects_garbage(client):
    assert client.post("/api/domains/exclude", json={"domain": ""}).status_code == 422
    assert client.post("/api/domains/exclude", json={"domain": "nodot"}).status_code == 400


def test_sync_endpoint_refreshes_cache(client, monkeypatch):
    def fake_sync(**kwargs):
        return DomainCache(
            generated_at="2026-12-07T10:00:00+00:00",
            domains=[DomainCount("github.com", 50), DomainCount("lobste.rs", 10), DomainCount("hn.com", 4)],
            total_urls=64,
            sources=["C:/fake/History"],
        )

    monkeypatch.setattr("psearch.web.app.sync_history", fake_sync)

    response = client.post("/api/sync", json={})
    assert response.status_code == 200
    assert response.json()["count"] == 3
    assert response.json()["last_sync"] == "2026-12-07T10:00:00+00:00"
    assert client.get("/api/domains").json()["count"] == 3


def test_sync_endpoint_picks_up_config_edits(client, config_file, monkeypatch):
    """Editing exclude_domains by hand must not require a server restart."""
    seen = {}

    def fake_sync(**kwargs):
        seen["exclude"] = list(kwargs["exclude_domains"])
        return DomainCache(
            generated_at="2026-12-07T10:05:00+00:00",
            domains=[DomainCount("github.com", 50)],
            total_urls=64,
            sources=["C:/fake/History"],
        )

    monkeypatch.setattr("psearch.web.app.sync_history", fake_sync)
    text = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        text.replace("exclude_domains:", "exclude_domains:\n  - brand-new.com"), encoding="utf-8"
    )

    assert client.post("/api/sync", json={}).status_code == 200
    assert "brand-new.com" in seen["exclude"]


def test_sync_reports_missing_history(client, monkeypatch):
    def fake_sync(**kwargs):
        raise FileNotFoundError("no browser history")

    monkeypatch.setattr("psearch.web.app.sync_history", fake_sync)
    response = client.post("/api/sync", json={})
    assert response.status_code == 404
    assert response.json()["code"] == "no_history"
