import json

import httpx
import pytest
import respx

from psearch.retrieval import (
    Candidate,
    RetrievalClient,
    RetrievalError,
    build_payload,
    canonical_url,
    fit_source_policy,
    is_api_domain,
    parse_results,
    rrf_fuse,
    sanitize_domains,
)

API = "https://api.parallel.ai/v1/search"


def _candidate(url: str, rank: int, bucket: str = "A") -> Candidate:
    return Candidate(
        url=url,
        title="t",
        excerpt="e",
        domain=url.split("//")[1].split("/")[0],
        rank=rank,
        bucket=bucket,
    )


# --------------------------------------------------------------------------- #
# payload hygiene
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "value,ok",
    [
        ("github.com", True),
        ("sub.example.co.uk", True),
        ("https://github.com", False),
        ("github.com/path", False),
        ("github.com:8080", False),
        ("", False),
        ("localhost", False),
        ("127.0.0.1", False),
        ("0.0.0.0", False),
        ("has space.com", False),
    ],
)
def test_is_api_domain(value, ok):
    assert is_api_domain(value) is ok


def test_sanitize_domains_dedupes_and_cleans():
    assert sanitize_domains(
        ["https://www.GitHub.com/x", "github.com", "bad host", "lobste.rs"]
    ) == ["github.com", "lobste.rs"]


def test_fit_source_policy_enforces_200_cap():
    includes = [f"d{i}.com" for i in range(250)]
    excludes = [f"x{i}.com" for i in range(150)]
    inc, exc = fit_source_policy(includes, excludes)
    assert len(inc) == 200
    assert len(exc) == 0
    assert len(inc) + len(exc) <= 200


def test_fit_source_policy_keeps_excludes_in_remaining_room():
    includes = [f"d{i}.com" for i in range(150)]
    excludes = [f"x{i}.com" for i in range(100)]
    inc, exc = fit_source_policy(includes, excludes)
    assert len(inc) == 150
    assert len(exc) == 50


def test_build_payload_shape():
    payload = build_payload(
        "async rust",
        ["github.com", "not a domain", "lobste.rs"],
        ["google.com"],
        mode="fast",
        max_results=99,
        max_chars_total=1234,
    )
    assert payload["objective"] == "Find niche, accurate answers for: async rust"
    assert payload["search_queries"] == ["async rust"]
    assert payload["mode"] == "fast"
    assert payload["max_chars_total"] == 1234
    policy = payload["advanced_settings"]["source_policy"]
    assert policy["include_domains"] == ["github.com", "lobste.rs"]
    assert policy["exclude_domains"] == ["google.com"]
    assert payload["advanced_settings"]["max_results"] == 20


def test_build_payload_without_domains_raises():
    with pytest.raises(RetrievalError):
        build_payload("q", [])


# --------------------------------------------------------------------------- #
# urls
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.Example.com/a/?utm_source=x&b=2#frag", "https://example.com/a?b=2"),
        ("http://example.com", "https://example.com/"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("https://example.com:8080/a", "https://example.com:8080/a"),
        ("https://example.com/a?z=1&a=2", "https://example.com/a?a=2&z=1"),
    ],
)
def test_canonical_url(url, expected):
    assert canonical_url(url) == expected


# --------------------------------------------------------------------------- #
# parsing + fusion
# --------------------------------------------------------------------------- #

def test_parse_results_tolerates_shapes():
    payload = {
        "results": [
            {"url": "https://a.com/x", "title": "A", "excerpts": ["one", "two"]},
            {"link": "https://b.com/y", "name": "B", "snippet": {"text": "snip"}},
            {"url": "https://c.com/z", "title": "C", "rank": 7},
            "https://d.com/plain",
            {"title": "no url"},
            {"url": "https://a.com/x?", "title": "dup"},
        ]
    }
    parsed = parse_results(payload)
    assert [c.domain for c in parsed] == ["a.com", "b.com", "c.com", "d.com", "a.com"]
    assert parsed[0].excerpt == "one two"
    assert parsed[1].excerpt == "snip"
    assert parsed[2].rank == 7
    assert parsed[0].passage.startswith("A | /x | one two")


def test_parse_results_empty_payload():
    assert parse_results({}) == []
    assert parse_results(None) == []


def test_rrf_fuse_orders_and_dedupes():
    bucket_a = [_candidate("https://a.com/1", 1), _candidate("https://shared.com/x", 2)]
    bucket_b = [_candidate("https://shared.com/x", 1, "B"), _candidate("https://b.com/1", 2, "B")]

    fused = rrf_fuse([bucket_a, bucket_b], k=60)
    assert [c.url for c in fused] == [
        "https://shared.com/x",
        "https://a.com/1",
        "https://b.com/1",
    ]
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert [c.rank for c in fused] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #

SEARCH_BODY = {
    "results": [
        {"url": "https://github.com/a", "title": "A", "excerpts": ["alpha"]},
        {"url": "https://lobste.rs/b", "title": "B", "excerpts": ["beta"]},
    ]
}


@respx.mock
async def test_search_single_bucket():
    route = respx.post(API).mock(return_value=httpx.Response(200, json=SEARCH_BODY))

    async with RetrievalClient("secret-key") as client:
        result = await client.search("q", ["github.com", "lobste.rs"], split=False)

    assert result.requests == 1
    assert result.buckets == ["all"]
    assert [c.domain for c in result.candidates] == ["github.com", "lobste.rs"]
    assert route.called
    request = route.calls[0].request
    assert request.headers["x-api-key"] == "secret-key"
    body = json.loads(request.content)
    assert body["advanced_settings"]["source_policy"]["include_domains"] == ["github.com", "lobste.rs"]


@respx.mock
async def test_search_split_makes_two_requests_and_fuses():
    payloads = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        includes = body["advanced_settings"]["source_policy"]["include_domains"]
        payloads[includes[0]] = includes
        if includes[0] == "d0.com":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"url": "https://d0.com/a", "title": "A", "excerpts": ["x"]},
                        {"url": "https://d3.com/shared", "title": "S", "excerpts": ["s"]},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"results": [{"url": "https://d3.com/shared", "title": "S", "excerpts": ["s"]}]},
        )

    route = respx.post(API).mock(side_effect=handler)
    domains = [f"d{i}.com" for i in range(30)]

    async with RetrievalClient("k") as client:
        result = await client.search("q", domains, split=True, bucket_a_size=25)

    assert route.call_count == 2
    assert len(payloads["d0.com"]) == 25
    assert len(payloads["d25.com"]) == 5
    assert result.buckets == ["A", "B"]
    # one URL came back from both buckets -> fused into a single candidate
    assert [c.domain for c in result.candidates].count("d3.com") == 1
    assert result.candidates[0].rrf_score is not None


@respx.mock
async def test_search_rejects_422():
    respx.post(API).mock(return_value=httpx.Response(422, json={"detail": "bad domain"}))

    async with RetrievalClient("k") as client:
        with pytest.raises(RetrievalError) as exc:
            await client.search("q", ["github.com"], split=False)
    assert "rejected" in str(exc.value)


@respx.mock
async def test_search_rejects_401():
    respx.post(API).mock(return_value=httpx.Response(401, json={"detail": "nope"}))

    async with RetrievalClient("k") as client:
        with pytest.raises(RetrievalError) as exc:
            await client.search("q", ["github.com"], split=False)
    assert "authentication" in str(exc.value).lower()


@respx.mock
async def test_search_retries_once_then_succeeds():
    route = respx.post(API).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=SEARCH_BODY)]
    )

    async with RetrievalClient("k", max_retries=1) as client:
        result = await client.search("q", ["github.com", "lobste.rs"], split=False)

    assert route.call_count == 2
    assert len(result.candidates) == 2


@respx.mock
async def test_off_list_results_are_dropped():
    respx.post(API).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"url": "https://github.com/a", "title": "A"},
                    {"url": "https://spam.example/b", "title": "B"},
                ]
            },
        )
    )

    async with RetrievalClient("k") as client:
        result = await client.search("q", ["github.com"], split=False)

    assert [c.domain for c in result.candidates] == ["github.com"]
    assert result.dropped_offlist == 1
    assert any("outside the top-100" in w for w in result.warnings)


@respx.mock
async def test_partial_bucket_failure_is_survivable():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        includes = body["advanced_settings"]["source_policy"]["include_domains"]
        if includes[0] == "d0.com":
            return httpx.Response(200, json={"results": [{"url": "https://d0.com/a", "title": "A"}]})
        return httpx.Response(500, json={"detail": "boom"})

    respx.post(API).mock(side_effect=handler)
    domains = [f"d{i}.com" for i in range(30)]

    async with RetrievalClient("k", max_retries=0) as client:
        result = await client.search("q", domains, split=True, bucket_a_size=25)

    assert [c.domain for c in result.candidates] == ["d0.com"]
    assert any("bucket B failed" in w for w in result.warnings)


async def test_search_without_valid_domains_raises():
    async with RetrievalClient("k") as client:
        with pytest.raises(RetrievalError):
            await client.search("q", ["localhost", "nodot"], split=False)
