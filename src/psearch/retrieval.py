"""Parallel.ai ``/v1/search`` client, two-bucket splitting and RRF fusion."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import Any, Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx

from .config import clean_domain_input

logger = logging.getLogger(__name__)

MAX_SOURCE_POLICY_ENTRIES = 200
MAX_RESULTS_PER_REQUEST = 20
SEARCH_PATH = "/v1/search"

_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}$)(?!-)[a-z0-9-]{1,63}(?:\.(?!-)[a-z0-9-]{1,63})+$"
)
_TRACKING_PARAMS = {
    "gclid", "fbclid", "msclkid", "yclid", "igshid", "mc_cid", "mc_eid",
    "ref", "ref_src", "ref_url", "referrer", "source", "_hsenc", "_hsmi",
    "spm", "si", "s", "share", "wt_mc",
}
_EXCERPT_KEYS = ("excerpts", "excerpt", "snippets", "snippet", "description", "content", "text")
_MAX_EXCERPT_CHARS = 420


class RetrievalError(RuntimeError):
    """Any failure that prevents us from getting candidates."""


# --------------------------------------------------------------------------- #
# Domain / URL hygiene
# --------------------------------------------------------------------------- #

def is_api_domain(domain: str) -> bool:
    """True when ``domain`` is safe to put in ``source_policy.include_domains``.

    Parallel rejects IP literals, single-label hosts and anything carrying a
    scheme, port or path, so those never leave this function.
    """
    value = (domain or "").strip().lower()
    if not _DOMAIN_RE.match(value):
        return False
    labels = value.split(".")
    if labels[-1].isdigit():  # 127.0.0.1, 0.0.0.0, numeric TLD
        return False
    try:
        ip_address(value)
    except ValueError:
        return True
    return False


def sanitize_domains(domains: Iterable[str]) -> list[str]:
    """Normalize, validate and de-duplicate domains, preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in domains:
        domain = clean_domain_input(str(raw))
        if domain and is_api_domain(domain) and domain not in seen:
            seen.add(domain)
            out.append(domain)
    return out


def fit_source_policy(
    include: Sequence[str],
    exclude: Sequence[str] = (),
    cap: int = MAX_SOURCE_POLICY_ENTRIES,
) -> tuple[list[str], list[str]]:
    """Trim to the hard 200-entry limit (includes win over excludes)."""
    includes = sanitize_domains(include)[:cap]
    taken = set(includes)
    room = max(cap - len(includes), 0)
    excludes = [d for d in sanitize_domains(exclude) if d not in taken][:room]
    return includes, excludes


def canonical_url(url: str) -> str:
    """Stable key for de-duplication: no fragment, no tracking params, sorted query."""
    raw = (url or "").strip()
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return raw.lower()

    if host.startswith("www."):
        host = host[4:]
    port_part = "" if port in (None, 80, 443) else f":{port}"
    path = re.sub(r"/+$", "", parts.path or "") or "/"

    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    query.sort()
    suffix = f"?{urlencode(query)}" if query else ""
    return f"https://{host}{port_part}{path}{suffix}"


def url_path(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return "/"
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    return path


def domain_of(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #

@dataclass
class Candidate:
    url: str
    title: str
    excerpt: str
    domain: str
    rank: int
    bucket: str = "all"
    rrf_score: float | None = None

    @property
    def path(self) -> str:
        return url_path(self.url)

    @property
    def key(self) -> str:
        return canonical_url(self.url)

    @property
    def passage(self) -> str:
        return f"{self.title} | {self.path} | {self.excerpt}"

    def as_dict(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "excerpt": self.excerpt,
            "domain": self.domain,
            "path": self.path,
            "rank": self.rank,
            "bucket": self.bucket,
            "rrf_score": self.rrf_score,
        }


@dataclass
class RetrievalResult:
    candidates: list[Candidate] = field(default_factory=list)
    requests: int = 0
    buckets: list[str] = field(default_factory=list)
    dropped_offlist: int = 0
    warnings: list[str] = field(default_factory=list)


def _collapse(text: str) -> str:
    """Excerpts arrive as scraped markdown/code: flatten to one readable line."""
    return re.sub(r"\s+", " ", text).strip()


def _coerce_text(item: dict, keys: Sequence[str]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return _collapse(value)
        if isinstance(value, list):
            parts: list[str] = []
            for sub in value:
                if isinstance(sub, str) and sub.strip():
                    parts.append(sub.strip())
                elif isinstance(sub, dict):
                    for inner in ("text", "excerpt", "content", "snippet"):
                        if isinstance(sub.get(inner), str) and sub[inner].strip():
                            parts.append(sub[inner].strip())
                            break
            if parts:
                return _collapse(" ".join(parts))
        if isinstance(value, dict):
            for inner in ("text", "excerpt", "content"):
                if isinstance(value.get(inner), str) and value[inner].strip():
                    return _collapse(value[inner])
    return ""


def parse_results(payload: Any, *, bucket: str = "all") -> list[Candidate]:
    """Tolerantly pull candidates out of a /v1/search response."""
    if not isinstance(payload, dict):
        return []
    items = payload.get("results")
    if isinstance(items, dict):
        items = items.get("results") or items.get("data") or []
    if not isinstance(items, list):
        items = payload.get("data") if isinstance(payload.get("data"), list) else []

    candidates: list[Candidate] = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            item = {"url": item}
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link") or item.get("source_url")
        if not isinstance(url, str) or not url.strip():
            continue
        url = url.strip()

        title = _coerce_text(item, ("title", "name", "heading"))
        excerpt = _coerce_text(item, _EXCERPT_KEYS)
        if len(excerpt) > _MAX_EXCERPT_CHARS:
            excerpt = excerpt[:_MAX_EXCERPT_CHARS].rstrip() + "…"

        rank = item.get("rank") or item.get("position")
        rank = int(rank) if isinstance(rank, (int, float)) and rank > 0 else index + 1

        candidates.append(
            Candidate(
                url=url,
                title=title or domain_of(url) or url,
                excerpt=excerpt,
                domain=domain_of(url),
                rank=int(rank),
                bucket=bucket,
            )
        )
    return candidates


def rrf_fuse(ranked_lists: Sequence[Sequence[Candidate]], k: int = 60) -> list[Candidate]:
    """Reciprocal Rank Fusion over per-bucket rankings."""
    scores: dict[str, float] = {}
    best: dict[str, Candidate] = {}
    for candidates in ranked_lists:
        ordered = sorted(candidates, key=lambda c: c.rank)
        for position, candidate in enumerate(ordered, start=1):
            key = candidate.key
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
            current = best.get(key)
            if current is None or len(candidate.excerpt) > len(current.excerpt):
                best[key] = candidate

    fused = sorted(best.items(), key=lambda kv: (-scores[kv[0]], kv[0]))
    out: list[Candidate] = []
    for position, (key, candidate) in enumerate(fused, start=1):
        out.append(
            Candidate(
                url=candidate.url,
                title=candidate.title,
                excerpt=candidate.excerpt,
                domain=candidate.domain,
                rank=position,
                bucket=candidate.bucket,
                rrf_score=scores[key],
            )
        )
    return out


def dedupe_by_url(candidates: Sequence[Candidate]) -> list[Candidate]:
    seen: set[str] = set()
    out: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda c: c.rank):
        if candidate.key in seen:
            continue
        seen.add(candidate.key)
        out.append(candidate)
    return out


def on_list(host: str, include: Sequence[str]) -> bool:
    """Lenient membership: allow parent/child host relations."""
    host = (host or "").lower()
    if not host:
        return False
    for domain in include:
        if host == domain or host.endswith("." + domain) or domain.endswith("." + host):
            return True
    return False


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #

def build_payload(
    query: str,
    include: Sequence[str],
    exclude: Sequence[str] = (),
    *,
    mode: str = "fast",
    max_results: int = MAX_RESULTS_PER_REQUEST,
    max_chars_total: int = 15000,
) -> dict:
    includes, excludes = fit_source_policy(include, exclude)
    if not includes:
        raise RetrievalError("No valid domains to search — run `psearch sync` first.")

    source_policy: dict[str, list[str]] = {"include_domains": includes}
    if excludes:
        source_policy["exclude_domains"] = excludes

    return {
        "objective": f"Find niche, accurate answers for: {query}",
        "search_queries": [query],
        "mode": mode,
        "max_chars_total": max_chars_total,
        "advanced_settings": {
            "max_results": max(1, min(int(max_results), MAX_RESULTS_PER_REQUEST)),
            "source_policy": source_policy,
        },
    }


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #

class RetrievalClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.parallel.ai",
        timeout_s: float = 25.0,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise RetrievalError("Missing Parallel API key.")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s),
            headers={
                "x-api-key": api_key,
                "content-type": "application/json",
                "accept": "application/json",
                "user-agent": "psearch/0.1",
            },
        )
        self._max_retries = max(0, int(max_retries))

    async def __aenter__(self) -> "RetrievalClient":
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _post(self, payload: dict) -> dict:
        last_error = ""
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(SEARCH_PATH, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                if attempt < self._max_retries:
                    await asyncio.sleep(0.4 * (2**attempt))
                    continue
                raise RetrievalError(f"Could not reach Parallel API ({last_error})") from exc

            status = response.status_code
            if status == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise RetrievalError("Parallel API returned a non-JSON body") from exc

            body = (response.text or "").strip()
            snippet = body[:400] if body else response.reason_phrase

            if status in (400, 422):
                raise RetrievalError(
                    f"Parallel API rejected the request ({status}): {snippet}\n"
                    "Check that every domain is a bare hostname (no scheme/port/path)."
                )
            if status in (401, 403):
                raise RetrievalError(
                    f"Parallel API authentication failed ({status}). Check PARALLEL_API_KEY."
                )
            if status == 429 or 500 <= status < 600:
                last_error = f"{status}: {snippet}"
                if attempt < self._max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise RetrievalError(f"Parallel API unavailable ({last_error})")

            raise RetrievalError(f"Unexpected Parallel API response ({status}): {snippet}")

        raise RetrievalError(f"Parallel API request failed ({last_error})")

    async def _search_bucket(
        self,
        query: str,
        bucket_name: str,
        domains: Sequence[str],
        *,
        exclude: Sequence[str],
        mode: str,
        max_results: int,
        max_chars_total: int,
    ) -> list[Candidate]:
        payload = build_payload(
            query,
            domains,
            exclude,
            mode=mode,
            max_results=max_results,
            max_chars_total=max_chars_total,
        )
        data = await self._post(payload)
        return parse_results(data, bucket=bucket_name)

    async def search(
        self,
        query: str,
        domains: Sequence[str],
        *,
        exclude_domains: Sequence[str] = (),
        mode: str = "fast",
        split: bool = True,
        max_results: int = MAX_RESULTS_PER_REQUEST,
        bucket_a_size: int = 25,
        rrf_k: int = 60,
        max_chars_total: int = 15000,
    ) -> RetrievalResult:
        includes = sanitize_domains(domains)
        if not includes:
            raise RetrievalError("No valid domains to search — run `psearch sync` first.")

        if split and len(includes) > bucket_a_size:
            buckets: list[tuple[str, list[str]]] = [
                ("A", includes[:bucket_a_size]),
                ("B", includes[bucket_a_size:]),
            ]
        else:
            buckets = [("all", includes)]

        tasks = [
            self._search_bucket(
                query,
                name,
                members,
                exclude=exclude_domains,
                mode=mode,
                max_results=max_results,
                max_chars_total=max_chars_total,
            )
            for name, members in buckets
        ]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

        per_bucket: list[list[Candidate]] = []
        warnings: list[str] = []
        errors: list[Exception] = []
        for (name, _members), outcome in zip(buckets, raw):
            if isinstance(outcome, Exception):
                errors.append(outcome)
                warnings.append(f"bucket {name} failed: {outcome}")
                logger.debug("bucket %s failed: %s", name, outcome)
                continue
            per_bucket.append(outcome)

        if not per_bucket:
            raise errors[0] if errors else RetrievalError("Search returned no buckets")

        if len(buckets) > 1 and len(per_bucket) == 2:
            candidates = rrf_fuse(per_bucket, k=rrf_k)
        else:
            candidates = dedupe_by_url([c for bucket in per_bucket for c in bucket])
            for position, candidate in enumerate(candidates, start=1):
                candidate.rank = position

        kept: list[Candidate] = []
        dropped = 0
        for candidate in candidates:
            if on_list(candidate.domain, includes):
                kept.append(candidate)
            else:
                dropped += 1

        if dropped:
            warnings.append(f"dropped {dropped} result(s) outside the top-100 domain list")

        return RetrievalResult(
            candidates=kept,
            requests=len(buckets),
            buckets=[name for name, _ in buckets],
            dropped_offlist=dropped,
            warnings=warnings,
        )
