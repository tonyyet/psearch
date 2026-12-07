"""Browser history -> normalized top-N domains, with a JSON cache.

Browsers keep their history in a SQLite file they hold open (and, for
Chromium, in WAL mode). We therefore never touch the live file: it is copied
into a throwaway temp directory first, which makes ``psearch sync`` safe while
Chrome or Firefox is running.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import urlsplit

import tldextract

from .config import clean_domain_input, domains_cache_path

logger = logging.getLogger(__name__)

# No network access for the public-suffix list: the bundled snapshot is used so
# that sync stays fast and works offline.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

_CHROME_FAMILY = ("chrome", "chromium", "edge", "brave")


@dataclass(frozen=True)
class DomainCount:
    domain: str
    visits: int

    def as_dict(self) -> dict:
        return {"domain": self.domain, "visits": self.visits}


@dataclass
class DomainCache:
    generated_at: str
    domains: list[DomainCount] = field(default_factory=list)
    browser: str = "auto"
    sources: list[str] = field(default_factory=list)
    total_urls: int = 0
    total_domains: int = 0

    @property
    def visits(self) -> dict[str, int]:
        return {d.domain: d.visits for d in self.domains}

    def as_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "browser": self.browser,
            "sources": self.sources,
            "total_urls": self.total_urls,
            "total_domains": self.total_domains,
            "domains": [d.as_dict() for d in self.domains],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "DomainCache":
        domains = [
            DomainCount(str(item["domain"]), int(item.get("visits", 0)))
            for item in raw.get("domains", [])
            if isinstance(item, dict) and item.get("domain")
        ]
        return cls(
            generated_at=str(raw.get("generated_at") or ""),
            domains=domains,
            browser=str(raw.get("browser") or "auto"),
            sources=[str(s) for s in raw.get("sources") or []],
            total_urls=int(raw.get("total_urls") or 0),
            total_domains=int(raw.get("total_domains") or len(domains)),
        )


# --------------------------------------------------------------------------- #
# URL -> domain
# --------------------------------------------------------------------------- #

def normalize_domain(url: str) -> str | None:
    """Return a clean, API-safe domain for ``url`` or ``None`` if unusable.

    Strips scheme, port, path, query, fragment, credentials and a leading
    ``www.``; rejects non-http(s) schemes, loopback / private / link-local
    hosts, single-label hostnames and anything without a public suffix.
    """
    if not url:
        return None
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme and scheme not in ("http", "https"):
        return None

    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        return None
    if host.startswith("www."):
        host = host[4:]
    host = host.rstrip(".")

    if host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        ip_address(host)
    except ValueError:
        pass
    else:  # every IP literal is rejected: API wants domains, and LAN pages are noise
        return None
    if host.endswith((".local", ".internal", ".localdomain", ".lan", ".home")):
        return None
    if "." not in host:
        return None

    ext = _EXTRACT(host)
    if not ext.suffix or not ext.domain:
        return None
    return host


@lru_cache(maxsize=16384)
def _facets(host: str) -> tuple[str, str]:
    """``(registrable domain, brand label)`` for ``host``.

    ``google.com.hk`` -> ``("google.com.hk", "google")``; IPs and single-label
    hosts get an empty brand so they only ever match exactly.
    """
    ext = _EXTRACT(host)
    top = getattr(ext, "top_domain_under_public_suffix", "") or ""
    brand = ext.domain if ext.suffix else ""
    return top, brand


@lru_cache(maxsize=8)
def _compiled_exclusions(exclude_domains: tuple[str, ...]) -> tuple[frozenset[str], frozenset[str]]:
    """Split the exclusion list into (blocked hosts, blocked brand labels).

    Every entry blocks itself and its subtree. An entry that *is* a registrable
    domain additionally blocks its whole brand family, so ``google.com`` covers
    ``google.com.hk`` / ``google.co.jp``; a subdomain entry such as
    ``tedlive.ted.com`` deliberately stays narrow. Single-letter brands are kept
    out of brand matching -- ``t.co`` should not swallow ``t.me``.
    """
    hosts: set[str] = set()
    brands: set[str] = set()
    for raw in exclude_domains:
        blocked = clean_domain_input(str(raw))
        if not blocked:
            continue
        hosts.add(blocked)
        top, brand = _facets(blocked)
        if brand and len(brand) >= 2 and top == blocked:
            brands.add(brand)
    return frozenset(hosts), frozenset(brands)


def is_excluded(host: str, exclude_domains: Iterable[str]) -> bool:
    """Domain-family match for ``host`` against ``exclude_domains``.

    ``google.com`` drops ``mail.google.com`` *and* ``google.com.hk``;
    ``tedlive.ted.com`` drops only that subtree; ``localhost`` matches exactly.
    """
    host = (host or "").lower().strip(".")
    if not host:
        return False

    blocked_hosts, blocked_brands = _compiled_exclusions(tuple(exclude_domains))
    if not blocked_hosts:
        return False

    labels = host.split(".")
    for i in range(len(labels)):
        if ".".join(labels[i:]) in blocked_hosts:
            return True

    if blocked_brands:
        _, brand = _facets(host)
        if brand and len(brand) >= 2 and brand in blocked_brands:
            return True
    return False


def aggregate(
    url_counts: dict[str, int],
    *,
    limit: int = 100,
    exclude_domains: Iterable[str] = (),
) -> list[DomainCount]:
    """Fold full URLs into ranked domains."""
    totals: dict[str, int] = {}
    for url, count in url_counts.items():
        host = normalize_domain(url)
        if host is None or is_excluded(host, exclude_domains):
            continue
        totals[host] = totals.get(host, 0) + max(int(count), 0)

    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    return [DomainCount(domain, visits) for domain, visits in ranked[:limit]]


# --------------------------------------------------------------------------- #
# Browser discovery
# --------------------------------------------------------------------------- #

def _platform_chrome_dirs() -> dict[str, Path]:
    home = Path.home()
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        return {
            "chrome": local / "Google" / "Chrome" / "User Data",
            "chromium": local / "Chromium" / "User Data",
            "edge": local / "Microsoft" / "Edge" / "User Data",
            "brave": local / "BraveSoftware" / "Brave-Browser" / "User Data",
        }
    if sys.platform == "darwin":
        support = home / "Library" / "Application Support"
        return {
            "chrome": support / "Google" / "Chrome",
            "chromium": support / "Chromium",
            "edge": support / "Microsoft Edge",
            "brave": support / "BraveSoftware" / "Brave-Browser",
        }
    config = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    return {
        "chrome": config / "google-chrome",
        "chromium": config / "chromium",
        "edge": config / "microsoft-edge",
        "brave": config / "BraveSoftware" / "Brave-Browser",
    }


def _platform_firefox_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        return [appdata / "Mozilla" / "Firefox" / "Profiles"]
    if sys.platform == "darwin":
        return [home / "Library" / "Application Support" / "Firefox" / "Profiles"]
    return [home / ".mozilla" / "firefox"]


def discover_databases(browser: str = "auto") -> list[tuple[str, Path]]:
    """Return ``[(browser_name, db_path), ...]``, most recently used first."""
    want = (browser or "auto").lower()

    found: list[tuple[str, Path]] = []
    if want in ("auto",) + _CHROME_FAMILY:
        dirs = _platform_chrome_dirs()
        names = _CHROME_FAMILY if want == "auto" else (want,)
        for name in names:
            base = dirs.get(name)
            if not base or not base.is_dir():
                continue
            for profile in sorted(base.iterdir()):
                if not profile.is_dir():
                    continue
                history = profile / "History"
                if history.is_file():
                    found.append((name, history))

    if want in ("auto", "firefox"):
        for profiles in _platform_firefox_dirs():
            if not profiles.is_dir():
                continue
            for profile in sorted(profiles.iterdir()):
                places = profile / "places.sqlite"
                if places.is_file():
                    found.append(("firefox", places))

    def _mtime(item: tuple[str, Path]) -> float:
        try:
            return item[1].stat().st_mtime
        except OSError:
            return 0.0

    return sorted(found, key=_mtime, reverse=True)


# --------------------------------------------------------------------------- #
# SQLite reading
# --------------------------------------------------------------------------- #

@contextlib.contextmanager
def copy_sqlite(db_path: Path) -> Iterator[Path]:
    """Copy a (possibly locked) SQLite DB plus its WAL sidecars into a temp dir."""
    db_path = Path(db_path)
    with tempfile.TemporaryDirectory(prefix="psearch-history-") as tmp:
        target = Path(tmp) / db_path.name
        shutil.copy2(db_path, target)
        for suffix in ("-wal", "-shm", "-journal"):
            side = db_path.with_name(db_path.name + suffix)
            if side.is_file():
                try:
                    shutil.copy2(side, target.with_name(target.name + suffix))
                except OSError:  # pragma: no cover - racing browser writes
                    logger.debug("could not copy %s", side)
        yield target


def detect_kind(db_path: Path) -> str:
    return "firefox" if Path(db_path).name.lower().startswith("places") else "chrome"


def read_url_counts(db_path: Path, kind: str | None = None) -> dict[str, int]:
    """Read ``{url: visit_count}`` from a Chrome or Firefox history DB."""
    kind = kind or detect_kind(db_path)
    if kind == "firefox":
        sql = "SELECT url, COALESCE(visit_count, 0) FROM moz_places WHERE url IS NOT NULL"
    else:
        sql = "SELECT url, COALESCE(visit_count, 0) FROM urls WHERE url IS NOT NULL"

    counts: dict[str, int] = {}
    try:
        with copy_sqlite(db_path) as snapshot:
            conn = sqlite3.connect(str(snapshot))
            try:
                for url, visits in conn.execute(sql):
                    if isinstance(url, str) and url:
                        counts[url] = counts.get(url, 0) + int(visits or 0)
            finally:
                conn.close()
    except (OSError, sqlite3.DatabaseError) as exc:
        logger.warning("Skipping %s (%s)", db_path, exc)
        return {}
    return counts


# --------------------------------------------------------------------------- #
# Sync + cache
# --------------------------------------------------------------------------- #

def sync_history(
    *,
    browser: str = "auto",
    db_path: Path | None = None,
    limit: int = 100,
    exclude_domains: Iterable[str] = (),
    cache_path: Path | None = None,
    now: datetime | None = None,
) -> DomainCache:
    """Extract, normalize, rank and persist the top-N domains."""
    if db_path is not None:
        sources = [(detect_kind(db_path), Path(db_path).expanduser())]
    else:
        sources = discover_databases(browser)

    if not sources:
        raise FileNotFoundError(
            "No browser history database found. Pass --db-path, or point "
            "history.db_path at your profile's History / places.sqlite file."
        )

    merged: dict[str, int] = {}
    used: list[str] = []
    for kind, path in sources:
        counts = read_url_counts(path, kind)
        if not counts:
            continue
        used.append(str(path))
        for url, visits in counts.items():
            merged[url] = merged.get(url, 0) + visits

    domains = aggregate(merged, limit=limit, exclude_domains=exclude_domains)
    stamp = now or datetime.now(timezone.utc)
    cache = DomainCache(
        generated_at=stamp.isoformat(timespec="seconds"),
        domains=domains,
        browser=browser,
        sources=used,
        total_urls=len(merged),
        total_domains=len(domains),
    )
    save_cache(cache, cache_path)
    return cache


def save_cache(cache: DomainCache, path: Path | None = None) -> Path:
    target = Path(path) if path else domains_cache_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def load_cache(path: Path | None = None) -> DomainCache | None:
    target = Path(path) if path else domains_cache_path()
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable domain cache %s (%s)", target, exc)
        return None
    if not isinstance(raw, dict):
        return None
    return DomainCache.from_dict(raw)


def load_domains(path: Path | None = None) -> list[DomainCount]:
    cache = load_cache(path)
    return cache.domains if cache else []


def remove_domain_from_cache(
    domain: str,
    path: Path | None = None,
    cache: DomainCache | None = None,
) -> DomainCache | None:
    """Drop a domain from the active cache (in memory and on disk)."""
    target = Path(path) if path else domains_cache_path()
    current = cache if cache is not None else load_cache(target)
    if current is None:
        return None
    cleaned = clean_domain_input(domain)
    kept = [d for d in current.domains if d.domain != cleaned]
    if len(kept) == len(current.domains):
        return current
    updated = DomainCache(
        generated_at=current.generated_at,
        domains=kept,
        browser=current.browser,
        sources=current.sources,
        total_urls=current.total_urls,
        total_domains=len(kept),
    )
    save_cache(updated, target)
    return updated
