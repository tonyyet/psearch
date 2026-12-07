import json
import sqlite3

import pytest

from psearch.history import (
    DomainCache,
    DomainCount,
    aggregate,
    is_excluded,
    load_cache,
    normalize_domain,
    read_url_counts,
    remove_domain_from_cache,
    sync_history,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://github.com/a/b?x=1#frag", "github.com"),
        ("http://WWW.NYTimes.com:8443/section", "nytimes.com"),
        ("https://user:pass@example.org/x", "example.org"),
        ("https://sub.example.co.uk/a", "sub.example.co.uk"),
        ("https://example.com./path", "example.com"),
        ("chrome://settings", None),
        ("file:///C:/tmp/x.html", None),
        ("http://localhost:3000/", None),
        ("http://app.localhost/", None),
        ("http://127.0.0.1:8000/", None),
        ("http://[::1]:8000/", None),
        ("http://10.0.0.5/", None),
        ("http://192.168.1.1/", None),
        ("http://intranet/portal", None),
        ("http://printer.local/", None),
        ("", None),
        ("javascript:void(0)", None),
    ],
)
def test_normalize_domain(url, expected):
    assert normalize_domain(url) == expected


def test_is_excluded_covers_the_whole_domain_family():
    excludes = ["google.com", "slack.com"]
    assert is_excluded("google.com", excludes)
    assert is_excluded("mail.google.com", excludes)
    assert is_excluded("a.b.google.com", excludes)
    assert is_excluded("google.co.uk", excludes)  # regional variant
    assert is_excluded("google.com.hk", excludes)
    assert is_excluded("scholar.google.co.jp", excludes)
    assert not is_excluded("notgoogle.com", excludes)
    assert not is_excluded("google.com.evil.net", excludes)


def test_is_excluded_keeps_subdomain_entries_narrow():
    assert is_excluded("book.douban.com", ["book.douban.com"])
    assert is_excluded("a.book.douban.com", ["book.douban.com"])
    assert not is_excluded("douban.com", ["book.douban.com"])
    assert not is_excluded("movie.douban.com", ["book.douban.com"])


def test_is_excluded_guards_short_brands_and_bare_hosts():
    assert is_excluded("t.co", ["t.co"])
    assert not is_excluded("t.me", ["t.co"])  # 1-letter brand must not fan out
    assert is_excluded("localhost", ["localhost"])
    assert is_excluded("127.0.0.1", ["127.0.0.1"])


def test_is_excluded_accepts_messy_config_entries():
    assert is_excluded("mail.google.com", ["https://www.google.com/mail"])


def test_aggregate_filters_and_ranks():
    counts = {
        "https://github.com/": 300,
        "https://github.com/repo": 92,
        "https://www.nytimes.com/a": 12,
        "https://nytimes.com/b": 8,
        "https://mail.google.com/mail": 900,
        "http://localhost:9000/": 500,
        "https://intranet/": 44,
    }
    ranked = aggregate(counts, limit=10, exclude_domains=["google.com"])
    assert [(d.domain, d.visits) for d in ranked] == [
        ("github.com", 392),
        ("nytimes.com", 20),
    ]


def test_aggregate_respects_limit():
    counts = {f"https://site{i}.com/": i for i in range(10)}
    ranked = aggregate(counts, limit=3)
    assert [d.domain for d in ranked] == ["site9.com", "site8.com", "site7.com"]


def test_read_chrome_counts(chrome_db):
    counts = read_url_counts(chrome_db)
    assert counts["https://github.com/"] == 300
    assert counts["https://mail.google.com/mail/u/0/"] == 900


def test_read_firefox_counts(firefox_db):
    counts = read_url_counts(firefox_db)
    assert counts["https://lobste.rs/"] == 80
    assert len(counts) == 3


def test_read_survives_open_write_lock(tmp_path):
    """The live DB may be locked by a running browser: copy first, never touch it."""
    db = tmp_path / "History"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT, visit_count INTEGER)")
    conn.executemany(
        "INSERT INTO urls (url, title, visit_count) VALUES (?, ?, ?)",
        [("https://kept.example/", "kept", 3)],
    )
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO urls (url, title, visit_count) VALUES ('https://uncommitted.example/', 'x', 1)")
    try:
        counts = read_url_counts(db)  # must not raise "database is locked"
        assert counts.get("https://kept.example/") == 3
    finally:
        conn.rollback()
        conn.close()


def test_sync_history_writes_cache(chrome_db, tmp_path):
    cache_path = tmp_path / "top_domains.json"
    cache = sync_history(
        db_path=chrome_db,
        limit=4,
        exclude_domains=["google.com"],
        cache_path=cache_path,
    )

    assert [d.domain for d in cache.domains] == [
        "github.com",
        "reddit.com",
        "old.reddit.com",
        "nytimes.com",
    ]
    assert cache.total_urls > 0
    assert cache.sources == [str(chrome_db)]

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    assert raw["generated_at"]
    assert raw["domains"][0] == {"domain": "github.com", "visits": 392}

    reloaded = load_cache(cache_path)
    assert reloaded is not None
    assert reloaded.visits["reddit.com"] == 140


def test_load_cache_missing_returns_none(tmp_path):
    assert load_cache(tmp_path / "nope.json") is None


def test_load_cache_survives_corruption(tmp_path):
    path = tmp_path / "top_domains.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_cache(path) is None


def test_remove_domain_from_cache(tmp_path):
    path = tmp_path / "top_domains.json"
    cache = DomainCache(
        generated_at="2026-01-01T00:00:00+00:00",
        domains=[DomainCount("a.com", 5), DomainCount("b.com", 3)],
        total_urls=8,
    )
    from psearch.history import save_cache

    save_cache(cache, path)
    updated = remove_domain_from_cache("a.com", path)
    assert updated is not None
    assert [d.domain for d in updated.domains] == ["b.com"]
    assert load_cache(path).domains[0].domain == "b.com"


def test_sync_history_without_history_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("psearch.history.discover_databases", lambda browser="auto": [])
    with pytest.raises(FileNotFoundError):
        sync_history(cache_path=tmp_path / "x.json")
