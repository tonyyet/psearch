import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch):
    """Keep a developer's real ``.env`` out of the suite.

    An empty value suppresses the file lookup (``load_dotenv(override=False)``)
    and is read as "missing" by ``get_api_key``. Tests that need a key set their
    own value with ``monkeypatch.setenv``.
    """
    monkeypatch.setenv("PARALLEL_API_KEY", "")


def _make_db(path: Path, table: str, rows) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, url TEXT, title TEXT, visit_count INTEGER)")
        conn.executemany(f"INSERT INTO {table} (url, title, visit_count) VALUES (?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    return path


CHROME_ROWS = [
    ("https://github.com/anthropics/claude-code", "claude-code", 92),
    ("https://github.com/", "GitHub", 300),
    ("https://www.nytimes.com/2026/01/02/world/thing.html", "Thing", 12),
    ("https://nytimes.com/section/business", "Business", 8),
    ("https://old.reddit.com/r/rust/comments/abc/title/", "Rust thread", 51),
    ("https://reddit.com/", "reddit", 140),
    ("https://mail.google.com/mail/u/0/", "Inbox", 900),
    ("https://docs.google.com/document/d/xyz", "Doc", 120),
    ("http://localhost:8000/admin", "Local", 44),
    ("http://192.168.1.1/setup", "Router", 7),
    ("https://intranet/portal", "Intranet", 30),
    ("chrome://settings", "Settings", 20),
    ("https://sub.example.co.uk/a?utm_source=x&b=2#frag", "Sub", 5),
    ("https://www.example.co.uk/b", "Example", 6),
]


@pytest.fixture
def chrome_db(tmp_path: Path) -> Path:
    return _make_db(tmp_path / "History", "urls", CHROME_ROWS)


FIREFOX_ROWS = [
    ("https://lobste.rs/s/abc/deep_dive", "deep dive", 31),
    ("https://lobste.rs/", "Lobsters", 80),
    ("https://developer.mozilla.org/en-US/docs/Web/API", "MDN", 65),
]


@pytest.fixture
def firefox_db(tmp_path: Path) -> Path:
    return _make_db(tmp_path / "places.sqlite", "moz_places", FIREFOX_ROWS)


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "\n".join(
            [
                "# test config",
                "exclude_domains:",
                '  - "google.com"',
                '  - "slack.com"',
                "",
                "history:",
                "  limit: 4",
                "",
                "retrieval:",
                "  mode: fast",
                "  max_results: 20",
                "",
                "rerank:",
                "  enabled: false",
                "",
                "personalization:",
                "  alpha: 0.08",
                "  gamma: 0.85",
                "  max_per_domain: 3",
                "  top_k: 10",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path
