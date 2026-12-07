"""Configuration loading, path resolution and credential lookup."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_EXCLUDE_DOMAINS: list[str] = [
    "google.com",
    "mail.google.com",
    "docs.google.com",
    "drive.google.com",
    "calendar.google.com",
    "meet.google.com",
    "accounts.google.com",
    "login.microsoftonline.com",
    "slack.com",
    "notion.so",
    "localhost",
    "127.0.0.1",
    "::1",
]

Mode = Literal["fast", "turbo", "basic"]


class ConfigError(RuntimeError):
    """Raised when configuration or credentials are unusable."""


class MissingCredentialError(ConfigError):
    """Raised when PARALLEL_API_KEY is not set."""


class HistorySettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    limit: int = Field(default=100, ge=1, le=1000)
    browser: str = "auto"
    db_path: Path | None = None


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_url: str = "https://api.parallel.ai"
    mode: Mode = "fast"
    max_chars_total: int = 15000
    max_results: int = Field(default=20, ge=1, le=20)
    split: bool = True
    bucket_a_size: int = Field(default=25, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    timeout_s: float = 25.0
    max_retries: int = Field(default=2, ge=0, le=5)


class RerankSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    model: str = "ms-marco-MultiBERT-L-12"
    max_length: int = 192


class PersonalizationSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    alpha: float = Field(default=0.08, ge=0.0, le=1.0)
    gamma: float = Field(default=0.85, gt=0.0, le=1.0)
    max_per_domain: int = Field(default=3, ge=1)
    top_k: int = Field(default=10, ge=1, le=50)


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    exclude_domains: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE_DOMAINS))
    history: HistorySettings = Field(default_factory=HistorySettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    personalization: PersonalizationSettings = Field(default_factory=PersonalizationSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    @field_validator("exclude_domains")
    @classmethod
    def _clean_excludes(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in value:
            domain = clean_domain_input(str(raw))
            if domain and domain not in seen:
                seen.add(domain)
                out.append(domain)
        return out


def clean_domain_input(value: str) -> str:
    """Normalize a user-supplied domain: no scheme, port, path, ``www.`` or ``*.``."""
    domain = (value or "").strip().lower()
    if domain.startswith("*."):
        domain = domain[2:]
    domain = re.sub(r"^[a-z][a-z0-9+.-]*://", "", domain)
    domain = domain.split("/", 1)[0]
    domain = domain.split("?", 1)[0]
    domain = domain.split("#", 1)[0]
    if domain.startswith("["):  # IPv6 literal
        domain = domain.split("]", 1)[0].lstrip("[")
    elif domain.count(":") == 1:  # host:port
        domain = domain.split(":", 1)[0]
    domain = domain.split("@")[-1]
    domain = domain.rstrip(".")
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

def cache_dir() -> Path:
    """``~/.cache/psearch`` unless overridden by PSEARCH_CACHE_DIR."""
    override = os.environ.get("PSEARCH_CACHE_DIR")
    path = Path(override).expanduser() if override else Path.home() / ".cache" / "psearch"
    path.mkdir(parents=True, exist_ok=True)
    return path


def domains_cache_path() -> Path:
    return cache_dir() / "top_domains.json"


def model_cache_dir() -> Path:
    path = cache_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_config_path() -> Path:
    override = os.environ.get("PSEARCH_CONFIG")
    if override:
        return Path(override).expanduser()
    cwd_candidate = Path.cwd() / "config.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    return Path(__file__).resolve().parents[2] / "config.yaml"


def _load_dotenv(config_path: Path) -> None:
    for candidate in (config_path.parent / ".env", Path.cwd() / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)


# --------------------------------------------------------------------------- #
# Loading / saving
# --------------------------------------------------------------------------- #

def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path).expanduser() if path else default_config_path()
    _load_dotenv(config_path)

    raw: dict = {}
    if config_path.is_file():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:  # pragma: no cover - defensive
            raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
        if isinstance(loaded, dict):
            raw = loaded

    config = Config(**raw)

    # Environment wins for infrastructure settings so deployments stay flexible.
    if os.environ.get("PARALLEL_BASE_URL"):
        config.retrieval.base_url = os.environ["PARALLEL_BASE_URL"].rstrip("/")
    if os.environ.get("PSEARCH_MODE"):
        config.retrieval.mode = os.environ["PSEARCH_MODE"]  # type: ignore[assignment]
    return config


def config_file_for(config: Config) -> Path:
    return default_config_path()


def get_api_key(required: bool = True) -> str | None:
    key = (os.environ.get("PARALLEL_API_KEY") or "").strip()
    if key:
        return key
    if required:
        raise MissingCredentialError(
            "PARALLEL_API_KEY is not set.\n"
            "  1. cp .env.example .env\n"
            "  2. add your key from https://platform.parallel.ai\n"
            "     PARALLEL_API_KEY=...\n"
            "  (.env next to config.yaml, or export it in your shell)"
        )
    return None


def add_exclusion(domain: str, config_path: Path | None = None) -> tuple[bool, Path, list[str]]:
    """Append ``domain`` to ``exclude_domains`` in config.yaml, keeping comments.

    Returns ``(changed, path, current_exclusions)``.
    """
    domain = clean_domain_input(domain)
    if not domain or "." not in domain:
        raise ConfigError(f"Not a usable domain: {domain!r}")

    path = Path(config_path).expanduser() if config_path else default_config_path()
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        text = (
            "# psearch configuration\n"
            "exclude_domains:\n"
            + "".join(f'  - "{d}"\n' for d in DEFAULT_EXCLUDE_DOMAINS)
        )

    lines = text.splitlines()
    key_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("exclude_domains:")),
        None,
    )

    current: list[str] = []
    changed = True

    if key_idx is None:
        lines = text.rstrip("\n").splitlines() + ["exclude_domains:", f'  - "{domain}"']
    else:
        header = lines[key_idx]
        rest = header[len("exclude_domains:"):].strip()

        if rest.startswith("["):
            # inline flow list -> expand into a block list
            try:
                parsed = yaml.safe_load(header)["exclude_domains"] or []
            except Exception:  # pragma: no cover - malformed list
                parsed = []
            current = [clean_domain_input(str(d)) for d in parsed]
            if domain in current:
                changed = False
            else:
                current.append(domain)
            lines[key_idx] = "exclude_domains:"
            block = [f'  - "{d}"' for d in current]
            lines[key_idx + 1:key_idx + 1] = block
        else:
            last_item = key_idx
            indent = "  "
            i = key_idx + 1
            while i < len(lines):
                stripped = lines[i].strip()
                if stripped.startswith("- "):
                    last_item = i
                    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
                    current.append(clean_domain_input(stripped[2:].strip().strip('"\'')))
                    i += 1
                    continue
                if not stripped:
                    i += 1
                    continue
                break
            if domain in current:
                changed = False
            else:
                lines.insert(last_item + 1, f'{indent}- "{domain}"')
                current.append(domain)

    new_text = "\n".join(lines) + "\n"
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new_text, encoding="utf-8")
    return changed, path, current
