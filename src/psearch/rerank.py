"""Local cross-encoder reranking (flashrank / ONNX) with a lexical fallback."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import threading
from collections import Counter
from pathlib import Path
from typing import Sequence

from .config import model_cache_dir

logger = logging.getLogger(__name__)

#: Multilingual mMARCO cross-encoder (105,879-token vocabulary: Latin, CJK,
#: Cyrillic, Arabic). The previous default, ``ms-marco-MiniLM-L-12-v2``, carries
#: a 30,522-token English vocabulary, so Chinese/Japanese/Korean passages collapse
#: into ``[UNK]`` or hangul-jamo fragments and the scores stop discriminating.
DEFAULT_MODEL = "ms-marco-MultiBERT-L-12"
_ENGLISH_MODEL = "ms-marco-MiniLM-L-12-v2"
_MODEL_ALIASES = {
    "ms-marco-minilm-l6-v2": _ENGLISH_MODEL,
    "ms-marco-minilm-l-6-v2": _ENGLISH_MODEL,
    "minilm-l6": _ENGLISH_MODEL,
    "minilm-l-6": _ENGLISH_MODEL,
    "ms-marco-minilm-l12-v2": _ENGLISH_MODEL,
    "ms-marco-minilm-l-12-v2": _ENGLISH_MODEL,
    "minilm-l12": _ENGLISH_MODEL,
    "multibert": DEFAULT_MODEL,
    "ms-marco-multibert-l-12": DEFAULT_MODEL,
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "how",
    "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
}

#: Han, kana and hangul runs. Scripts without spaces need their own tokenisation;
#: a ``[a-z0-9]+`` regex silently returns nothing for them, which used to leave
#: every CJK candidate tied at 0.0 in the lexical fallback.
_CJK_RUN = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+"
)


class RerankError(RuntimeError):
    """Raised when the configured reranker cannot be used at all."""


def normalize_model_name(name: str | None) -> str:
    key = (name or DEFAULT_MODEL).strip()
    return _MODEL_ALIASES.get(key.lower(), key)


def _sigmoid(value: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-value))
    except OverflowError:  # pragma: no cover - extreme logits
        return 0.0 if value < 0 else 1.0


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Guarantee [0, 1]: sigmoid only when the values are raw logits."""
    values = [float(s) for s in scores]
    if not values:
        return []
    if all(0.0 <= v <= 1.0 for v in values):
        return [round(v, 6) for v in values]
    return [round(_sigmoid(v), 6) for v in values]


def build_passage(title: str, path: str, excerpt: str) -> str:
    """``f"{title} | {url_path} | {excerpt}"`` as specified."""
    parts = [(title or "").strip(), (path or "").strip(), (excerpt or "").strip()]
    return " | ".join(p for p in parts if p)


def _terms(text: str) -> list[str]:
    """Latin words plus CJK unigrams and bigrams.

    Chinese, Japanese and Korean have no spaces, so bag-of-words tokenisation has
    to fall back on n-grams. Bigrams carry most of the signal ("取消" = cancel);
    unigrams keep short queries and inflections from missing entirely.
    """
    lowered = (text or "").lower()
    words = re.findall(r"[a-z0-9][a-z0-9'+#.-]*", lowered)
    terms = [w for w in words if len(w) > 1 and w not in _STOPWORDS]
    for run in _CJK_RUN.findall(lowered):
        terms.extend(run)
        if len(run) > 1:
            terms.extend(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def cjk_ratio(text: str) -> float:
    """Share of visible characters that belong to a CJK script."""
    letters = [ch for ch in (text or "") if not ch.isspace()]
    if not letters:
        return 0.0
    hits = sum(len(run) for run in _CJK_RUN.findall("".join(letters)))
    return round(hits / len(letters), 4)


class LexicalScorer:
    """Deterministic BM25-flavoured scorer used when ONNX is unavailable."""

    name = "lexical-fallback"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        query_terms = sorted(set(_terms(query)))
        if not query_terms or not texts:
            return [0.0 for _ in texts]

        doc_terms = [set(_terms(t)) for t in texts]
        total = len(texts)
        idf = {}
        for term in query_terms:
            df = sum(1 for terms in doc_terms if term in terms)
            idf[term] = math.log((total + 1) / (df + 1)) + 1.0

        denom = sum(idf[t] for t in query_terms) or 1.0
        scores: list[float] = []
        for terms in doc_terms:
            counts = Counter(terms)
            matched = sum(idf[t] for t in query_terms if counts.get(t))
            scores.append(round(matched / denom, 6))
        return scores


def _rerank_request(query: str, passages: list[dict]):
    from flashrank import RerankRequest

    return RerankRequest(query=query, passages=passages)


class Reranker:
    """Lazily-loaded cross-encoder. ``warm()`` pays the model-load cost once."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = 512,
        cache_dir: Path | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = normalize_model_name(model_name)
        self.max_length = max_length
        self._cache_dir = Path(cache_dir) if cache_dir else model_cache_dir()
        self._allow_fallback = allow_fallback
        self._ranker = None
        self._state = "cold"
        self._lock = threading.Lock()
        self._fallback = LexicalScorer()

    @property
    def backend(self) -> str:
        if self._state == "ready":
            return f"flashrank:{self.model_name}"
        if self._state == "fallback":
            return "lexical-fallback"
        return "unloaded"

    @property
    def is_ready(self) -> bool:
        return self._state != "cold"

    def warm(self) -> str:
        with self._lock:
            self._load()
            if self._state == "ready" and self._ranker is not None:
                # First inference pays tokenizer/ONNX thread-pool setup; do it now
                # so the first real query does not.
                try:
                    self._ranker.rerank(
                        _rerank_request("warmup", [{"id": 0, "text": "warmup passage"}])
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("reranker warmup failed: %s", exc)
        return self.backend

    def _load(self) -> None:
        if self._state != "cold":
            return
        try:
            from flashrank import Ranker

            self._ranker = Ranker(
                model_name=self.model_name,
                cache_dir=str(self._cache_dir),
                max_length=self.max_length,
                log_level="WARNING",
            )
            if self._repair_tokenizer():
                # The bundled tokenizer was unusable; reload it now that the file
                # on disk matches the model's vocabulary.
                self._ranker = Ranker(
                    model_name=self.model_name,
                    cache_dir=str(self._cache_dir),
                    max_length=self.max_length,
                    log_level="WARNING",
                )
            self._state = "ready"
            logger.info("reranker ready (%s)", self.model_name)
        except Exception as exc:  # model download / onnx runtime problems
            self._ranker = None
            if not self._allow_fallback:
                raise RerankError(f"Could not load {self.model_name}: {exc}") from exc
            self._state = "fallback"
            logger.warning("reranker unavailable (%s); falling back to lexical scoring", exc)

    def _repair_tokenizer(self) -> bool:
        """Rebuild ``tokenizer.json`` when it disagrees with ``config.json``.

        flashrank's ``ms-marco-MultiBERT-L-12`` zip pairs a 105,879-token mBERT
        model with the 30,522-token *English* tokenizer, so every CJK character
        is fed to the model as ``[UNK]``. The archive does ship the correct
        ``vocab.txt``; rebuilding the fast tokenizer from it is enough to make
        the multilingual checkpoint behave.
        """
        model_dir = self._cache_dir / self.model_name
        tokenizer_json = model_dir / "tokenizer.json"
        vocab_file = model_dir / "vocab.txt"
        config_file = model_dir / "config.json"
        if not (tokenizer_json.is_file() and vocab_file.is_file() and config_file.is_file()):
            return False
        try:
            declared = int(json.loads(config_file.read_text(encoding="utf-8"))["vocab_size"])
            actual = self._ranker.tokenizer.get_vocab_size() if self._ranker else 0
        except Exception:
            return False
        if not declared or actual == declared:
            return False

        logger.warning(
            "tokenizer/model vocabulary mismatch for %s (%d vs %d); rebuilding tokenizer from vocab.txt",
            self.model_name,
            actual,
            declared,
        )
        try:
            from tokenizers import BertWordPieceTokenizer

            backup = tokenizer_json.with_suffix(".json.orig")
            if not backup.exists():
                shutil.copy(tokenizer_json, backup)
            rebuilt = BertWordPieceTokenizer(
                vocab=str(vocab_file),
                unk_token="[UNK]",
                sep_token="[SEP]",
                cls_token="[CLS]",
                pad_token="[PAD]",
                clean_text=True,
                handle_chinese_chars=True,
                lowercase=True,
            )
            if rebuilt.get_vocab_size() != declared:
                logger.warning(
                    "vocab.txt has %d entries, config wants %d; leaving tokenizer untouched",
                    rebuilt.get_vocab_size(),
                    declared,
                )
                return False
            rebuilt.save(str(tokenizer_json))
            return True
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("could not rebuild tokenizer for %s: %s", self.model_name, exc)
            return False


    def score(self, query: str, candidates: Sequence) -> list[float]:
        """Score candidates in order; ``candidates`` need ``title``/``path``/``excerpt``."""
        if not candidates:
            return []
        texts = [
            build_passage(
                getattr(c, "title", ""),
                getattr(c, "path", ""),
                getattr(c, "excerpt", ""),
            )
            for c in candidates
        ]
        return self.score_texts(query, texts)

    def score_texts(self, query: str, texts: Sequence[str]) -> list[float]:
        self._load()
        if self._state == "ready" and self._ranker is not None:
            try:
                passages = [{"id": i, "text": t} for i, t in enumerate(texts)]
                ranked = self._ranker.rerank(_rerank_request(query, passages))
                by_id = {int(item["id"]): float(item["score"]) for item in ranked}
                ordered = [by_id.get(i, 0.0) for i in range(len(texts))]
                return normalize_scores(ordered)
            except Exception as exc:
                logger.warning("rerank failed (%s); using lexical fallback", exc)
                with self._lock:
                    self._state = "fallback"
                    self._ranker = None
        return normalize_scores(self._fallback.score(query, texts))
