import pytest

from psearch.rerank import (
    DEFAULT_MODEL,
    LexicalScorer,
    Reranker,
    build_passage,
    cjk_ratio,
    normalize_model_name,
    normalize_scores,
)
from psearch.retrieval import Candidate


def _cand(url: str, title: str, excerpt: str) -> Candidate:
    host = url.split("//")[1].split("/")[0]
    return Candidate(url=url, title=title, excerpt=excerpt, domain=host, rank=1)


def test_build_passage_matches_spec():
    assert build_passage("Title", "/path", "Excerpt") == "Title | /path | Excerpt"
    assert build_passage("Title", "", "Excerpt") == "Title | Excerpt"
    assert build_passage("", "/p", "") == "/p"


def test_candidate_passage_uses_title_path_excerpt():
    candidate = Candidate(
        url="https://a.com/docs/start",
        title="Start",
        excerpt="how to begin",
        domain="a.com",
        rank=1,
    )
    assert candidate.passage == "Start | /docs/start | how to begin"


def test_normalize_scores_passes_through_probabilities():
    assert normalize_scores([0.2, 0.8, 1.0]) == [0.2, 0.8, 1.0]


def test_normalize_scores_applies_sigmoid_to_logits():
    result = normalize_scores([-2.0, 0.0, 2.0])
    assert result[0] == pytest.approx(0.119203, abs=1e-6)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(0.880797, abs=1e-6)
    assert all(0.0 <= s <= 1.0 for s in result)


def test_normalize_scores_empty():
    assert normalize_scores([]) == []


def test_model_alias_maps_missing_checkpoint():
    assert normalize_model_name("ms-marco-MiniLM-L6-v2") == "ms-marco-MiniLM-L-12-v2"
    assert normalize_model_name(None) == DEFAULT_MODEL
    assert normalize_model_name("multibert") == DEFAULT_MODEL
    assert normalize_model_name("ms-marco-TinyBERT-L-2-v2") == "ms-marco-TinyBERT-L-2-v2"


def test_default_model_is_multilingual():
    """CJK queries need a vocabulary that covers them; the English MiniLM does not."""
    assert DEFAULT_MODEL == "ms-marco-MultiBERT-L-12"


def test_cjk_ratio_separates_scripts():
    assert cjk_ratio("异步任务如何取消") == pytest.approx(1.0)
    assert cjk_ratio("привет") == 0.0
    assert cjk_ratio("Rust 异步") == pytest.approx(2 / 6, abs=0.01)
    assert cjk_ratio("") == 0.0


def test_lexical_scorer_handles_chinese():
    """A `[a-z0-9]` tokenizer used to score every CJK candidate 0.0."""
    scorer = LexicalScorer()
    scores = scorer.score(
        "取消异步任务",
        [
            "异步编程：如何取消一个正在运行的任务",
            "红烧肉的家常做法",
            "摄影构图入门",
        ],
    )
    assert scores[0] > scores[1]
    assert scores[0] > 0.0
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_lexical_scorer_handles_korean_and_japanese():
    scorer = LexicalScorer()
    ko = scorer.score("비동기 작업 취소", ["비동기 작업을 취소하는 방법", "고양이 사진"])
    ja = scorer.score("非同期タスクのキャンセル", ["非同期タスクをキャンセルする方法", "猫の写真"])
    assert ko[0] > ko[1] > -1e-9
    assert ja[0] > ja[1] > -1e-9


def test_lexical_scorer_prefers_matching_document():
    scorer = LexicalScorer()
    scores = scorer.score(
        "rust async await",
        [
            "Async Rust: await and the future trait",
            "A page about cats and dogs",
        ],
    )
    assert scores[0] > scores[1]
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_lexical_scorer_is_deterministic_and_handles_empty_query():
    scorer = LexicalScorer()
    texts = ["alpha beta", "beta gamma"]
    assert scorer.score("beta", texts) == scorer.score("beta", texts)
    assert scorer.score("", texts) == [0.0, 0.0]


def test_reranker_falls_back_when_flashrank_unavailable(monkeypatch, tmp_path):
    def boom(**kwargs):
        raise RuntimeError("no onnx model here")

    monkeypatch.setattr("flashrank.Ranker", boom)

    reranker = Reranker("ms-marco-MiniLM-L-12-v2", cache_dir=tmp_path, allow_fallback=True)
    candidates = [
        _cand("https://a.com/1", "Async rust", "await futures"),
        _cand("https://b.com/2", "Cat pictures", "meow"),
    ]
    scores = reranker.score("async rust", candidates)

    assert reranker.backend == "lexical-fallback"
    assert len(scores) == 2
    assert scores[0] > scores[1]
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_reranker_can_refuse_fallback(monkeypatch, tmp_path):
    def boom(**kwargs):
        raise RuntimeError("no onnx model here")

    monkeypatch.setattr("flashrank.Ranker", boom)
    reranker = Reranker("whatever", cache_dir=tmp_path, allow_fallback=False)
    with pytest.raises(Exception):
        reranker.warm()


def test_reranker_empty_input(tmp_path):
    reranker = Reranker(cache_dir=tmp_path)
    assert reranker.score("q", []) == []


def _fake_model_dir(tmp_path, declared: int):
    model_dir = tmp_path / "fake-multilingual"
    model_dir.mkdir()
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + [f"tok{i}" for i in range(declared - 4)]
    (model_dir / "vocab.txt").write_text("\n".join(tokens), encoding="utf-8")
    (model_dir / "config.json").write_text(f'{{"vocab_size": {declared}}}', encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return model_dir


class _StubTokenizer:
    def __init__(self, size):
        self._size = size

    def get_vocab_size(self):
        return self._size


class _StubRanker:
    def __init__(self, size):
        self.tokenizer = _StubTokenizer(size)


def test_repair_tokenizer_rebuilds_from_vocab_txt(tmp_path):
    """flashrank's mBERT zip ships a 30k English tokenizer against a 105k model."""
    from tokenizers import Tokenizer

    model_dir = _fake_model_dir(tmp_path, declared=40)
    reranker = Reranker("fake-multilingual", cache_dir=tmp_path)
    reranker._ranker = _StubRanker(30_522)  # the wrong, English-sized tokenizer

    assert reranker._repair_tokenizer() is True
    rebuilt = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    assert rebuilt.get_vocab_size() == 40
    assert (model_dir / "tokenizer.json.orig").exists()


def test_repair_tokenizer_is_a_noop_when_vocab_matches(tmp_path):
    model_dir = _fake_model_dir(tmp_path, declared=40)
    before = (model_dir / "tokenizer.json").read_text(encoding="utf-8")
    reranker = Reranker("fake-multilingual", cache_dir=tmp_path)
    reranker._ranker = _StubRanker(40)

    assert reranker._repair_tokenizer() is False
    assert (model_dir / "tokenizer.json").read_text(encoding="utf-8") == before

