# Multilingual reranking

The reranker is the only language-sensitive stage in the pipeline, and it is the
reason Chinese, Japanese and Korean queries used to rank almost randomly.

## What went wrong

An English checkpoint (`ms-marco-MiniLM-L-12-v2`) carries a 30,522-token *English*
vocabulary. Feed it Chinese and most characters become `[UNK]`; Korean syllables
are shredded into hangul jamo (`러` → `ᄅ ##ᅥ`); every candidate lands around 0.99.

Scores stay flat, so the final order is decided by the visit prior instead of
relevance — the results look like your bookmarks, not like search results.

Measured on three candidates (relevant / unrelated / unrelated), before → after:

| Query | Old spread | New spread |
| --- | --- | --- |
| English | 0.983 | 0.991 |
| Chinese | **0.003** | 0.999 |
| Japanese | 0.999 (wrong order) | 0.999 |
| Korean | **0.011** (wrong order) | 0.016 (right order) |

## What changed

**The default model is now `ms-marco-MultiBERT-L-12`**: mMARCO-trained, 105,879
tokens covering Latin, CJK, Cyrillic and Arabic. It costs ~0.6 s per query for
Latin text and ~1.2 s for CJK at `max_length: 192` — roughly 2.4× the old English
model, which is why `ms-marco-MiniLM-L-12-v2` is still selectable.

**The lexical fallback was blind to CJK.** Its tokeniser was
`re.findall(r"[a-z0-9]+")`, which returns nothing for Chinese, so every candidate
scored 0.0 whenever the ONNX model was unavailable. It now emits CJK unigrams
*and* bigrams: `取消` carries the meaning, unigrams catch short queries.

**flashrank's multilingual bundle is broken.** Its
`ms-marco-MultiBERT-L-12.zip` pairs a 105,879-token model with the 30,522-token
*English* tokeniser, so renaming the model changes nothing. `psearch` compares
`tokenizer.json` against `config.json`'s `vocab_size`, and on a mismatch rebuilds
`tokenizer.json` from the `vocab.txt` shipped in the archive, keeping the original
as `tokenizer.json.orig`.

## Korean

Korean is the weakest of the four. mBERT's vocabulary decomposes hangul into jamo,
so absolute scores are low (0.02 vs 0.99) even though the ordering is correct.

If Korean matters more than latency, the next step is an XLM-R based reranker
(`bge-reranker-v2-m3`). It is not in flashrank's zoo and needs a custom ONNX
loader.

## Detecting a regression

Queries whose rerank scores are nearly uniform (spread < 0.02) surface a warning
instead of silently degrading — that spread is the signature of a vocabulary or
script mismatch. If it appears, check that `rerank.model` is the multilingual
default and that the tokeniser repair actually ran.
