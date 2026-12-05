# Lost in the Middle: reranker test, 2026-12-04

## Question

Does ranking the documents by relevance before the model
reads them fix the middle?

The cross-run analysis found the middle failure is selection:
28 of 30 middle misses were answers taken from the wrong
document, none were hallucinations. If the failure is picking,
a ranker should help. This run tests that directly.

## Method

Everything is held at the run 2 baseline except the document
order: same 20-document pools (gold plus the first 19
distractors), same direct prompt, same model (Qwen2.5-0.5B-Instruct,
greedy), same scorer. The only change is that the 20 documents
are sorted by BM25 rank, best first, instead of sitting with
gold at a fixed start, middle, or end position.

Ranker: Okapi BM25, implemented from scratch in `rerank.py`.
No new dependencies, no model downloads. Lowercase word tokens,
k1 = 1.5, b = 0.75, standard IDF. The query is the question,
the corpus is that question's own 20 documents. Ties are broken
by pool index, so the ranking is deterministic.

Two parts: (a) ranker-only, gold-doc rank per question,
recall@1/@3/@5 and MRR, no model; (b) ranker plus reader,
the BM25-ranked order fed to the model, 12 generations.

Run: `.venv/bin/python rerank.py`
Results: `runs/results-20docs-rerank.jsonl`
Runtime: about 3.5 minutes for the full run.

## Results: the ranker

Gold-doc rank per question:

| question | gold rank |
|----------|-----------|
| q01 | 1 |
| q02 | 1 |
| q03 | 2 |
| q04 | 1 |
| q05 | 1 |
| q06 | 1 |
| q07 | 1 |
| q08 | 1 |
| q09 | 1 |
| q10 | 1 |
| q11 | 2 |
| q12 | 2 |

Median gold rank 1. Recall@1 0.750 (9/12), recall@3 1.000
(12/12), recall@5 1.000 (12/12), MRR 0.875.

The three rank 2 cases are near-ties, all decided by exact
word matching quirks, and all within 0.34 BM25 points of gold:

- q03: the Jorvik coral doc outscored gold by 0.33 because it
  contains the word "what" ("take only what the reef can
  spare"). "What" appears in one document, so BM25 treats a
  question word as a rare content word. Gold also never matches
  the query word "export": gold says "is known for", the docs
  say "exports".
- q11: the Casterly bridge doc outscored gold by 0.01 because
  it contains "cross" ("as they cross") while gold says
  "crossed". The query token is "cross". A stem mismatch.
- q12: the wren doc outscored gold by 0.08 because it contains
  "bird" ("the loudest of any bird its size"), a generic word
  that happens to appear in only one document in this pool.

BM25 here has no stemming, no stopword list, no synonyms.
All three failures are lexical accidents, not a failure to
understand the question.

## Results: the reader

Reader accuracy on the BM25-ranked order: 12/12.

| gold's reranked position | accuracy |
|--------------------------|----------|
| ranked 1st (9 questions) | 9/9 |
| ranked 2nd (3 questions) | 3/3 |

Baseline for comparison: run 2, same 20 documents in the
original order, middle position was 6/12. Reranking recovers
the run 2 start-position accuracy of 12/12.

The six documents that supplied the run 2 middle-miss answers
were pushed down by the ranker: plasma cells 19th, bright
yellow 11th, migraines 2nd, bassoon 18th, Dunmore 17th,
1879 15th. Five of the six landed in the bottom half.

The exception is q07. The Kellin migraines doc ranked 2nd,
directly behind gold, and the model still answered
"Sleeplessness". When gold sits first, the reader can beat a
strong distractor sitting second.

## What this means

Be plain about what the 12/12 is. Reranking moves gold to
the top, so the "middle" no longer exists in this run. The
reader accuracy is mostly testing the ranker, not the reader.
12/12 here is the same number as the start position in run 2,
which is exactly what you expect if position was the whole
problem. It removes the position penalty; it does not beat
the start position.

The real finding is the ranker's. BM25, a keyword ranker with
no tuning, no embeddings, and no model, puts gold in the top 3
every time on this data. The selection failure the cross-run
analysis found is fixable by ranking, at least when the
question shares words with the gold document.

Caveats:

- This corpus is kind to BM25. Every question names the key
  entity (Zorbian, Kessra, Voss bridge, Merrin) and that name
  appears in the gold doc. A question that paraphrases instead
  of naming would break exact matching. The three rank 2 cases
  already show the cracks: no stemming, no stopwords, no
  synonyms.
- 12 questions, one model, one run. The 12/12 is a small-n
  result.

## Next experiment

Two directions, both one variable at a time:

1. Make the ranker's job harder. Paraphrase the questions so
   they share fewer words with the gold doc, or add distractors
   that share the key entity name. The Halvor 1879 doc already
   does this for q11 and ranked 15th, which is encouraging,
   but the test needs more of them.
2. Truncation. Feed the model only the top 5 BM25 documents
   instead of all 20, and see if accuracy holds. That tests
   whether ranking can shrink the context, not just reorder it.
