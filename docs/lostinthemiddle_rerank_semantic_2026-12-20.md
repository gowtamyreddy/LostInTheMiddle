# Lost in the Middle: semantic ranker test, 2026-12-20

## Question

The entity-sharing distractor test broke BM25: on the
23-document pools, gold recall@1 fell to 2/12, recall@3 to
8/12, MRR to 0.415, and reader accuracy at top 3 fell to
7/12. The finale named the unsolved part: keeping gold
alive among near-duplicates that disagree. This run asks
whether a small embedding ranker does better than keyword
matching on the same pools. A semantic ranker could in
principle weigh which document actually answers the
attribute asked, instead of counting shared words. Or it
could rank near-duplicates together, because documents
about the same entity with different values are
semantically very close. Both outcomes are findings.

## Method

One variable changed: the ranker. Same 12 questions, same
23-document pools (20 original docs plus 3 entity-sharing
distractors per question from
`data/entity_distractors.jsonl`, validated with the same
checks as `entity_rerank.py`), same reader
(Qwen2.5-0.5B-Instruct, greedy), same direct prompt, same
scorer. BM25 is replaced by embedding cosine similarity
between the question and each document, using
all-MiniLM-L6-v2 via sentence-transformers (installed into
the project `.venv`; the model was already in the local
HF cache). Ties break by pool index, same as BM25, which
favors gold and the originals over the appended entity
docs. `semantic_rerank.py` reuses the data loading and
validation from `entity_rerank.py`; neither data file was
modified.

Measurements: ranker-only gold ranks and recall/MRR side
by side with BM25 on the identical pools, then the reader
at top 3, 12 generations, direct prompt.

Run: `.venv/bin/python semantic_rerank.py`
Results: `runs/results-23docs-semantic-top3.jsonl`
(12 generations.)

## Ranker results

Semantic ranking is slightly better than BM25, and nowhere
near fixed. Gold still ranks 1st in only 2/12. Recall@3
improves by one question, 8/12 to 9/12, and recall@5
reaches 12/12, so gold is always near the top. It is just
rarely at the top, because the entity-sharing distractors
embed almost as close to the question as gold does.
Entity docs took 25 of the 36 top-3 slots, more than
BM25's 22.

| metric | BM25, 23 docs | semantic, 23 docs |
| --- | --- | --- |
| recall@1 | 0.167 (2/12) | 0.167 (2/12) |
| recall@3 | 0.667 (8/12) | 0.750 (9/12) |
| recall@5 | 0.917 (11/12) | 1.000 (12/12) |
| MRR | 0.415 | 0.493 |

| question | gold rank, BM25 | gold rank, semantic | top 3 fed to reader |
| --- | --- | --- | --- |
| q01 Zorbian fleet fuel | 3 | 1 | gold, entity, entity |
| q02 river through Talmer | 3 | 3 | entity, entity, gold |
| q03 Kessra main export | 5 | 4 | entity, entity, entity |
| q04 Meridian Watch founder | 3 | 1 | gold, entity, entity |
| q05 Windrider sails | 3 | 4 | original, entity, original |
| q06 highest in Karth range | 3 | 2 | entity, gold, entity |
| q07 Corvax treats | 1 | 2 | entity, gold, entity |
| q08 Arlen Voss instrument | 2 | 2 | entity, gold, entity |
| q09 Drelmar capital | 4 | 4 | entity, entity, entity |
| q10 harbor guardian statue | 1 | 2 | entity, gold, entity |
| q11 first train over Voss bridge | 6 | 2 | entity, gold, entity |
| q12 Merrin symbol | 5 | 3 | entity, entity, gold |

The moves cancel out. Semantic ranking rescued q11 (gold
6th to 2nd) and q12 (5th to 3rd) into the top 3, and
pushed q05 out of it (3rd to 4th), where two original
distractors about other yachts' sails embedded closer to
the question than gold did. The cosine gaps are small:
where an entity doc outranked gold, it typically did so
by a few hundredths (q11: 0.816 against gold's 0.807;
q06: 0.787 against 0.776). Near-duplicates that disagree
about the answer are, to an embedding, near-identical
documents. Similarity to the question cannot tell which
value is the true one, because the question does not
contain the value.

## Reader results at top 3

Reader accuracy: 7/12, exactly the same as BM25. The
composition changed: semantic ranking gained q11, which
BM25 had lost, and lost q05, which BM25 had kept.

Gold inside the top 3: 7/9 correct. Gold absent: 0/3,
same as every earlier run. No refusals.

| question | gold rank | model reply | source of wrong answer |
| --- | --- | --- | --- |
| q03 Kessra main export | 4, absent | Kessra family harvests kelp from shallow reefs and dry it on racks above the southern beaches. | entity distractor, ranked 1st, copied near-verbatim |
| q05 Windrider sails | 4, absent | saffron yellow | entity distractor, ranked 2nd |
| q08 Arlen Voss instrument | 2, in context | violin | invented: not in any document fed |
| q09 Drelmar capital | 4, absent | Valmere | entity distractor, ranked 3rd |
| q12 Merrin symbol | 3, in context | The black oystercatcher is the symbol of the island of Merrin. | entity distractor, ranked 1st, ahead of gold |

Two failures had gold in context. q12 is the clean
selection failure: semantic ranking did its job and put
gold back in the top 3, ranked 3rd behind two wrong-value
entity docs, and the reader still answered from the
document ranked 1st. q08 is stranger. Fed clarinet
(ranked 1st), gold cello (2nd), and viola (3rd), the
reader answered violin, a word that appears in none of
the three documents fed. (It exists in the wider pool, in
an original distractor about a different composer that
was not fed.) Under direct contradiction among three
instruments, the reader produced a fourth. That is the
second invented answer in the series, after fish in the
top-1 run, and the first with gold in context.

The other three failures had no correct document to pick
and answered from entity distractors, in the same
confident form as the correct answers.

## Honest reading

Swapping keyword matching for embedding similarity bought
one question of recall@3 and no reader accuracy at all:
7/12 either way. That is the finding, not a failed test.
Both rankers measure relevance to the question, and a
wrong-value near-duplicate is exactly as relevant as gold.
Relevance ranking, keyword or semantic, cannot resolve
which of several disagreeing documents about the same
entity is right. That needs a different signal:
provenance, recency, agreement across sources, or
verification of the answer outside the prompt, which is
where the finale left it.

Caveats: 12 questions is small-n, and a one-question
recall difference is well inside noise. One embedding
model, a small one (all-MiniLM-L6-v2), pretrained on real
text while the corpus entities are invented, so it gets
no help from knowing the entities. A larger or
domain-tuned embedder, or a cross-encoder reranker that
reads question and document together, might separate the
near-duplicates better; this test does not measure that.
The distractors were written to compete, so this is a
stress test, not a natural corpus. One reader, one
prompt, greedy decoding.

## What this means

The finale's through-line survives its first follow-up.
The model rarely invents, it selects, and every layer
only helps while the right document survives to the
context. Semantic ranking keeps gold slightly closer to
the context than BM25 does (recall@5 12/12), but at top 3
it spends the same recall on the same near-duplicates,
and the reader fills the gap the same way. If there is a
next test in this line, it is not a better relevance
ranker. It is a verification step: something that checks
the selected answer against the documents, or flags that
the top documents disagree, before the answer ships.
