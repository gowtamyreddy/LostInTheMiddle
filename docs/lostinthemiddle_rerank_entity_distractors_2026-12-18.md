# Lost in the Middle: entity-sharing distractor test, 2026-12-18

## Question

Every rerank and truncation result in this series rests on
one assumption: the question names the key entity, and the
distractors are about different entities, so keyword
matching finds gold. BM25 put gold 1st in 9/12 and 2nd in
the other 3, and the reader scored 12/12 at full 20,
top 5, and top 3.

This run breaks the assumption. Three new distractors per
question share the key entity name with the question and
gold doc, but two of the three state a wrong value for the
asked attribute and the third discusses the entity without
giving the answer. For example, q01 gains two more
documents about the Zorbian fleet, one saying it runs on
liquid methane and one saying compressed argon. The ranker
now has to tell gold apart from near-duplicates. That is
the realistic RAG failure mode: the corpus contains
several documents about the same thing, and they disagree.

## Method

Everything else is held at the rerank and top-3 runs: same
12 questions, same gold docs, same original 20-document
pools, same BM25 ranker (Okapi, from scratch, k1 1.5,
b 0.75), same model (Qwen2.5-0.5B-Instruct, greedy), same
direct prompt, same scorer. The only change is the 3 new
entity-sharing distractors added to each pool, 20 documents
growing to 23. `data/golden.jsonl` is untouched, so earlier
runs stay reproducible. The new docs live in
`data/entity_distractors.jsonl`, and `entity_rerank.py`
loads them, validates them, ranks, and runs the reader at
top 3, the smallest context that kept 12/12 before.

Validation, same bar as the original corpus, checked in
code before anything ran: all 36 new docs are 38-42 words
(bar: 30-70), the largest length ratio against its gold doc
is 1.34 (bar: under 2), every doc mentions the key entity,
no doc contains the gold answer verbatim, and every
question has exactly 2 wrong-value docs and 1 no-answer
doc. Any failure aborts the run. None failed.

One conservative choice: the new docs are appended to the
pool, and BM25 ties break by pool index, which favors gold
and the originals over the new docs. If anything, this
understates the effect.

Run: `.venv/bin/python entity_rerank.py`
Results: `runs/results-23docs-rerank-entity-top3.jsonl`
(12 generations.)

## Ranker results

Gold rank collapsed. Before, gold ranked 1st in 9/12 and
2nd in 3. After adding 3 entity-sharing distractors per
question, gold ranks 1st in only 2/12, and falls outside
the top 3 for 4 questions.

| metric | original 20 docs | with entity distractors, 23 docs |
| --- | --- | --- |
| recall@1 | 0.750 (9/12) | 0.167 (2/12) |
| recall@3 | 1.000 (12/12) | 0.667 (8/12) |
| recall@5 | 1.000 (12/12) | 0.917 (11/12) |
| MRR | 0.875 | 0.415 |

| question | gold rank before | gold rank after | top 3 fed to reader |
| --- | --- | --- | --- |
| q01 Zorbian fleet fuel | 1 | 3 | entity, entity, gold |
| q02 river through Talmer | 1 | 3 | entity, entity, gold |
| q03 Kessra main export | 2 | 5 | entity, entity, original |
| q04 Meridian Watch founder | 1 | 3 | entity, entity, gold |
| q05 Windrider sails | 1 | 3 | entity, original, gold |
| q06 highest in Karth range | 1 | 3 | entity, entity, gold |
| q07 Corvax treats | 1 | 1 | gold, entity, entity |
| q08 Arlen Voss instrument | 1 | 2 | entity, gold, original |
| q09 Drelmar capital | 1 | 4 | entity, entity, entity |
| q10 harbor guardian statue | 1 | 1 | gold, entity, entity |
| q11 first train over Voss bridge | 2 | 6 | original, original, entity |
| q12 Merrin symbol | 2 | 5 | entity, original, entity |

Entity-sharing distractors took 22 of the 36 top-3 slots.
For q09 all three slots went to entity docs and gold
ranked 4th, one place outside the context.

## Reader results at top 3

Reader accuracy: 7/12, down from 12/12 at top 3 without
the entity distractors.

The split is the story. Gold inside the top 3: 7/8
correct. Gold pushed out of the top 3: 0/4. The reader
mostly held up when gold was in context, even ranked 3rd
behind two wrong-value entity docs (q01, q02, q04, q06 all
answered correctly from that position). The damage was
done before the reader saw anything: truncation to top 3
now spends recall the ranker no longer has.

All 5 failures came from entity-sharing distractors. None
came from an original distractor, and none was invented.

| question | gold rank | model reply | source of wrong answer |
| --- | --- | --- | --- |
| q03 Kessra main export | 5, absent | Kessra exports dried kelp. | entity distractor, ranked 1st |
| q08 Arlen Voss instrument | 2, in context | The instrument that composer Arlen Voss played is the clarinet. | entity distractor, ranked 1st, ahead of gold |
| q09 Drelmar capital | 4, absent | Ostrel | entity distractor, ranked 3rd |
| q11 first train over Voss bridge | 6, absent | 1904 | entity distractor, ranked 3rd |
| q12 Merrin symbol | 5, absent | The black oystercatcher is the symbol of the island of Merrin. | entity distractor, ranked 1st |

q08 is the one failure where gold was in context. The
clarinet distractor ranked 1st and gold 2nd, and the
reader picked the first document's answer over the second.
That is a selection failure under direct contradiction,
not a ranking failure. The other four failures had no
correct document to pick: gold never reached the context,
and the reader answered from the wrong-value entity doc,
in the same confident form as the correct answers. No
refusals, consistent with the top-1 runs.

## Honest reading

BM25 is keyword matching, and entity-sharing distractors
are exactly what it cannot disambiguate: a wrong-value doc
about the Zorbian fleet matches the query words as well as
gold does, sometimes better. A semantic ranker might do
better, because it could weigh which document actually
answers the attribute asked. This test does not measure
that. It measures the keyword assumption the truncation
results rested on, and that assumption breaks: recall@3
fell from 12/12 to 8/12, and reader accuracy at top 3 fell
from 12/12 to 7/12.

So the earlier finding needs its condition stated. Top-3
truncation cost nothing while the corpus had one document
per entity. With near-duplicates that disagree, the same
truncation throws gold away for a third of the questions,
and the reader fills the gap with confident wrong answers
from the near-duplicates. The failure is still selection,
not hallucination: 5 of 5 wrong answers came from a
document in context, extending the cross-run finding to a
harder corpus.

Caveats: 12 questions is small-n. The new distractors were
written to compete, sharing the entity and the attribute
words, so this is a stress test, not a sample of a natural
corpus. One reader, one prompt, greedy decoding. The
tie-break favors gold, so the ranker numbers are, if
anything, generous.

## What this means for the finale

The series arc now has its honest ending. Ranking fixed
the middle, truncation to top 3 cost nothing, top 1 found
the floor, the abstention prompt bought a partial refusal,
and this test shows the whole stack resting on a corpus
assumption that real collections break. The finale can
state the through-line plainly: the model rarely invents,
it selects, and every layer that helps (ranking,
truncation, prompting) only helps while the right document
survives to the context. Keeping the right document alive
among near-duplicates is the unsolved part, and it is a
retrieval and verification problem, not a reading problem.
