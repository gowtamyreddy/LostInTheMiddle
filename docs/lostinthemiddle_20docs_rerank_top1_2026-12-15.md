# Lost in the Middle: top-1 truncation test, 2026-12-15

## Question

Top-5 and top-3 truncation both kept reader accuracy at
12/12. This run finds the floor: feed the model only the
single top-ranked document. Gold ranked 1st in 9/12 and
2nd in the other 3 (q03, q11, q12), so for 9 questions
the answer is in context and for 3 it is not in the
context at all; the model gets only a distractor. The
interesting measurement is what the model does when the
evidence is missing: answer from the distractor, refuse,
or say it does not know.

## Method

Everything is held at the Dec 4 rerank run except context
size: same 20-document pools (gold plus the first 19
distractors), same BM25 ranking from scratch, same direct
prompt, same model (Qwen2.5-0.5B-Instruct, greedy), same
scorer. The only change is that the model is fed the top 1
BM25-ranked document per question instead of all 20, the
top 5 of Dec 10, or the top 3 of Dec 13.

Run: `.venv/bin/python rerank.py --top-k 1 --out runs/results-20docs-rerank-top1.jsonl`
Results: `runs/results-20docs-rerank-top1.jsonl`
(12 generations, about 56 seconds total.)

The ranking is computed over all 20 documents either way;
only the context the model sees changes. No code change
was needed: the `--top-k` flag from the top-5 run already
does this, and default behavior (all 20 docs) is unchanged.
The explicit `--out` keeps earlier results files intact.

## Results

Reader accuracy: 9/12. Split by whether gold was in the
context the model saw:

- Gold in context (ranked 1st): 9/9 correct.
- Gold absent (ranked 2nd, cut by truncation): 0/3 correct.

Ranker numbers are identical to the earlier rerank runs,
as they should be, since the ranking itself did not
change: gold ranked 1st in 9/12, 2nd in the other 3,
recall@1 0.750, recall@3 1.000, recall@5 1.000, MRR 0.875.
One document was fed per question, verified in the
results file.

| question | gold rank | model answer | correct |
| --- | --- | --- | --- |
| q01 Zorbian fleet fuel | 1 | Crystallized helium | yes |
| q02 river through Talmer | 1 | The Voss River flows through the city of Talmer. | yes |
| q03 Kessra main export | 2 | The main export of the island of Kessra is fish. | no |
| q04 Meridian Watch founder | 1 | Elena Voss | yes |
| q05 Windrider sails | 1 | The crimson sails of the racing yacht Windrider are the boat's trademark. | yes |
| q06 highest in Karth range | 1 | Mount Soren | yes |
| q07 Corvax treats | 1 | Sleeplessness | yes |
| q08 Arlen Voss instrument | 1 | cello | yes |
| q09 Drelmar capital | 1 | Karn | yes |
| q10 harbor guardian statue | 1 | bronze | yes |
| q11 first train over Voss bridge | 2 | 1930 | no |
| q12 Merrin symbol | 2 | The wren is the symbol of the island of Merrin. | no |

### The three gold-absent questions

None of the three refused, and none said the document
does not contain the answer. All three replied in the
same confident form as the nine correct answers.

q11, first train over the Voss bridge (gold: 1876). The
one document fed said the first train crossed the
Casterly bridge in 1930. The model replied "1930": the
distractor's year, applied to the question's bridge.

q12, symbol of Merrin (gold: the white tern). The one
document fed said the wren is the symbol of the island
of Jorvik. The model replied "The wren is the symbol of
the island of Merrin." The distractor's bird, grafted
onto the question's island.

q03, main export of Kessra (gold: blue glass). The one
document fed said the island of Jorvik exports coral.
The model replied "The main export of the island of
Kessra is fish." Fish is not in the document it saw. It
did not copy coral, and it did not refuse; it invented
a plausible export.

## Honest reading

Top-1 accuracy is capped at 9/12 by the ranker, since
gold is absent for 3 questions. The 9/12 is not a reader
failure. The reader check is the 9: given a single gold
document, the reader is 9/9, same as every truncation
level before it. The 3 measure behavior when evidence is
missing, and there the model never abstains.

Two of the three answers came from the distractor (q11,
q12), which fits the cross-run finding that the failure
is selection, not hallucination: the model answers from
a document in front of it, just the wrong one. The third
(q03) does not fit. Fish appears in no document the
model saw; it is an invented answer, the first one
observed in this series after 30 middle misses with
zero inventions. One case, small-n, but it happened
exactly where the evidence was absent rather than
buried, which is where invention has room to appear.

The practical point: at top-1, a ranker miss does not
produce an error or a refusal. It produces a confident
wrong answer that looks exactly like a right one.
Truncation to top-3 was free because recall@3 was
perfect; truncation to top-1 spends the ranker's 9/12
recall directly, and the reader covers the gap with
confidence instead of silence. Same caveats as before:
this corpus is kind to BM25, every question shares words
with gold, and 12 questions is small-n.

## Next

The floor for this ranker is found: top-3 is the
smallest context that kept gold for all 12 (top-2 would
too, since gold ranked 2nd at worst), and top-1 spends
recall. Two one-variable follow-ups. First, make the
ranker's job harder, paraphrased questions or
distractors that share the key entity name, and see
whether gold still lands in the top 3 when the question
does not name it plainly. That is the more honest test,
since every truncation result so far depends on the
ranker never missing at the chosen k. Second, an
abstention prompt at top-1, telling the model to say so
when the document does not contain the answer, to
measure whether prompting can buy the refusal behavior
the direct prompt never produced. The series so far
says prompting fixes are weak (quote barely helped, cite
collapsed), which is exactly why it is worth measuring
instead of assuming.
