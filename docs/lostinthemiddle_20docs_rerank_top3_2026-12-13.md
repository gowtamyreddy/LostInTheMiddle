# Lost in the Middle: top-3 truncation test, 2026-12-13

## Question

The top-5 test showed the reader does the same work with
only the top 5 ranked documents: 12 of 12, context cut to a
quarter. This run asks how small the context can get. Can
the reader still do it with only the top 3?

## Method

Everything is held at the Dec 4 rerank run except context
size: same 20-document pools (gold plus the first 19
distractors), same BM25 ranking from scratch, same direct
prompt, same model (Qwen2.5-0.5B-Instruct, greedy), same
scorer. The only change is that the model is fed the top 3
BM25-ranked documents per question instead of all 20, or
the top 5 of the Dec 10 run.

Run: `.venv/bin/python rerank.py --top-k 3 --out runs/results-20docs-rerank-top3.jsonl`
Results: `runs/results-20docs-rerank-top3.jsonl`
(12 generations, about 80 seconds total.)

The ranking is computed over all 20 documents either way;
only the context the model sees changes. No code change
was needed: the `--top-k` flag from the top-5 run already
does this, and default behavior (all 20 docs) is unchanged.

## Results

Reader accuracy: 12/12.

Ranker numbers are identical to the full rerank and top-5
runs, as they should be, since the ranking itself did not
change: gold ranked 1st in 9/12, 2nd in the other 3,
recall@1 0.750, recall@3 1.000, recall@5 1.000, MRR 0.875.
Gold was inside the top 3 for all 12 questions, verified
in the results file, and 3 documents were fed per question.

| question | gold rank | model answer | correct |
| --- | --- | --- | --- |
| q01 Zorbian fleet fuel | 1 | Crystallized helium | yes |
| q02 river through Talmer | 1 | Voss River | yes |
| q03 Kessra main export | 2 | blue glass | yes |
| q04 Meridian Watch founder | 1 | Elena Voss | yes |
| q05 Windrider sails | 1 | crimson | yes |
| q06 highest in Karth range | 1 | Mount Soren | yes |
| q07 Corvax treats | 1 | Sleeplessness | yes |
| q08 Arlen Voss instrument | 1 | The instrument that composer Arlen Voss played was the cello. | yes |
| q09 Drelmar capital | 1 | Karn | yes |
| q10 harbor guardian statue | 1 | bronze | yes |
| q11 first train over Voss bridge | 2 | 1876 | yes |
| q12 Merrin symbol | 2 | The white tern is the symbol of the island of Merrin. | yes |

Gold ranked 1st: 9/9 correct. Gold ranked 2nd: 3/3
correct (q03, q11, q12). Two replies (q08, q12) were
full sentences rather than the answer alone; the substring
scorer counted them correct, as in earlier runs.

The q07 migraines distractor, the one that supplied run
2's middle miss for that question, ranked 2nd and stayed
inside the top-3 context. The model still answered
Sleeplessness. The other five run-2 middle-miss documents
ranked 19, 11, 18, 17, and 15, and were cut entirely,
same as the top-5 run.

## Honest reading

The reader only needed the top 3, and the ranker is still
doing the heavy lifting. This 12/12 is a ranker result with
a reader check on top, same as the full rerank and top-5
runs. Cutting 17 documents cost nothing because gold was
already in the top 3 every time, and ranked 2nd at worst.
The context is now 3 documents of 30-70 words instead of
20, about a seventh of its original size, with no accuracy
loss.

That is the finding, and it is also the limit of what this
run can claim. It does not show the reader got better. It
shows the reader never needed the other 17 documents once
the order was ranked. The floor has not been found yet:
gold ranked 2nd at worst, so even a top-2 context would
still contain gold for all 12 questions. Same caveats as
before: this corpus is kind to BM25, every question shares
words with gold, and 12 questions is small-n.

## Next

Two one-variable follow-ups. First, keep shrinking:
top-2 still contains gold for all 12, and top-1 is where
the ranker starts losing gold outright, 9 of 12, so the
reader would have nothing to read for the other 3. That
boundary is worth measuring. Second, make the ranker's
job harder, paraphrased questions or distractors that
share the key entity name, and see whether gold still
lands in the top 3. The second one is the more honest
test, since every truncation result so far depends
entirely on the ranker never missing.
