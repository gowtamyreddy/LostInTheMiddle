# Lost in the Middle, cite-first prompt at 9 documents (2026-12-02)

Follow-up to the 20-document cite run in
`docs/lostinthemiddle_20docs_cite_2026-11-27.md`. Same cite
prompt, same 12 questions, one variable changed: 20
documents back down to 9. The question was whether the
middle collapse at 20 documents was the cite format or
the length.

## Results (sandbox, 12 questions x 3 positions)

- start: 10/12 (0.833), cited the right document 11/11
- middle: 7/12 (0.583), cited the right document 10/12
- end: 11/12 (0.917), cited the right document 12/12

## Against the other runs

- 9 documents, plain prompt: start 12/12, middle 9/12,
  end 11/12.
- 9 documents, cite first: start 10/12, middle 7/12,
  end 11/12.
- 20 documents, plain prompt: start 12/12, middle 6/12,
  end 11/12.
- 20 documents, cite first: start 11/12, middle 1/12,
  end 10/12.

Citing first costs a little at 9 documents, middle 9 to 7,
and collapses at 20, middle 6 to 1. The format is not the
problem on its own. Length is what breaks it.

## What the citations show

At 9 documents the model cited the middle document, number
5, in 10 of 12 cases. The two misses cited 4. At 20
documents it never once cited the middle document, number
11, citing 7, 8, or 9 every time. So the model can place
the middle document at 9 documents and cannot at 20.

## Two format failures, honestly noted

q02 at the start replied 'Document N: 1', echoing the
format template instead of filling in the number, with no
answer. q04 at the start replied 'Document 1: 1', giving
the document number as the answer. Both are format
failures, not retrieval failures, and both count as misses.

One more near-miss: q03 at the middle cited the right
document, 5, but answered with a distractor's text, wool
instead of blue glass. Right number, wrong text, the
mirror image of the 20-document q07 case, which had the
right text and the wrong number.

## Honest limits

- n=12 is small. A move of one or two questions is within
  noise, but the citation pattern, 10 of 12 against 0 of
  12, is the sharp part of this result.
- The model is 0.5B. A bigger model may place the middle
  document correctly at 20 documents too.
- The facts are synthetic. Real documents may behave
  differently.

Full per-case log: `runs/results-cite.jsonl`.
