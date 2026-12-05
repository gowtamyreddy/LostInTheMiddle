# Lost in the Middle, cross-run analysis: what the middle misses are (2026-12-02)

Analysis of all five runs so far, not a new run:

- 9 documents, plain prompt: start 12/12, middle 9/12, end 11/12
- 20 documents, plain prompt: start 12/12, middle 6/12, end 11/12
- 20 documents, quote first: start 12/12, middle 7/12, end 11/12
- 20 documents, cite first: start 11/12, middle 1/12, end 10/12
- 9 documents, cite first: start 10/12, middle 7/12, end 11/12

## The finding

There are 30 middle misses in total across the five runs.
Two gave no answer at all, both 'Document 5:' with nothing
after it, in the 9-document cite run. The other 28 all gave
a substantive answer, and every one of those 28 is a
distractor document's answer: the wrong fuel, the wrong
river, the wrong founder, the wrong year, always from a
document that was in the context. Not one is an invented
answer.

The middle failure is a selection failure, not a
hallucination failure. The model does not invent. It picks
the wrong document.

## Per-question middle accuracy across the five runs

- q01 Zorbian fuel: 2/5
- q02 Voss river: 3/5
- q03 Kessra export: 3/5
- q04 Meridian Watch founder: 2/5
- q05 Windrider sails: 2/5
- q06 Karth highest peak: 3/5
- q07 Corvax treats: 2/5
- q08 Arlen Voss instrument: 3/5
- q09 Drelmar capital: 2/5
- q10 harbor statue: 3/5
- q11 first train year: 1/5, hardest
- q12 Merrin symbol: 4/5, easiest

No question is 0/5 or 5/5 at the middle. Every question
failed at least once and succeeded at least once there.
The hardest is q11, the year the first train crossed the
Voss bridge: 1876 against a distractor saying 1879. The
wrong answer at the middle is always 1879.

## How the check was done

Each middle miss was classified by hand against the
dataset in `data/golden.jsonl`. A reply counted as a
distractor answer when its answer text appears in, or
names the key fact of, one of that question's distractor
documents. Seven replies needed a by-eye check because
the model paraphrased the distractor text, for example
'played the bassoon' and 'exports amber'. All seven
traced to a distractor document.

## What it changes

If the failure were hallucination, the fix would be
grounding: force the model to quote or cite. But quoting
first moved the middle only from 6 to 7, and citing first
collapsed it to 1. The fix has to help the model choose
the right document when twenty of them look alike, not
stop it from inventing. That points at retrieval and
ranking, or at making the documents easier to tell apart,
rather than at more prompting.

## Honest limits

- n=12 questions, 30 misses. The pattern is consistent
  across five runs, but it is still a small dataset.
- The model is 0.5B. A bigger model may select better.
- The facts are synthetic, and the distractors were
  written to be similar on purpose, so selection is
  deliberately hard.
