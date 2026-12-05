# Lost in the Middle, cite-first prompt (2026-11-27)

Follow-up to the 20-document runs in
`docs/lostinthemiddle_20docs_2026-11-25.md` (direct prompt)
and `docs/lostinthemiddle_20docs_quote_2026-11-26.md`
(quote-first prompt). Same 12 questions, same 20 documents,
same model, one variable changed: the prompt asks for the
answer on one line as 'Document N: answer', forcing the
model to choose a document before answering.

## Setup

- First attempt used two lines, 'Document:' then 'Answer:'.
  The model stopped after the Document line and never gave
  an answer, so the format was changed to a single line,
  'Document N: answer'.
- Scoring measures the answer part only, the text after
  'Document N:'. The harness also records which document
  number the model cited and whether it was the gold one.

## Results (sandbox, 12 questions x 3 positions)

- start: 11/12 (0.917), cited the right document 12/12
- middle: 1/12 (0.083), cited the right document 0/12
- end: 10/12 (0.833), cited the right document 12/12

Against the direct prompt at 20 documents (start 12/12,
middle 6/12, end 11/12) and the quote prompt (12/12, 7/12,
11/12): the middle collapsed from 6 to 1.

## What happened at the middle

The model never once cited document 11, where the gold
document sits. Its middle citations were 7, 7, 7, 8, 9, 9,
9, 9, 9, 9, 9, 9. It picks a document just before the
middle, every time. In 11 of 12 middle cases it also pulled
that wrong document's content, so the answer was wrong too.

The one middle answer that was right, q07, is the most
telling: the model reproduced the gold document's text
about Corvax and sleeplessness, but labeled it Document 9.
It found the right text and still could not say where it
was.

At the start and the end the model cited the right document
every time. The failure is specific to the middle.

## One near-miss, honestly noted

q02 at the end cited the right document and answered
'River Voss' instead of 'the Voss river'. Same river,
reversed words. The strict substring scorer marks it
wrong. Under a lenient reading the end would be 11/12.
The headline numbers keep the strict scorer so all four
runs stay comparable.

## Scorer note, plainly

The first cited-doc check looked for 'Document:' and
missed the model's 'Document N:' format, so every cited
document read as missing. The check was fixed and the same
36 replies were re-parsed. Answer accuracy did not change.

## Honest limits

- n=12 is small. A collapse to 1 of 12 is dramatic, but it
  is still 12 questions.
- The model is 0.5B. A bigger model may place the middle
  document correctly.
- The facts are synthetic. Real documents may behave
  differently.

Full per-case log: `runs/results-20docs-cite.jsonl`.
