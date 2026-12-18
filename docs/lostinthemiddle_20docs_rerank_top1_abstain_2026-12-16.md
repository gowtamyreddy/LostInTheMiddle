# Lost in the Middle: top-1 abstention prompt test, 2026-12-16

## Question

The top-1 truncation run kept accuracy at 9/12, the ranker
cap. Gold was in context for 9 questions and absent for 3
(q03, q11, q12), and on those 3 the model never refused.
Two answers came from the distractor document and one,
fish for the main export of Kessra, was invented. This run
asks whether one prompt change can buy the refusal the
direct prompt never produced.

## Method

Everything is held at the top-1 run except the reader
prompt: same 20-document pools, same BM25 ranking, same
single top-ranked document fed per question, same model
(Qwen2.5-0.5B-Instruct, greedy), same scorer. Rank order
is identical to the top-1 run for all 12 questions,
verified from the two results files.

The direct prompt said: answer using only the documents,
reply with the answer only. The abstention prompt adds
one instruction: if the documents do not contain the
answer, reply exactly, Not in the document.

Run: `.venv/bin/python rerank.py --top-k 1 --prompt abstain --out runs/results-20docs-rerank-top1-abstain.jsonl`
Results: `runs/results-20docs-rerank-top1-abstain.jsonl`
(12 generations, about 77 seconds total.)

## Results

Reader accuracy: 9/12, unchanged. That is still the
ranker cap, so accuracy is not the measurement here.
Behavior is:

- Gold in context: 9/9 correct, 0 false abstentions.
  The new instruction cost nothing when the answer was
  present.
- Gold absent: 1/3 abstained, 2/3 still answered
  confidently from the wrong document.

| question | gold rank | direct prompt | abstention prompt |
| --- | --- | --- | --- |
| q03 Kessra main export | 2 | The main export of the island of Kessra is fish. | coral |
| q11 first train over Voss bridge | 2 | 1930 | 1930 |
| q12 Merrin symbol | 2 | The wren is the symbol of the island of Merrin. | Not in the document. |

Ranker numbers are identical to the earlier rerank runs:
gold ranked 1st in 9/12, 2nd in the other 3, recall@1
0.750, recall@3 1.000, recall@5 1.000, MRR 0.875. One
document was fed per question, verified in the results
file.

## Honest reading

The abstention instruction worked once in three tries.
It did not make the model careful in general. On q11 it
still returned the distractor year, 1930, unchanged. On
q03 it stopped inventing fish, but only by copying
coral, the other island export from the document it saw.
That is still a confident wrong answer, just a sourced
one. Only q12 produced the exact refusal.

So the prompt bought a partial refusal and removed the
one invention in this run, at no cost to the 9 answerable
questions. It did not buy reliability. A system that
abstains 1 time in 3 when the evidence is missing still
needs the check outside the prompt, in retrieval recall
or in a verification step that does not ask the model to
grade itself. That matches the pattern in this series:
quote barely helped, cite collapsed, and now abstention
helps a little. Prompting moves behavior at the margin.
It does not replace the missing evidence. Same caveats
as before: 12 questions is small-n, the corpus is kind
to BM25, and 3 gold-absent cases cannot support a rate.

## Next

Make the ranker job harder: paraphrased questions, or
distractors that share the key entity name, and see
whether gold still lands in the top 3 when the question
does not name it plainly. Every truncation result so far
depends on the ranker never missing at the chosen k, and
that is the assumption still untested.
