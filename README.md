# Lost in the Middle harness

Rebuilds the Liu et al. test from scratch: same question, same
documents, the answer document moved from the start to the middle
to the end. Measures accuracy by answer position.

Paper: https://arxiv.org/abs/2307.03172

## Why

Models get long contexts and still miss the answer when it sits
in the middle. This harness measures that on a small local model
instead of taking the paper's word for it.

## How it works

- 12 questions in `data/golden.jsonl`. The facts are invented,
  so the model cannot answer from pretraining. It has to read
  the context.
- Each question has one gold document holding the answer and
  8 distractor documents about similar invented entities.
  All documents are 30-70 words, so length is not a cue.
- Each question runs three times: gold document at the start,
  the middle, and the end of 9 documents.
- Scoring is a plain substring match on the answer. No LLM judge.

## Model

Qwen/Qwen2.5-0.5B-Instruct, local, greedy decoding. No API key,
no paid service. The same model as the AgentOps Workbench brain.

## Run it

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install transformers
.venv/bin/python harness.py            # full run, 12 questions x 3 positions, 9 docs
.venv/bin/python harness.py --num-docs 20   # same, with 20 documents
.venv/bin/python harness.py --num-docs 20 --prompt quote   # quote the supporting doc first
.venv/bin/python harness.py --num-docs 20 --prompt cite    # answer as 'Document N: answer'
.venv/bin/python rerank.py   # BM25-rank the 20 docs first, then read (direct prompt)
.venv/bin/python rerank.py --ranker-only   # ranker metrics only, no model
.venv/bin/python rerank.py --top-k 5   # rank, then feed only the top 5 docs
.venv/bin/python rerank.py --top-k 3 --out runs/results-20docs-rerank-top3.jsonl   # top 3 only
.venv/bin/python rerank.py --top-k 1 --out runs/results-20docs-rerank-top1.jsonl   # top 1 only (floor test)
.venv/bin/python rerank.py --top-k 1 --prompt abstain --out runs/results-20docs-rerank-top1-abstain.jsonl   # top 1, refuse if absent
.venv/bin/python entity_rerank.py   # add 3 entity-sharing distractors per question (23 docs), rank, read top 3
.venv/bin/python entity_rerank.py --ranker-only   # entity-distractor ranker metrics only, no model
.venv/bin/python -m pip install sentence-transformers   # needed once for the semantic ranker
.venv/bin/python semantic_rerank.py   # same 23 docs, embedding ranker instead of BM25, read top 3
.venv/bin/python semantic_rerank.py --ranker-only   # semantic ranker metrics only, no reader
.venv/bin/python harness.py --smoke    # 1 question, checks it runs
```

The `quote` prompt asks the model to quote the document that
answers the question, then give the answer on an `Answer:`
line. The `cite` prompt asks for one line, `Document N:
answer`, forcing the model to choose a document before
answering. Scoring measures the final answer only, not the
quote or the citation.

On a Mac, install torch without the `--index-url` flag:
`.venv/bin/python -m pip install torch`

Results go to `runs/results.jsonl`, with accuracy by position
printed at the end.

## Results

- 9 documents: start 12/12, middle 9/12, end 11/12.
  See `docs/lostinthemiddle_2026-11-24.md`.
- 20 documents: start 12/12, middle 6/12, end 11/12.
  See `docs/lostinthemiddle_20docs_2026-11-25.md`.
- 20 documents, quote-first prompt: start 12/12, middle 7/12,
  end 11/12. See `docs/lostinthemiddle_20docs_quote_2026-11-26.md`.
- 20 documents, cite-first prompt: start 11/12, middle 1/12,
  end 10/12. See `docs/lostinthemiddle_20docs_cite_2026-11-27.md`.
- 9 documents, cite-first prompt: start 10/12, middle 7/12,
  end 11/12. See `docs/lostinthemiddle_9docs_cite_2026-12-02.md`.
- Cross-run analysis: all 30 middle misses checked, none is
  a hallucination. See
  `docs/lostinthemiddle_crossrun_analysis_2026-12-02.md`.
- 20 documents, BM25 rerank first: reader 12/12, gold ranked
  1st in 9/12 and top 3 in 12/12, MRR 0.875. See
  `docs/lostinthemiddle_20docs_rerank_2026-12-04.md`.
- 20 documents, BM25 rerank then top 5 only: reader 12/12,
  gold inside the top 5 in 12/12. See
  `docs/lostinthemiddle_20docs_rerank_top5_2026-12-10.md`.
- 20 documents, BM25 rerank then top 3 only: reader 12/12,
  gold inside the top 3 in 12/12. See
  `docs/lostinthemiddle_20docs_rerank_top3_2026-12-13.md`.
- 20 documents, BM25 rerank then top 1 only: reader 9/12,
  the ranker cap. Gold in context 9/9, gold absent 0/3,
  and the model never refused: two answers from the
  distractor, one invented. See
  `docs/lostinthemiddle_20docs_rerank_top1_2026-12-15.md`.
- 20 documents, BM25 rerank then top 1 only, abstention
  prompt: reader still 9/12, gold in context 9/9 with no
  false abstentions, gold absent abstained 1/3 and still
  answered from the distractor 2/3. See
  `docs/lostinthemiddle_20docs_rerank_top1_abstain_2026-12-16.md`.
- 23 documents, 3 entity-sharing distractors added per
  question, BM25 rerank then top 3 only: gold recall@1
  fell 9/12 to 2/12, recall@3 12/12 to 8/12, MRR 0.875 to
  0.415, and reader accuracy at top 3 fell 12/12 to 7/12.
  All 5 failures came from entity-sharing distractors,
  none invented. See
  `docs/lostinthemiddle_rerank_entity_distractors_2026-12-18.md`.
- 23 documents, semantic ranker (all-MiniLM-L6-v2 cosine)
  instead of BM25, then top 3 only: recall@1 unchanged at
  2/12, recall@3 8/12 to 9/12, recall@5 12/12, MRR 0.415
  to 0.493, and reader accuracy at top 3 unchanged at
  7/12. Relevance ranking cannot tell which disagreeing
  near-duplicate is right. See
  `docs/lostinthemiddle_rerank_semantic_2026-12-20.md`.
