"""Reranker test for the Lost in the Middle harness.

Question: does ranking the documents by relevance before the
model reads them fix the middle?

Design, one variable at a time: everything else is held at the
run 2 baseline (20 documents, direct prompt, same Qwen 0.5B,
same scorer). The only change is the order of the 20 documents:
BM25 rank, best first, instead of the gold doc sitting at a
fixed start/middle/end position.

Ranker: Okapi BM25, implemented from scratch in this file.
No new dependencies, no model downloads. Query is the
question, tokenized as lowercase words. Corpus is that
question's own 20 documents, the same pool as run 2
(harness.order_docs with n_docs=20).

Two parts:
  (a) Ranker-only: gold-doc rank per question, recall@1/@3/@5,
      and MRR. No model needed; run with --ranker-only.
  (b) Ranker+reader: the BM25-ranked order is fed to the model
      with the direct prompt, 12 generations, scored by the
      harness scorer.

Run: .venv/bin/python rerank.py [--ranker-only] [--top-k 5]
Writes runs/results-20docs-rerank.jsonl (or the --out path).
With --top-k 5, only the top 5 ranked docs are fed to the
model; the ranking itself is still computed over all 20.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

from harness import ROOT, load_data, load_model, order_docs, run_case, score

K1 = 1.5
B = 0.75


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query_tokens, docs):
    """Okapi BM25 scores, one per doc, in doc order.

    Standard form: idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)),
    tf component = f * (k1 + 1) / (f + k1 * (1 - b + b * len / avg_len)).
    Ties are broken by original doc index, so the ranking is
    deterministic.
    """
    tokenized = [tokenize(d) for d in docs]
    n = len(tokenized)
    doc_lens = [len(t) for t in tokenized]
    avg_len = sum(doc_lens) / n
    df = {}
    for tokens in tokenized:
        for t in set(tokens):
            df[t] = df.get(t, 0) + 1
    scores = [0.0] * n
    for i, tokens in enumerate(tokenized):
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        for t in set(query_tokens):
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            f = tf[t]
            denom = f + K1 * (1 - B + B * doc_lens[i] / avg_len)
            scores[i] += idf * f * (K1 + 1) / denom
    return scores


def rank_docs(question, docs):
    """BM25 rank order: pool indices, best first. Ties by pool index."""
    scores = bm25_scores(tokenize(question), docs)
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
    return order, scores


def ranker_metrics(records):
    """Recall@1/@3/@5 and MRR from per-question gold ranks."""
    n = len(records)
    r1 = sum(1 for r in records if r["gold_rank"] <= 1) / n
    r3 = sum(1 for r in records if r["gold_rank"] <= 3) / n
    r5 = sum(1 for r in records if r["gold_rank"] <= 5) / n
    mrr = sum(1 / r["gold_rank"] for r in records) / n
    return {"recall@1": r1, "recall@3": r3, "recall@5": r5, "mrr": mrr}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--questions", type=int, default=None)
    parser.add_argument("--ranker-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=None,
                        help="Feed only the top k ranked docs to the "
                        "model (default: all 20)")
    parser.add_argument("--prompt", choices=["direct", "abstain"],
                        default="direct",
                        help="Reader prompt (default: direct)")
    parser.add_argument("--out", default="runs/results-20docs-rerank.jsonl")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cases = load_data()
    if args.questions:
        cases = cases[: args.questions]
    print(f"loaded {len(cases)} questions, 20 docs, BM25 rerank"
          + (f", top {args.top_k} fed to the model" if args.top_k else ""))

    tok = model = None
    if not args.ranker_only:
        tok, model = load_model(args.model)

    records = []
    for case in cases:
        # Same 20-doc pool as run 2: gold + the first 19 distractors.
        # order_docs(..., "start", 20) is [gold, d0..d18]; the pool
        # set is identical at any position, only the order differs.
        pool = order_docs(case, "start", 20)
        order, scores = rank_docs(case["question"], pool)
        ranked_docs = [pool[i] for i in order]
        # --top-k: truncate the ranked order before the model reads it.
        # Ranking is computed over all 20 docs either way; only the
        # context the model sees changes.
        fed_docs = (ranked_docs[: args.top_k]
                    if args.top_k else ranked_docs)
        gold_rank = order.index(0) + 1  # pool index 0 is the gold doc
        record = {
            "id": case["id"],
            "question": case["question"],
            "answer": case["answer"],
            "gold_rank": gold_rank,
            "gold_in_top1": gold_rank <= 1,
            "gold_in_top3": gold_rank <= 3,
            "gold_in_top5": gold_rank <= 5,
            "reciprocal_rank": 1 / gold_rank,
            "rank_order": order,  # pool indices, best first
            "bm25_scores": [round(s, 4) for s in scores],
            "top_k": args.top_k,
            "prompt": args.prompt,
            "docs_fed": len(fed_docs),
        }
        if not args.ranker_only:
            reply = run_case(
                tok, model, case["question"], fed_docs,
                max_new_tokens=40, prompt=args.prompt,
            )
            record["reply"] = reply
            record["correct"] = score(reply, case["answer"])
            print(f"{case['id']} gold_rank={gold_rank:2d} "
                  f"{'OK ' if record['correct'] else 'MISS'} {reply!r}")
        else:
            print(f"{case['id']} gold_rank={gold_rank:2d}")
        records.append(record)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {out_path}")

    metrics = ranker_metrics(records)
    print(f"gold-rank median: "
          f"{sorted(r['gold_rank'] for r in records)[len(records) // 2]}")
    print(f"recall@1 {metrics['recall@1']:.3f} "
          f"({sum(r['gold_in_top1'] for r in records)}/{len(records)})")
    print(f"recall@3 {metrics['recall@3']:.3f} "
          f"({sum(r['gold_in_top3'] for r in records)}/{len(records)})")
    print(f"recall@5 {metrics['recall@5']:.3f} "
          f"({sum(r['gold_in_top5'] for r in records)}/{len(records)})")
    print(f"MRR {metrics['mrr']:.3f}")
    if not args.ranker_only:
        acc = sum(r["correct"] for r in records) / len(records)
        print(f"reader accuracy {acc:.3f} "
              f"({sum(r['correct'] for r in records)}/{len(records)})")
        top1 = [r for r in records if r["gold_rank"] == 1]
        rest = [r for r in records if r["gold_rank"] > 1]
        if top1:
            a = sum(r["correct"] for r in top1) / len(top1)
            print(f"gold ranked 1st: {a:.3f} "
                  f"({sum(r['correct'] for r in top1)}/{len(top1)})")
        if rest:
            a = sum(r["correct"] for r in rest) / len(rest)
            print(f"gold ranked below 1st: {a:.3f} "
                  f"({sum(r['correct'] for r in rest)}/{len(rest)})")


if __name__ == "__main__":
    main()
