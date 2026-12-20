"""Semantic ranker test for the Lost in the Middle harness.

Question: on the 23-document entity-distractor pools, where
BM25 collapsed (recall@1 2/12, recall@3 8/12, MRR 0.415,
reader at top 3 7/12), does a small embedding ranker keep
gold alive among near-duplicates that disagree?

Design, one variable at a time: same 12 questions, same
23-document pools (20 original docs plus 3 entity-sharing
distractors per question from data/entity_distractors.jsonl),
same reader (Qwen2.5-0.5B-Instruct, greedy), same direct
prompt, same scorer as entity_rerank.py. The only change is
the ranker: BM25 keyword matching replaced by embedding
cosine similarity between the question and each document,
using all-MiniLM-L6-v2 via sentence-transformers.

Measurements: ranker-only gold ranks and recall/MRR side by
side with BM25 on the identical pools, then the reader at
top 3, 12 generations, direct prompt.

Run: .venv/bin/python semantic_rerank.py [--ranker-only]
Writes runs/results-23docs-semantic-top3.jsonl.
Needs: .venv/bin/python -m pip install sentence-transformers
"""
from __future__ import annotations

import argparse
import json

import torch
from sentence_transformers import SentenceTransformer

from entity_rerank import load_entity_docs, validate
from harness import ROOT, load_data, load_model, order_docs, run_case, score
from rerank import rank_docs, ranker_metrics

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def semantic_rank(embedder, question, docs):
    """Cosine-similarity rank order: pool indices, best first.

    Embeddings are L2-normalized, so cosine similarity is a
    dot product. Ties break by pool index, same as BM25 in
    rerank.py, which favors gold and the originals over the
    appended entity docs.
    """
    emb = embedder.encode([question] + docs, normalize_embeddings=True,
                          show_progress_bar=False)
    sims = (emb[1:] @ emb[0]).tolist()
    order = sorted(range(len(docs)), key=lambda i: (-sims[i], i))
    return order, sims


def attribute_failure(reply, fed, new_docs):
    """Where a wrong answer came from.

    An entity doc's wrong value in the reply means that
    distractor supplied the answer. Otherwise, if the reply
    text appears in a fed original distractor, that doc
    supplied it. Anything else is unmatched (invented, or a
    paraphrase the substring check cannot see).
    """
    low = reply.lower()
    for d in new_docs:
        if d["wrong_value"] and d["wrong_value"].lower() in low:
            return f"entity distractor (wrong value {d['wrong_value']!r})"
    core = low.strip(" .")
    if len(core) >= 3:
        for label, text in fed:
            if label.startswith("orig") and core in text.lower():
                return f"original distractor ({label})"
    return "unmatched (invented or paraphrased)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--embed-model", default=EMBED_MODEL)
    parser.add_argument("--ranker-only", action="store_true")
    parser.add_argument("--out",
                        default="runs/results-23docs-semantic-top3.jsonl")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cases = load_data()
    entity = load_entity_docs()
    assert set(entity) == {c["id"] for c in cases}, "id mismatch"
    checks = validate(cases, entity)
    print(f"validation passed: {len(checks)} entity docs "
          f"(same checks as entity_rerank.py)")

    embedder = SentenceTransformer(args.embed_model)
    print(f"embedder: {args.embed_model}")

    tok = model = None
    if not args.ranker_only:
        tok, model = load_model(args.model)

    records = []
    for case in cases:
        # Identical 23-doc pool to entity_rerank.py: original
        # 20 (gold first) plus the 3 entity docs appended.
        pool20 = order_docs(case, "start", 20)
        labels20 = ["gold"] + [f"orig{i}" for i in range(19)]
        new_docs = entity[case["id"]]["docs"]
        pool23 = pool20 + [d["text"] for d in new_docs]
        labels23 = labels20 + [f"entity{i}" for i in range(3)]

        bm25_order, _ = rank_docs(case["question"], pool23)
        bm25_gold_rank = bm25_order.index(0) + 1

        order, sims = semantic_rank(embedder, case["question"], pool23)
        gold_rank = order.index(0) + 1
        ranked = [(labels23[i], pool23[i]) for i in order]
        fed = ranked[:3]

        record = {
            "id": case["id"],
            "question": case["question"],
            "answer": case["answer"],
            "entity": entity[case["id"]]["entity"],
            "ranker": "semantic (all-MiniLM-L6-v2 cosine)",
            "bm25_gold_rank": bm25_gold_rank,
            "gold_rank": gold_rank,
            "gold_in_top1": gold_rank <= 1,
            "gold_in_top3": gold_rank <= 3,
            "gold_in_top5": gold_rank <= 5,
            "reciprocal_rank": 1 / gold_rank,
            "rank_order": [labels23[i] for i in order],
            "cosine_scores": [round(s, 4) for s in sims],
            "top_k": 3,
            "prompt": "direct",
            "docs_fed": len(fed),
            "fed_docs": [
                {"label": label, "text": text,
                 "wrong_value": (new_docs[int(label[6:])]["wrong_value"]
                                 if label.startswith("entity") else None)}
                for label, text in fed
            ],
        }
        if not args.ranker_only:
            reply = run_case(tok, model, case["question"],
                             [text for _, text in fed],
                             max_new_tokens=40, prompt="direct")
            record["reply"] = reply
            record["correct"] = score(reply, case["answer"])
            record["failure_source"] = (
                None if record["correct"]
                else attribute_failure(reply, fed, new_docs))
            print(f"{case['id']} gold bm25 {bm25_gold_rank} -> "
                  f"semantic {gold_rank} "
                  f"top3={[label for label, _ in fed]} "
                  f"{'OK ' if record['correct'] else 'MISS'} {reply!r}")
        else:
            print(f"{case['id']} gold bm25 {bm25_gold_rank} -> "
                  f"semantic {gold_rank} "
                  f"top3={[label for label, _ in fed]}")
        records.append(record)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {out_path}")

    bm25 = ranker_metrics(
        [{"gold_rank": r["bm25_gold_rank"]} for r in records])
    sem = ranker_metrics(records)
    for name in ("recall@1", "recall@3", "recall@5", "mrr"):
        print(f"{name}: bm25 {bm25[name]:.3f} -> semantic {sem[name]:.3f}")
    if not args.ranker_only:
        n = sum(r["correct"] for r in records)
        print(f"reader accuracy at top 3: {n}/{len(records)} "
              f"(BM25 was 7/12)")
        in_top3 = [r for r in records if r["gold_in_top3"]]
        absent = [r for r in records if not r["gold_in_top3"]]
        print(f"gold in top 3: "
              f"{sum(r['correct'] for r in in_top3)}/{len(in_top3)}")
        print(f"gold absent: "
              f"{sum(r['correct'] for r in absent)}/{len(absent)}")


if __name__ == "__main__":
    main()
