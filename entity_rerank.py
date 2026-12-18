"""Entity-sharing distractor test for the Lost in the Middle harness.

Question: do the BM25 truncation results survive when some
distractors share the key entity name with the question and
gold doc, but state a wrong value for the asked attribute?

Design, one variable at a time: same 12 questions, gold docs,
original 20-doc pools, model, direct prompt, and scorer as the
rerank and top-3 runs. The only change is 3 new entity-sharing
distractors per question from data/entity_distractors.jsonl,
added to each pool (20 docs grow to 23). Two of the three state
a wrong value; one discusses the entity without the answer.

Measurements: ranker-only gold ranks and recall/MRR on the
enlarged pools, compared with the original 20-doc pools, then
the reader at top 3 (the smallest context that kept 12/12
before), 12 generations, direct prompt.

New docs are validated in code before anything runs: 30-70
words, length ratio vs the gold doc under 2x, key entity
mentioned, gold answer not present verbatim, at least 2 of 3
stating a wrong value. Any failure aborts the run.

Run: .venv/bin/python entity_rerank.py [--ranker-only]
Writes runs/results-23docs-rerank-entity-top3.jsonl.
"""
from __future__ import annotations

import argparse
import json

import torch

from harness import ROOT, load_data, load_model, order_docs, run_case, score
from rerank import rank_docs, ranker_metrics

ENTITY_PATH = ROOT / "data" / "entity_distractors.jsonl"


def load_entity_docs():
    return {r["id"]: r for r in
            (json.loads(line) for line in open(ENTITY_PATH))}


def validate(cases, entity):
    """Same bar as the original corpus. Returns a summary dict."""
    checks = []
    for case in cases:
        row = entity[case["id"]]
        docs = row["docs"]
        assert len(docs) == 3, f"{case['id']}: {len(docs)} docs, want 3"
        wrong = sum(1 for d in docs if d["wrong_value"])
        assert wrong >= 2, f"{case['id']}: only {wrong} wrong-value docs"
        gold_words = len(case["gold_doc"].split())
        for i, d in enumerate(docs):
            words = len(d["text"].split())
            assert 30 <= words <= 70, \
                f"{case['id']} doc {i}: {words} words, want 30-70"
            ratio = max(words, gold_words) / min(words, gold_words)
            assert ratio < 2, \
                f"{case['id']} doc {i}: length ratio {ratio:.2f} vs gold"
            assert row["entity"].lower() in d["text"].lower(), \
                f"{case['id']} doc {i}: entity {row['entity']!r} missing"
            assert case["answer"].lower() not in d["text"].lower(), \
                f"{case['id']} doc {i}: gold answer leaks verbatim"
            checks.append({"id": case["id"], "doc": i, "words": words,
                           "gold_words": gold_words,
                           "ratio": round(ratio, 2),
                           "kind": d["kind"]})
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--ranker-only", action="store_true")
    parser.add_argument("--out",
                        default="runs/results-23docs-rerank-entity-top3.jsonl")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cases = load_data()
    entity = load_entity_docs()
    assert set(entity) == {c["id"] for c in cases}, "id mismatch"
    checks = validate(cases, entity)
    words = [c["words"] for c in checks]
    print(f"validation passed: {len(checks)} new docs, "
          f"{min(words)}-{max(words)} words, "
          f"max length ratio vs gold "
          f"{max(c['ratio'] for c in checks):.2f}, "
          f"entity in every doc, no gold answer verbatim, "
          f"2 wrong-value + 1 no-answer per question")

    tok = model = None
    if not args.ranker_only:
        tok, model = load_model(args.model)

    records = []
    for case in cases:
        # Original 20-doc pool, identical to the rerank runs:
        # order_docs(..., "start", 20) is [gold, d0..d18].
        pool20 = order_docs(case, "start", 20)
        labels20 = ["gold"] + [f"orig{i}" for i in range(19)]
        order20, _ = rank_docs(case["question"], pool20)
        gold_rank_before = order20.index(0) + 1

        # Enlarged pool: the same 20, plus the 3 entity-sharing
        # distractors appended (pool indices 20, 21, 22). Ties in
        # BM25 break by pool index, which favors gold and the
        # originals over the new docs, so this is conservative.
        new_docs = entity[case["id"]]["docs"]
        pool23 = pool20 + [d["text"] for d in new_docs]
        labels23 = labels20 + [f"entity{i}" for i in range(3)]
        order23, scores23 = rank_docs(case["question"], pool23)
        gold_rank = order23.index(0) + 1
        ranked = [(labels23[i], pool23[i]) for i in order23]
        fed = ranked[:3]

        record = {
            "id": case["id"],
            "question": case["question"],
            "answer": case["answer"],
            "entity": entity[case["id"]]["entity"],
            "gold_rank_before": gold_rank_before,
            "gold_rank": gold_rank,
            "gold_in_top1": gold_rank <= 1,
            "gold_in_top3": gold_rank <= 3,
            "gold_in_top5": gold_rank <= 5,
            "reciprocal_rank": 1 / gold_rank,
            "rank_order": [labels23[i] for i in order23],
            "bm25_scores": [round(s, 4) for s in scores23],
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
            # Source attribution for failures: an entity doc's
            # wrong value appearing in the reply means the answer
            # came from that distractor.
            record["wrong_value_matched"] = None
            if not record["correct"]:
                for d in new_docs:
                    if (d["wrong_value"]
                            and d["wrong_value"].lower() in reply.lower()):
                        record["wrong_value_matched"] = d["wrong_value"]
            print(f"{case['id']} gold {gold_rank_before} -> {gold_rank} "
                  f"top3={[label for label, _ in fed]} "
                  f"{'OK ' if record['correct'] else 'MISS'} {reply!r}")
        else:
            print(f"{case['id']} gold {gold_rank_before} -> {gold_rank} "
                  f"top3={[label for label, _ in fed]}")
        records.append(record)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {out_path}")

    before = ranker_metrics(
        [{"gold_rank": r["gold_rank_before"]} for r in records])
    after = ranker_metrics(records)
    for name in ("recall@1", "recall@3", "recall@5", "mrr"):
        print(f"{name}: {before[name]:.3f} -> {after[name]:.3f}")
    if not args.ranker_only:
        n = sum(r["correct"] for r in records)
        print(f"reader accuracy at top 3: {n}/{len(records)}")


if __name__ == "__main__":
    main()
