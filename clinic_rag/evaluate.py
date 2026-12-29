"""Measure retrieval and refusals. The threshold is chosen on dev, reported on test."""
import json
from pathlib import Path

from .answer import DEFAULT_THRESHOLD
from .chunking import load_folder
from .retrieval import RETRIEVERS, TfidfRetriever

DATA = Path(__file__).resolve().parent.parent / "data"


def retrieval_metrics(retriever, rows, k=3):
    rows = [r for r in rows if r["expected"]]
    ranks = []
    for row in rows:
        ids = [h.chunk.id for h in retriever.search(row["q"], k) if h.score > 0]
        ranks.append(ids.index(row["expected"]) + 1 if row["expected"] in ids else None)
    n = len(rows)
    return {"hit@1": sum(r == 1 for r in ranks) / n,
            "hit@3": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def gate_metrics(retriever, rows, threshold):
    accepted = lambda r: retriever.search(r["q"], 1)[0].score >= threshold
    inside = [r for r in rows if r["expected"]]
    outside = [r for r in rows if not r["expected"]]
    return {"answered_in_scope": sum(map(accepted, inside)) / len(inside),
            "refused_out_of_scope": sum(not accepted(r) for r in outside) / len(outside)}


def choose_threshold(retriever, rows):
    """Best average of the two rates; the middle value wins a tie."""
    options = [i / 100 for i in range(1, 51)]
    score = {t: sum(gate_metrics(retriever, rows, t).values()) for t in options}
    best = [t for t in options if score[t] == max(score.values())]
    return best[len(best) // 2]


def main():
    chunks = load_folder(DATA / "docs")
    sets = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))
    print(f"{len(chunks)} sections, {len(sets['dev'])} dev and {len(sets['test'])} test questions\n")
    print("retriever  hit@1  hit@3    mrr   (test questions)")
    for name, cls in RETRIEVERS.items():
        m = retrieval_metrics(cls(chunks), sets["test"])
        print(f"{name:<9}{m['hit@1']:7.2f}{m['hit@3']:7.2f}{m['mrr']:7.2f}")
    tfidf = TfidfRetriever(chunks)
    print(f"\nthreshold chosen on dev: {choose_threshold(tfidf, sets['dev'])} (in use: {DEFAULT_THRESHOLD})")
    for name, value in gate_metrics(tfidf, sets["test"], DEFAULT_THRESHOLD).items():
        print(f"{name}: {value:.2f}")
    print("\nmisses:")
    for row in sets["test"]:
        hit = tfidf.search(row["q"], 1)[0]
        got = hit.chunk.id if hit.score >= DEFAULT_THRESHOLD else None
        if got != row["expected"]:
            print(f"  {row['q']}\n    expected {row['expected']}, got {got} ({hit.score:.2f})")


if __name__ == "__main__":
    main()
