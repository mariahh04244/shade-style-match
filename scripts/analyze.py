"""Final results + error analysis from results/<run>/per_query.json.

Usage (repo root):
    python scripts/analyze.py --run results/real_run --out results/final --drop q20
Writes results/final/final_table.md, groups.md, paired.md, per_query_table.md and prints them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shadestyle.evaluate import format_markdown, summarize  # noqa: E402


def paired(a, b, n=5000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), int((d > 0.001).sum()), int((d < -0.001).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/real_run")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--drop", nargs="*", default=["q20"])
    ap.add_argument("--queries", default="data/queries.json")
    a = ap.parse_args()

    pq = json.loads(Path(a.run, "per_query.json").read_text())
    texts = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text())}
    pq = {m: {q: v for q, v in d.items() if q not in a.drop} for m, d in pq.items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    qids = sorted(next(iter(pq.values())))
    hair = [q for q in qids if int(q[1:]) <= 13]
    skin = [q for q in qids if int(q[1:]) >= 14]

    rows = [{"method": m, **summarize(d)} for m, d in pq.items()]
    t1 = f"Queries kept: {len(qids)} (dropped: {', '.join(a.drop) or 'none'})\n\n" + format_markdown(rows)
    g = "| Method | hair queries NDCG@10 (n=%d) | skin/makeup queries NDCG@10 (n=%d) |\n|---|---|---|\n" % (len(hair), len(skin))
    for m, d in pq.items():
        g += f"| {m} | {np.mean([d[q]['ndcg'] for q in hair]):.3f} | {np.mean([d[q]['ndcg'] for q in skin]):.3f} |\n"
    pairs = [("bm25+tags", "bm25"), ("hybrid+tags", "hybrid"), ("bm25", "hybrid"), ("bm25", "tfidf"), ("bm25", "lsa")]
    if "dense" in pq:
        pairs += [("dense", "bm25"), ("hybrid_dense", "bm25")]
    p = "| A vs B | mean diff in NDCG@10 (95% CI) | queries A better | B better |\n|---|---|---|---|\n"
    for A, B in pairs:
        if A in pq and B in pq:
            md, lo, hi, w, l = paired([pq[A][q]["ndcg"] for q in qids], [pq[B][q]["ndcg"] for q in qids])
            p += f"| {A} vs {B} | {md:+.3f} ({lo:+.3f} to {hi:+.3f}) | {w} | {l} |\n"
    names = list(pq)
    pt = "| query | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    for q in qids:
        pt += f"| {q}: {texts.get(q, '')[:48]} | " + " | ".join(f"{pq[m][q]['ndcg']:.2f}" for m in names) + " |\n"
    ch = "\nBiggest changes from adding tags to BM25 (NDCG@10):\n"
    if "bm25" in pq and "bm25+tags" in pq:
        diffs = sorted(((pq['bm25+tags'][q]['ndcg'] - pq['bm25'][q]['ndcg'], q) for q in qids))
        ch += "  worst: " + ", ".join(f"{q} ({d:+.2f})" for d, q in diffs[:4]) + "\n  best:  " + ", ".join(f"{q} ({d:+.2f})" for d, q in diffs[-4:][::-1]) + "\n"
    for name, txt in (("final_table.md", t1), ("groups.md", g), ("paired.md", p), ("per_query_table.md", pt + ch)):
        (out / name).write_text(txt, encoding="utf-8")
        print(f"\n### {name}\n{txt}")


if __name__ == "__main__":
    main()
