"""Quick look at what each query retrieves, to decide which queries to keep.

Usage (from the repo root):
    python scripts/answerability.py --data data/corpus_all.jsonl --queries data/queries.json > answerability.txt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shadestyle.loaders import load_jsonl  # noqa: E402
from shadestyle.search import SearchEngine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus_all.jsonl")
    ap.add_argument("--queries", default="data/queries.json")
    ap.add_argument("--method", default="hybrid_lsa")
    ap.add_argument("--show", type=int, default=4)
    a = ap.parse_args()

    docs = load_jsonl(a.data)
    eng = SearchEngine(docs, dense="off")
    raw = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    queries = raw if isinstance(raw, list) else raw.get("queries", raw)
    for q in queries:
        qid, text = (q["id"], q["text"]) if isinstance(q, dict) else q
        hits = eng.search(text, a.method, 10, True)
        n_tag = sum(1 for h in hits if h.tag_match > 0)
        by_src = {}
        for h in hits:
            by_src[h.doc.source or "?"] = by_src.get(h.doc.source or "?", 0) + 1
        print(f"\n== {qid}: {text}\n   top10 with tag match: {n_tag}/10; sources: {by_src}")
        for h in hits[: a.show]:
            snip = (h.doc.title + " | " + h.doc.text)[:130].replace("\n", " ")
            print(f"   {h.rank}. [{h.doc.source or '?'}] tm={h.tag_match:.2f} {snip}")


if __name__ == "__main__":
    main()
