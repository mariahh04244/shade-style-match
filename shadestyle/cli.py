"""Command line interface:  python -m shadestyle <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .evaluate import (
    build_runs, default_configs, format_markdown, import_labels, load_qrels, load_queries,
    pool_candidates, results_table, write_label_csv, evaluate_run, config_name,
)
from .extract import extract_tags
from .loaders import load_jsonl, merge_corpora, prepare_amazon_hair, prepare_sephora
from .search import SearchEngine

DEFAULT_DATA = "data/sample_corpus.jsonl"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve(path: str) -> str:
    """Use the path as given, or fall back to the same path inside the repo (so bundled files work from any folder)."""
    if path is None or Path(path).exists():
        return path
    alt = REPO_ROOT / path
    return str(alt) if alt.exists() else path


def _engine(args) -> SearchEngine:
    t = time.time()
    args.data = _resolve(args.data)
    docs = load_jsonl(args.data, getattr(args, "max_docs", None))
    eng = SearchEngine(docs, dense="off" if getattr(args, "no_dense", False) else "auto", dense_cache=getattr(args, "dense_cache", None))
    print(f"[index] {len(docs)} documents from {args.data} in {time.time() - t:.1f}s; methods: {', '.join(eng.methods)}", file=sys.stderr)
    if eng.dense_note:
        print(f"[note] {eng.dense_note}", file=sys.stderr)
    return eng


def _add_data_args(p) -> None:
    p.add_argument("--data", default=DEFAULT_DATA, help=f"corpus .jsonl (default {DEFAULT_DATA})")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--no-dense", action="store_true", help="skip sentence-transformers even if installed")
    p.add_argument("--dense-cache", default=None, help="path prefix to cache document embeddings (.npy)")


def cmd_search(args) -> int:
    eng = _engine(args)
    print("query tags:", {c: sorted(v) for c, v in extract_tags(args.query).items()} or "none")
    for h in eng.search(args.query, args.method, args.k, args.tags):
        print(f"\n{h.rank:>2}. [{h.doc.id}] {h.doc.title}  (score {h.score:.3f}, tag match {h.tag_match:.2f})")
        print("    " + h.doc.text[:240].replace("\n", " "))
    return 0


def cmd_tags(args) -> int:
    print(json.dumps({c: sorted(v) for c, v in extract_tags(args.text).items()}, indent=2))
    return 0


def cmd_eval(args) -> int:
    eng = _engine(args)
    queries, qrels = load_queries(_resolve(args.queries)), load_qrels(_resolve(args.qrels))
    runs = build_runs(eng, queries, default_configs(eng), k=args.k, tag_weight=args.tag_weight)
    rows = results_table(runs, qrels, args.k)
    table = format_markdown(rows, args.k)
    print(table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_table.md").write_text(table, encoding="utf-8")
    per_q = {n: evaluate_run(r, qrels, args.k) for n, r in runs.items()}
    (out / "per_query.json").write_text(json.dumps(per_q, indent=1), encoding="utf-8")
    (out / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"wrote {out}/eval_table.md, per_query.json, runs.json", file=sys.stderr)
    return 0


def cmd_pool(args) -> int:
    eng = _engine(args)
    queries = load_queries(args.queries)
    runs = build_runs(eng, queries, default_configs(eng), k=args.k)
    rows = pool_candidates(runs, queries, {d.id: d for d in eng.docs}, seed=args.seed)
    write_label_csv(rows, args.out)
    print(f"wrote {len(rows)} candidate rows for {len(queries)} queries to {args.out}. Fill the 'grade' column (0/1/2).")
    return 0


def cmd_import(args) -> int:
    qrels, n, blank = import_labels(args.csv)
    Path(args.out).write_text(json.dumps(qrels, indent=1), encoding="utf-8")
    print(f"imported {n} judgments for {len(qrels)} queries ({blank} blank rows skipped) -> {args.out}")
    return 0


def cmd_audit(args) -> int:
    """Hand-check sheet for the tag extractor + automatic skin-tone agreement."""
    import csv
    import random

    from .extract import skin_agreement

    docs = load_jsonl(_resolve(args.data), args.max_docs)
    agree = skin_agreement(docs)
    print("skin-depth extraction vs reviewers' own skin tone:", json.dumps(agree))
    if agree["text_also_tagged"]:
        n = agree["text_also_tagged"]
        print(f"  exact {agree['exact'] / n:.1%}, within one bucket {(agree['exact'] + agree['adjacent']) / n:.1%} "
              f"(of {n} reviews that state both)")
    tagged, untagged = [], []
    for d in docs:
        (tagged if extract_tags(d.full_text, d.meta) else untagged).append(d)
    rng = random.Random(args.seed)
    half = args.n // 2
    take_t = min(half, len(tagged))
    take_u = min(args.n - take_t, len(untagged))
    take_t = min(args.n - take_u, len(tagged))  # top up from the other group if one is small
    sample = rng.sample(tagged, take_t) + rng.sample(untagged, take_u)
    rng.shuffle(sample)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "text", "extracted_tags", "correct (y/n)", "missed_or_wrong (notes)"])
        for d in sample:
            tags = extract_tags(d.full_text, d.meta)
            summary = "; ".join(f"{c}={'|'.join(sorted(v))}" for c, v in sorted(tags.items())) or "(none)"
            w.writerow([d.id, d.full_text[:700], summary, "", ""])
    print(f"wrote {len(sample)} rows to {args.out}: mark 'correct' y/n. "
          "Rows tagged (none) estimate misses; rows with tags estimate precision.")
    return 0


def cmd_serve(args) -> int:
    from .webapp import create_app

    app = create_app(_engine(args))
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def cmd_prepare_amazon(args) -> int:
    print(json.dumps(prepare_amazon_hair(args.reviews, args.out, args.max_docs, scan_limit=args.scan_limit), indent=2))
    return 0


def cmd_merge(args) -> int:
    print(json.dumps(merge_corpora(args.inputs, args.out), indent=2))
    return 0


def cmd_prepare(args) -> int:
    info = prepare_sephora(args.reviews, args.products, args.out, args.max_docs, args.min_chars, args.scan_limit, hair_share=args.hair_share)
    print(json.dumps(info, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="shadestyle", description="Shade & Style Match search engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="run one query")
    s.add_argument("query")
    s.add_argument("--method", default="hybrid")
    s.add_argument("--tags", action="store_true", help="tag-aware reranking")
    s.add_argument("-k", type=int, default=10)
    _add_data_args(s)
    s.set_defaults(fn=cmd_search)

    t = sub.add_parser("tags", help="show the attributes extracted from a piece of text")
    t.add_argument("text")
    t.set_defaults(fn=cmd_tags)

    e = sub.add_parser("eval", help="compare methods with NDCG/Precision/MRR")
    e.add_argument("--queries", default="data/sample_queries.json")
    e.add_argument("--qrels", default="data/sample_qrels.json")
    e.add_argument("--out", default="results")
    e.add_argument("-k", type=int, default=10)
    e.add_argument("--tag-weight", type=float, default=None)
    _add_data_args(e)
    e.set_defaults(fn=cmd_eval)

    po = sub.add_parser("pool", help="write a blind, pooled CSV of candidates to label")
    po.add_argument("--queries", required=True)
    po.add_argument("--out", default="labels_to_fill.csv")
    po.add_argument("-k", type=int, default=10)
    po.add_argument("--seed", type=int, default=0)
    _add_data_args(po)
    po.set_defaults(fn=cmd_pool)

    i = sub.add_parser("import-labels", help="turn a filled label CSV into qrels.json")
    i.add_argument("--csv", required=True)
    i.add_argument("--out", default="data/qrels.json")
    i.set_defaults(fn=cmd_import)

    au = sub.add_parser("audit-tags", help="measure tag-extraction quality (hand-check sheet + skin-tone agreement)")
    au.add_argument("--n", type=int, default=100)
    au.add_argument("--out", default="tag_audit.csv")
    au.add_argument("--seed", type=int, default=0)
    _add_data_args(au)
    au.set_defaults(fn=cmd_audit)

    sv = sub.add_parser("serve", help="start the web interface")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=5000)
    _add_data_args(sv)
    sv.set_defaults(fn=cmd_serve)

    pr = sub.add_parser("prepare-sephora", help="build corpus.jsonl from the Kaggle Sephora review CSVs")
    pr.add_argument("--reviews", required=True, help="glob, e.g. 'raw/reviews_*.csv'")
    pr.add_argument("--products", default=None, help="product_info.csv (optional)")
    pr.add_argument("--out", default="data/corpus.jsonl")
    pr.add_argument("--max-docs", type=int, default=50000)
    pr.add_argument("--min-chars", type=int, default=60)
    pr.add_argument("--scan-limit", type=int, default=400000)
    pr.add_argument("--hair-share", type=float, default=0.25, help="fraction of the corpus reserved for hair-product reviews")
    pr.set_defaults(fn=cmd_prepare)

    pa = sub.add_parser("prepare-amazon-hair", help="build a hair-review corpus from an Amazon Reviews 2023 file (path or URL, .jsonl or .jsonl.gz)")
    pa.add_argument("--reviews", required=True)
    pa.add_argument("--out", default="data/amazon_hair.jsonl")
    pa.add_argument("--max-docs", type=int, default=15000)
    pa.add_argument("--scan-limit", type=int, default=3000000, help="stop after this many lines")
    pa.set_defaults(fn=cmd_prepare_amazon)

    mg = sub.add_parser("merge", help="combine corpus .jsonl files into one")
    mg.add_argument("--inputs", nargs="+", required=True)
    mg.add_argument("--out", default="data/corpus.jsonl")
    mg.set_defaults(fn=cmd_merge)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
