"""Evaluation: metrics, pooled relevance labelling, and a method-comparison table.

Relevance grades:  0 = not relevant,  1 = partly relevant,  2 = highly relevant.
Unjudged documents count as not relevant (standard TREC practice); ``judged@k`` reports
how much of each top-k list was actually judged so that you can see how far to trust a number.

Metrics (per query, then averaged over queries that have at least one relevant document)
  NDCG@k       DCG with linear gains = grade / log2(rank + 1), divided by the ideal DCG
  Precision@k  fraction of the top k with grade >= 1
  MRR          1 / rank of the first document with grade >= 1
"""
from __future__ import annotations

import csv
import json
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Qrels = Dict[str, Dict[str, int]]
Run = Dict[str, List[str]]


def dcg(grades: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked: Sequence[str], qrel: Dict[str, int], k: int = 10) -> Optional[float]:
    ideal = dcg(sorted(qrel.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([qrel.get(d, 0) for d in ranked[:k]]) / ideal


def precision_at_k(ranked: Sequence[str], qrel: Dict[str, int], k: int = 10) -> float:
    return sum(1 for d in ranked[:k] if qrel.get(d, 0) >= 1) / k


def reciprocal_rank(ranked: Sequence[str], qrel: Dict[str, int]) -> float:
    for i, d in enumerate(ranked, start=1):
        if qrel.get(d, 0) >= 1:
            return 1.0 / i
    return 0.0


def judged_at_k(ranked: Sequence[str], qrel: Dict[str, int], k: int = 10) -> float:
    return sum(1 for d in ranked[:k] if d in qrel) / k


def evaluate_run(run: Run, qrels: Qrels, k: int = 10) -> Dict[str, Dict[str, float]]:
    """Per-query metrics for queries that have at least one relevant (grade >= 1) judgment."""
    out = {}
    for qid, qrel in qrels.items():
        if qid not in run or not any(g >= 1 for g in qrel.values()):
            continue
        ranked = run[qid]
        out[qid] = {
            "ndcg": ndcg_at_k(ranked, qrel, k),
            "precision": precision_at_k(ranked, qrel, k),
            "mrr": reciprocal_rank(ranked, qrel),
            "judged": judged_at_k(ranked, qrel, k),
        }
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean (resampling queries)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(per_query: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    if not per_query:
        return {}
    cols = {m: [q[m] for q in per_query.values()] for m in ("ndcg", "precision", "mrr", "judged")}
    lo, hi = bootstrap_ci(cols["ndcg"])
    return {
        "queries": len(per_query),
        "ndcg": float(np.mean(cols["ndcg"])),
        "ndcg_lo": lo,
        "ndcg_hi": hi,
        "precision": float(np.mean(cols["precision"])),
        "mrr": float(np.mean(cols["mrr"])),
        "judged": float(np.mean(cols["judged"])),
    }


def config_name(method: str, use_tags: bool) -> str:
    return f"{method}+tags" if use_tags else method


def build_runs(engine, queries: Sequence[dict], configs: Sequence[Tuple[str, bool]], k: int = 10, tag_weight: Optional[float] = None) -> Dict[str, Run]:
    """Run every (method, use_tags) config over every query: {config_name: {qid: [doc_id, ...]}}."""
    runs: Dict[str, Run] = {}
    for method, use_tags in configs:
        runs[config_name(method, use_tags)] = {
            q["id"]: engine.ranked_ids(q["text"], method, k, use_tags, tag_weight) for q in queries
        }
    return runs


def default_configs(engine) -> List[Tuple[str, bool]]:
    cfgs: List[Tuple[str, bool]] = [("bm25", False), ("tfidf", False)]
    if engine.lsa:
        cfgs.append(("lsa", False))
    if engine.dense:
        cfgs.append(("dense", False))
    cfgs.append(("hybrid", False))
    cfgs += [("bm25", True), ("hybrid", True)]
    return cfgs


def results_table(runs: Dict[str, Run], qrels: Qrels, k: int = 10) -> List[dict]:
    rows = []
    for name, run in runs.items():
        s = summarize(evaluate_run(run, qrels, k))
        if s:
            rows.append({"method": name, **s})
    return rows


def format_markdown(rows: List[dict], k: int = 10) -> str:
    head = f"| Method | NDCG@{k} (95% CI) | Precision@{k} | MRR | judged@{k} | queries |\n|---|---|---|---|---|---|\n"
    body = "".join(
        f"| {r['method']} | {r['ndcg']:.3f} ({r['ndcg_lo']:.3f}-{r['ndcg_hi']:.3f}) | {r['precision']:.3f} | {r['mrr']:.3f} | {r['judged']:.2f} | {r['queries']} |\n"
        for r in rows
    )
    return head + body


# ------------------------------------------------------------- pooled labelling
LABEL_FIELDS = ["qid", "query", "doc_id", "grade", "title", "text", "profile_skin_tone"]


def pool_candidates(runs: Dict[str, Run], queries: Sequence[dict], docs_by_id: dict, seed: int = 0) -> List[dict]:
    """Union of every method's top-k per query, shuffled so labelling is blind to the method."""
    rng = random.Random(seed)
    rows = []
    for q in queries:
        pooled = []
        for run in runs.values():
            for d in run.get(q["id"], []):
                if d not in pooled:
                    pooled.append(d)
        rng.shuffle(pooled)
        for d in pooled:
            doc = docs_by_id[d]
            rows.append(
                {
                    "qid": q["id"],
                    "query": q["text"],
                    "doc_id": d,
                    "grade": "",
                    "title": doc.title,
                    "text": doc.text.replace("\n", " ")[:600],
                    "profile_skin_tone": doc.meta.get("skin_tone", ""),
                }
            )
    return rows


def write_label_csv(rows: Iterable[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        w.writerows(rows)


def import_labels(path: str) -> Tuple[Qrels, int, int]:
    """Read a labelled CSV -> (qrels, n_labelled, n_blank). Grades must be 0, 1 or 2."""
    qrels: Qrels = {}
    labelled = blank = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            g = (row.get("grade") or "").strip()
            if g == "":
                blank += 1
                continue
            if g not in ("0", "1", "2"):
                raise ValueError(f"line {i}: grade must be 0, 1 or 2 (got {g!r})")
            qrels.setdefault(row["qid"], {})[row["doc_id"]] = int(g)
            labelled += 1
    return qrels, labelled, blank


def load_queries(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        qs = json.load(f)
    for q in qs:
        if "id" not in q or "text" not in q:
            raise ValueError("each query needs 'id' and 'text'")
    return qs


def load_qrels(path: str) -> Qrels:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {qid: {d: int(g) for d, g in rel.items()} for qid, rel in raw.items()}
