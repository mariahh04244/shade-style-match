"""Corpus loading and preparation.

Corpus format: JSON Lines, one document per line:

    {"id": "r1", "title": "...", "text": "...", "source": "sephora", "meta": {"skin_tone": "deep"}}

``meta.skin_tone`` (optional) is the reviewer's own stated skin tone and is used as a
high-confidence skin_depth tag.  Anything else in ``meta`` is carried along untouched.
"""
from __future__ import annotations

import glob
import json
import random
from pathlib import Path
from typing import List, Optional, Sequence

from .extract import extract_tags
from .search import Doc


def load_jsonl(path: str, max_docs: Optional[int] = None) -> List[Doc]:
    docs: List[Doc] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                docs.append(
                    Doc(
                        id=str(obj["id"]),
                        text=str(obj["text"]),
                        title=str(obj.get("title") or ""),
                        source=str(obj.get("source") or ""),
                        meta=dict(obj.get("meta") or {}),
                    )
                )
            except (KeyError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{lineno}: bad document line ({e})") from e
            if max_docs and len(docs) >= max_docs:
                break
    ids = [d.id for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate document ids")
    return docs


def write_jsonl(docs: Sequence[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def _is_interesting(text: str, skin_tone: str) -> bool:
    """A review is 'in scope' if the reviewer or the prose points to deeper skin or textured hair."""
    tags = extract_tags(text, {"skin_tone": skin_tone})
    if "hair_type" in tags and tags["hair_type"] & {"type4", "type3", "low_porosity", "high_porosity"}:
        return True
    if tags.get("skin_depth", frozenset()) & {"deep_dark", "medium_deep"}:
        return True
    return bool(tags.get("shade_fit", frozenset()) & {"white_cast", "no_white_cast", "oxidation", "no_oxidation"})


def prepare_sephora(
    reviews_glob: str,
    products_csv: Optional[str],
    out_path: str,
    max_docs: int = 50000,
    min_chars: int = 60,
    scan_limit: int = 400000,
    in_scope_share: float = 0.7,
    seed: int = 0,
) -> dict:
    """Turn the Kaggle 'Sephora Products and Skincare Reviews' CSVs into a corpus.jsonl.

    Reads the review files, joins product names/categories when ``products_csv`` is given,
    then samples at most ``max_docs`` reviews: up to ``in_scope_share`` of them are
    "in scope" (deeper skin or textured hair mentioned) and the rest are random other
    reviews, so the search engine has realistic distractors to rank against.
    Column names are matched case-insensitively and missing optional columns are tolerated.
    """
    import pandas as pd

    paths = sorted(glob.glob(reviews_glob))
    if not paths:
        raise FileNotFoundError(f"no files match {reviews_glob!r}")
    frames = [pd.read_csv(p, low_memory=False) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    if "review_text" not in df.columns:
        raise ValueError(f"no 'review_text' column; found {list(df.columns)}")

    df = df[df["review_text"].fillna("").str.len() >= min_chars]
    if len(df) > scan_limit:
        df = df.sample(n=scan_limit, random_state=seed)

    if products_csv:
        prod = pd.read_csv(products_csv, low_memory=False)
        prod.columns = [c.strip().lower() for c in prod.columns]
        keep = [c for c in ("product_id", "product_name", "brand_name", "primary_category", "secondary_category", "tertiary_category") if c in prod.columns]
        if "product_id" in keep and "product_id" in df.columns:
            df = df.merge(prod[keep].drop_duplicates("product_id"), on="product_id", how="left", suffixes=("", "_p"))

    def col(row, name):
        v = row.get(name)
        return "" if v is None or (isinstance(v, float) and v != v) else str(v)

    scoped, others = [], []
    for i, row in enumerate(df.to_dict("records")):
        text = col(row, "review_text").replace("\r", " ").strip()
        skin = col(row, "skin_tone")
        meta = {k: col(row, k) for k in ("skin_tone", "hair_color", "eye_color", "skin_type", "product_name", "brand_name", "primary_category", "secondary_category", "rating") if col(row, k)}
        doc = {
            "id": f"sephora-{i}",
            "title": col(row, "review_title"),
            "text": text,
            "source": "sephora-review",
            "meta": meta,
        }
        (scoped if _is_interesting(f"{doc['title']}. {text}", skin) else others).append(doc)

    rng = random.Random(seed)
    rng.shuffle(scoped)
    rng.shuffle(others)
    n_scope = min(len(scoped), int(max_docs * in_scope_share))
    chosen = scoped[:n_scope] + others[: max_docs - n_scope]
    rng.shuffle(chosen)
    write_jsonl(chosen, out_path)
    return {"files": len(paths), "scanned": len(df), "in_scope_found": len(scoped), "written": len(chosen), "out": out_path}
