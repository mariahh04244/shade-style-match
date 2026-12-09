"""Corpus loading and preparation.

Corpus format: JSON Lines, one document per line:

    {"id": "r1", "title": "...", "text": "...", "source": "sephora", "meta": {"skin_tone": "deep"}}

``meta.skin_tone`` (optional) is the reviewer's own stated skin tone and is used as a
high-confidence skin_depth tag.  Anything else in ``meta`` is carried along untouched.
"""
from __future__ import annotations

import glob
import gzip
import io
import json
import random
import re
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


_HAIR_NAME_PATTERN = r"shampoo|conditioner|\bhair\b|\bcurl|scalp|leave-in|edge control|braid|\bcoil"


def prepare_sephora(
    reviews_glob: str,
    products_csv: Optional[str],
    out_path: str,
    max_docs: int = 50000,
    min_chars: int = 60,
    scan_limit: int = 400000,
    in_scope_share: float = 0.7,
    seed: int = 0,
    hair_share: float = 0.25,
) -> dict:
    """Turn the Kaggle 'Sephora Products and Skincare Reviews' CSVs into a corpus.jsonl.

    Reads the review files and joins product names/categories when ``products_csv`` is given.
    Hair-product reviews are rare among the ~1M reviews (skincare dominates), so up to
    ``hair_share`` of the output is reserved for them (a product counts as hair if any category
    contains "hair" or its name looks like a hair product).  Within that quota and within the rest,
    "in scope" reviews (deeper skin or textured hair mentioned) come first; random reviews fill the
    remainder so the search engine has realistic distractors to rank against.
    Column names are matched case-insensitively and missing optional columns are tolerated.
    """
    import pandas as pd

    paths = sorted(glob.glob(reviews_glob))
    if not paths:
        raise FileNotFoundError(f"no files match {reviews_glob!r}")
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    if "review_text" not in df.columns:
        raise ValueError(f"no 'review_text' column; found {list(df.columns)}")
    df = df[df["review_text"].fillna("").str.len() >= min_chars]

    if products_csv:
        prod = pd.read_csv(products_csv, low_memory=False)
        prod.columns = [c.strip().lower() for c in prod.columns]
        keep = [c for c in ("product_id", "product_name", "brand_name", "primary_category", "secondary_category", "tertiary_category") if c in prod.columns]
        if "product_id" in keep and "product_id" in df.columns:
            df = df.merge(prod[keep].drop_duplicates("product_id"), on="product_id", how="left", suffixes=("", "_p"))

    hair_mask = pd.Series(False, index=df.index)
    for c in ("primary_category", "secondary_category", "tertiary_category"):
        if c in df.columns:
            hair_mask |= df[c].fillna("").astype(str).str.contains("hair", case=False)
    if "product_name" in df.columns:
        hair_mask |= df["product_name"].fillna("").astype(str).str.contains(_HAIR_NAME_PATTERN, case=False, regex=True)
    hair_df = df[hair_mask].assign(_hair=True)
    rest = df[~hair_mask]
    if len(rest) > scan_limit:
        rest = rest.sample(n=scan_limit, random_state=seed)
    df = pd.concat([hair_df, rest.assign(_hair=False)], ignore_index=True)

    def col(row, name):
        v = row.get(name)
        return "" if v is None or (isinstance(v, float) and v != v) else str(v)

    buckets = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}  # (is_hair, in_scope)
    for i, row in enumerate(df.to_dict("records")):
        text = col(row, "review_text").replace("\r", " ").strip()
        meta = {k: col(row, k) for k in ("skin_tone", "hair_color", "eye_color", "skin_type", "product_name", "brand_name", "primary_category", "secondary_category", "rating") if col(row, k)}
        doc = {"id": f"sephora-{i}", "title": col(row, "review_title"), "text": text, "source": "sephora-review", "meta": meta}
        scoped = _is_interesting(f"{doc['title']}. {text}", col(row, "skin_tone"))
        buckets[(bool(row.get("_hair")), scoped)].append(doc)

    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    hair_pool = buckets[(True, True)] + buckets[(True, False)]  # in-scope hair reviews first
    chosen_hair = hair_pool[: min(len(hair_pool), int(max_docs * hair_share))]
    remaining = max_docs - len(chosen_hair)
    other_scoped, others = buckets[(False, True)], buckets[(False, False)]
    n_scope = min(len(other_scoped), int(remaining * in_scope_share))
    chosen = chosen_hair + other_scoped[:n_scope] + others[: remaining - n_scope]
    rng.shuffle(chosen)
    write_jsonl(chosen, out_path)
    return {
        "files": len(paths),
        "scanned": len(df),
        "hair_product_reviews_found": len(hair_pool),
        "in_scope_found": len(buckets[(True, True)]) + len(other_scoped),
        "hair_written": len(chosen_hair),
        "written": len(chosen),
        "out": out_path,
    }


_HAIR_WORD_RE = re.compile(r"\bhair\b|\bscalp\b|\bcurls?\b|\bcoils?\b|\bbraids?\b|\bwigs?\b|\bedges\b", re.I)
_TEXTURED_STYLES = {"braids", "knotless", "cornrows", "twists", "twist_out", "braid_out", "locs", "bantu_knots", "wash_and_go", "silk_press", "protective_style"}


def _open_lines(source: str):
    """Yield text lines from a local or http(s) .jsonl / .jsonl.gz, streaming (never loads the whole file)."""
    if source.startswith(("http://", "https://")):
        import urllib.request

        raw = urllib.request.urlopen(source)  # noqa: S310  (user-supplied dataset URL)
    else:
        raw = open(source, "rb")
    stream = gzip.GzipFile(fileobj=raw) if source.endswith(".gz") else raw
    try:
        with io.TextIOWrapper(stream, encoding="utf-8", errors="replace") as text:
            yield from text
    finally:
        raw.close()


def prepare_amazon_hair(
    reviews_source: str,
    out_path: str,
    max_docs: int = 15000,
    min_chars: int = 60,
    scan_limit: int = 3000000,
    textured_share: float = 0.7,
    seed: int = 0,
) -> dict:
    """Build a hair-review corpus from an Amazon Reviews 2023 category file (JSON Lines, optionally .gz).

    Streams the file, stops after ``scan_limit`` lines, keeps reviews that mention hair, and fills up to
    ``textured_share`` of ``max_docs`` with reviews that mention textured hair (type 3/4, porosity,
    braids, twists, locs, wash and go, ...).  Other hair mentions fill the rest as distractors.
    ``reviews_source`` may be a local path or an http(s) URL.
    """
    rng = random.Random(seed)
    textured, others, seen_textured, seen_other = [], [], 0, 0
    scanned = hair_mentions = 0
    lines = _open_lines(reviews_source)
    for n, line in enumerate(lines):
        if n >= scan_limit:
            break
        scanned += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text, title = str(obj.get("text") or "").replace("\r", " ").strip(), str(obj.get("title") or "")
        if len(text) < min_chars or not _HAIR_WORD_RE.search(f"{title} {text}"):
            continue
        hair_mentions += 1
        tags = extract_tags(f"{title}. {text}")
        is_textured = bool(tags.get("hair_type", frozenset()) & {"type4", "type3", "low_porosity", "high_porosity"}) or bool(
            tags.get("style", frozenset()) & _TEXTURED_STYLES
        )
        meta = {k: str(obj[k]) for k in ("rating", "parent_asin", "verified_purchase") if obj.get(k) is not None}
        doc = {"id": f"amazon-{n}", "title": title, "text": text, "source": "amazon-review", "meta": meta}
        if is_textured:
            seen_textured += 1
            if len(textured) < max_docs:
                textured.append(doc)
            else:  # reservoir sampling: every textured review seen so far is equally likely to be kept
                j = rng.randrange(seen_textured)
                if j < max_docs:
                    textured[j] = doc
        else:
            seen_other += 1
            if len(others) < max_docs:
                others.append(doc)
            else:
                j = rng.randrange(seen_other)
                if j < max_docs:
                    others[j] = doc
    lines.close()
    rng.shuffle(textured)
    rng.shuffle(others)
    n_t = min(len(textured), int(max_docs * textured_share))
    chosen = textured[:n_t] + others[: max_docs - n_t]
    if len(chosen) < max_docs:  # not enough distractors: top up with remaining textured reviews
        chosen += textured[n_t: n_t + (max_docs - len(chosen))]
    rng.shuffle(chosen)
    write_jsonl(chosen, out_path)
    return {"scanned_lines": scanned, "hair_mentions": hair_mentions, "textured_found": len(textured),
            "written": len(chosen), "textured_written": min(len(textured), len(chosen)), "out": out_path}


def merge_corpora(inputs: Sequence[str], out_path: str) -> dict:
    """Concatenate several corpus .jsonl files into one (ids must be unique across files)."""
    seen, rows, per_file = set(), [], {}
    for path in inputs:
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj["id"] in seen:
                    raise ValueError(f"duplicate id {obj['id']!r} (file {path})")
                seen.add(obj["id"])
                rows.append(obj)
                count += 1
        per_file[path] = count
    write_jsonl(rows, out_path)
    return {"written": len(rows), "per_file": per_file, "out": out_path}
