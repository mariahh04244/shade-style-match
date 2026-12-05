# Shade & Style Match: an inclusive beauty search engine

CS410 Text Information Systems, Fall 2026 course project.

Searching the web for hairstyles and makeup that work for **4B/4C hair** and **deeper skin tones** is
frustrating. Generic search ranks by keywords and popularity, and the details that decide whether a
result is useful ("lasts two weeks", "no white cast", "works on low-porosity 4B") are buried in the
way people describe their own experience in a review or tutorial. Retailer tools such as shade
finders only cover their own catalogue.

**Shade & Style Match** is a search engine over beauty reviews and hair/makeup text that:

1. retrieves with classic lexical models (BM25, TF-IDF) and semantic models (LSA, optional neural embeddings), and fuses them (hybrid);
2. **extracts attributes from free text**: hair type (3A-4C, porosity), skin depth, undertone, practical needs (moisture, longevity, low maintenance, scalp comfort), style, product type, and shade-fit signals (white cast, oxidation) with negation handled;
3. **re-ranks** results by how well those attributes fit what the searcher asked for;
4. ships a reproducible **evaluation workflow** (blind pooled relevance labelling, NDCG / Precision / MRR with bootstrap confidence intervals) to compare every method.

## Quick start (works offline with the bundled sample corpus)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m shadestyle search "protective style for 4c hair that lasts weeks" --tags
python -m shadestyle tags "foundation for deep skin that does not oxidize"
python -m shadestyle serve            # web UI at http://127.0.0.1:5000
python -m unittest discover -s tests -t .      # unit and integration tests
```

`data/sample_corpus.jsonl` is a small hand-written corpus (50 short reviews) included so the software
runs without downloads. It is for smoke tests and demos only, not for reported results. Use real data
for evaluation (next section).

## Using real data (Sephora reviews)

1. Download the Kaggle dataset **"Sephora Products and Skincare Reviews"** (free Kaggle account; check the dataset page for its licence/terms). Put the `reviews_*.csv` files and `product_info.csv` in `raw/`.
2. Build a corpus (samples up to 50,000 reviews, mostly those mentioning textured hair or deeper skin, plus random distractors so ranking is realistic):

```bash
python -m shadestyle prepare-sephora --reviews "raw/reviews_*.csv" --products raw/product_info.csv \
       --out data/corpus.jsonl --max-docs 50000
python -m shadestyle serve --data data/corpus.jsonl
```

Reviewer-reported `skin_tone` (when the file has that column) is used as a high-confidence skin-depth tag;
missing columns are tolerated. Any other corpus works too: provide a JSON Lines file with
`{"id", "text", "title"?, "source"?, "meta"?}` per line (hairstyle tutorials, forum posts, blog text you are allowed to use).

### Optional: neural embeddings

```bash
pip install sentence-transformers
python -m shadestyle search "..." --data data/corpus.jsonl --dense-cache data/emb
```

If `sentence-transformers` is installed it is detected automatically and enables the `dense` and
`hybrid_dense` methods (model `all-MiniLM-L6-v2`; downloaded on first use). Document embeddings are
cached to `data/emb.<hash>.npy`. `hybrid` automatically uses dense when available, otherwise LSA.
Use `--no-dense` to switch it off.

## Evaluation workflow

Relevance grades: **2** = highly relevant (right topic *and* fits the hair type / skin tone / need in the query),
**1** = partly relevant (right topic, but the fit is partial or unstated), **0** = not relevant.

```bash
# 1. write ~25-40 realistic queries in data/queries.json: [{"id": "q01", "text": "..."}, ...]
# 2. pool the top-10 of every method into one shuffled CSV (labelling is blind to the method)
python -m shadestyle pool --data data/corpus.jsonl --queries data/queries.json --out labels_to_fill.csv
# 3. fill the grade column (0/1/2) in a spreadsheet, then import
python -m shadestyle import-labels --csv labels_to_fill.csv --out data/qrels.json
# 4. compare all methods
python -m shadestyle eval --data data/corpus.jsonl --queries data/queries.json --qrels data/qrels.json --out results
# 5. measure the tag extractor (hand-check sheet + agreement with reviewers' own skin tone)
python -m shadestyle audit-tags --data data/corpus.jsonl --n 100 --out tag_audit.csv
```

`eval` reports, per method: NDCG@10 with a 95% bootstrap CI over queries, Precision@10, MRR, and
`judged@10` (share of each top-10 that was actually judged; unjudged documents count as non-relevant).
Methods: `bm25`, `tfidf`, `lsa`, `dense`\*, `hybrid`, and `bm25+tags`, `hybrid+tags` (\*if available).
The tag-rerank weight can be varied with `--tag-weight`.

`data/sample_queries.json` and `data/sample_qrels.json` demonstrate the file formats;
`results/sample_run/` is the output of that demo run. Because the sample corpus and its labels were written
together, those numbers are only a pipeline check and say nothing about real performance.

## Results

> Replace this section with your real results after running the workflow on `data/corpus.jsonl`:
> the `results/eval_table.md` table, the audit numbers, 2-3 failure cases, and a short discussion.

## How it works

```
corpus.jsonl -> loaders -> Doc(text, meta) --extract_tags--> doc tags
                               |
            preprocess (tokenize, stop words, light stemmer)
                               |
                          TermMatrix (sparse tf)
                 +-------------+--------------+
               BM25          TF-IDF -> LSA   (optional) sentence embeddings
                 +-------------+--------------+
                     RRF fusion  ->  tag-aware rerank  ->  CLI / web UI / evaluation
```

| Module | Responsibility |
|---|---|
| `shadestyle/preprocess.py` | Tokenizer that preserves hair codes (`4c`), stop words that keep negations, light stemmer |
| `shadestyle/extract.py` | Rule-based attribute extraction, negation handling, `tag_match` scoring, skin-tone agreement check |
| `shadestyle/indexes.py` | `TermMatrix`, `BM25`, `TfidfVSM`, `LSA`, `DenseRetriever` (embedding cache keyed by corpus hash) |
| `shadestyle/search.py` | `SearchEngine`: method dispatch, reciprocal rank fusion, tag reranking |
| `shadestyle/evaluate.py` | NDCG/Precision/MRR, bootstrap CI, blind pooling, label import |
| `shadestyle/loaders.py` | JSONL I/O and the Sephora corpus builder |
| `shadestyle/cli.py`, `webapp.py` | Command line and Flask interface (`/`, `/api/search`, `/health`) |

**BM25** (Lucene-style, non-negative IDF), `k1 = 1.2`, `b = 0.75`:
`score(q,d) = sum_t idf(t) * tf * (k1+1) / (tf + k1 * (1 - b + b*|d|/avgdl))`, `idf(t) = ln(1 + (N - df + 0.5)/(df + 0.5))`.
Implemented from scratch on a sparse matrix; a unit test checks it against a hand computation.

**TF-IDF** uses sublinear tf (`1 + ln tf`), smoothed idf and cosine similarity. **LSA** is a truncated SVD (100 dimensions) of
the TF-IDF matrix; queries are folded into the same space, so related words ("dry"/"brittle", "ashy"/"chalky") can match
without sharing a term. **Hybrid** fuses the BM25 and semantic rankings with reciprocal rank fusion, `sum 1/(60 + rank)`.

**Attribute extraction and tag-aware rerank.** Documents and queries are parsed with the same rules. Hair codes
(`4a`-`4c`, ranges such as `4a-4c`) also yield group labels (`type4`), so a 4B document earns half credit for a 4C query.
Skin depth is ordered (`fair_light < medium < tan_olive < medium_deep < deep_dark`); an adjacent bucket earns half credit.
"White cast" vs "no white cast" and "oxidizes" vs "doesn't oxidize" are separated by a negation window.
For the top 100 candidates: `final = score / max_score + w * tag_match(query, doc)` with `w = 0.5` by default and
`tag_match` a weighted fraction of the query's attribute labels the document satisfies. Tag reranking reorders
the candidate pool and never adds documents the base method did not retrieve.

## Limitations

* Extraction is regex based. It misses unusual phrasing and can be fooled by context (a reviewer describing someone else's hair). Use `audit-tags` to measure it on your corpus.
* Sephora reviews are product reviews: they cover hair-care products and makeup well, and hairstyle tutorials poorly. Add your own hairstyle text via the JSONL format if hairstyles matter to you.
* Skin tone and hair type are self-reported and imbalanced in review data; results reflect who wrote reviews.
* LSA is a weaker semantic model than neural embeddings; install `sentence-transformers` for the stronger `dense` and `hybrid_dense` methods.
* With about 25-40 queries, differences between methods are often within the confidence intervals; read the CI column before drawing conclusions.

## Layout

```
shadestyle/   package (see table above)      tests/    unit and integration tests
data/         sample corpus, queries, qrels  docs/     finish checklist and video script
results/      evaluation outputs             requirements.txt
```
