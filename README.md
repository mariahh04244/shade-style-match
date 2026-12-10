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
## Using real data (reproducing the reported results)

Requires Python 3.10+. The reported results use two public datasets; neither is
redistributed here (check each dataset's terms before reuse).

1. **Sephora reviews.** Download the Kaggle dataset "Sephora Products and Skincare
   Reviews" and put `reviews_*.csv` and `product_info.csv` in `raw/`.
2. **Amazon beauty reviews (hair).** Amazon Reviews 2023, All_Beauty
   (McAuley Lab, UCSD). Either stream it directly or download the `.jsonl.gz`
   into `raw/` and pass that path.

```bash
python -m shadestyle prepare-sephora --reviews "raw/reviews_*.csv" --products raw/product_info.csv \
       --out data/corpus.jsonl --max-docs 50000
python -m shadestyle prepare-amazon-hair \
       --reviews "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz" \
       --out data/amazon_hair.jsonl --max-docs 15000
python -m shadestyle merge --inputs data/corpus.jsonl data/amazon_hair.jsonl --out data/corpus_all.jsonl

python -m shadestyle serve --data data/corpus_all.jsonl --port 5057
python -m shadestyle eval --data data/corpus_all.jsonl --queries data/queries.json \
       --qrels data/qrels.json --out results/real_run
```

The queries (`data/queries.json`) and relevance labels (`data/qrels.json`) used in the
report are included. Final tables are in `results/final/` (`python scripts/analyze.py`).

Reviewer-reported `skin_tone` (Sephora) is used as a high-confidence skin-depth tag.
Any other corpus works too: provide a JSON Lines file with
`{"id", "text", "title"?, "source"?, "meta"?}` per line.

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

Corpus: 50,000 Sephora skincare reviews plus 15,000 Amazon beauty reviews sampled
for textured-hair language (65,000 documents). Queries: 27 (28 written; 1 dropped
because fewer than 3 documents were judged relevant). Graded relevance 0/1/2,
pooled from all methods. Metric: NDCG@10 with 95% bootstrap CIs over queries.

| Method | NDCG@10 (95% CI) | P@10 | MRR |
|---|---|---|---|
| BM25 | 0.703 (0.631-0.764) | 0.793 | 0.931 |
| TF-IDF | 0.571 (0.495-0.641) | 0.685 | 0.912 |
| LSA (100d) | 0.296 (0.195-0.413) | 0.356 | 0.577 |
| Hybrid (BM25 + LSA, RRF) | 0.522 (0.451-0.591) | 0.585 | 0.806 |
| BM25 + tag rerank | 0.743 (0.680-0.806) | 0.774 | 0.920 |
| Hybrid + tag rerank | 0.693 (0.614-0.763) | 0.733 | 0.926 |

Full per-query scores, group breakdowns and paired comparisons are in `results/final/`.

### Findings
- BM25 is the strongest single retriever (paired gains over TF-IDF +0.132 and over
  LSA +0.407, CIs exclude zero).
- Tag-aware reranking improves BM25 by +0.041 NDCG (paired 95% CI -0.012 to +0.092;
  better on 18 of 27 queries), which is not statistically conclusive. It improves
  the hybrid by +0.171 (CI +0.105 to +0.232).
- Tags help most when the query's attribute separates good from bad results
  (eye cream for deep skin, +0.31; hyperpigmentation serum for deep skin, +0.19).
  They hurt when product type decides relevance: for "co-wash for dry 4c hair"
  (-0.30), the boost for 4c matches pushed 4c reviews of henna, butters and
  other non-co-wash products above genuine co-wash reviews.
- Fusing BM25 with LSA lowers quality (0.522 vs 0.703); LSA is weak on this corpus.
- Sensitivity: lowering the tag weight from 0.5 to 0.2 leaves BM25+tags nearly
  unchanged (NDCG@10 0.739 vs 0.735, 28 queries). Hybrid+tags falls from 0.704 to
  0.628, but 7% of its top-10 documents were unjudged at the lower weight
  (judged@10 = 0.93), so that figure is understated. The main table keeps the
  default weight of 0.5, which was fixed before any labels existed.

### Tag extraction audit
Reviewer-entered skin tone vs text-derived skin depth, before and after fixing
false positives: agreement within one bucket 66.1% -> 74.9%; exact agreement
48.4% -> 43.9% (a deliberate trade-off toward fewer false "deep" tags).

## Limitations
- 50% of Relevance labels were assigned by an AI assistant (Claude) using the rubric however peer reaviewd and 50% were labeled by an actual human who has a coarse her type and dark skin 
  This differs from the original plan of hand labeling.
- The tag reranker uses the same attributes (hair type, skin depth) emphasized in
  the labeling rubric, so its gain may be overstated.
- Candidates were pooled from these methods only, so judged@10 is 1.00 for them;
  methods outside the pool are penalized for unjudged documents.
- Sephora data is skincare-focused, so hair queries rely on Amazon reviews. Skin
  tone is self-reported on Sephora only; skin tones and hair types are imbalanced.
- Attribute extraction is regex-based and can miss or misread attributes.
- Queries were adjusted to match corpus coverage, not method performance.
- Dense sentence-transformer embeddings were not evaluated; "semantic" here means LSA.

### Labeling rubric
2 = right product type, reviewer's hair/skin fits the query, and the review is useful;
1 = partly relevant (right product but adjacent or unclear fit); 0 = wrong product
type, wrong hair/skin, or not useful. Judged from review text only.

## Data and credits
Sephora Products and Skincare Reviews (Kaggle) and Amazon Reviews 2023, All_Beauty
(McAuley Lab, UCSD). Raw data and built corpus files are not included in this
repository; see "Build the corpus" above to recreate them.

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
