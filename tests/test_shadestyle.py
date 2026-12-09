import csv
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shadestyle.evaluate import (
    bootstrap_ci, evaluate_run, import_labels, ndcg_at_k, pool_candidates, precision_at_k,
    reciprocal_rank, write_label_csv, judged_at_k,
)
from shadestyle.extract import extract_tags, tag_match
from shadestyle.indexes import BM25, TermMatrix
from shadestyle.loaders import load_jsonl, merge_corpora, prepare_amazon_hair, prepare_sephora
from shadestyle.preprocess import make_analyzer, stem, tokenize
from shadestyle.search import Doc, SearchEngine, reciprocal_rank_fusion, top_indices

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_corpus.jsonl"


class PreprocessTests(unittest.TestCase):
    def test_hair_codes_survive(self):
        self.assertEqual(make_analyzer()("Hair type 4C and 3b/4a"), ["hair", "type", "4c", "3b", "4a"])

    def test_stemming_groups_variants(self):
        for w in ("braids", "braided", "braiding"):
            self.assertEqual(stem(w), "braid")
        self.assertEqual(stem("lasts"), stem("lasting"))

    def test_negation_is_kept(self):
        self.assertIn("no", make_analyzer()("no white cast"))

    def test_curly_apostrophe(self):
        self.assertEqual(tokenize("doesn’t"), ["doesn't"])


class ExtractTests(unittest.TestCase):
    def test_hair_type_and_group(self):
        t = extract_tags("moisturizing leave-in for 4C hair")
        self.assertEqual(t["hair_type"], {"4c", "type4"})
        self.assertIn("moisture", t["hair_need"])
        self.assertIn("leave_in", t["product"])

    def test_ranges_and_words(self):
        self.assertTrue({"4a", "4b", "4c"} <= extract_tags("styles for 4a-4c")["hair_type"])
        self.assertIn("type4", extract_tags("kinky coily hair")["hair_type"])
        self.assertIn("type4", extract_tags("I have type 4 hair")["hair_type"])

    def test_false_positive_guards(self):
        self.assertNotIn("hair_type", extract_tags("I take 3 a day and 2 a week"))
        self.assertNotIn("skin_depth", extract_tags("a deep conditioner and deep cleansing shampoo"))
        self.assertNotIn("skin_depth", extract_tags("fair price, fair enough"))

    def test_skin_depth(self):
        self.assertEqual(extract_tags("makeup for deep skin")["skin_depth"], {"deep_dark"})
        self.assertEqual(extract_tags("works on medium brown skin")["skin_depth"], {"medium_deep"})

    def test_negation_flips_meaning(self):
        self.assertIn("no_white_cast", extract_tags("sunscreen with no white cast")["shade_fit"])
        self.assertNotIn("white_cast", extract_tags("sunscreen with no white cast")["shade_fit"])
        self.assertIn("white_cast", extract_tags("it leaves a white cast")["shade_fit"])
        self.assertIn("no_oxidation", extract_tags("foundation that doesn't oxidize")["shade_fit"])
        self.assertIn("oxidation", extract_tags("it oxidized and turned orange")["shade_fit"])

    def test_longevity_and_style(self):
        t = extract_tags("knotless braids lasted six weeks")
        self.assertIn("longevity", t["hair_need"])
        self.assertTrue({"braids", "knotless"} <= t["style"])

    def test_skin_false_positive_fixes(self):
        for text in ["love this pale pink lipstick", "I get very dark circles", "wish there were deeper shades and darker shades"]:
            self.assertNotIn("skin_depth", extract_tags(text), text)
        self.assertIn("shade_range", extract_tags("wish there were deeper shades")["shade_fit"])
        self.assertEqual(extract_tags("I have very dark skin")["skin_depth"], {"deep_dark"})
        self.assertEqual(extract_tags("pale skin here")["skin_depth"], {"fair_light"})

    def test_skin_compounds_comparatives_and_brands(self):
        sd = lambda x: extract_tags(x).get("skin_depth")
        self.assertEqual(sd("tinted moisturizer for medium deep skin"), {"medium_deep"})
        self.assertEqual(sd("Medium-Deep Skin Beware"), {"medium_deep"})
        self.assertEqual(sd("I am medium to dark skin"), {"medium_deep"})
        self.assertEqual(sd("no white cast on my darker skin tone"), {"medium_deep"})
        self.assertEqual(sd("foundation for deep skin"), {"deep_dark"})
        self.assertEqual(sd("makeup for dark skin tones"), {"deep_dark"})
        self.assertIsNone(sd("works under my Bobbi Brown Skin foundation"))
        self.assertIsNone(sd("the darker skin spots are lightening"))
        self.assertEqual(sd("works on medium brown skin"), {"medium_deep"})

    def test_profile_overrides_text(self):
        t = extract_tags("works on fair skin", {"skin_tone": "deep"})
        self.assertEqual(t["skin_depth"], {"deep_dark"})
        self.assertEqual(extract_tags("x", {"skin_tone": "fairLight"})["skin_depth"], {"fair_light"})
        self.assertEqual(extract_tags("on deep skin", {"skin_tone": "notSureST"})["skin_depth"], {"deep_dark"})  # unknown value: keep text

    def test_profile_skin_tone(self):
        self.assertEqual(extract_tags("great product", {"skin_tone": "ebony"})["skin_depth"], {"deep_dark"})
        self.assertEqual(extract_tags("great product", {"skin_tone": "lightMedium"})["skin_depth"], {"medium"})

    def test_tag_match_scores(self):
        q = extract_tags("4c hair")
        self.assertEqual(tag_match(q, extract_tags("my 4C coils")), 1.0)
        self.assertEqual(tag_match(q, extract_tags("my 4B coils")), 0.5)  # shares type4 only
        self.assertEqual(tag_match(q, extract_tags("straight hair")), 0.0)
        self.assertEqual(tag_match({}, extract_tags("anything")), 0.0)

    def test_adjacent_skin_depth_half_credit(self):
        q = extract_tags("deep skin")
        self.assertEqual(tag_match(q, extract_tags("deep skin")), 1.0)
        self.assertEqual(tag_match(q, extract_tags("medium brown skin")), 0.5)
        self.assertEqual(tag_match(q, extract_tags("fair skin")), 0.0)


class BM25Tests(unittest.TestCase):
    def test_matches_hand_computation(self):
        docs = [["braid", "braid", "hair"], ["hair", "oil"], ["oil", "oil", "oil", "gel"]]
        tm = TermMatrix(docs)
        bm = BM25(tm, k1=1.2, b=0.75)
        n, df, avgdl = 3, 1, sum(map(len, docs)) / 3
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        tf, dl = 2, 3
        expected = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / avgdl))
        s = bm.scores(["braid"])
        self.assertAlmostEqual(s[0], expected, places=9)
        self.assertEqual(s[1], 0.0)

    def test_unknown_terms_score_zero(self):
        bm = BM25(TermMatrix([["a"], ["b"]]))
        self.assertTrue(np.all(bm.scores(["zzz"]) == 0))


class FusionTests(unittest.TestCase):
    def test_rrf_value_and_order(self):
        f = reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)
        self.assertAlmostEqual(f[1], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(f[3], 1 / 63 + 1 / 61)
        self.assertGreater(f[1], f[3])
        self.assertGreater(f[3], f[2])

    def test_top_indices_ties_by_index(self):
        s = np.array([0.5, 0.9, 0.9, 0.1])
        self.assertEqual(list(top_indices(s, 3)), [1, 2, 0])
        self.assertEqual(len(top_indices(s, 10)), 4)


class MetricTests(unittest.TestCase):
    def test_ndcg_perfect_and_worst(self):
        qrel = {"a": 2, "b": 1}
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "x"], qrel, 3), 1.0)
        self.assertLess(ndcg_at_k(["b", "a"], qrel, 2), 1.0)
        self.assertEqual(ndcg_at_k(["x", "y"], qrel, 2), 0.0)
        self.assertIsNone(ndcg_at_k(["a"], {"a": 0}, 1))

    def test_ndcg_known_value(self):
        qrel = {"a": 2, "b": 1}
        dcg = 1 / math.log2(2) + 2 / math.log2(3)  # ranking b, a
        ideal = 2 / math.log2(2) + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], qrel, 2), dcg / ideal)

    def test_precision_mrr_judged(self):
        qrel = {"a": 1, "b": 0, "c": 2}
        self.assertAlmostEqual(precision_at_k(["a", "b", "c", "x"], qrel, 4), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["b", "x", "c"], qrel), 1 / 3)
        self.assertEqual(reciprocal_rank(["x"], qrel), 0.0)
        self.assertAlmostEqual(judged_at_k(["a", "x", "b", "y"], qrel, 4), 0.5)

    def test_evaluate_skips_queries_without_relevant(self):
        out = evaluate_run({"q1": ["a"], "q2": ["a"]}, {"q1": {"a": 1}, "q2": {"a": 0}}, 1)
        self.assertEqual(list(out), ["q1"])

    def test_bootstrap_contains_mean(self):
        lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8])
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)


def fake_encoder(texts):
    """Deterministic bag-of-characters embedding: enough to exercise the dense code path."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, hash_word(w) % 64] += 1
    return out


def hash_word(w):
    return sum((j + 1) * ord(c) for j, c in enumerate(w))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_jsonl(str(SAMPLE))
        cls.engine = SearchEngine(cls.docs, dense="off")

    def test_loads_sample(self):
        self.assertGreaterEqual(len(self.docs), 40)
        self.assertEqual(len({d.id for d in self.docs}), len(self.docs))

    def test_bm25_finds_obvious_doc(self):
        self.assertEqual(self.engine.ranked_ids("edge control flake 4c", "bm25", 1), ["h06"])

    def test_every_method_runs(self):
        for m in self.engine.methods:
            hits = self.engine.search("protective style for 4c hair", m, 5)
            self.assertTrue(hits, m)
            self.assertEqual([h.rank for h in hits], list(range(1, len(hits) + 1)))

    def test_no_overlap_returns_empty_for_lexical(self):
        self.assertEqual(self.engine.search("zzzzqqq", "bm25"), [])

    def test_tag_rerank_prefers_matching_hair_type(self):
        plain = self.engine.ranked_ids("styles for 4c hair", "bm25", 10)
        tagged = self.engine.ranked_ids("styles for 4c hair", "bm25", 10, use_tags=True, tag_weight=1.0)
        d = {x.id: x for x in self.docs}
        def n4c(ids): return sum("4c" in d[i].tags.get("hair_type", ()) for i in ids[:5])
        self.assertGreaterEqual(n4c(tagged), n4c(plain))

    def test_tags_never_add_documents(self):
        base = set(self.engine.ranked_ids("deep skin foundation", "bm25", 100))
        tagged = set(self.engine.ranked_ids("deep skin foundation", "bm25", 100, use_tags=True))
        self.assertTrue(tagged <= base)

    def test_dense_path_with_injected_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = SearchEngine(self.docs, dense=fake_encoder, dense_cache=os.path.join(tmp, "emb"))
            self.assertIn("dense", eng.methods)
            self.assertIn("hybrid_dense", eng.methods)
            self.assertTrue(eng.search("braids", "dense", 3))
            self.assertTrue(eng.search("braids", "hybrid", 3))
            cached = [f for f in os.listdir(tmp) if f.endswith(".npy")]
            self.assertEqual(len(cached), 1)
            eng2 = SearchEngine(self.docs, dense=lambda t: (_ for _ in ()).throw(AssertionError("cache not used")) if len(t) > 1 else fake_encoder(t), dense_cache=os.path.join(tmp, "emb"))
            self.assertTrue(eng2.search("braids", "dense", 3))

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            self.engine.search("x", "nope")

    def test_tiny_corpus_does_not_crash(self):
        eng = SearchEngine([Doc("a", "braids last"), Doc("b", "foundation shade")], dense="off")
        self.assertEqual(eng.ranked_ids("braids", "bm25", 5), ["a"])
        self.assertNotIn("lsa", eng.methods)


class SampleEvalTests(unittest.TestCase):
    def test_sample_eval_runs_and_methods_beat_nothing(self):
        from shadestyle.evaluate import build_runs, default_configs, load_qrels, load_queries, results_table
        eng = SearchEngine(load_jsonl(str(SAMPLE)), dense="off")
        q, r = load_queries(str(ROOT / "data/sample_queries.json")), load_qrels(str(ROOT / "data/sample_qrels.json"))
        rows = results_table(build_runs(eng, q, default_configs(eng)), r)
        self.assertGreaterEqual(len(rows), 5)
        for row in rows:
            self.assertEqual(row["queries"], 12)
            self.assertGreater(row["ndcg"], 0.3)


class LabelWorkflowTests(unittest.TestCase):
    def test_pool_label_import_roundtrip(self):
        docs = {d.id: d for d in load_jsonl(str(SAMPLE))}
        queries = [{"id": "q1", "text": "4c braids"}]
        runs = {"a": {"q1": ["h03", "h13"]}, "b": {"q1": ["h13", "h20"]}}
        rows = pool_candidates(runs, queries, docs, seed=1)
        self.assertEqual(sorted(r["doc_id"] for r in rows), ["h03", "h13", "h20"])  # union, deduplicated
        self.assertNotIn("method", rows[0])  # blind to method
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "l.csv")
            for r, g in zip(rows, ["2", "1", ""]):
                r["grade"] = g
            write_label_csv(rows, p)
            qrels, n, blank = import_labels(p)
            self.assertEqual((n, blank), (2, 1))
            self.assertEqual(len(qrels["q1"]), 2)
            rows[0]["grade"] = "5"
            write_label_csv(rows, p)
            with self.assertRaises(ValueError):
                import_labels(p)


class LoaderTests(unittest.TestCase):
    def test_bad_line_reports_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "c.jsonl")
            Path(p).write_text('{"id": "1", "text": "ok"}\n{"id": "2"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "c.jsonl:2"):
                load_jsonl(p)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "c.jsonl")
            Path(p).write_text('{"id": "1", "text": "a"}\n{"id": "1", "text": "b"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_jsonl(p)

    def test_hair_product_name_pattern(self):
        import re
        from shadestyle.loaders import _HAIR_NAME_PATTERN as P
        for name in ["Hair Perfume", "Curl Cream", "Leave-In Conditioner", "4A Hair Hydration Dream", "Scalp Serum", "Braid Spray", "Edge Control Gel"]:
            self.assertTrue(re.search(P, name, re.I), name)
        for name in ["Foundation", "Daily Hydrating Cream", "Rapid Dark Spot Serum", "Sunscreen SPF 50"]:
            self.assertFalse(re.search(P, name, re.I), name)

    def test_prepare_sephora_on_synthetic_fixture(self):
        """Fixture mimics the Kaggle layout (reviews_*.csv + product_info.csv); it is test data, not real reviews."""
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(40):
                rows.append({
                    "product_id": f"P{i % 3}", "rating": 5, "review_text": f"Review number {i}. This product works well on my skin and hair, would buy again.",
                    "review_title": f"title {i}", "skin_tone": "deep" if i % 4 == 0 else ("fair" if i % 4 == 1 else ""),
                })
            rows.append({"product_id": "P0", "rating": 4, "review_text": "Great leave-in for my 4C hair, keeps my coils moisturized for days.", "review_title": "4c", "skin_tone": ""})
            rows.append({"product_id": "P1", "rating": 4, "review_text": "short", "review_title": "x", "skin_tone": ""})
            with open(os.path.join(tmp, "reviews_0_250.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            cats = {"P0": "Skincare", "P1": "Makeup", "P2": "Hair"}
            with open(os.path.join(tmp, "product_info.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["product_id", "product_name", "brand_name", "primary_category"])
                w.writeheader()
                for i in range(3):
                    w.writerow({"product_id": f"P{i}", "product_name": f"Prod {i}", "brand_name": "B", "primary_category": cats[f"P{i}"]})
            out = os.path.join(tmp, "corpus.jsonl")
            info = prepare_sephora(os.path.join(tmp, "reviews_*.csv"), os.path.join(tmp, "product_info.csv"), out, max_docs=20, min_chars=30, hair_share=0.5)
            self.assertEqual(info["written"], 20)
            self.assertEqual(info["hair_written"], 10)  # quota honoured
            docs = load_jsonl(out)
            self.assertEqual(len(docs), 20)
            self.assertEqual(sum(d.meta.get("primary_category") == "Hair" for d in docs), 10)
            self.assertTrue(any("4C" in d.text for d in docs))  # in-scope review is prioritised
            self.assertFalse(any(d.text == "short" for d in docs))  # too short is dropped
            self.assertTrue(any(d.meta.get("product_name") == "Prod 0" for d in docs))  # join worked
            SearchEngine(docs, dense="off")  # and the result is searchable
            info0 = prepare_sephora(os.path.join(tmp, "reviews_*.csv"), os.path.join(tmp, "product_info.csv"), out, max_docs=20, min_chars=30, hair_share=0.0)
            self.assertEqual(info0["hair_written"], 0)


class AmazonLoaderTests(unittest.TestCase):
    def _fixture(self, tmp, gz=True):
        import gzip
        rows = []
        for i in range(30):
            rows.append({"rating": 5.0, "title": f"t{i}", "text": f"Great shampoo for my hair number {i}, leaves it soft and shiny every time.", "parent_asin": "B0", "verified_purchase": True})
        for i in range(10):
            rows.append({"rating": 4.0, "title": "4c", "text": f"My 4C coily hair stays moisturized for days with this leave-in, review {i}.", "parent_asin": "B1", "verified_purchase": True})
        rows.append({"rating": 5.0, "title": "face", "text": "Lovely face cream that hydrates my skin all day long without any scent.", "parent_asin": "B2"})
        rows.append({"rating": 5.0, "title": "short", "text": "hair", "parent_asin": "B3"})
        path = os.path.join(tmp, "All_Beauty.jsonl" + (".gz" if gz else ""))
        data = "\n".join(json.dumps(r) for r in rows) + "\nnot json\n"
        if gz:
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(data)
        else:
            Path(path).write_text(data, encoding="utf-8")
        return path

    def test_prepare_amazon_hair_prioritises_textured(self):
        with tempfile.TemporaryDirectory() as tmp:
            for gz in (True, False):
                src = self._fixture(tmp, gz)
                out = os.path.join(tmp, f"hair{gz}.jsonl")
                info = prepare_amazon_hair(src, out, max_docs=20, min_chars=40, textured_share=0.5)
                self.assertEqual(info["hair_mentions"], 40)   # face cream and the too-short row are excluded
                self.assertEqual(info["textured_found"], 10)
                self.assertEqual(info["written"], 20)
                docs = load_jsonl(out)
                self.assertEqual(sum("4C" in d.text for d in docs), 10)  # all textured reviews kept
                self.assertTrue(all(d.source == "amazon-review" for d in docs))
                self.assertFalse(any("face cream" in d.text for d in docs))

    def test_reservoir_is_uniform_when_overflowing(self):
        """With 200 textured reviews and room for 20, each should be kept about 10% of the time."""
        import collections
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "r.jsonl")
            rows = [{"title": "t", "text": f"My 4C coily hair stays moisturized, review {i}, really works well.", "rating": 5} for i in range(200)]
            Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            kept = collections.Counter()
            trials = 150
            for seed in range(trials):
                out = os.path.join(tmp, "o.jsonl")
                prepare_amazon_hair(path, out, max_docs=20, min_chars=30, textured_share=1.0, seed=seed)
                kept.update(d.id for d in load_jsonl(out))
            first, last = sum(kept[f"amazon-{i}"] for i in range(20)), sum(kept[f"amazon-{i}"] for i in range(180, 200))
            expected = trials * 20 * 0.1  # 300
            self.assertLess(abs(first - expected), 90)   # early and late rows are kept at similar rates
            self.assertLess(abs(last - expected), 90)

    def test_scan_limit_stops_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._fixture(tmp, False)
            info = prepare_amazon_hair(src, os.path.join(tmp, "o.jsonl"), max_docs=50, min_chars=40, scan_limit=5)
            self.assertEqual(info["scanned_lines"], 5)

    def test_merge_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (os.path.join(tmp, n) for n in ("a.jsonl", "b.jsonl", "c.jsonl"))
            Path(a).write_text('{"id": "a1", "text": "x"}\n', encoding="utf-8")
            Path(b).write_text('{"id": "b1", "text": "y"}\n{"id": "b2", "text": "z"}\n', encoding="utf-8")
            Path(c).write_text('{"id": "a1", "text": "dup"}\n', encoding="utf-8")
            out = os.path.join(tmp, "m.jsonl")
            self.assertEqual(merge_corpora([a, b], out)["written"], 3)
            self.assertEqual(len(load_jsonl(out)), 3)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                merge_corpora([a, c], out)

    def test_cli_prepare_amazon_and_merge(self):
        import contextlib, io
        from shadestyle.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            src = self._fixture(tmp, True)
            hair = os.path.join(tmp, "hair.jsonl"); merged = os.path.join(tmp, "m.jsonl")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["prepare-amazon-hair", "--reviews", src, "--out", hair, "--max-docs", "15"]), 0)
                self.assertEqual(main(["merge", "--inputs", str(SAMPLE), hair, "--out", merged]), 0)
            self.assertEqual(len(load_jsonl(merged)), 50 + len(load_jsonl(hair)))


class WebAppTests(unittest.TestCase):
    def test_pages_and_api(self):
        from shadestyle.webapp import create_app
        app = create_app(SearchEngine(load_jsonl(str(SAMPLE)), dense="off"))
        c = app.test_client()
        self.assertEqual(c.get("/health").get_json()["status"], "ok")
        page = c.get("/?q=edge+control+for+4c+hair&method=bm25&tags=1")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Edge control that does not flake", page.data)
        self.assertIn(b"hair_type: 4c", page.data)
        api = c.get("/api/search?q=sunscreen+no+white+cast&method=bm25&k=3").get_json()
        self.assertEqual(api["results"][0]["id"], "m04")
        self.assertEqual(c.get("/api/search").status_code, 400)
        self.assertEqual(c.get("/api/search?q=x&method=bogus").status_code, 400)

    def test_html_is_escaped(self):
        from shadestyle.webapp import create_app
        app = create_app(SearchEngine([Doc("a", "braids <script>alert(1)</script>", "t"), Doc("b", "oil")], dense="off"))
        html = app.test_client().get("/?q=braids&method=bm25").data
        self.assertNotIn(b"<script>alert(1)", html)


class CliTests(unittest.TestCase):
    def test_cli_search_eval_pool_import(self):
        import contextlib, io
        from shadestyle.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            def run(*a):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                    rc = main(list(a))
                return rc, buf.getvalue()
            data = str(SAMPLE)
            rc, out = run("search", "edge control 4c", "--data", data, "--method", "bm25", "-k", "2")
            self.assertEqual(rc, 0); self.assertIn("h06", out)
            rc, out = run("tags", "no white cast on deep skin")
            self.assertIn("no_white_cast", out)
            rc, out = run("eval", "--data", data, "--queries", str(ROOT / "data/sample_queries.json"), "--qrels", str(ROOT / "data/sample_qrels.json"), "--out", tmp)
            self.assertEqual(rc, 0); self.assertTrue(os.path.exists(os.path.join(tmp, "eval_table.md")))
            lab = os.path.join(tmp, "l.csv")
            rc, out = run("pool", "--data", data, "--queries", str(ROOT / "data/sample_queries.json"), "--out", lab)
            self.assertEqual(rc, 0)
            with open(lab, encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            for r in rows: r["grade"] = "1"
            write_label_csv(rows, lab)
            q = os.path.join(tmp, "qrels.json")
            rc, out = run("import-labels", "--csv", lab, "--out", q)
            with open(q, encoding="utf-8") as f:
                self.assertEqual(rc, 0); self.assertEqual(len(json.load(f)), 12)


class AuditTests(unittest.TestCase):
    def test_skin_agreement_counts(self):
        from shadestyle.extract import skin_agreement
        docs = [
            Doc("1", "great on my deep skin", meta={"skin_tone": "deep"}),        # exact
            Doc("2", "works on medium brown skin", meta={"skin_tone": "deep"}),   # adjacent
            Doc("3", "I have fair skin", meta={"skin_tone": "deep"}),             # disagree
            Doc("4", "no skin words here", meta={"skin_tone": "deep"}),           # profile only
            Doc("5", "deep skin", meta={}),                                       # no profile
        ]
        a = skin_agreement(docs)
        self.assertEqual(a, {"profile_docs": 4, "text_also_tagged": 3, "exact": 1, "adjacent": 1, "disagree": 1})

    def test_audit_cli_writes_sheet(self):
        import contextlib, io
        from shadestyle.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "a.csv")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["audit-tags", "--data", str(SAMPLE), "--n", "10", "--out", out])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 11)
            self.assertIn("exact", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
