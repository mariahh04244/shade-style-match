# Finish checklist: from today (Sat Dec 5) to submission

The course page says code, documentation and the tutorial video are due **Thursday, Dec 10 (Reading Day)**.
Plan for the 10th unless your course site says the 11th. Confirm solo-team approval with the instructor or a TA if you have not.

## What is already done
Search engine (BM25, TF-IDF, LSA, optional dense, hybrid, tag-aware rerank), web UI, CLI, evaluation + labelling tools,
README, 41 passing tests. What remains needs **you**: real data, your own relevance labels, your results, the video, and the submission.

## Day by day

**Sat Dec 5 (about 1 h): get it running and on GitHub**
- [ ] Unzip, create a venv, `pip install -r requirements.txt`, run `python -m unittest discover -s tests -t .`
- [ ] Create a **public** GitHub repo, push everything (`git init`, `git add .`, `git commit`, `git remote add origin ...`, `git push -u origin main`)
- [ ] Download the Kaggle dataset "Sephora Products and Skincare Reviews" into `raw/` (needs a Kaggle login)
- [ ] Run `python -m shadestyle serve` and try the UI on the sample corpus

**Sun Dec 6 (about 2 h): real corpus**
- [ ] `prepare-sephora` (README, "Using real data"). Open `data/corpus.jsonl`; if no column or very few reviews came through, check the file's headers (`head -1 raw/reviews_0_250.csv`) and tell me what they are
- [ ] `serve --data data/corpus.jsonl`; try 10 searches you actually care about
- [ ] Optional but recommended: `pip install sentence-transformers`, rerun with `--dense-cache data/emb` (first run embeds 50k reviews; it can take 10+ minutes on a laptop CPU). **Run `dense` at least once on your machine**; it was only tested with a stand-in encoder
- [ ] Write **25-30 queries** in `data/queries.json` (use your own: hair for 4B/4C, shade matching, longevity, moisture, scalp). Mix easy and hard

**Mon Dec 7 (about 2-3 h): labelling**
- [ ] `pool` then fill the `grade` column (0/1/2). Expect roughly 500-800 rows. Rubric is in the README
- [ ] Short on time? Use `pool -k 5` and `eval -k 5` and say so in the README (NDCG@5 instead of @10)
- [ ] Do not peek at which method found a document; the CSV is shuffled on purpose

**Tue Dec 8 (about 2 h): results**
- [ ] `import-labels`, then `eval`; copy `results/eval_table.md` into the README "Results" section
- [ ] `audit-tags --n 100`, hand-check the sheet (mark y/n), report precision and any misses in the README
- [ ] Error analysis: pick 2-3 queries where a method does badly and write what went wrong and why
- [ ] Optional: try `--tag-weight 0.25` and `1.0` and report it as a sensitivity check (do not quietly pick the best and call it the default)

**Wed Dec 9 (about 2 h): docs and video**
- [ ] Replace the README "Results" placeholder; re-read the README top to bottom
- [ ] Test a fresh clone in a new venv: `git clone`, install, run the quick-start commands
- [ ] Record the video (script below), 5-8 minutes

**Thu Dec 10: submit (leave this day as buffer)**
- [ ] Upload the video to **Illinois Media Space** (processing takes time; do it early in the day)
- [ ] Edit your TextData proposal post: add the GitHub link and Media Space link, then add `#report`

## TextData update (paste into your existing post)

```
Progress Report: (keep your existing progress report)

Project Code + Documentation Submission Link: https://github.com/<you>/shade-style-match

Project Presentation Submission Link: https://mediaspace.illinois.edu/media/<your-video>

#report
```

## Video script (about 6 minutes)

1. **Problem (45 s).** Your story: styling your own 4C/4B hair without your mom, needing styles you can copy, that keep moisture and last all week. Why search results do not help.
2. **What it does (45 s).** Show the README top and the pipeline diagram: lexical + semantic retrieval, attribute extraction, tag-aware rerank.
3. **Install and run (60 s).** Clone, `pip install -r requirements.txt`, `python -m shadestyle serve --data data/corpus.jsonl`.
4. **Demo (2 min).** Search "protective style for 4c hair that lasts weeks". Show the "Understood from your query" chips and the green matched-tag chips on results. Toggle tag-aware rerank and compare. Try a makeup query ("foundation for deep skin that does not oxidize"). Show `python -m shadestyle tags "..."`.
5. **Evaluation (60 s).** Show your results table: which method wins, with the confidence intervals. Mention the number of queries and the labelling rubric.
6. **Limitations and wrap-up (30 s).** Regex extraction, review-data skew, what you would do next.
