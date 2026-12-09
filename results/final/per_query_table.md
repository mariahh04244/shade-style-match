| query | bm25 | tfidf | lsa | hybrid | bm25+tags | hybrid+tags |
|---|---|---|---|---|---|---|
| q01: moisturizing leave-in conditioner for 4c hair | 0.64 | 0.49 | 0.35 | 0.52 | 0.69 | 0.74 |
| q02: deep conditioner for low porosity 4b hair | 0.76 | 0.64 | 0.00 | 0.39 | 0.90 | 0.81 |
| q03: gel for defined wash and go on coily hair | 0.76 | 0.70 | 0.06 | 0.44 | 0.88 | 0.45 |
| q04: edge control that does not flake or leave residu | 0.76 | 0.74 | 0.29 | 0.58 | 0.80 | 0.80 |
| q05: product that stretches coily hair and reduces sh | 0.63 | 0.79 | 0.00 | 0.51 | 0.81 | 0.61 |
| q06: shampoo for dry itchy scalp on natural hair | 0.85 | 0.78 | 0.00 | 0.51 | 0.76 | 0.67 |
| q07: curl cream that keeps a twist out defined for da | 0.87 | 0.71 | 0.07 | 0.41 | 0.88 | 0.69 |
| q08: hair oil for sealing in moisture on coily hair | 0.39 | 0.04 | 0.59 | 0.57 | 0.41 | 0.59 |
| q09: detangler for tight coils that prevents breakage | 0.13 | 0.18 | 0.09 | 0.00 | 0.32 | 0.46 |
| q10: heat protectant spray for a silk press on natura | 0.88 | 0.83 | 0.00 | 0.42 | 0.63 | 0.63 |
| q11: hair butter for dry brittle 4c hair | 0.81 | 0.60 | 0.13 | 0.59 | 0.82 | 0.56 |
| q12: protein treatment for breakage on 4b hair | 0.86 | 0.69 | 0.00 | 0.54 | 0.81 | 0.56 |
| q13: hair product that holds a style for days without | 0.75 | 0.44 | 0.11 | 0.44 | 0.86 | 0.69 |
| q14: foundation for deep skin with warm undertones | 0.52 | 0.39 | 0.09 | 0.19 | 0.68 | 0.59 |
| q15: foundation for dark skin that does not look ashy | 0.47 | 0.39 | 0.49 | 0.57 | 0.52 | 0.76 |
| q16: eye cream for dark circles on deep skin | 0.65 | 0.59 | 0.84 | 0.78 | 0.96 | 0.96 |
| q17: sunscreen with no white cast for dark skin | 1.00 | 0.75 | 0.80 | 0.93 | 0.97 | 1.00 |
| q18: moisturizer for dark skin that does not leave an | 0.73 | 0.72 | 0.47 | 0.65 | 0.74 | 0.80 |
| q19: serum for hyperpigmentation on deep skin | 0.59 | 0.50 | 0.18 | 0.32 | 0.78 | 0.69 |
| q21: sunscreen for brown skin that works well under m | 0.89 | 0.87 | 0.75 | 0.86 | 0.70 | 0.83 |
| q22: product for locs that does not leave buildup | 0.83 | 0.67 | 0.15 | 0.45 | 0.82 | 0.86 |
| q23: foundation with a wide shade range including dee | 0.67 | 0.51 | 0.32 | 0.56 | 0.61 | 0.62 |
| q24: primer for oily deep skin that helps makeup last | 0.76 | 0.48 | 0.47 | 0.63 | 0.95 | 0.81 |
| q25: co-wash for dry 4c hair | 0.71 | 0.44 | 0.00 | 0.33 | 0.41 | 0.00 |
| q26: treatment for dark spots on deep skin | 0.78 | 0.55 | 0.72 | 0.74 | 0.92 | 0.96 |
| q27: primer that keeps makeup from fading on oily ski | 0.71 | 0.60 | 0.61 | 0.61 | 0.71 | 0.73 |
| q28: tinted sunscreen for deep skin tones | 0.58 | 0.34 | 0.38 | 0.56 | 0.73 | 0.83 |

Biggest changes from adding tags to BM25 (NDCG@10):
  worst: q25 (-0.30), q10 (-0.25), q21 (-0.19), q06 (-0.10)
  best:  q16 (+0.31), q19 (+0.19), q09 (+0.19), q24 (+0.19)
