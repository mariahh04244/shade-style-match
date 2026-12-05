"""Tokenization, stop-word removal and a deliberately light stemmer.

Design notes
------------
* Hair-type codes such as ``4c`` or ``3b`` are plain alphanumeric tokens, so the
  tokenizer keeps them intact and the stemmer never touches tokens that start
  with a digit.  That matters: ``4c`` is the single most important query term
  for this project.
* Negation words ("no", "not", "without") are NOT stop words, so phrases such as
  "no white cast" keep their meaning for the lexical matchers.
* The stemmer is a small suffix stripper (plurals, -ing, -ed, -ly, trailing -e).
  It is not Porter; it is just consistent, which is all retrieval needs
  ("braids"/"braiding"/"braided" -> "braid").
"""
from __future__ import annotations

import re
from typing import Callable, List

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself of off
    on once only or other our ours ourselves out over own same she should so some
    such than that the their theirs them themselves then there these they this those
    through to too under until up very was we were what when where which while who
    whom why will with would you your yours yourself yourselves""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> List[str]:
    """Lower-case and split into alphanumeric tokens (apostrophes kept inside words)."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return _TOKEN_RE.findall(text)


def stem(token: str) -> str:
    """Light, deterministic suffix stripping. Tokens starting with a digit are untouched."""
    if token[0].isdigit() or len(token) <= 3:
        return token
    if "'" in token:  # "doesn't" -> "doesn't"; "hair's" -> "hair"
        base, _, tail = token.partition("'")
        return stem(base) if tail == "s" and len(base) > 3 else token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("sses"):
        token = token[:-2]
    elif token.endswith(("ss", "us", "is")):
        pass
    elif token.endswith("s"):
        token = token[:-1]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
        if len(token) > 3 and token[-1] == token[-2] and token[-1] not in "lsz":
            token = token[:-1]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
        if len(token) > 3 and token[-1] == token[-2] and token[-1] not in "lsz":
            token = token[:-1]
    elif token.endswith("ly") and len(token) > 4:
        token = token[:-2]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def make_analyzer(use_stem: bool = True, use_stop: bool = True) -> Callable[[str], List[str]]:
    """Return a function text -> list of index terms."""

    def analyze(text: str) -> List[str]:
        toks = tokenize(text)
        if use_stop:
            toks = [t for t in toks if t not in STOPWORDS]
        if use_stem:
            toks = [stem(t) for t in toks]
        return toks

    return analyze
