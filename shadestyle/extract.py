"""Rule-based attribute extraction from unstructured text.

Beauty reviews almost never come with clean metadata: people write "perfect for
my 4C hair" or "no white cast on my deep skin", not ``hair_type=4C``.  This
module turns such phrases into normalised tags, for documents *and* for queries,
so the ranker can reward documents whose tags fit the searcher's.

Tag categories
--------------
hair_type   4a..4c / 3a..3c / 2a..2c / 1a..1c, group labels type1..type4,
            low_porosity / high_porosity
hair_need   moisture, longevity, low_maintenance, definition, shrinkage,
            breakage, scalp, detangling, growth, conditioning
style       braids, knotless, cornrows, twists, twist_out, locs, bantu_knots,
            wash_and_go, silk_press, wig, ...
skin_depth  fair_light < medium < tan_olive < medium_deep < deep_dark
undertone   warm, cool, neutral, olive, red
shade_fit   white_cast / no_white_cast, oxidation / no_oxidation,
            good_match, shade_mismatch, shade_range
product     foundation, concealer, sunscreen, leave_in, edge_control, ...

Negation is handled for the two phenomena where it flips the meaning for the
searcher ("white cast" vs "no white cast"; "oxidizes" vs "doesn't oxidize").
Everything else is a plain mention.  This is a heuristic, not a trained model;
``python -m shadestyle audit-tags`` measures how well it does on your corpus.
"""
from __future__ import annotations

import re
from typing import Dict, FrozenSet, Mapping, Optional

Tags = Dict[str, FrozenSet[str]]

SKIN_ORDER = ["fair_light", "medium", "tan_olive", "medium_deep", "deep_dark"]

CATEGORY_WEIGHTS = {
    "hair_type": 1.0,
    "skin_depth": 1.0,
    "undertone": 0.5,
    "hair_need": 0.7,
    "style": 0.7,
    "shade_fit": 0.7,
    "product": 0.5,
}

_F = re.IGNORECASE

# ---------------------------------------------------------------- plain patterns
_PLAIN: Dict[str, Dict[str, str]] = {
    "hair_type": {
        "type4": r"\b(?:coily|kinky(?:[- ]coily)?|afro[- ]textured|tightly[- ]coiled|tight coils?|z[- ]pattern)\b",
        "type2": r"\bwavy\b|\b2[abc] waves\b",
        "type1": r"\bstraight hair\b|\bpin[- ]straight\b",
        "low_porosity": r"\blow[- ]porosity\b",
        "high_porosity": r"\bhigh[- ]porosity\b",
    },
    "hair_need": {
        "moisture": r"\bmoistur\w*|\bhydrat\w*|\bdry(?:ness)?\b|\bdried out\b|\bbrittle\b|\bretain(?:s|ed|ing)? (?:moisture|water)\b",
        "longevity": (
            r"\blong[- ]?lasting\b|\blast(?:s|ed|ing)?\b(?:\s+\w+){0,3}?\s+(?:days?|weeks?|months?)\b"
            r"|\b(?:all|whole|entire)\s+(?:week|day)\b|\b\d+\s*(?:weeks?|wks?)\b"
            r"|\b(?:two|three|four|five|six|eight|few|couple of)\s+weeks?\b|\blongevity\b|\bheld up\b"
            r"|\bstays? (?:put|in place)\b|\bwear[- ]?time\b|\bno touch[- ]?ups?\b|\bwithout (?:redoing|retouching|touching up)\b"
            r"|\bwears? (?:well|for)\b(?:\s+\w+){0,2}\s+hours\b|\bnot have to redo\b"
        ),
        "low_maintenance": r"\blow[- ]maintenance\b|\blow[- ]manipulation\b|\bminimal (?:maintenance|manipulation|effort)\b|\bretouch\w*|\btouch[- ]?ups?\b|\bredo(?:ing)?\b|\beasy to maintain\b",
        "definition": r"\bdefin(?:ed|ition|e)\b|\bclump(?:s|ed|ing)?\b",
        "shrinkage": r"\bshrinkage\b|\bshrinks?\b",
        "breakage": r"\bbreakage\b|\bbreaking\b|\bsplit ends\b|\bheat damage\w*|\bdamaged\b",
        "scalp": r"\bscalp\b|\bitch(?:y|ing)\b|\bflak(?:y|es|ing)\b(?!\s+(?:or|and)\s+hard)|\bdandruff\b",
        "detangling": r"\bdetangl\w*",
        "growth": r"\blength retention\b|\bgrowth\b|\bgrow(?:ing)? (?:my |your )?hair\b",
        "conditioning": r"\bdeep[- ]condition\w*",
    },
    "style": {
        "braids": r"\bbraids?\b|\bbraided\b|\bbraiding\b",
        "knotless": r"\bknotless\b",
        "cornrows": r"\bcornrows?\b",
        "twists": r"\btwists?\b|\bflat[- ]twists?\b|\btwo[- ]strand\b",
        "twist_out": r"\btwist[- ]?outs?\b",
        "braid_out": r"\bbraid[- ]?outs?\b",
        "locs": r"\blocs\b|\blocks\b(?! of)|\bfaux locs\b|\bdreadlocks?\b",
        "bantu_knots": r"\bbantu knots?\b",
        "wash_and_go": r"\bwash[- ]and[- ]go\b",
        "silk_press": r"\bsilk press\b",
        "wig": r"\bwigs?\b|\blace front\b",
        "crochet": r"\bcrochet\b",
        "updo": r"\bupdo\b|\bbun\b|\bpuff\b|\bponytail\b",
        "protective_style": r"\bprotective (?:style|styling|hairstyle)s?\b",
    },
    "undertone": {
        "warm": r"\b(?:warm|golden|yellow|peach)(?:er)?[- ]?(?:undertones?|toned|tones?)\b",
        "cool": r"\b(?:cool|pink|blue)(?:er)?[- ]?(?:undertones?|toned|tones?)\b",
        "neutral": r"\bneutral[- ]?(?:undertones?|toned)\b",
        "olive": r"\bolive[- ]?(?:undertones?|toned|skin)\b",
        "red": r"\bred(?:dish)?[- ]?undertones?\b",
    },
    "product": {
        "foundation": r"\bfoundations?\b",
        "concealer": r"\bconcealers?\b",
        "powder": r"\bpowders?\b",
        "blush": r"\bblush(?:es)?\b",
        "bronzer": r"\bbronzers?\b",
        "contour": r"\bcontour(?:ing)?\b",
        "highlighter": r"\bhighlighters?\b",
        "lip": r"\blip(?:stick|s|liner)?\b|\bgloss\b",
        "primer": r"\bprimers?\b",
        "sunscreen": r"\bsunscreens?\b|\bspf\b",
        "mascara": r"\bmascara\b",
        "eyeshadow": r"\beye ?shadows?\b",
        "shampoo": r"\bshampoos?\b",
        "conditioner": r"\bconditioners?\b",
        "leave_in": r"\bleave[- ]ins?\b",
        "gel": r"\bgel\b",
        "edge_control": r"\bedge control\b|\bedges\b",
        "oil": r"\boils?\b",
        "butter": r"\bbutters?\b",
        "curl_cream": r"\bcurl cream\b|\bcustard\b",
        "bonnet": r"\bbonnets?\b|\bsatin (?:scarf|pillowcase)\b",
    },
    "shade_fit": {
        "good_match": r"\bperfect(?:ly)? match\w*|\bmatch(?:es|ed)? my (?:skin|tone|shade|complexion)\b|\bshade match\b|\bspot[- ]on\b|\bmy exact shade\b|\btrue to shade\b|\bfound (?:a|my) match\b",
        "shade_mismatch": r"\btoo (?:light|dark|pale|orange|pink|yellow|red)\b|\b(?:doesn'?t|does not|didn'?t) match\b|\bwrong shade\b|\bnot a match\b",
        "shade_range": r"\bshade range\b|\brange of shades\b|\b(?:\d{2}|forty|fifty|thirty) shades\b|\binclusive\b|\bdeeper shades\b|\bdarker shades\b|\bdeepest shade\b",
    },
}

# ----------------------------------------------------------- skin depth patterns
# "dark skin spots", "deep skin patches": the skin phrase is not about skin tone
_NOT_SPOTS = r"(?!\s+(?:spots?|patch\w*|marks?|areas?|circles?|discolou?ration))"
_SKIN: Dict[str, str] = {
    "fair_light": r"\bfair[- ](?:skin|complexion|toned?)\b|\bvery fair\b|\bporcelain\b|\bpale[- ](?:skin|complexion|toned?)\b|\blight[- ](?:skin|complexion|toned?)\b|\bfair skinned\b",
    "medium": r"\bmedium[- ](?:skin|complexion|toned?|beige)\b|\blight[- ]medium\b",
    "tan_olive": r"\btan[- ](?:skin|complexion|toned?)\b|\bmedium[- ]tan\b|\bolive[- ](?:skin|complexion)\b|\btanned skin\b",
    "medium_deep": (
        r"\bmedium[- ](?:deep|dark|brown)\b|\b(?<!bobbi )brown[- ]skin(?:ned)?\b|\bgolden brown\b|\bcaramel (?:skin|complexion)\b|\btan[- ]deep\b"
        r"|\b(?:darker|deeper)[- ](?:skin|complexion|tones?|toned)\b" + _NOT_SPOTS
    ),
    "deep_dark": (
        r"\b(?:deep|deepest|dark)[- ](?:skin|complexion|tones?|toned)\b" + _NOT_SPOTS
        + r"|\bebony\b|\bvery dark (?:skin|complexion|toned?)\b|\bmelanin\b|\bmelanated\b|\brich (?:skin|complexion|tones?)\b"
        + r"|\bdark brown skin\b|\bdeep brown skin\b"
    ),
}

# --------------------------------------------------------- negatable patterns
_NEG_WINDOW = 30
_NEG_RE = re.compile(r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|\bzero\b|\bfree\b|n['’]t\b|\bnor\b)", _F)

_NEGATABLE = {
    "cast": (
        "white_cast",
        "no_white_cast",
        re.compile(
            r"\bwhite[- ]?cast\b|\bgr[ae]y(?:ish)?[- ]?cast\b|\bash(?:y|iness)\b|\bchalk(?:y|iness)\b|\bflashback\b"
            r"|\blook(?:s|ed)? (?:gr[ae]y|ashy)\b",
            _F,
        ),
    ),
    "oxidation": (
        "oxidation",
        "no_oxidation",
        re.compile(r"\boxidi[sz]\w*|\bturn(?:s|ed)? orange\b|\bgo(?:es)? orange\b", _F),
    ),
}

_COMPILED_PLAIN = {
    cat: {label: re.compile(pat, _F) for label, pat in labels.items()} for cat, labels in _PLAIN.items()
}
_COMPILED_SKIN = {label: re.compile(pat, _F) for label, pat in _SKIN.items()}
# "medium-deep", "medium to dark", "tan/deep": a range, tagged medium_deep and removed so
# the words "deep"/"dark" inside it are not read again as the deepest bucket.
_MD_RANGE_RE = re.compile(r"\b(?:medium|tan|olive)\s*(?:-|/|to)?\s*(?:deep|dark)(?:er)?\b", _F)
_CURL_RE = re.compile(r"\b([1-4])([abc])\b", _F)
_RANGE_RE = re.compile(r"\b([1-4])([abc])\s?(?:-|–|—|/|to|through)\s?(?:\1)?([abc])\b", _F)
_TYPE_RE = re.compile(r"\btype\s*([1-4])\b(?!\s*[abc]\b)", _F)
_CLEAR_RE = re.compile(r"\brubs? in clear\b|\bblends? (?:in )?clear\b", _F)

# Reviewer-profile values (e.g. the Sephora skin_tone field) -> skin depth bucket.
PROFILE_SKIN_MAP = {
    "porcelain": "fair_light",
    "fairlight": "fair_light",
    "fair": "fair_light",
    "light": "fair_light",
    "lightmedium": "medium",
    "medium": "medium",
    "mediumtan": "tan_olive",
    "tan": "tan_olive",
    "olive": "tan_olive",
    "deep": "deep_dark",
    "rich": "deep_dark",
    "dark": "deep_dark",
    "ebony": "deep_dark",
}


def _negated(text: str, start: int) -> bool:
    return bool(_NEG_RE.search(text[max(0, start - _NEG_WINDOW): start]))


def extract_tags(text: str, profile: Optional[Mapping[str, object]] = None) -> Tags:
    """Return {category: frozenset(labels)} found in ``text``.

    ``profile`` may carry reviewer metadata (``skin_tone``); when it maps to a bucket it
    REPLACES any skin_depth inferred from the text, because it describes the reviewer
    while prose often describes products ("deeper shades") or other people.
    """
    found: Dict[str, set] = {}

    def add(cat: str, label: str) -> None:
        found.setdefault(cat, set()).add(label)

    for cat, labels in _COMPILED_PLAIN.items():
        for label, rx in labels.items():
            if rx.search(text):
                add(cat, label)

    for m in _CURL_RE.finditer(text):
        add("hair_type", m.group(0).lower())
        add("hair_type", f"type{m.group(1)}")
    for m in _RANGE_RE.finditer(text):  # "4a-4c" / "4a to c" -> 4a, 4b, 4c
        lo, hi = sorted((m.group(2).lower(), m.group(3).lower()))
        for letter in "abc":
            if lo <= letter <= hi:
                add("hair_type", f"{m.group(1)}{letter}")
        add("hair_type", f"type{m.group(1)}")
    for m in _TYPE_RE.finditer(text):
        add("hair_type", f"type{m.group(1)}")

    if _MD_RANGE_RE.search(text):
        add("skin_depth", "medium_deep")
    skin_text = _MD_RANGE_RE.sub(" ", text)
    for label, rx in _COMPILED_SKIN.items():
        if rx.search(skin_text):
            add("skin_depth", label)

    for pos, neg, rx in _NEGATABLE.values():
        for m in rx.finditer(text):
            add("shade_fit", neg if _negated(text, m.start()) else pos)
    if _CLEAR_RE.search(text):
        add("shade_fit", "no_white_cast")

    if profile:
        raw = str(profile.get("skin_tone") or "")
        bucket = PROFILE_SKIN_MAP.get(re.sub(r"[^a-z]", "", raw.lower()))
        if bucket:  # the reviewer's own field beats guessing from prose (which often describes products or other people)
            found["skin_depth"] = {bucket}

    return {cat: frozenset(v) for cat, v in found.items()}


def tag_match(query_tags: Tags, doc_tags: Tags) -> float:
    """Weighted fit in [0, 1] between what the query asks for and what the doc offers.

    Only categories present in the query count.  Within a category the score is the
    fraction of query labels the document has (so a "4b" document gets half credit
    for a "4c" query via the shared ``type4`` label).  Skin depth is graded: an
    adjacent bucket earns half credit.
    """
    total_w = 0.0
    got = 0.0
    for cat, q_labels in query_tags.items():
        if not q_labels:
            continue
        w = CATEGORY_WEIGHTS.get(cat, 0.5)
        d_labels = doc_tags.get(cat, frozenset())
        if cat == "skin_depth":
            sims = []
            for q in q_labels:
                qi = SKIN_ORDER.index(q)
                best = 0.0
                for d in d_labels:
                    gap = abs(SKIN_ORDER.index(d) - qi)
                    best = max(best, 1.0 if gap == 0 else 0.5 if gap == 1 else 0.0)
                sims.append(best)
            cat_score = sum(sims) / len(sims)
        else:
            cat_score = len(q_labels & d_labels) / len(q_labels)
        total_w += w
        got += w * cat_score
    return got / total_w if total_w else 0.0


def skin_agreement(docs) -> Dict[str, int]:
    """Automatic check of the skin-depth extractor against reviewers' self-reported skin tone.

    For documents that have both a profile ``skin_tone`` and a skin-depth phrase in their
    prose, count exact agreement, adjacent-bucket agreement and disagreement.
    """
    out = {"profile_docs": 0, "text_also_tagged": 0, "exact": 0, "adjacent": 0, "disagree": 0}
    for d in docs:
        raw = str(d.meta.get("skin_tone") or "")
        truth = PROFILE_SKIN_MAP.get(re.sub(r"[^a-z]", "", raw.lower()))
        if not truth:
            continue
        out["profile_docs"] += 1
        found = extract_tags(d.full_text).get("skin_depth", frozenset())  # text only, no profile
        if not found:
            continue
        out["text_also_tagged"] += 1
        gaps = [abs(SKIN_ORDER.index(f) - SKIN_ORDER.index(truth)) for f in found]
        out["exact" if 0 in gaps else "adjacent" if 1 in gaps else "disagree"] += 1
    return out


def matched_labels(query_tags: Tags, doc_tags: Tags) -> Dict[str, list]:
    """Labels shared by query and document, for display in the UI."""
    out = {}
    for cat, q_labels in query_tags.items():
        shared = sorted(q_labels & doc_tags.get(cat, frozenset()))
        if shared:
            out[cat] = shared
    return out
