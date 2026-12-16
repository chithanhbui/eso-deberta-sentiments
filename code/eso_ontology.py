#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ESO v2 -- English Sentiment Ontology: leakage-free construction, loading,
compositional feature extraction and explanation traces.

Pure Python + NumPy (no rdflib / torch needed), so the ontology part of the
pipeline can be audited and unit-tested on any machine.

Main entry points
-----------------
build   : python eso_ontology.py build --train Dataset/train.csv --dataset_tag SST2 \
              --domain MovieReviewSentence --out ESO_v2_sst2.owl --report build_report.json
audit   : python eso_ontology.py audit --ontology ESO_v2_sst2.owl --train ... --dev ... --test ...
explain : python eso_ontology.py explain --ontology ESO_v2_sst2.owl --text "not a bad film , but too slow"

Design notes (match the manuscript, Section III.B):
* Lexical units (1-3-grams) are mined from the TRAINING split only.
* Eq. (1) class salience is computed on prior-corrected counts so that class
  imbalance does not bias polarity; Eq. (2) q = sigmoid(s) then equals the
  smoothed, class-balanced posterior P(c | w).
* Tokens inside a negation scope are NOT counted for the head word (otherwise
  "not good" would teach that "good" is negative); negated n-grams are kept
  only as lexicalised multi-word expressions when they are non-compositional
  (e.g. "not bad" -> Positive).
* Closed-class valence shifters (negation, intensifier, downtoner, contrast)
  are curated linguistic lists, not mined from data.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import html
import json
import math
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Tokenisation
# ---------------------------------------------------------------------------

_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")
_HTML = re.compile(r"<[^>]+>")
_CONTRACTION = re.compile(r"(\w)n't\b")
_EMOTICON = r"(?:<3|</3|[:;=8xX][-o*']?[)(\]\[dDpP/\\|@3*]|[)(\]\[dDpP/\\|][-o*']?[:;=8])(?=\s|$)"
_TOKEN = re.compile(_EMOTICON + r"|n't|[^\W_]+(?:[-'][^\W_]+)*|[.,;:!?]")
PUNCT = set(".,;:!?")


def normalize_text(text: object) -> str:
    text = "" if text is None else str(text)
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(_HTML.sub(" ", text))
    text = _URL.sub(" http ", text)
    text = _USER.sub(" @user ", text)
    text = text.replace("#", " ")
    text = text.replace("’", "'").replace("`", "'")
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: object) -> List[str]:
    """Lower-case tokens; keeps n't and sentence punctuation (needed for negation scope)."""
    t = normalize_text(text).lower()
    t = _CONTRACTION.sub(r"\1 n't", t)          # don't -> do n't ; can't -> ca n't
    return _TOKEN.findall(t)


# ---------------------------------------------------------------------------
# 2. Curated closed-class valence shifters
# ---------------------------------------------------------------------------

NEGATION_CUES = [
    "not", "n't", "no", "never", "nor", "neither", "none", "nobody", "nothing",
    "nowhere", "without", "hardly", "scarcely", "barely", "cannot", "lack",
    "lacks", "lacking", "lacked",
]
INTENSIFIER_CUES = [
    "very", "extremely", "really", "so", "too", "absolutely", "completely",
    "totally", "incredibly", "remarkably", "deeply", "truly", "highly",
    "utterly", "thoroughly", "particularly", "especially", "most",
    "exceptionally", "insanely", "hugely", "enormously", "entirely", "fully",
    "unbelievably", "amazingly", "awfully", "terribly", "seriously",
]
DOWNTONER_CUES = [
    "slightly", "somewhat", "fairly", "rather", "mildly", "a bit", "a little",
    "kind of", "sort of", "marginally", "partly", "moderately", "relatively",
    "almost", "nearly",
]
# "after" contrast: the clause AFTER the cue dominates (but, however, ...)
CONTRAST_AFTER = ["but", "however", "yet", "nevertheless", "nonetheless", "still"]
# "concessive" contrast: the clause INTRODUCED by the cue is backgrounded
CONTRAST_CONCESSIVE = ["although", "though", "even though", "despite", "while", "whereas"]

STOPWORDS = set("""
a an the and or of to in on at for with by from as is are was were be been being am
it its it's 's this that these those there here he she they them his her their we our
you your i me my mine us one ones who whom which what when where why how than then
s ll re ve d m o t do does did doing have has had having will would shall should can
could may might must about into over under again further once all any both each few
more other some such only own same just also film movie movies films story director
character characters
""".split())
# NB: domain nouns ("film", "movie") are excluded as stand-alone unigrams because
# their polarity in SST is an artefact of frequency, not of meaning.

INTENSITY_LEVELS = ("HighIntensity", "MediumIntensity", "LowIntensity")


# ---------------------------------------------------------------------------
# 3. Data structures
# ---------------------------------------------------------------------------

@dataclass
class LexEntry:
    form: str                       # space-joined token string (match key)
    polarity: str                   # Positive / Negative / Neutral
    salience: float                 # s(w,c*)    Eq. (1)
    confidence: float               # q(w,c*)    Eq. (2)  == balanced P(c*|w)
    intensity: str                  # High/Medium/LowIntensity
    frequency: int                  # number of training texts containing w
    class_freq: Dict[str, int] = field(default_factory=dict)
    is_mwe: bool = False
    lexicalised_negation: bool = False
    source_dataset: str = ""
    domain: str = ""


@dataclass
class Cue:
    form: str
    kind: str                       # NegationCue / IntensifierCue / DowntonerCue / ContrastCue
    subtype: str = ""               # after / concessive (contrast only)


# ---------------------------------------------------------------------------
# 4. Negation scope + n-gram mining (TRAIN ONLY)
# ---------------------------------------------------------------------------

def negation_mask(tokens: Sequence[str], max_scope: int = 4) -> List[bool]:
    """True for tokens inside the scope of a preceding negation cue.

    Scope = up to `max_scope` tokens after the cue, stopping at punctuation or
    a contrast cue (Das & Chen 2001; Pang et al. 2002 style heuristic)."""
    neg = set(NEGATION_CUES)
    stop = PUNCT | set(CONTRAST_AFTER) | {"although", "though"}
    mask = [False] * len(tokens)
    i = 0
    while i < len(tokens):
        if tokens[i] in neg:
            j = i + 1
            while j < len(tokens) and j <= i + max_scope and tokens[j] not in stop:
                mask[j] = True
                j += 1
            i = j
        else:
            i += 1
    return mask


def _valid_ngram(gram: Tuple[str, ...]) -> bool:
    if any(t in PUNCT for t in gram):
        return False
    if len(gram) == 1:
        t = gram[0]
        return (t not in STOPWORDS and t not in NEGATION_CUES and t not in INTENSIFIER_CUES
                and t not in DOWNTONER_CUES and not t.isdigit() and len(t) > 1)
    # multi-word: must not start/end with a plain stopword (allows "not bad", "a must-see")
    if gram[-1] in STOPWORDS or gram[-1] in NEGATION_CUES:
        return False
    if gram[0] in STOPWORDS and gram[0] not in {"a"}:
        return False
    return True


def mine_counts(texts: Iterable[str], labels: Iterable[int], max_n: int = 3
                ) -> Tuple[Dict[str, List[int]], collections.Counter]:
    """Document-frequency counts f(w,c) per class for 1..max_n-grams.

    Unigrams inside a negation scope are skipped (they carry shifted polarity);
    n-grams that START with a negation cue are kept as candidate lexicalised
    negations ("not bad", "never dull")."""
    labels = [int(y) for y in labels]
    K = max(labels) + 1 if labels else 1
    counts: Dict[str, List[int]] = {}          # gram -> per-class document frequency (compact: long texts / IMDb)
    class_n: collections.Counter = collections.Counter()
    neg = set(NEGATION_CUES)
    for text, y in zip(texts, labels):
        toks = tokenize(text)
        mask = negation_mask(toks)
        class_n[int(y)] += 1
        seen = set()
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                gram = tuple(toks[i:i + n])
                starts_neg = gram[0] in neg and n > 1
                if not starts_neg:
                    if any(mask[i:i + n]) or not _valid_ngram(gram):
                        continue
                else:
                    if any(t in PUNCT for t in gram) or gram[-1] in STOPWORDS:
                        continue
                seen.add(" ".join(gram))
        for g in seen:
            arr = counts.get(g)
            if arr is None:
                arr = counts[g] = [0] * K
            arr[y] += 1
    return counts, class_n


# ---------------------------------------------------------------------------
# 5. Eq. (1)-(2): salience and confidence
# ---------------------------------------------------------------------------

def salience_confidence(cnt: collections.Counter, class_n: collections.Counter,
                        classes: Sequence[int], alpha: float = 1.0
                        ) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Prior-corrected Eq. (1) and Eq. (2).

    f~(w,c) = f(w,c) * N / (C * N_c)   (re-weights counts to a balanced corpus)
    s(w,c)  = log( (f~(w,c)+alpha) / (sum_{c'!=c} f~(w,c') / (C-1) + alpha) )
    q(w,c)  = sigmoid(s(w,c))
    For C = 2 the (C-1) term vanishes and q(w,c) is exactly the smoothed,
    class-balanced posterior P(c|w)."""
    C = len(classes)
    N = sum(class_n[c] for c in classes)
    ft = {c: cnt.get(c, 0) * N / (C * max(1, class_n[c])) for c in classes}
    s, q = {}, {}
    for c in classes:
        other = sum(ft[o] for o in classes if o != c) / max(1, C - 1)
        s[c] = math.log((ft[c] + alpha) / (other + alpha))
        q[c] = 1.0 / (1.0 + math.exp(-s[c]))
    return s, q


def intensity_from_conf(q: float, hi: float, mid: float) -> str:
    if q >= hi:
        return "HighIntensity"
    if q >= mid:
        return "MediumIntensity"
    return "LowIntensity"


def build_lexicon(texts: Sequence[str], labels: Sequence[int], label_names: Dict[int, str],
                  dataset_tag: str, domain: str, min_df: int = 5, q_min: float = 0.70,
                  mwe_gain: float = 0.08, alpha: float = 1.0, max_n: int = 3,
                  hi: float = 0.95, mid: float = 0.88, max_entries: int = 0,
                  ) -> Tuple[Dict[str, LexEntry], Dict[str, object]]:
    classes = sorted(label_names)
    counts, class_n = mine_counts(texts, labels, max_n=max_n)
    if min_df <= 0:   # "auto": scale the frequency threshold with corpus size (low-resource runs)
        min_df = int(max(2, min(5, sum(class_n.values()) // 2000)))
    stats = collections.Counter(candidates=len(counts))
    uni_best: Dict[str, Tuple[int, float]] = {}
    scored: Dict[str, Tuple[int, float, float, int, collections.Counter]] = {}
    for g, arr in counts.items():
        df = sum(arr)
        if df < min_df:
            continue
        cnt = collections.Counter({c: v for c, v in enumerate(arr) if v})
        stats["freq_ok"] += 1
        s, q = salience_confidence(cnt, class_n, classes, alpha)
        c_star = max(classes, key=lambda c: q[c])
        scored[g] = (c_star, s[c_star], q[c_star], df, cnt)
        if len(g.split()) == 1:
            uni_best[g] = (c_star, q[c_star])

    neg = set(NEGATION_CUES)
    lex: Dict[str, LexEntry] = {}
    for g, (c_star, s_val, q_val, df, cnt) in scored.items():
        thr = q_min          # same threshold for 2 and 3 classes; select q_min on DEV (select_qmin.py)
        if q_val < thr:
            continue
        toks = g.split()
        is_mwe = len(toks) > 1
        lexneg = is_mwe and toks[0] in neg
        if is_mwe:
            # keep an MWE only if it is NON-compositional: it changes the polarity of
            # its strongest component or is clearly more class-specific than it.
            comps = [uni_best[t] for t in toks if t in uni_best]
            if comps:
                best_c, best_q = max(comps, key=lambda x: x[1])
                if best_c == c_star and q_val - best_q < mwe_gain:
                    stats["mwe_compositional_dropped"] += 1
                    continue
            elif not lexneg and q_val < thr + mwe_gain:
                stats["mwe_weak_dropped"] += 1
                continue
        lex[g] = LexEntry(form=g, polarity=label_names[c_star], salience=round(s_val, 5),
                          confidence=round(q_val, 5), intensity=intensity_from_conf(q_val, hi, mid),
                          frequency=int(df), class_freq={label_names[c]: int(cnt.get(c, 0)) for c in classes},
                          is_mwe=is_mwe, lexicalised_negation=lexneg,
                          source_dataset=dataset_tag, domain=domain)
    if max_entries and len(lex) > max_entries:
        keep = sorted(lex.values(), key=lambda e: (e.confidence * math.log1p(e.frequency)), reverse=True)[:max_entries]
        lex = {e.form: e for e in keep}
    stats["kept"] = len(lex)
    stats["kept_mwe"] = sum(e.is_mwe for e in lex.values())
    stats["kept_lexicalised_negation"] = sum(e.lexicalised_negation for e in lex.values())
    for p in label_names.values():
        stats[f"kept_{p}"] = sum(e.polarity == p for e in lex.values())
    for lvl in INTENSITY_LEVELS:
        stats[f"kept_{lvl}"] = sum(e.intensity == lvl for e in lex.values())
    report = dict(stats)
    report.update(dict(min_df=min_df, q_min=q_min, mwe_gain=mwe_gain, alpha=alpha, max_n=max_n,
                       intensity_thresholds=dict(high=hi, medium=mid),
                       train_texts=int(sum(class_n.values())),
                       train_class_counts={label_names[c]: int(class_n[c]) for c in classes}))
    return lex, report


def load_external_lexicon(path: str, source: str, domain: str = "General",
                          score_scale: float = 4.0) -> Dict[str, LexEntry]:
    """Import a general-purpose polarity lexicon as label-independent prior knowledge.

    Accepted formats (tab- or comma-separated, header optional):
      * VADER  vader_lexicon.txt : token <TAB> mean_score[-4..4] <TAB> ...
      * generic CSV               : form,polarity(Positive/Negative/Neutral),confidence[0..1]
      * Hu & Liu word lists       : one word per line; pass source=HuLiuPositive / HuLiuNegative
    """
    out: Dict[str, LexEntry] = {}
    # curated valence shifters are modelled by rules R1-R5, never as polar lexical entries
    # (e.g. VADER scores "no" -1.2 and "but" 0.0; importing them would double-count the cue)
    shifters = set(NEGATION_CUES) | set(INTENSIFIER_CUES) | set(DOWNTONER_CUES) | set(CONTRAST_AFTER) | set(CONTRAST_CONCESSIVE)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = re.split(r"\t|,", line)
            form = " ".join(tokenize(parts[0]))
            if not form or form in out or form in shifters or form in PUNCT:
                continue
            if source.startswith("HuLiu"):
                pol, conf = ("Positive" if source.endswith("Positive") else "Negative"), 0.8
            elif len(parts) >= 3 and parts[1] in {"Positive", "Negative", "Neutral"}:
                pol, conf = parts[1], float(parts[2])
            else:
                try:
                    score = float(parts[1])
                except (IndexError, ValueError):
                    continue
                pol = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
                conf = min(1.0, 0.5 + abs(score) / (2 * score_scale))
            q = round(conf, 5)
            out[form] = LexEntry(form=form, polarity=pol, salience=round(math.log(q / (1 - q + 1e-9)), 5),
                                 confidence=q, intensity=intensity_from_conf(q, 0.95, 0.88), frequency=0,
                                 is_mwe=len(form.split()) > 1, source_dataset=source, domain=domain)
    return out


def merge_lexicons(induced: Dict[str, LexEntry], external: Dict[str, LexEntry],
                   min_freq_override: int = 10) -> Dict[str, LexEntry]:
    """Union of a dataset-induced and a label-independent lexicon.

    A form present in both keeps the induced entry only if it was seen in at least
    `min_freq_override` training texts ("trust the data when there is enough of it");
    otherwise the external (general-purpose) entry is kept. With tiny training sets
    (low-resource runs) this prevents a few noisy phrases from overriding VADER."""
    merged = dict(external)
    for form, e in induced.items():
        if form not in merged or e.frequency >= min_freq_override or e.frequency == 0:
            merged[form] = e
    return merged


def curated_cues() -> List[Cue]:
    cues = [Cue(f, "NegationCue") for f in NEGATION_CUES]
    cues += [Cue(f, "IntensifierCue") for f in INTENSIFIER_CUES]
    cues += [Cue(f, "DowntonerCue") for f in DOWNTONER_CUES]
    cues += [Cue(f, "ContrastCue", "after") for f in CONTRAST_AFTER]
    cues += [Cue(f, "ContrastCue", "concessive") for f in CONTRAST_CONCESSIVE]
    return cues


# ---------------------------------------------------------------------------
# 6. OWL (RDF/XML) writer -- schema = manuscript Section III.B.2
# ---------------------------------------------------------------------------

NS = "https://w3id.org/eso#"          # placeholder persistent IRI (register before publication)
XSD = "http://www.w3.org/2001/XMLSchema#"
RDFNS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFSNS = "http://www.w3.org/2000/01/rdf-schema#"
OWLNS = "http://www.w3.org/2002/07/owl#"
DCT = "http://purl.org/dc/terms/"
MARL = "http://www.gsi.upm.es/ontologies/marl/ns#"
ONTOLEX = "http://www.w3.org/ns/lemon/ontolex#"
PROV = "http://www.w3.org/ns/prov#"

SCHEMA_CLASSES = {
    # class: (parent, label, comment)
    "SentimentCategory": (None, "Sentiment category", "Target sentiment classes."),
    "Positive": ("SentimentCategory", "Positive", "Positive polarity."),
    "Neutral": ("SentimentCategory", "Neutral", "Neutral / no polarity."),
    "Negative": ("SentimentCategory", "Negative", "Negative polarity."),
    "IntensityLevel": (None, "Intensity level", "Graded sentiment strength."),
    "HighIntensity": ("IntensityLevel", "High intensity", "q >= high threshold."),
    "MediumIntensity": ("IntensityLevel", "Medium intensity", "medium <= q < high."),
    "LowIntensity": ("IntensityLevel", "Low intensity", "q < medium threshold."),
    "ValenceShifter": (None, "Valence shifter", "Closed-class cue that modifies polarity or strength."),
    "NegationCue": ("ValenceShifter", "Negation cue", "Reverses/shifts polarity in its scope."),
    "IntensifierCue": ("ValenceShifter", "Intensifier cue", "Amplifies the following expression."),
    "DowntonerCue": ("ValenceShifter", "Downtoner cue", "Attenuates the following expression."),
    "ContrastCue": ("ValenceShifter", "Contrast cue", "Re-weights clauses around a discourse contrast."),
    "LexiconEntry": (None, "Lexicon entry", "Word- or phrase-level sentiment trigger."),
    "MultiWordExpression": ("LexiconEntry", "Multi-word expression", "Non-compositional phrase-level trigger."),
    "LexicalisedNegation": ("MultiWordExpression", "Lexicalised negation", "Negated phrase whose polarity is not the flip of its head (e.g. 'not bad')."),
    "DomainTag": (None, "Domain tag", "Source domain/genre of an expression."),
    "ExplanationTrace": (None, "Explanation trace", "Record of the evidence and rules behind one prediction."),
    "InferenceRule": (None, "Inference rule", "Symbolic rule used for refinement and explanation."),
}
DISJOINT_GROUPS = [["Positive", "Neutral", "Negative"],
                   ["HighIntensity", "MediumIntensity", "LowIntensity"],
                   ["NegationCue", "IntensifierCue", "DowntonerCue", "ContrastCue"]]
OBJECT_PROPS = {
    "hasPolarity": ("LexiconEntry", "SentimentCategory", True, MARL + "hasPolarity"),
    "hasIntensity": ("LexiconEntry", "IntensityLevel", True, None),
    "hasCue": ("ExplanationTrace", "ValenceShifter", False, None),
    "modifiedBy": ("LexiconEntry", "ValenceShifter", False, None),
    "belongsToDomain": ("LexiconEntry", "DomainTag", False, None),
    "supportsPrediction": ("LexiconEntry", "SentimentCategory", False, None),
    "generatesExplanation": ("InferenceRule", "ExplanationTrace", False, None),
    "oppositePolarityOf": ("SentimentCategory", "SentimentCategory", False, None),
}
DATA_PROPS = {
    "lexicalForm": ("LexiconEntry", "string", ONTOLEX + "writtenRep"),
    "salienceScore": ("LexiconEntry", "decimal", None),
    "confidenceScore": ("LexiconEntry", "decimal", None),
    "occurrenceFrequency": ("LexiconEntry", "integer", None),
    "classFrequency": ("LexiconEntry", "string", None),
    "sourceDataset": ("LexiconEntry", "string", None),
    "cueSubtype": ("ValenceShifter", "string", None),
    "scopeWindow": ("NegationCue", "integer", None),
    "weightFactor": ("ValenceShifter", "decimal", None),
}
RULES = [
    ("R1_NegationShift", "IF LexiconEntry(?e) ^ hasPolarity(?e,?p) ^ inScopeOf(?e,?n) ^ NegationCue(?n) ^ oppositePolarityOf(?p,?q) THEN supportsPrediction(?e,?q) [weight x 0.75]"),
    ("R2_Intensify", "IF modifiedBy(?e,?i) ^ IntensifierCue(?i) THEN evidence weight x 1.5"),
    ("R3_Downtone", "IF modifiedBy(?e,?d) ^ DowntonerCue(?d) THEN evidence weight x 0.5"),
    ("R4_ContrastAfter", "IF ContrastCue(?c) ^ cueSubtype(?c,'after') ^ follows(?e,?c) THEN weight x 1.5 ; precedes(?e,?c) THEN weight x 0.5"),
    ("R5_Concessive", "IF ContrastCue(?c) ^ cueSubtype(?c,'concessive') ^ inClauseOf(?e,?c) THEN weight x 0.5"),
    ("R6_LexicalisedNegation", "IF LexicalisedNegation(?e) THEN R1 is not applied to ?e (non-compositional MWE wins by longest match)"),
    ("R7_ConservativeRefinement", "IF p_max < tau1 ^ |Pol+ - Pol-| >= tau2 ^ sign(Pol+ - Pol-) != y_hat THEN y_tilde = ontology polarity (else y_hat)"),
]


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "x"


def write_owl(path: str, lexicon: Dict[str, LexEntry], cues: Sequence[Cue], report: Dict[str, object],
              title: str, version: str = "2.0.0") -> None:
    ET.register_namespace("rdf", RDFNS); ET.register_namespace("rdfs", RDFSNS)
    ET.register_namespace("owl", OWLNS); ET.register_namespace("xsd", XSD)
    ET.register_namespace("dcterms", DCT); ET.register_namespace("eso", NS)
    ET.register_namespace("prov", PROV)
    R = lambda t: f"{{{RDFNS}}}{t}"
    root = ET.Element(R("RDF"))

    def node(kind_ns: str, kind: str, about: str) -> ET.Element:
        return ET.SubElement(root, f"{{{kind_ns}}}{kind}", {R("about"): about})

    def res(el, ns, prop, target):
        ET.SubElement(el, f"{{{ns}}}{prop}", {R("resource"): target})

    def lit(el, ns, prop, value, dtype=None, lang=None):
        attrs = {R("datatype"): XSD + dtype} if dtype else {}
        if lang:
            attrs["{http://www.w3.org/XML/1998/namespace}lang"] = lang
        e = ET.SubElement(el, f"{{{ns}}}{prop}", attrs)
        e.text = str(value)

    onto = node(OWLNS, "Ontology", NS.rstrip("#"))
    lit(onto, DCT, "title", title, lang="en")
    lit(onto, OWLNS, "versionInfo", version)
    lit(onto, DCT, "created", _dt.date.today().isoformat(), "date")
    lit(onto, DCT, "license", "https://creativecommons.org/licenses/by/4.0/")
    lit(onto, RDFSNS, "comment", "English Sentiment Ontology (ESO). Lexicon mined from TRAINING splits only "
        "(Eq. 1-2, prior-corrected); valence shifters are curated closed-class lists. Build report: "
        + json.dumps(report, ensure_ascii=False), lang="en")

    for c, (parent, label, comment) in SCHEMA_CLASSES.items():
        el = node(OWLNS, "Class", NS + c)
        lit(el, RDFSNS, "label", label, lang="en"); lit(el, RDFSNS, "comment", comment, lang="en")
        if parent:
            res(el, RDFSNS, "subClassOf", NS + parent)
    res(root.find(f"{{{OWLNS}}}Class[@{R('about')}='{NS}SentimentCategory']"), OWLNS, "equivalentClass", MARL + "Polarity")
    res(root.find(f"{{{OWLNS}}}Class[@{R('about')}='{NS}LexiconEntry']"), RDFSNS, "subClassOf", ONTOLEX + "LexicalEntry")
    for group in DISJOINT_GROUPS:
        el = ET.SubElement(root, f"{{{OWLNS}}}AllDisjointClasses")
        members = ET.SubElement(el, f"{{{OWLNS}}}members", {R("parseType"): "Collection"})
        for m in group:
            ET.SubElement(members, f"{{{OWLNS}}}Class", {R("about"): NS + m})
    for p, (dom, rng, functional, eq) in OBJECT_PROPS.items():
        el = node(OWLNS, "ObjectProperty", NS + p)
        res(el, RDFSNS, "domain", NS + dom); res(el, RDFSNS, "range", NS + rng)
        if functional:
            res(el, RDFNS, "type", OWLNS + "FunctionalProperty")
        if eq:
            res(el, OWLNS, "equivalentProperty", eq)
    oppo = root.find(f"{{{OWLNS}}}ObjectProperty[@{R('about')}='{NS}oppositePolarityOf']")
    res(oppo, RDFNS, "type", OWLNS + "SymmetricProperty")
    for p, (dom, dtype, eq) in DATA_PROPS.items():
        el = node(OWLNS, "DatatypeProperty", NS + p)
        res(el, RDFSNS, "domain", NS + dom); res(el, RDFSNS, "range", XSD + dtype)
        if eq:
            res(el, RDFSNS, "subPropertyOf", eq)
    # category / intensity individuals (punning-free: separate individuals)
    for c in ("Positive", "Neutral", "Negative"):
        el = node(OWLNS, "NamedIndividual", NS + f"{c}_polarity")
        res(el, RDFNS, "type", NS + c)
    for a, b in (("Positive", "Negative"),):
        el = root.find(f"{{{OWLNS}}}NamedIndividual[@{R('about')}='{NS}{a}_polarity']")
        res(el, NS, "oppositePolarityOf", NS + f"{b}_polarity")
    for lvl in INTENSITY_LEVELS:
        el = node(OWLNS, "NamedIndividual", NS + f"{lvl}_level")
        res(el, RDFNS, "type", NS + lvl)
    domains = sorted({e.domain for e in lexicon.values() if e.domain})
    for d in domains:
        el = node(OWLNS, "NamedIndividual", NS + f"domain_{_slug(d)}")
        res(el, RDFNS, "type", NS + "DomainTag"); lit(el, RDFSNS, "label", d)
    weights = {"NegationCue": 0.75, "IntensifierCue": 1.5, "DowntonerCue": 0.5, "ContrastCue": 1.5}
    for cue in cues:
        el = node(OWLNS, "NamedIndividual", NS + f"cue_{_slug(cue.kind)}_{_slug(cue.form)}")
        res(el, RDFNS, "type", NS + cue.kind)
        lit(el, RDFSNS, "label", cue.form, lang="en"); lit(el, NS, "lexicalForm", cue.form, "string")
        lit(el, NS, "weightFactor", weights[cue.kind], "decimal")
        if cue.subtype:
            lit(el, NS, "cueSubtype", cue.subtype, "string")
        if cue.kind == "NegationCue":
            lit(el, NS, "scopeWindow", 4, "integer")
    for e in sorted(lexicon.values(), key=lambda x: (x.polarity, -x.confidence, x.form)):
        el = node(OWLNS, "NamedIndividual", NS + f"lex_{_slug(e.source_dataset)}_{_slug(e.form)}")
        res(el, RDFNS, "type", NS + ("LexicalisedNegation" if e.lexicalised_negation else
                                     "MultiWordExpression" if e.is_mwe else "LexiconEntry"))
        lit(el, RDFSNS, "label", e.form, lang="en")
        lit(el, NS, "lexicalForm", e.form, "string")
        res(el, NS, "hasPolarity", NS + f"{e.polarity}_polarity")
        res(el, NS, "hasIntensity", NS + f"{e.intensity}_level")
        if e.domain:
            res(el, NS, "belongsToDomain", NS + f"domain_{_slug(e.domain)}")
        lit(el, NS, "salienceScore", e.salience, "decimal")
        lit(el, NS, "confidenceScore", e.confidence, "decimal")
        lit(el, NS, "occurrenceFrequency", e.frequency, "integer")
        lit(el, NS, "classFrequency", json.dumps(e.class_freq), "string")
        lit(el, NS, "sourceDataset", e.source_dataset, "string")
        lit(el, PROV, "wasDerivedFrom", f"{e.source_dataset}:train", "string")
    for rid, text in RULES:
        el = node(OWLNS, "NamedIndividual", NS + rid)
        res(el, RDFNS, "type", NS + "InferenceRule")
        lit(el, RDFSNS, "label", rid); lit(el, RDFSNS, "comment", text, lang="en")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
# 7. Loader (v2 schema; ElementTree, no rdflib) + matcher + features
# ---------------------------------------------------------------------------

@dataclass
class Evidence:
    span: str
    start: int
    end: int
    polarity: str
    confidence: float
    weight: float
    modifiers: List[str]
    rules: List[str]


def evidence_to_hint(evid: Sequence["Evidence"], aux: Dict[str, float], max_items: int = 5) -> str:
    pos = sorted([e for e in evid if e.polarity == "Positive"], key=lambda e: -e.weight)[:max_items]
    neg = sorted([e for e in evid if e.polarity == "Negative"], key=lambda e: -e.weight)[:max_items]
    fmt = lambda e: e.span + (" (negated)" if "negation" in e.modifiers else "")
    overall = "positive" if aux["pos"] > aux["neg"] else "negative" if aux["neg"] > aux["pos"] else "none"
    parts = [f"overall: {overall}"]
    if pos:
        parts.append("positive: " + ", ".join(fmt(e) for e in pos))
    if neg:
        parts.append("negative: " + ", ".join(fmt(e) for e in neg))
    if any(m in e.modifiers for e in evid for m in ("after_contrast", "before_contrast", "concessive_clause")):
        parts.append("contrast: yes")
    return "; ".join(parts)


class SentimentOntologyV2:
    FEATURE_NAMES = [
        "pos_mass", "neg_mass", "neu_mass", "polarity_margin", "high_int_mass", "med_int_mass",
        "n_negation_cues", "n_negated_evidence", "n_intensified", "n_downtoned", "n_contrast_cues",
        "log_match_count", "polar_coverage", "reliability", "max_pos_conf", "max_neg_conf",
    ]
    DIM = len(FEATURE_NAMES)

    def __init__(self, path: str, neg_weight: float = 0.75, int_weight: float = 1.5,
                 down_weight: float = 0.5, contrast_after: float = 1.5, contrast_before: float = 0.5,
                 neg_scope: int = 4):
        self.lex: Dict[Tuple[str, ...], LexEntry] = {}
        self.cues: Dict[Tuple[str, ...], Cue] = {}
        self.w = dict(neg=neg_weight, inten=int_weight, down=down_weight, after=contrast_after,
                      before=contrast_before)
        self.neg_scope = neg_scope
        if path:
            self._load(path)
        self.max_len = max([len(k) for k in list(self.lex) + list(self.cues)] + [1])

    @classmethod
    def from_lexicon(cls, lexicon: Dict[str, LexEntry], cues: Optional[Sequence[Cue]] = None,
                     **kw) -> "SentimentOntologyV2":
        """In-memory ontology (used for K-fold cross-fitted features, Sec. III.C)."""
        obj = cls("", **kw)
        obj.lex = {tuple(k.split()): v for k, v in lexicon.items()}
        obj.cues = {tuple(c.form.split()): c for c in (cues or curated_cues())}
        obj.max_len = max([len(k) for k in list(obj.lex) + list(obj.cues)] + [1])
        return obj

    def _load(self, path: str) -> None:
        root = ET.parse(path).getroot()
        about = f"{{{RDFNS}}}about"; resource = f"{{{RDFNS}}}resource"
        for el in root:
            if el.tag != f"{{{OWLNS}}}NamedIndividual":
                continue
            types = [c.get(resource, "").split("#")[-1] for c in el if c.tag == f"{{{RDFNS}}}type"]
            vals: Dict[str, str] = {}
            for c in el:
                k = c.tag.split("}")[-1]
                vals[k] = c.get(resource, "").split("#")[-1] if c.get(resource) else (c.text or "")
            form = vals.get("lexicalForm")
            if not form:
                continue
            key = tuple(form.split())
            if any(t in types for t in ("NegationCue", "IntensifierCue", "DowntonerCue", "ContrastCue")):
                kind = next(t for t in types if t.endswith("Cue"))
                self.cues[key] = Cue(form, kind, vals.get("cueSubtype", ""))
            elif any(t in types for t in ("LexiconEntry", "MultiWordExpression", "LexicalisedNegation")):
                pol = vals.get("hasPolarity", "Neutral_polarity").replace("_polarity", "")
                inten = vals.get("hasIntensity", "LowIntensity_level").replace("_level", "")
                self.lex[key] = LexEntry(form=form, polarity=pol, salience=float(vals.get("salienceScore", 0)),
                                         confidence=float(vals.get("confidenceScore", 1)), intensity=inten,
                                         frequency=int(float(vals.get("occurrenceFrequency", 0))),
                                         is_mwe=len(key) > 1,
                                         lexicalised_negation="LexicalisedNegation" in types,
                                         source_dataset=vals.get("sourceDataset", ""))

    # -- matching -------------------------------------------------------
    def _scan(self, toks: List[str]) -> Tuple[List[Tuple[int, int, LexEntry]], List[Tuple[int, int, Cue]]]:
        lex_hits, cue_hits = [], []
        i = 0
        while i < len(toks):
            hit = None
            for L in range(min(self.max_len, len(toks) - i), 0, -1):
                key = tuple(toks[i:i + L])
                if key in self.lex:          # lexicon first: longest match lets "not bad" beat "not"
                    hit = ("lex", L, self.lex[key]); break
                if key in self.cues:
                    hit = ("cue", L, self.cues[key]); break
            if hit is None:
                i += 1
                continue
            kind, L, obj = hit
            (lex_hits if kind == "lex" else cue_hits).append((i, i + L, obj))
            i += L
        return lex_hits, cue_hits

    def analyse(self, text: str) -> Tuple[np.ndarray, List[Evidence], Dict[str, float]]:
        toks = tokenize(text)
        lex_hits, cue_hits = self._scan(toks)
        neg_pos = [s for s, e, c in cue_hits if c.kind == "NegationCue"]
        int_pos = [(s, e) for s, e, c in cue_hits if c.kind == "IntensifierCue"]
        down_pos = [(s, e) for s, e, c in cue_hits if c.kind == "DowntonerCue"]
        after_pos = [s for s, e, c in cue_hits if c.kind == "ContrastCue" and c.subtype == "after"]
        conc_pos = [s for s, e, c in cue_hits if c.kind == "ContrastCue" and c.subtype == "concessive"]
        stop = PUNCT | set(CONTRAST_AFTER)

        def in_neg_scope(start: int) -> bool:
            for n in neg_pos:
                if n < start <= n + self.neg_scope and not any(t in stop for t in toks[n + 1:start]):
                    return True
            return False

        def clause_end(i: int) -> int:
            j = i + 1
            while j < len(toks) and toks[j] not in {",", ";", ".", ":", "!", "?"}:
                j += 1
            return j

        evid: List[Evidence] = []
        v = np.zeros(self.DIM, dtype=np.float32)
        for s, e, ent in lex_hits:
            sign = {"Positive": 1, "Negative": -1}.get(ent.polarity, 0)
            weight = ent.confidence
            mods, rules = [], []
            if not ent.lexicalised_negation and in_neg_scope(s):
                sign = -sign; weight *= self.w["neg"]; mods.append("negation"); rules.append("R1_NegationShift")
            elif ent.lexicalised_negation:
                rules.append("R6_LexicalisedNegation")
            if any(ie == s or ie == s - 1 for _, ie in int_pos):
                weight *= self.w["inten"]; mods.append("intensifier"); rules.append("R2_Intensify")
            if any(de == s or de == s - 1 for _, de in down_pos):
                weight *= self.w["down"]; mods.append("downtoner"); rules.append("R3_Downtone")
            if after_pos:
                if any(a < s for a in after_pos):
                    weight *= self.w["after"]; mods.append("after_contrast"); rules.append("R4_ContrastAfter")
                elif any(a > s for a in after_pos):
                    weight *= self.w["before"]; mods.append("before_contrast"); rules.append("R4_ContrastAfter")
            if any(c <= s < clause_end(c) for c in conc_pos):
                weight *= self.w["before"]; mods.append("concessive_clause"); rules.append("R5_Concessive")
            pol = "Positive" if sign > 0 else "Negative" if sign < 0 else "Neutral"
            evid.append(Evidence(span=ent.form, start=s, end=e, polarity=pol, confidence=ent.confidence,
                                 weight=round(float(weight), 4), modifiers=mods, rules=rules))
            if pol == "Positive":
                v[0] += weight; v[14] = max(v[14], ent.confidence)
            elif pol == "Negative":
                v[1] += weight; v[15] = max(v[15], ent.confidence)
            else:
                v[2] += weight
            if ent.intensity == "HighIntensity":
                v[4] += weight
            elif ent.intensity == "MediumIntensity":
                v[5] += weight
            v[7] += "negation" in mods; v[8] += "intensifier" in mods; v[9] += "downtoner" in mods
        v[3] = (v[0] - v[1]) / (v[0] + v[1] + 1e-6)
        v[6] = len(neg_pos); v[10] = len(after_pos) + len(conc_pos)
        v[11] = math.log1p(len(lex_hits))
        polar_tokens = sum(e.end - e.start for e in evid if e.polarity != "Neutral")
        n_words = max(1, sum(t not in PUNCT for t in toks))
        v[12] = polar_tokens / n_words
        v[13] = float(np.mean([e.confidence for e in evid])) if evid else 0.0     # r_i, Eq. (7)
        # log-scale the masses so long documents (IMDb) stay on the same scale as SST
        for k in (0, 1, 2, 4, 5):
            v[k] = math.log1p(v[k])
        for k in (6, 7, 8, 9, 10):
            v[k] = math.log1p(v[k])
        aux = dict(pos=float(np.expm1(v[0])), neg=float(np.expm1(v[1])), margin=float(v[3]),
                   reliability=float(v[13]), n_evidence=len(evid))
        return v, evid, aux

    # -- symbolic prediction / prior --------------------------------------
    def symbolic_label(self, text: str, min_margin: float = 0.0) -> Optional[str]:
        _, _, aux = self.analyse(text)
        if aux["n_evidence"] == 0 or abs(aux["pos"] - aux["neg"]) <= min_margin:
            return None
        return "Positive" if aux["pos"] > aux["neg"] else "Negative"

    def hint(self, text: str, max_items: int = 5) -> str:
        """Ontology evidence written as text, appended to the transformer input as a second segment
        (knowledge-augmented input). Example: 'overall: positive; positive: moving, genuinely;
        negative: great (negated); contrast: but'."""
        _, evid, aux = self.analyse(text)
        return evidence_to_hint(evid, aux, max_items)

    def explanation(self, text: str, prediction: Optional[str] = None, prob: Optional[float] = None,
                    refined_from: Optional[str] = None) -> Dict[str, object]:
        v, evid, aux = self.analyse(text)
        return dict(text=text, prediction=prediction, confidence=prob, refined_from=refined_from,
                    ontology_polarity=("Positive" if aux["pos"] > aux["neg"] else "Negative" if aux["neg"] > aux["pos"] else "None"),
                    pos_evidence=round(aux["pos"], 4), neg_evidence=round(aux["neg"], 4),
                    reliability=round(aux["reliability"], 4),
                    evidence=[asdict(e) for e in evid])


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------

def _read_split(path: str, text_col: Optional[str], label_col: Optional[str]):
    import pandas as pd
    df = pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")
    tc = text_col or next(c for c in df.columns if c.lower() in {"text", "sentence", "review", "tweet"})
    lc = label_col or next(c for c in df.columns if c.lower() in {"label", "sentiment", "class"})
    return df[tc].astype(str).tolist(), df[lc].astype(int).tolist()


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train", required=True); b.add_argument("--out", required=True)
    b.add_argument("--report", default=None)
    b.add_argument("--dataset_tag", default="SST2"); b.add_argument("--domain", default="MovieReviewSentence")
    b.add_argument("--labels", default="0:Negative,1:Positive",
                   help="e.g. '0:Negative,1:Neutral,2:Positive' for TweetEval")
    b.add_argument("--text_col"); b.add_argument("--label_col")
    b.add_argument("--min_df", type=int, default=5, help="0 = auto (scales with corpus size)"); b.add_argument("--q_min", type=float, default=0.70)
    b.add_argument("--mwe_gain", type=float, default=0.08); b.add_argument("--alpha", type=float, default=1.0)
    b.add_argument("--max_n", type=int, default=3); b.add_argument("--max_entries", type=int, default=0)
    b.add_argument("--external", nargs="*", default=[],
                   help="external lexicons as path:SOURCE, e.g. vader_lexicon.txt:VADER negative-words.txt:HuLiuNegative")
    e = sub.add_parser("explain")
    e.add_argument("--ontology", required=True); e.add_argument("--text", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        names = {int(k): v for k, v in (x.split(":") for x in args.labels.split(","))}
        texts, labels = _read_split(args.train, args.text_col, args.label_col)
        lex, rep = build_lexicon(texts, labels, names, args.dataset_tag, args.domain, min_df=args.min_df,
                                 q_min=args.q_min, mwe_gain=args.mwe_gain, alpha=args.alpha,
                                 max_n=args.max_n, max_entries=args.max_entries)
        rep["source_file"] = __import__("os").path.basename(args.train)
        for spec in args.external:
            path, source = spec.rsplit(":", 1)
            ext = load_external_lexicon(path, source)
            rep[f"external_{source}"] = len(ext)
            lex = merge_lexicons(lex, ext)
        rep["kept_total_after_merge"] = len(lex)
        write_owl(args.out, lex, curated_cues(), rep, title=f"English Sentiment Ontology (ESO) - {args.dataset_tag}")
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=2, ensure_ascii=False)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.cmd == "explain":
        onto = SentimentOntologyV2(args.ontology)
        print(json.dumps(onto.explanation(args.text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
