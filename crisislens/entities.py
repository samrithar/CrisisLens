"""Named-entity and relationship extraction.

Two layers:
1. Domain gazetteers + regex (crisis.py): EVENT, LOC (with country/region
   hierarchy), AGENCY, DATE, impact quantities.  High precision on the entity
   types the investigation needs and fully explainable.
2. spaCy en_core_web_sm statistical NER (if installed) adds generic
   PERSON / ORG / GPE entities that are not in the gazetteers.

Relations (typed edges for the entity graph):
  (agency) -[reported]-> (event)          "the NHC reported / said / confirmed"
  (event)  -[landfall_in]-> (location)    "made landfall near Perry, Florida"
  (event)  -[affected]-> (location)       casualty/damage fact located in X
  (agency) -[responded_in]-> (location)   "FEMA deployed ... to North Carolina"
  (location) -[part_of]-> (location)      gazetteer hierarchy (North Carolina -> United States)
  (x) -[co_mentioned]- (y)                fallback: same sentence
Pattern-based extraction was chosen over a trained relation classifier because
there is no labelled relation data for this domain; the patterns are evaluated
on a hand-checked sample (report section 6.1).
"""
from __future__ import annotations
import re
from . import crisis as cr

AGENCIES = {
    "national hurricane center": "NHC", "nhc": "NHC", "noaa": "NOAA", "national weather service": "NWS", "nws": "NWS",
    "fema": "FEMA", "federal emergency management agency": "FEMA", "usgs": "USGS", "u.s. geological survey": "USGS",
    "united states geological survey": "USGS", "afad": "AFAD", "disaster and emergency management presidency": "AFAD",
    "world health organization": "WHO", "who": "WHO", "red cross": "Red Cross", "red crescent": "Red Crescent",
    "ifrc": "IFRC", "united nations": "UN", "un": "UN", "ocha": "OCHA", "unicef": "UNICEF", "white helmets": "White Helmets",
    "syrian civil defence": "White Helmets", "moroccan interior ministry": "Moroccan Interior Ministry",
    "interior ministry": "Interior Ministry", "national guard": "National Guard", "coast guard": "Coast Guard",
    "national disaster risk reduction and management authority": "NDRRMA", "ndrrma": "NDRRMA",
    "nepal police": "Nepal Police", "nepali police": "Nepal Police", "armed police force": "Armed Police Force",
    "nepal army": "Nepal Army", "nepalese army": "Nepal Army", "nepal red cross": "Nepal Red Cross",
    "xinhua": "Xinhua", "chinese authorities": "Chinese authorities", "funvisis": "FUNVISIS",
    "health ministry": "Health Ministry", "ministry of health": "Health Ministry", "civil protection": "Civil Protection",
    "protección civil": "Civil Protection", "state administration council": "State Administration Council",
    "military government": "Myanmar military government", "junta": "Myanmar military government",
    "national unity government": "National Unity Government", "odpem": "ODPEM", "undp": "UNDP", "wfp": "WFP",
    "world food programme": "WFP", "usaid": "USAID", "european union": "EU", "echo": "ECHO", "copernicus": "Copernicus",
    "pager": "USGS",
}
_AG_RE = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, AGENCIES), key=len, reverse=True)) + r")(?![\w])", re.I)
_REPORT = re.compile(r"\b(said|says|reported|reports|announced|confirmed|estimated|stated|according to|counted|recorded|issued)\b", re.I)
_LANDFALL = re.compile(r"landfall\s+(?:\w+\s+){0,4}?(?:near|in|at|on|over)\s+", re.I)
_RESPOND = re.compile(r"\b(deployed|sent|dispatched|provided|delivered|distributed|approved|declared|rescued|evacuated|opened shelters)\b", re.I)

_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception:
            _nlp = False
    return _nlp


def find_agencies(text: str) -> list[str]:
    out = []
    for m in _AG_RE.finditer(text):
        tok = m.group(1)
        if tok.lower() in {"who", "un"} and tok not in {"WHO", "UN"}:   # avoid the pronoun 'who'
            continue
        out.append(AGENCIES[tok.lower()])
    return out


def extract_entities(text: str, doc_event: str | None = None, use_spacy: bool = False) -> list[dict]:
    ents = []
    for e in cr.find_events(text):
        ents.append({"label": "EVENT", "norm": e})
    for loc, _ in cr.find_locations(text):
        ents.append({"label": "LOC", "norm": loc})
    for a in find_agencies(text):
        ents.append({"label": "AGENCY", "norm": a})
    for d in cr.find_dates(text):
        ents.append({"label": "DATE", "norm": d})
    if use_spacy and nlp():
        for e in nlp()(text[:5000]).ents:
            if e.label_ in {"PERSON", "ORG", "GPE", "NORP"}:
                ents.append({"label": e.label_, "norm": e.text})
    seen, out = set(), []
    for e in ents:
        k = (e["label"], e["norm"])
        if k not in seen:
            seen.add(k); out.append(e)
    return out


def extract_relations(sentence: str, doc_event: str | None = None) -> list[tuple[str, str, str]]:
    rels = []
    evs = cr.find_events(sentence) or ([doc_event] if doc_event else [])
    locs = [l for l, _ in cr.find_locations(sentence)]
    ags = find_agencies(sentence)
    ev = evs[0] if evs else None
    if ev and ags and _REPORT.search(sentence):
        rels += [(a, "reported", ev) for a in ags]
    m = _LANDFALL.search(sentence)
    if ev and m:
        after = [l for l, p in cr.find_locations(sentence) if p >= m.end() - 2]
        if after:
            rels.append((ev, "landfall_in", after[0]))
    if ags and locs and _RESPOND.search(sentence):
        rels += [(a, "responded_in", l) for a in ags for l in locs]
    if ev and locs and re.search(r"\b(killed|deaths?|died|damage|destroy\w*|flood\w*|collaps\w*|affected|devastat\w*|struck|hit)\b", sentence, re.I):
        rels += [(ev, "affected", l) for l in locs]
    for l in locs:
        par = cr.loc_parent(l)
        if par and par != "World":
            rels.append((l, "part_of", par))
    nodes = list(dict.fromkeys(([ev] if ev else []) + locs + ags))
    typed = {(h, t) for h, _, t in rels}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if (nodes[i], nodes[j]) not in typed and (nodes[j], nodes[i]) not in typed:
                rels.append((nodes[i], "co_mentioned", nodes[j]))
    return rels
