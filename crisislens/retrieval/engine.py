"""Adaptive retrieval engine.

Retrievers
  bm25   - lexical, probabilistic (implemented from scratch, retrieval/bm25.py)
  tfidf  - lexical, vector space (retrieval/tfidf.py)
  dense  - semantic bi-encoder + FAISS (retrieval/dense.py)
  graph  - relationship-oriented: scores chunks that carry typed edges between
           the query's entities in the entity graph built at ingestion
  + metadata filters (event, reporting date) applied on top of any retriever.

Adaptive mechanism
  1. Query analysis extracts features: events, locations, agencies, dates/years,
     impact metrics, quoted exact terms and cue words (relational / comparative /
     temporal / open "why/how").
  2. An intent label is predicted - by the fine-tuned transformer intent
     classifier if available (models/intent_minilm), else by transparent rules.
  3. Intent -> retriever weights; results fused with *weighted* Reciprocal
     Rank Fusion:  RRF(d) = sum_r w_r / (k + rank_r(d))   (Cormack et al. 2009).
     RRF uses ranks only, so BM25 scores (unbounded) and cosine scores ([-1,1])
     need no score calibration.
  4. Temporal queries: "by/as of <date>" keeps only sources published up to that
     date (what was known then); "final/official/latest" boosts the most recent
     official sources. Event filter: chunks of other events are removed
     (relaxed automatically if fewer than top_k candidates remain).
"""
from __future__ import annotations
import re, time
from collections import defaultdict
from dataclasses import dataclass
from .. import crisis as cr
from ..entities import find_agencies

INTENTS = ["exact_lookup", "semantic", "temporal", "relational", "comparative"]

WEIGHTS = {
    "exact_lookup": {"bm25": 1.0, "tfidf": 0.5, "dense": 0.5, "graph": 0.2},
    "semantic":     {"bm25": 0.4, "tfidf": 0.2, "dense": 1.0, "graph": 0.2},
    "temporal":     {"bm25": 1.0, "tfidf": 0.3, "dense": 0.6, "graph": 0.1},
    "relational":   {"bm25": 0.5, "tfidf": 0.2, "dense": 0.6, "graph": 1.0},
    "comparative":  {"bm25": 1.0, "tfidf": 0.3, "dense": 0.7, "graph": 0.3},
}
REL_CUES = re.compile(r"\b(respond\w*|relief|aid|deploy\w*|rescue\w*|agenc\w+|organi[sz]ations?|who (?:reported|issued|declared)|"
                      r"which (?:agenc|organi)\w*|landfall|relationship|related|linked|connect\w*|declared|coordinat\w*|involved)\b", re.I)
CMP_CUES = re.compile(r"\b(compare[sd]?|comparison|versus|vs\.?|deadlier|more (?:deaths|people|damage)|fewer|higher|lower|"
                      r"which (?:event|storm|hurricane|earthquake|disaster|state|country)|both|difference between|differ\w*|than|combined|total of all)\b", re.I)
TEMP_CUES = re.compile(r"\b(change[sd]?|evolv\w+|over time|initial(?:ly)?|first reports?|early reports?|later|final|latest|"
                       r"revis\w+|updated?|as of|by (?:\d|january|february|march|april|may|june|july|august|september|october|november|december)|"
                       r"rose|increase[sd]?|grew|days? after|weeks? after|months? after|timeline)\b", re.I)
SEM_CUES = re.compile(r"\b(why|how (?!many|much)|explain|describe|what (?:caused|made|contributed|led)|causes?|reasons?|"
                      r"factors?|lessons?|challenges?|impact on|consequences?)\b", re.I)
METRIC_Q = {"deaths": r"\bdeaths?\b|\bdead\b|\bdied\b|\bdie\b|\bkill|fatalit|death toll|casualt|\blives\b",
            "missing": r"missing|unaccounted", "injured": r"injur|wounded",
            "displaced": r"displac|homeless|evacuat", "damage": r"damage|cost|loss|billion|dollar",
            "magnitude": r"magnitude|how strong", "buildings": r"building|homes|collaps"}
DEF_Q = {"direct": r"\bdirect", "indirect": r"\bindirect", "confirmed": r"confirmed"}


@dataclass
class QueryAnalysis:
    query: str
    events: list
    locations: list
    agencies: list
    dates: list
    years: list
    metrics: list
    definition: str | None
    quoted: list
    cues: dict
    time_mode: str = "any"        # any | as_of | latest | evolution
    unknown_events: list = None
    intent: str = ""
    intent_source: str = "rules"
    intent_conf: float | None = None

    def as_dict(self):
        return self.__dict__.copy()


def analyse(query: str) -> QueryAnalysis:
    low = query.lower()
    dates = cr.find_dates(query)
    tm = "any"
    if re.search(r"\b(by|as of|on|before|until)\b", low) and dates:
        tm = "as_of"
    elif re.search(r"\b(final|latest|official|current|most recent|ultimately|in total)\b", low):
        tm = "latest"
    elif re.search(r"\b(change[sd]?|evolv\w+|over time|initial|first reports?|early reports?|revis\w+|timeline|rose)\b", low):
        tm = "evolution"
    definition = next((d for d, rx in DEF_Q.items() if re.search(rx, low)), None)
    return QueryAnalysis(
        query=query, events=cr.find_events(query), locations=list(dict.fromkeys(l for l, _ in cr.find_locations(cr._mask_events(query)))),
        agencies=find_agencies(query), dates=dates, years=cr.query_years(query),
        metrics=[m for m, rx in METRIC_Q.items() if re.search(rx, low)], definition=definition,
        quoted=re.findall(r"\"([^\"]+)\"", query),
        cues={"relational": bool(REL_CUES.search(query)), "comparative": bool(CMP_CUES.search(query)),
              "temporal": bool(TEMP_CUES.search(query)), "semantic": bool(SEM_CUES.search(query))},
        time_mode=tm, unknown_events=cr.unknown_events(query))


def rule_intent(a: QueryAnalysis) -> str:
    """Transparent baseline router (also the fallback when no model is trained)."""
    if len(a.events) >= 2 or (a.cues["comparative"] and (len(a.locations) >= 2 or len(a.events) >= 2)):
        return "comparative"
    if a.cues["relational"] and not a.metrics:
        return "relational"
    if a.time_mode in ("as_of", "evolution"):
        return "temporal"
    if a.cues["semantic"] and not (a.metrics and re.match(r"\s*how many|\s*what (was|is) the", a.query, re.I)):
        return "semantic"
    if a.quoted or a.metrics:
        return "exact_lookup"
    if a.cues["relational"]:
        return "relational"
    return "semantic"


class IntentModel:
    """Wrapper around the fine-tuned transformer intent classifier (train_intent.py).
    Falls back to rules if the model directory is missing."""
    def __init__(self, path):
        self.ok = False
        try:
            from pathlib import Path
            if Path(path, "config.json").exists():
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.tok = AutoTokenizer.from_pretrained(path)
                self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
                self.torch = torch
                self.ok = True
        except Exception as e:
            print(f"[router] intent model unavailable ({e}); using rules")

    def predict(self, q):
        with self.torch.no_grad():
            x = self.tok(q, return_tensors="pt", truncation=True, max_length=64)
            p = self.model(**x).logits.softmax(-1)[0]
        i = int(p.argmax())
        return self.model.config.id2label[i], float(p[i])


class RetrievalEngine:
    def __init__(self, kb, intent_model: IntentModel | None = None):
        self.kb = kb
        self.intent_model = intent_model

    # ---------------------------------------------------------- single retrievers
    def run(self, name: str, query: str, k: int, allowed_ids: set | None = None):
        kb = self.kb
        if name == "bm25":
            allowed = None if allowed_ids is None else {i for i, c in enumerate(kb.bm25.ids) if c in allowed_ids}
            return kb.bm25.search(query, k, allowed)
        if name == "tfidf":
            allowed = None if allowed_ids is None else {i for i, c in enumerate(kb.tfidf.ids) if c in allowed_ids}
            return kb.tfidf.search(query, k, allowed)
        if name == "dense":
            if not kb._ensure_dense():
                return []
            q = kb.embedder.encode([query])[0]
            res = kb.dense.search(q, k * 6 if allowed_ids is not None else k)
            if allowed_ids is not None:
                res = [r for r in res if r[0] in allowed_ids]
            return res[:k]
        if name == "graph":
            return self.graph_search(query, k, allowed_ids)
        raise ValueError(name)

    def graph_search(self, query, k, allowed_ids=None):
        """score(chunk) = sum over edges incident to query nodes:
             w = 0.3 for co_mentioned, 1.0 for a typed relation,
                 2.0 if the relation type matches the query cue,
                 +1.0 if BOTH endpoints are query entities."""
        kb = self.kb
        a = analyse(query)
        nodes = a.events + a.locations + a.agencies
        if not nodes:
            return []
        low = query.lower()
        cue_rel = ("responded_in" if re.search(r"respond|relief|aid|deploy|rescue", low) else
                   "landfall_in" if "landfall" in low else
                   "reported" if re.search(r"report|issued|confirm|announc|who (?:said|counted)", low) else
                   "affected" if re.search(r"affect|hit|struck|worst", low) else None)
        qset = set(nodes)
        scores = defaultdict(float)
        for n in nodes:
            for nb, edges in kb.graph.get(n, {}).items():
                for rel, cid in edges:
                    if allowed_ids is not None and cid not in allowed_ids:
                        continue
                    w = 0.3 if rel == "co_mentioned" else 1.0
                    if cue_rel and rel == cue_rel:
                        w = 2.0
                    if nb in qset and nb != n:
                        w += 1.0
                    scores[cid] += w
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    # ---------------------------------------------------------- adaptive
    def route(self, query: str) -> QueryAnalysis:
        a = analyse(query)
        if self.intent_model is not None and self.intent_model.ok:
            a.intent, a.intent_conf = self.intent_model.predict(query)
            a.intent_source = "transformer"
        else:
            a.intent = rule_intent(a)
        return a

    def candidate_filter(self, a: QueryAnalysis, use_temporal=True, use_entity=True):
        """Metadata pre-filter (event + reporting date). Returns a set of chunk ids or None."""
        kb = self.kb
        allowed = None
        if use_entity and a.events:
            allowed = {cid for cid, ch in kb.chunks.items() if set(a.events) & set(ch["events"])}
        if use_temporal and a.time_mode == "as_of" and a.dates:
            limit = max(a.dates)
            tset = {cid for cid, ch in kb.chunks.items() if ch["as_of"] and ch["as_of"] <= limit}
            allowed = tset if allowed is None else (allowed & tset)
        if allowed is not None and len(allowed) < kb.cfg.top_k:
            return None   # relax: too restrictive
        return allowed

    def search(self, query: str, strategy: str = "adaptive", k: int | None = None,
               use_temporal=True, use_entity=True, return_debug=False, analysis: QueryAnalysis | None = None):
        """strategy: 'adaptive' | 'rrf_equal' | one of bm25/tfidf/dense/graph"""
        kb = self.kb
        k = k or kb.cfg.top_k
        ck = max(kb.cfg.candidate_k, k)
        t0 = time.perf_counter()
        a = analysis or self.route(query)
        debug = {"analysis": a.as_dict(), "strategy": strategy}
        allowed = self.candidate_filter(a, use_temporal, use_entity) if strategy == "adaptive" else None
        debug["filtered_to"] = None if allowed is None else len(allowed)
        if strategy in ("bm25", "tfidf", "dense", "graph"):
            fused = self.run(strategy, query, k)
            debug["weights"] = {strategy: 1.0}
        else:
            weights = dict(WEIGHTS[a.intent]) if strategy == "adaptive" else {"bm25": 1, "tfidf": 1, "dense": 1, "graph": 1}
            if not kb.use_dense:
                weights.pop("dense", None)
            debug["weights"] = weights
            runs = {r: self.run(r, query, ck, allowed) for r in weights}
            debug["per_retriever"] = {r: [c for c, _ in res[:5]] for r, res in runs.items()}
            fused_s = defaultdict(float)
            for r, res in runs.items():
                for rank, (cid, _) in enumerate(res, start=1):
                    fused_s[cid] += weights[r] / (kb.cfg.rrf_k + rank)
            if strategy == "adaptive" and use_temporal and a.time_mode == "latest" and fused_s:
                # prefer the most recent and official sources (final reports supersede early news)
                dates = sorted({kb.chunks[c]["as_of"] for c in fused_s if kb.chunks[c]["as_of"]})
                for c in fused_s:
                    d = kb.chunks[c]["as_of"]
                    rec = (dates.index(d) + 1) / len(dates) if d in dates else 0.0
                    off = 1.0 if kb.chunks[c]["doc_type"] in ("official_report", "official_data") else 0.0
                    fused_s[c] *= 1.0 + 0.3 * rec + 0.3 * off
            fused = sorted(fused_s.items(), key=lambda x: -x[1])[:k]
        debug["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return (fused, debug) if return_debug else fused
