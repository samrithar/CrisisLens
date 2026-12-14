"""Multi-step investigation (requirements D, E, F).

  question
    -> route (intent) -> DECOMPOSE into sub-questions
    -> for each hop: retrieve -> extract candidate facts / evidence sentences
         (bridge hops feed their answer into the next hop's query)
    -> reconcile candidates with the discrepancy cascade (contradiction.py)
    -> combine findings: comparisons, changes over time, shares  (INFERENCES)
    -> compose claims with citations (extractive, or Ollama-written then re-verified)
    -> VERIFY every claim; missing hop -> one broadened re-retrieval -> MISSING
    -> answer / answer_with_missing / abstain

Output sections (requirement E): supported_facts, conflicts (genuine),
explained_differences, inferences, missing, uncertainty - each with sources.

Decomposition is rule-based (patterns over the query analysis): comparison of
events or places, evolution over time, ranking ("worst-hit state") and bridge
questions ("the state where Helene made landfall"). Rules are deterministic and
testable; an LLM decomposer would add latency and a failure mode that needs its
own verification. The ablation (experiments/exp_ablation.py) switches
decomposition off to show that multi-hop answers depend on combining hops.
"""
from __future__ import annotations
import json, re, time, urllib.request
from collections import Counter
from dataclasses import dataclass, field
from . import crisis as cr
from .contradiction import compare_facts, textual_contradictions, GENUINE
from .retrieval.engine import RetrievalEngine, analyse, QueryAnalysis
from .textutils import sentences, tokenize
from .verify import Verifier
from .entities import extract_relations

BRIDGE = re.compile(r"\b(?:the\s+)?(state|country|region|place|province)\s+where\s+(.+?)\s+(made landfall|struck|hit|was centered|was centred|had its epicent(?:er|re))", re.I)
RANK = re.compile(r"\b(which|what)\s+(state|country|region|province|place|district|municipality|parish|department|city)\b.*\b(most|highest|worst|largest|deadliest|fewest|least)\b", re.I)


@dataclass
class SubQ:
    text: str
    kind: str                       # fact | text | bridge | rank | evolution
    event: str | None = None
    metric: str | None = None
    definition: str | None = None
    location: str | None = None
    time_mode: str = "any"
    date_limit: str | None = None
    official_only: bool = False
    result: dict = field(default_factory=dict)


def _metric_word(m):
    return {"deaths": "deaths killed", "damage": "damage billion", "missing": "missing", "injured": "injured",
            "displaced": "displaced evacuated", "magnitude": "magnitude", "buildings": "buildings collapsed destroyed"}.get(m, m or "")


class Investigator:
    def __init__(self, kb, engine: RetrievalEngine, verifier: Verifier, nli=None, cfg=None, use_fact_index=True):
        self.kb, self.engine, self.verifier, self.nli = kb, engine, verifier, nli
        self.cfg = cfg or kb.cfg
        self.use_fact_index = use_fact_index
        self.source_filter = None

    # ================================================================ decomposition
    def decompose(self, q: str, a: QueryAnalysis, enabled: bool = True) -> list[SubQ]:
        metric = a.metrics[0] if a.metrics else None
        if metric == "magnitude" and len(a.metrics) > 1:
            metric = a.metrics[1]
        date_limit = max(a.dates) if (a.time_mode == "as_of" and a.dates) else None
        base = dict(metric=metric, definition=a.definition, time_mode=a.time_mode, date_limit=date_limit,
                    official_only=bool(re.search(r"\b(official report|nhc|national hurricane center|usgs|pager|according to the official)\b", q, re.I)))
        if not enabled or not metric:
            ev = a.events[0] if a.events else None
            return [SubQ(q, "fact" if metric else "text", event=ev, location=a.locations[0] if a.locations else None, **base)]
        m = BRIDGE.search(q)
        if m:
            ev = (cr.find_events(m.group(2)) or a.events or [None])[0]
            return [SubQ(f"Where did {cr.EVENTS.get(ev, {}).get('name', m.group(2))} {m.group(3)}?", "bridge", event=ev,
                         time_mode="any"),
                    SubQ(q, "fact", event=ev, **base)]          # location filled from the bridge hop
        if len(a.events) >= 2:
            return [SubQ(f"{_metric_word(metric)} {cr.EVENTS[e]['name']} " + " ".join(a.locations), "fact",
                         event=e, location=a.locations[0] if len(a.locations) == 1 else None, **base)
                    for e in a.events]
        ev = a.events[0] if a.events else None
        if len(a.locations) >= 2:
            return [SubQ(f"{_metric_word(metric)} {cr.EVENTS.get(ev, {}).get('name', '')} {l}", "fact",
                         event=ev, location=l, **base) for l in a.locations]
        if RANK.search(q):
            return [SubQ(q, "rank", event=ev, **base)]
        if a.time_mode == "evolution":
            name = cr.EVENTS.get(ev, {}).get("name", "")
            return [SubQ(f"initial early reported {_metric_word(metric)} {name}", "evolution", event=ev,
                         location=a.locations[0] if a.locations else None, **{**base, "time_mode": "evolution"})]
        return [SubQ(q, "fact", event=ev, location=a.locations[0] if a.locations else None, **base)]

    # ================================================================ retrieval per hop
    def _retrieve(self, sq: SubQ, k: int, broaden: bool = False, strategy: str = "adaptive"):
        a = analyse(sq.text)
        if sq.event and not a.events:
            a.events = [sq.event]
        if sq.date_limit:
            a.time_mode, a.dates = "as_of", [sq.date_limit]
        a.intent = self.engine.route(sq.text).intent
        if broaden:
            return self.engine.search(sq.text + " " + _metric_word(sq.metric), strategy="rrf_equal", k=k * 2)
        return self.engine.search(sq.text, strategy=strategy, k=k, analysis=a)

    def _candidates(self, sq: SubQ, chunk_ids: list[str]) -> list[cr.Fact]:
        """Candidate facts = facts in the retrieved chunks PLUS (if the event is known) every fact of
        that event and metric from the structured fact index built at ingestion (hybrid text + fact
        retrieval: a headline figure in an infobox is often not in the top-k text chunks)."""
        cset = set(chunk_ids)
        out = []
        for f in self.kb.facts:
            if f.metric != sq.metric:
                continue
            if f.chunk_id not in cset and not (self.use_fact_index and sq.event and f.event == sq.event):
                continue
            if self.source_filter and not any(sf in f.doc_id for sf in self.source_filter):
                continue
            if sq.event and f.event and f.event != sq.event:
                continue
            if sq.date_limit and f.as_of and f.as_of > sq.date_limit:
                continue
            out.append(f)
        return out

    def _select(self, sq: SubQ, cands: list[cr.Fact]) -> tuple[cr.Fact | None, list[cr.Fact]]:
        """Pick the answer fact. Preference order:
        location match > definition match > reporting-time rule > officialness > corroboration."""
        if not cands:
            return None, []
        def_want = sq.definition or "total"
        if sq.location:
            pool = [f for f in cands if f.location == sq.location] or \
                   [f for f in cands if f.location is None and sq.location in f.sentence]
        else:   # event-level question: unscoped figures or the event's main country (not 'Brazil: 2')
            main = set(cr.EVENTS.get(sq.event, {}).get("countries", []))
            nat = [f for f in cands if f.location is None or f.location in main]
            pool = nat or cands
        if not pool:
            return None, cands
        pool_def = [f for f in pool if f.definition == def_want] or pool
        if sq.official_only:
            pool_def = [f for f in pool_def if f.source_type in ("official_report", "official_data")] or pool_def
        support = Counter(f.value for f in pool_def)
        official = lambda f: 1 if f.source_type in ("official_report", "official_data") else 0
        if sq.metric == "magnitude":   # physical measurement: the official seismological value of the main shock
            key = lambda f: (official(f), f.value, f.as_of or "")
        elif sq.time_mode == "evolution":
            key = lambda f: (f.as_of or "", support[f.value])
        elif sq.location:   # place-level question: latest figure for that place
            # latest date; among figures of that date the largest is the cumulative total for the place
            # (smaller ones are breakdowns such as "213 Indians" among the dead), then summary statements
            key = lambda f: (f.as_of or "", f.value, f.headline, official(f))
        else:
            # event-level question: a summary statement (infobox line > "death toll ..." sentence) outranks a
            # passing mention of a sub-incident ("15 deaths in a collapsed tower"); then the latest report wins
            key = lambda f: (min(f.headline, 1), f.as_of or "", f.headline, official(f), support[f.value], f.value)
        best = max(pool_def, key=key)
        return best, cands

    # ================================================================ main
    def investigate(self, question: str, strategy: str = "adaptive", decompose: bool = True,
                    verify: bool = True, k: int | None = None) -> dict:
        t0 = time.perf_counter()
        k = k or self.cfg.top_k
        a = self.engine.route(question)
        # "according to the National Hurricane Center / USGS / Wikipedia" -> restrict figures to that source
        self.source_filter = ([s for k, s in (("national hurricane center", "__nhc__"), ("nhc", "__nhc__"), ("usgs", "__usgs__"),
                                               ("geological survey", "__usgs__"), ("wikipedia", "__wikipedia__"))
                               if k in question.lower()] or None)
        subqs = self.decompose(question, a, enabled=decompose)
        timings = {"route_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if a.unknown_events and not a.events:      # scope check: the event is not covered by the corpus
            return self._out_of_scope(question, a, t0)
        all_chunks, hops = [], []
        claims, inferences, explained, conflicts, missing, uncertainty = [], [], [], [], [], []
        ambiguous = cr.is_ambiguous(question)
        if ambiguous:
            uncertainty.append("Ambiguous event reference: the question matches " +
                               " and ".join(f"{cr.EVENTS[e]['name']} ({cr.EVENTS[e]['start']})" for e in ambiguous) +
                               ". Each is answered separately; add the year or month to disambiguate.")
        answer_facts: list[tuple[SubQ, cr.Fact]] = []
        t1 = time.perf_counter()
        for i, sq in enumerate(subqs):
            if sq.kind == "bridge":
                res = self._retrieve(sq, k, strategy=strategy)
                cids = [c for c, _ in res]
                loc = self._bridge_location(sq.event, cids, level="country" if re.search(r"\bcountry\b", question, re.I) else "region")
                hops.append({"hop": i + 1, "subquestion": sq.text, "kind": "bridge", "retrieved": cids[:k], "answer": loc})
                all_chunks += cids
                if loc:
                    nxt = subqs[i + 1]
                    nxt.location = loc
                    nxt.text = f"{_metric_word(nxt.metric)} {cr.EVENTS.get(nxt.event, {}).get('name', '')} {loc}"
                    claims.append(self._claim_text(f"{cr.EVENTS.get(sq.event, {}).get('name', 'The event')} made landfall in {loc}.",
                                                   self._chunks_mentioning(cids, loc)))
                else:
                    missing.append(f"Could not resolve: {sq.text}")
                continue
            res = self._retrieve(sq, k, strategy=strategy)
            cids = [c for c, _ in res]
            if sq.kind == "text" or not sq.metric:
                hops.append({"hop": i + 1, "subquestion": sq.text, "kind": "text", "retrieved": cids})
                all_chunks += cids
                for s, cid in self._top_sentences(question, cids, 3, relational=a.intent == "relational"):
                    claims.append(self._claim_text(s, [cid]))
                continue
            cands = self._candidates(sq, cids)
            if sq.kind == "rank":
                ranked = self._rank(sq, cands)
                hops.append({"hop": i + 1, "subquestion": sq.text, "kind": "rank", "retrieved": cids,
                             "answer": [f.short() for f in ranked[:5]]})
                all_chunks += cids
                if ranked:
                    for f in ranked[:3]:
                        claims.append(self._fact_claim(f))
                        answer_facts.append((sq, f))
                    if len(ranked) >= 2:
                        inferences.append({"text": f"{ranked[0].location} has the highest reported figure among the "
                                                   f"{len(ranked)} places found ({ranked[0].value:,.0f} vs next {ranked[1].value:,.0f}).",
                                           "depends_on": [ranked[0].chunk_id, ranked[1].chunk_id], "kind": "ranking"})
                else:
                    missing.append(f"No place-level figures found for: {sq.text}")
                continue
            best, cands = self._select(sq, cands)
            if best is None:   # self-evaluation: one broadened retrieval round before declaring MISSING
                res = self._retrieve(sq, k, broaden=True)
                cids2 = [c for c, _ in res]
                best, cands = self._select(sq, self._candidates(sq, cids2))
                cids = cids + [c for c in cids2 if c not in cids]
                if best is not None:
                    uncertainty.append(f"'{sq.text}' needed a second, broadened retrieval round.")
            hops.append({"hop": i + 1, "subquestion": sq.text, "kind": sq.kind, "retrieved": cids[:k],
                         "answer": best.short() if best else None, "n_candidates": len(cands)})
            all_chunks += cids
            if best is None:
                missing.append(f"No evidence found for: {sq.text}" + (f" (location {sq.location})" if sq.location else ""))
                continue
            if sq.kind == "evolution":
                timeline = self._timeline(sq, cands)
                for f in timeline:
                    claims.append(self._fact_claim(f))
                if len(timeline) >= 2:
                    first, last = timeline[0], timeline[-1]
                    ch = last.value - first.value
                    pct = ch / first.value * 100 if first.value else float("nan")
                    inferences.append({"text": f"The reported figure changed from {first.value:,.0f} ({first.as_of}) to "
                                               f"{last.value:,.0f} ({last.as_of}), a change of {ch:+,.0f} ({pct:+.0f}%).",
                                       "depends_on": [first.chunk_id, last.chunk_id], "kind": "change",
                                       "value": pct, "recomputed": (last.value - first.value) / first.value * 100 if first.value else pct})
                answer_facts.append((sq, timeline[-1] if timeline else best))
            else:
                claims.append(self._fact_claim(best))
                answer_facts.append((sq, best))
            # reconcile the chosen fact with every other candidate of the same metric
            seen = set()
            for f in cands:
                if f is best or (f.value, f.location, f.definition, f.as_of) in seen or \
                        (f.sentence == best.sentence and not (f.reporter and best.reporter and f.reporter != best.reporter)):
                    continue   # facts listed in one statement are not independent reports (unless two sources are quoted)
                seen.add((f.value, f.location, f.definition, f.as_of))
                c = compare_facts(best, f)
                if c.label == "consistent":
                    continue
                (conflicts if c.label == GENUINE else explained).append(c.as_dict())
        timings["retrieve_reconcile_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        # combine findings across hops (comparative inference)
        facts_only = [(sq, f) for sq, f in answer_facts if sq.kind == "fact"]
        if len(facts_only) >= 2 and not ambiguous:
            (s1, f1), (s2, f2) = facts_only[0], facts_only[1]
            lab1 = cr.EVENTS.get(f1.event, {}).get("name", f1.event) if f1.event != f2.event else f1.location
            lab2 = cr.EVENTS.get(f2.event, {}).get("name", f2.event) if f1.event != f2.event else f2.location
            hi, lo, lh, ll = (f1, f2, lab1, lab2) if f1.value >= f2.value else (f2, f1, lab2, lab1)
            ratio = hi.value / lo.value if lo.value else float("inf")
            inferences.append({"text": f"{lh} has the higher figure: {hi.value:,.0f} vs {lo.value:,.0f} for {ll} "
                                       f"({ratio:.1f}x). This comparison combines evidence from two separate sources.",
                               "depends_on": [hi.chunk_id, lo.chunk_id], "kind": "comparison",
                               "value": ratio, "recomputed": hi.value / lo.value if lo.value else ratio})
            if f1.definition != f2.definition or (f1.as_of[:4] != f2.as_of[:4]):
                uncertainty.append("The compared figures differ in definition or reporting date; comparison is indicative.")
        if len(facts_only) == 1 and facts_only[0][1].definition == "total" and facts_only[0][1].metric == "deaths":
            f = facts_only[0][1]
            direct = [x for x in self.kb.facts if x.chunk_id == f.chunk_id and x.definition == "direct" and x.location == f.location]
            if direct:
                d = direct[0]
                inferences.append({"text": f"About {d.value / f.value:.0%} of the reported deaths were direct "
                                           f"({d.value:,.0f} of {f.value:,.0f}).", "depends_on": [f.chunk_id],
                                   "kind": "share", "value": d.value / f.value, "recomputed": d.value / f.value})

        # textual contradictions among top evidence sentences (NLI)
        t2 = time.perf_counter()
        if self.nli is not None and getattr(self.nli, "ok", False) and a.intent in ("semantic", "relational"):
            items = [{"text": s, "chunk_id": cid, "event": self.kb.chunks[cid]["event"], "as_of": self.kb.chunks[cid]["as_of"]}
                     for s, cid in self._top_sentences(question, list(dict.fromkeys(all_chunks))[:8], 6)]
            for x in textual_contradictions(items, self.nli, max_pairs=15):
                (conflicts if x["label"] == GENUINE else explained).append(x)
        timings["nli_ms"] = round((time.perf_counter() - t2) * 1000, 1)

        # optional LLM wording (claims are re-verified, so the LLM cannot add unsupported facts silently)
        summary = None
        if self.cfg.generator == "ollama" and claims:
            summary = self._ollama_summary(question, claims, inferences)
            if summary:
                ev = [cid for c in claims for cid in c["evidence"]]
                claims = claims + [self._claim_text(s, list(dict.fromkeys(ev))[:6], generated=True)
                                   for s in sentences(summary)]

        # verification
        t3 = time.perf_counter()
        checks = []
        if verify:
            for c in claims:
                evid = [{"chunk_id": cid, "text": self.kb.chunks[cid]["text"], "event": self.kb.chunks[cid]["event"]}
                        for cid in c["evidence"] if cid in self.kb.chunks]
                checks.append({**self.verifier.check_claim(c["text"], evid), "generated": c.get("generated", False)})
            for inf in inferences:
                if "value" in inf:
                    checks.append({**self.verifier.check_inference(inf["text"], inf["value"], inf["recomputed"]),
                                   "generated": False, "inference": True})
        else:
            checks = [{"claim": c["text"], "verdict": "supported", "reasons": [], "evidence": c["evidence"],
                       "generated": c.get("generated", False)} for c in claims]
        timings["verify_ms"] = round((time.perf_counter() - t3) * 1000, 1)
        subq_ok = []
        for h in hops:
            ok = bool(h.get("answer")) or (h["kind"] == "text" and any(c["verdict"] == "supported" for c in checks))
            subq_ok.append(ok)
        decision = self.verifier.decide([c for c in checks if not c.get("inference")], subq_ok, self.cfg.min_support_ratio)
        if decision["action"] == "abstain":
            uncertainty.append("Evidence is insufficient or unverified; the system abstains from a definitive answer.")

        # uncertainty notes
        for sq, f in answer_facts:
            if f.qualifier == "lower_bound":
                uncertainty.append(f"'{f.raw}' is a lower bound; the true figure may be higher.")
            n_src = len({x.doc_id for x in self.kb.facts if x.event == f.event and x.metric == f.metric
                         and cr.numbers_match(x.value, f.value) and x.location == f.location})
            if n_src <= 1:
                uncertainty.append(f"{f.short()} is supported by a single document.")
            if self.kb.chunks.get(f.chunk_id, {}).get("near_dup"):
                uncertainty.append(f"Source of {f.short()} is a near-duplicate of another document; not independent corroboration.")
        if any(c["verdict"] != "supported" for c in checks):
            uncertainty.append(f"{sum(c['verdict'] != 'supported' for c in checks)} claim(s) failed verification and are excluded.")

        supported = [c for c in checks if c["verdict"] == "supported" and not c.get("inference")]
        primary = answer_facts[-1][1] if answer_facts else None
        out = {
            "question": question, "intent": a.intent, "intent_source": a.intent_source, "time_mode": a.time_mode,
            "subquestions": [h["subquestion"] for h in hops], "hops": hops,
            "answer": self._short_answer(answer_facts, supported, decision),
            "answer_values": [f.value for _, f in answer_facts],
            "primary_fact": primary.as_dict() if primary else None,
            "supported_facts": supported,
            "unsupported_claims": [c for c in checks if c["verdict"] != "supported"],
            "inferences": inferences, "conflicts": conflicts, "explained_differences": explained[:12],
            "missing": missing, "uncertainty": list(dict.fromkeys(uncertainty)),
            "decision": decision, "summary": summary,
            "evidence": [{"chunk_id": c, "doc": self.kb.docs[self.kb.chunks[c]["doc_id"]]["name"],
                          "as_of": self.kb.chunks[c]["as_of"], "doc_type": self.kb.chunks[c]["doc_type"],
                          "text": self.kb.chunks[c]["text"]} for c in list(dict.fromkeys(all_chunks))[: 3 * k]],
            "timings": {**timings, "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }
        return out

    # ================================================================ helpers
    def _out_of_scope(self, question, a, t0):
        msg = f"The knowledge base contains no documents about {', '.join(a.unknown_events)}."
        return {"question": question, "intent": a.intent, "intent_source": a.intent_source, "time_mode": a.time_mode,
                "subquestions": [], "hops": [], "answer": "Insufficient verified evidence to answer.", "answer_values": [],
                "primary_fact": None, "supported_facts": [], "unsupported_claims": [], "inferences": [], "conflicts": [],
                "explained_differences": [], "missing": [msg], "uncertainty": [msg],
                "decision": {"support_ratio": 0.0, "coverage": 0.0, "action": "abstain", "n_claims": 0, "n_supported": 0},
                "summary": None, "evidence": [], "timings": {"route_ms": 0, "retrieve_reconcile_ms": 0, "nli_ms": 0, "verify_ms": 0,
                                                             "total_ms": round((time.perf_counter() - t0) * 1000, 1)}}

    def _bridge_location(self, event, cids, level="region"):
        cnt = Counter()
        for h, rels in self.kb.graph.get(event, {}).items():
            for r, cid in rels:
                if r == "landfall_in":
                    cnt[h] += 2 if cid in cids else 1
        if cnt:
            # the bridge answer must have the level the question asks for ("the country where ...")
            lv = [(l, n) for l, n in cnt.most_common() if cr.loc_level(l) == level]
            if not lv and level == "country":    # lift a region to its country
                up = Counter()
                for l, n in cnt.items():
                    up[l if cr.loc_level(l) == "country" else cr.loc_parent(l)] += n
                lv = [(l, n) for l, n in up.most_common() if l and l != "World"]
            return (lv or cnt.most_common())[0][0]
        return None

    def _chunks_mentioning(self, cids, loc):
        hits = [c for c in cids if loc in self.kb.chunks[c]["locations"] and "landfall" in self.kb.chunks[c]["text"].lower()]
        if not hits:
            hits = [cid for h, rels in self.kb.graph.get(loc, {}).items() for r, cid in rels if r == "landfall_in"][:2]
        return hits[:2]

    def _rank(self, sq: SubQ, cands):
        best_by_loc = {}
        for f in cands:
            if cr.loc_level(f.location) != "region" or f.definition != (sq.definition or "total"):
                continue
            cur = best_by_loc.get(f.location)
            if cur is None or (f.as_of, f.value) > (cur.as_of, cur.value):
                best_by_loc[f.location] = f
        # compare like with like: keep the regions of the dominant country (no Tibet among Nepali districts)
        parents = Counter()
        for l, f in best_by_loc.items():
            parents[cr.loc_parent(l)] += f.value
        if parents:
            main = parents.most_common(1)[0][0]
            best_by_loc = {l: f for l, f in best_by_loc.items() if cr.loc_parent(l) == main}
        rev = not re.search(r"fewest|least|lowest", sq.text, re.I)
        return sorted(best_by_loc.values(), key=lambda f: f.value, reverse=rev)

    def _timeline(self, sq: SubQ, cands):
        pool = [f for f in cands if (f.location == sq.location if sq.location else cr.loc_level(f.location) in ("country", "unspecified"))
                and f.definition == (sq.definition or "total") and f.as_of]
        by_date = {}
        for f in sorted(pool, key=lambda f: (f.as_of, f.value)):
            by_date[f.as_of] = f     # max value reported on each date
        return [by_date[d] for d in sorted(by_date)]

    def _top_sentences(self, q, cids, n, relational=False):
        qt = set(tokenize(q))
        low = q.lower()
        cue = ("responded_in" if re.search(r"respond|relief|aid|deploy|rescue|agenc|organi", low) else
               "landfall_in" if "landfall" in low else
               "reported" if re.search(r"report|issued|confirm|announc", low) else None)
        scored = []
        for cid in cids:
            for s in sentences(self.kb.chunks[cid]["text"]):
                if len(s.split()) < 6 or re.match(r"(TITLE|SOURCE|PUBLISHED):|Wikipedia article '", s):
                    continue
                st = set(tokenize(s))
                score = len(qt & st) / (len(qt) ** 0.5 * (len(st) ** 0.5 or 1))
                if relational:   # sentences that express the relation type the question asks about
                    rels = [r for r in extract_relations(s, self.kb.chunks[cid]["event"])
                            if (r[1] == cue if cue else r[1] not in ("co_mentioned", "part_of"))]
                    score += 1.0 * len(rels)
                scored.append((score, s, cid))
        scored.sort(key=lambda x: -x[0])
        out, seen = [], set()
        for _, s, cid in scored:
            if s not in seen:
                seen.add(s); out.append((s, cid))
            if len(out) >= n:
                break
        return out

    @staticmethod
    def _claim_text(text, cids, generated=False):
        return {"text": text, "evidence": list(cids), "generated": generated}

    def _fact_claim(self, f: cr.Fact):
        doc = self.kb.docs.get(f.doc_id, {})
        src = {"official_report": "an official report", "official_data": "official data", "encyclopedia": "an encyclopedia revision",
               "news": "a news report"}.get(doc.get("doc_type"), "a source")
        name = cr.EVENTS.get(f.event, {}).get("name", "The event")
        return self._claim_text(f"{name}: {f.short()}, according to {src} ({doc.get('name', '?')}).", [f.chunk_id])

    def _short_answer(self, answer_facts, supported, decision):
        if decision["action"] == "abstain":
            return "Insufficient verified evidence to answer."
        if answer_facts:
            return "; ".join(f"{cr.EVENTS.get(f.event, {}).get('name', '')} {f.short()}" for _, f in answer_facts)
        return " ".join(c["claim"] for c in supported[:2])

    def _ollama_summary(self, question, claims, inferences):
        facts = "\n".join(f"- {c['text']}" for c in claims) + "\n" + "\n".join(f"- (inference) {i['text']}" for i in inferences)
        prompt = ("You are a humanitarian situation analyst. Using ONLY the facts below, answer the question in "
                  "2-3 sentences. Do not add any number or place that is not in the facts.\n\n"
                  f"Question: {question}\nFacts:\n{facts}\nAnswer:")
        try:
            req = urllib.request.Request(f"{self.cfg.ollama_url}/api/generate",
                                         data=json.dumps({"model": self.cfg.ollama_model, "prompt": prompt, "stream": False,
                                                          "options": {"temperature": 0, "num_ctx": 2048}}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["response"].strip()
        except Exception as e:
            print(f"[ollama] unavailable: {e}")
            return None
