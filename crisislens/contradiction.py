"""Contradiction & evidence intelligence (requirement E).

Two facts about the same event and the same metric family whose values differ
are NOT automatically a contradiction. The *discrepancy cascade* decides, slot by
slot, whether the difference is explained:

  0. agreement       values equal (or within 0.5 %)                -> consistent
  1. ENTITY          different shocks of an earthquake sequence /
                     different countries (Turkey vs Syria)         -> different entity
  2. SCOPE           region vs its country (Chitwan vs Nepal)         -> scope difference
  3. TERMINOLOGY     direct vs indirect vs total, confirmed count vs
                     modelled estimate (PAGER)                      -> definition difference
  3b. SCOPE          one figure has no stated place                 -> scope difference (ambiguous)
  4. PERIOD          different reporting dates, even one day apart (counts evolve:
                     rising tolls, report revisions)                -> reporting-period difference
  5. QUALIFIER       "at least 249" vs "250": a lower bound is
                     compatible with any larger value               -> compatible bound
  6. otherwise       same entity, scope, definition and reporting
                     window but different value                     -> GENUINE CONTRADICTION

Ordering rationale: the cheapest, most certain explanations come first; PERIOD
is checked after scope/definition because two sources on different days can
also differ in scope - the more specific explanation is reported.
Figures reported on the SAME day by DIFFERENT agencies (e.g. NDRRMA 579 vs Nepal
Police 553) are reported as a genuine contradiction of type 'source disagreement'.

Textual (non-numeric) contradictions are found with the NLI cross-encoder between
evidence sentences of the same event; then the same entity/period checks are
applied so that e.g. "the storm weakened" (Oct 10) vs "the storm intensified"
(Oct 8) is reported as a period difference, not a contradiction.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from . import crisis as cr

GENUINE = "genuine_contradiction"
LABELS = ["consistent", "different_entity", "scope_difference", "definition_difference",
          "period_difference", "compatible_bound", GENUINE]


@dataclass
class Comparison:
    a: cr.Fact
    b: cr.Fact
    label: str
    explanation: str

    def as_dict(self):
        return {"label": self.label, "explanation": self.explanation,
                "a": self.a.short(), "a_source": self.a.chunk_id, "a_sentence": self.a.sentence[:300],
                "b": self.b.short(), "b_source": self.b.chunk_id, "b_sentence": self.b.sentence[:300]}


def _days(d1: str, d2: str) -> int | None:
    try:
        return abs((date.fromisoformat(d1[:10]) - date.fromisoformat(d2[:10])).days)
    except (ValueError, TypeError):
        return None


def _v(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 or float(x).is_integer() else f"{x:g}"


def compare_facts(f1: cr.Fact, f2: cr.Fact, period_window: int = 0) -> Comparison:
    if cr.numbers_match(f1.value, f2.value):
        return Comparison(f1, f2, "consistent", "values agree")
    # 1. entity
    if f1.metric == "magnitude" and f1.detail and f2.detail and f1.detail != f2.detail:
        return Comparison(f1, f2, "different_entity",
                          f"different shocks of the sequence (origin times {f1.detail} vs {f2.detail} UTC)")
    l1, l2 = f1.location, f2.location
    if l1 and l2 and l1 != l2:
        p1, p2 = cr.loc_parent(l1), cr.loc_parent(l2)
        if p1 == l2 or p2 == l1:
            sub, sup = (l1, l2) if p1 == l2 else (l2, l1)
            return Comparison(f1, f2, "scope_difference", f"{sub} is part of {sup}: a regional figure vs a national one")
        return Comparison(f1, f2, "different_entity", f"figures refer to different places ({l1} vs {l2})")
    # 3. terminology / definition
    if f1.definition != f2.definition:
        if "subgroup" in (f1.definition, f2.definition):
            sub = f1 if f1.definition == "subgroup" else f2
            return Comparison(f1, f2, "definition_difference",
                              f"'{sub.raw}' counts a subgroup (e.g. a nationality or occupation), not the total")
        if "estimated" in (f1.definition, f2.definition):
            est, rep = (f1, f2) if f1.definition == "estimated" else (f2, f1)
            return Comparison(f1, f2, "definition_difference",
                              f"a modelled/projected estimate ({_v(est.value)}) vs a reported count ({_v(rep.value)}); "
                              f"they measure different things")
        return Comparison(f1, f2, "definition_difference",
                          f"different counting definitions ({f1.definition} vs {f2.definition})")
    # 3b. scope ambiguity (one side has no stated place)
    if bool(l1) != bool(l2):
        return Comparison(f1, f2, "scope_difference",
                          f"one figure is stated for {l1 or l2}, the other has no explicit geographic scope")
    # 4. reporting period
    d = _days(f1.as_of, f2.as_of)
    if d is not None and d > period_window:
        early, late = (f1, f2) if f1.as_of < f2.as_of else (f2, f1)
        trend = "rose" if late.value > early.value else "was revised down"
        return Comparison(f1, f2, "period_difference",
                          f"reported {d} days apart: the figure {trend} from {_v(early.value)} ({early.as_of}) "
                          f"to {_v(late.value)} ({late.as_of})")
    # 5. qualifiers
    lo, hi = (f1, f2) if f1.value < f2.value else (f2, f1)
    if lo.qualifier == "lower_bound" or hi.qualifier == "upper_bound":
        return Comparison(f1, f2, "compatible_bound",
                          f"'{lo.raw}' is a bound that is compatible with {hi.value:,.0f}")
    if lo.qualifier == "approx" or hi.qualifier == "approx":
        rel = (hi.value - lo.value) / hi.value
        if rel < 0.05:
            return Comparison(f1, f2, "compatible_bound", f"approximate figure within {rel:.1%}")
    # 6. genuine
    if f1.reporter and f2.reporter and f1.reporter.lower() != f2.reporter.lower():
        return Comparison(f1, f2, GENUINE,
                          f"source disagreement: {f1.reporter} reports {_v(f1.value)} while {f2.reporter} reports {_v(f2.value)} "
                          f"for the same event, place, definition and date ({f1.as_of})")
    return Comparison(f1, f2, GENUINE,
                      f"same event, place, definition and reporting window ({f1.as_of} / {f2.as_of}) "
                      f"but {_v(f1.value)} vs {_v(f2.value)}")


def analyse_facts(facts: list[cr.Fact], max_pairs: int = 400):
    """All pairwise comparisons within (event, metric) groups. Near-identical
    facts from the same document are skipped (they are not independent)."""
    groups: dict[tuple, list] = {}
    for f in facts:
        groups.setdefault(f.key(), []).append(f)
    out = []
    for _, fs in groups.items():
        for x, y in combinations(fs, 2):
            if x.sentence == y.sentence and not (x.reporter and y.reporter and x.reporter != y.reporter):
                continue   # values listed in one statement describe different things, unless attributed to different sources
            out.append(compare_facts(x, y))
            if len(out) >= max_pairs:
                return out
    return out


def textual_contradictions(items: list[dict], nli, threshold: float = 0.7, max_pairs: int = 40):
    """items: [{'text', 'chunk_id', 'event', 'as_of'}]. Returns NLI-detected
    contradictions after entity/period screening."""
    if nli is None or not getattr(nli, "ok", False):
        return []
    pairs, meta = [], []
    for x, y in combinations(items, 2):
        if x["chunk_id"].split("#")[0] == y["chunk_id"].split("#")[0]:
            continue
        if x.get("event") and y.get("event") and x["event"] != y["event"]:
            continue
        pairs.append((x["text"], y["text"])); meta.append((x, y))
        if len(pairs) >= max_pairs:
            break
    out = []
    for (x, y), p in zip(meta, nli.predict(pairs)):
        if p["contradiction"] < threshold:
            continue
        d = _days(x.get("as_of", ""), y.get("as_of", ""))
        lx = {l for l, _ in cr.find_locations(x["text"])}
        ly = {l for l, _ in cr.find_locations(y["text"])}
        if lx and ly and not (lx & ly):
            label, why = "different_entity", f"sentences are about different places ({', '.join(sorted(lx))} vs {', '.join(sorted(ly))})"
        elif d is not None and d > 1:
            label, why = "period_difference", f"statements were made {d} days apart; the situation may have changed"
        else:
            label, why = GENUINE, "NLI judges the statements contradictory; same event and reporting window"
        out.append({"label": label, "explanation": why, "p_contradiction": round(p["contradiction"], 3),
                    "a": x["text"][:300], "a_source": x["chunk_id"], "b": y["text"][:300], "b_source": y["chunk_id"]})
    return out
