"""Independent evaluation of the claim verifier (requirement F).

Test set construction (no overlap with the QA evaluation, no tuning on it):
for N facts sampled from the corpus (seed 0), a SUPPORTED claim is written from
the fact with a fixed template, plus four UNSUPPORTED perturbations, each paired
with the ORIGINAL evidence chunk:
  number      value changed by +30..+90 % (and not present in the chunk)
  location    place swapped for another place of the same level
  definition  'direct' inserted for a figure the evidence does not call direct
  event       the event name swapped for another corpus event
Thresholds are fixed a priori (entailment tau = 0.5), never tuned on this set.

Systems:  lexical-overlap baseline | NLI only | numeric+slot rules only | full (rules + NLI)
Metrics:  accuracy, precision/recall/F1 for detecting UNSUPPORTED claims, per perturbation type.

  python experiments/exp_verifier.py [--nli] [--n 120]
"""
import argparse, json, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crisislens.config import STORE
from crisislens.kb import KnowledgeBase
from crisislens import crisis as cr
from crisislens.verify import Verifier, numbers_in
from crisislens.textutils import tokenize, sentences

LEVEL_PLACES = {"region": ["North Carolina", "South Carolina", "Georgia", "Florida", "Tennessee", "Virginia", "Hatay",
                           "Kahramanmaras", "Gaziantep", "Aleppo", "Idlib", "Al Haouz", "Taroudant"],
                "country": ["United States", "Cuba", "Mexico", "Turkey", "Syria", "Morocco"]}


def claim_from(f, event=None, loc=None, value=None, definition=None):
    name = cr.EVENTS[event or f.event]["name"]
    v = value if value is not None else f.value
    d = definition if definition is not None else ("" if f.definition == "total" else f.definition)
    q = {"lower_bound": "at least ", "approx": "about ", "upper_bound": "up to ", "exact": ""}[f.qualifier]
    L = loc or f.location
    return f"{name} caused {q}{v:,.0f} {d + ' ' if d else ''}deaths in {L}."


def build_set(kb, n, seed=0):
    rnd = random.Random(seed)
    pool = [f for f in kb.facts if f.metric == "deaths" and f.location and f.event in cr.EVENTS and f.value >= 2]
    uniq = {}
    for f in pool:
        uniq.setdefault((f.event, f.value, f.location, f.definition), f)
    pool = list(uniq.values()); rnd.shuffle(pool)
    items = []
    for f in pool[:n]:
        ch = kb.chunks[f.chunk_id]
        ev = [{"chunk_id": f.chunk_id, "text": ch["text"], "event": ch["event"]}]
        nums = numbers_in(ch["text"])
        items.append({"type": "original", "label": "supported", "claim": claim_from(f), "evidence": ev})
        for _ in range(20):
            nv = round(f.value * rnd.uniform(1.3, 1.9))
            if not any(cr.numbers_match(nv, x) for x in nums):
                items.append({"type": "number", "label": "unsupported", "claim": claim_from(f, value=nv), "evidence": ev}); break
        lvl = cr.loc_level(f.location)
        others = [p for p in LEVEL_PLACES.get(lvl, []) if p != f.location and p not in ch["text"]]
        if others:
            items.append({"type": "location", "label": "unsupported", "claim": claim_from(f, loc=rnd.choice(others)), "evidence": ev})
        if f.definition == "total" and "direct" not in f.sentence.lower():
            items.append({"type": "definition", "label": "unsupported", "claim": claim_from(f, definition="direct"), "evidence": ev})
        oe = [e for e in cr.EVENTS if e != f.event]
        items.append({"type": "event", "label": "unsupported", "claim": claim_from(f, event=rnd.choice(oe)), "evidence": ev})
    return items


def lexical_baseline(claim, evidence, thr=0.7):
    ct = set(tokenize(claim))
    best = max((len(ct & set(tokenize(s))) / max(1, len(ct)) for e in evidence for s in sentences(e["text"])), default=0)
    return "supported" if best >= thr else "unsupported"


def score(items, preds):
    tp = sum(p != "supported" and i["label"] == "unsupported" for i, p in zip(items, preds))
    fp = sum(p != "supported" and i["label"] == "supported" for i, p in zip(items, preds))
    fn = sum(p == "supported" and i["label"] == "unsupported" for i, p in zip(items, preds))
    acc = sum((p == "supported") == (i["label"] == "supported") for i, p in zip(items, preds)) / len(items)
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    by = {}
    for t in sorted({i["type"] for i in items}):
        idx = [k for k, i in enumerate(items) if i["type"] == t]
        by[t] = round(sum((preds[k] == "supported") == (items[k]["label"] == "supported") for k in idx) / len(idx), 3)
    return {"accuracy": round(acc, 3), "precision_unsupported": round(pr, 3), "recall_unsupported": round(rc, 3),
            "f1_unsupported": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0, "accuracy_by_type": by}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nli", action="store_true"); ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    kb = KnowledgeBase.load(STORE, use_dense=False)
    items = build_set(kb, args.n)
    print(f"{len(items)} claims: " + ", ".join(f"{t}={sum(i['type']==t for i in items)}" for t in sorted({i['type'] for i in items})))
    nli = None
    if args.nli:
        from crisislens.nli import NLI
        nli = NLI(kb.cfg.nli_model)
    systems = {"lexical_overlap": None,
               "rules_only(numeric+slots)": Verifier(None, use_nli=False)}
    if nli and nli.ok:
        systems["nli_only"] = Verifier(nli, use_numeric=False, use_slots=False, nli_on_numeric=True)
        systems["rules+nli_on_all_claims"] = Verifier(nli, nli_on_numeric=True)
        systems["final(rules; nli for non-numeric)"] = Verifier(nli)
    res = {"n_claims": len(items), "types": {t: sum(i['type'] == t for i in items) for t in sorted({i['type'] for i in items})}}
    for name, v in systems.items():
        t0 = time.perf_counter()
        preds = [lexical_baseline(i["claim"], i["evidence"]) if v is None else v.check_claim(i["claim"], i["evidence"])["verdict"]
                 for i in items]
        res[name] = {**score(items, preds), "ms_per_claim": round((time.perf_counter() - t0) / len(items) * 1000, 2)}
        print(name, res[name])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/verifier.json").write_text(json.dumps(res, indent=1))
    (ROOT / "results/verifier_examples.json").write_text(json.dumps(items[:25], indent=1))


if __name__ == "__main__":
    main()
