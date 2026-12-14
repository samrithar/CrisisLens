"""Evaluation of the discrepancy cascade (requirement E).

Step 1 (automatic):  python experiments/exp_contradiction.py --export
   - runs the cascade over all fact pairs of the corpus -> label distribution
   - writes a stratified random sample (seed 0, up to 8 pairs per label) to
     results/contradiction_sample.csv with an EMPTY column `human_label`
Step 2 (manual, ~15 min): read each pair's two sentences and fill `human_label` with one of
   consistent | different_entity | scope_difference | definition_difference |
   period_difference | compatible_bound | genuine_contradiction | extraction_error
Step 3:  python experiments/exp_contradiction.py --score
   - agreement (accuracy, per-label precision) of system labels vs your labels
   - extraction_error rows measure fact-extraction precision
The human labels are made WITHOUT looking at the system label column (hide it in Excel).
"""
import argparse, csv, json, random, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crisislens.config import STORE
from crisislens.kb import KnowledgeBase
from crisislens.contradiction import analyse_facts, LABELS

OUT = ROOT / "results/contradiction_sample.csv"


def export():
    if OUT.exists() and any(r["human_label"].strip() for r in csv.DictReader(open(OUT, encoding="utf-8"))):
        print(f"{OUT} already contains human labels - not overwritten (delete it to re-sample)")
        return
    kb = KnowledgeBase.load(STORE, use_dense=False)
    comps = analyse_facts([f for f in kb.facts if f.event], max_pairs=100000)
    dist = Counter(c.label for c in comps)
    print("pairs:", len(comps), dict(dist))
    rnd = random.Random(0)
    by = {}
    for c in comps:
        by.setdefault(c.label, []).append(c)
    sample = []
    for lab, cs in by.items():
        rnd.shuffle(cs); sample += cs[:8]
    rnd.shuffle(sample)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "human_label", "fact_a", "sentence_a", "source_a", "fact_b", "sentence_b", "source_b", "system_label", "system_explanation"])
        for i, c in enumerate(sample):
            w.writerow([i, "", c.a.short(), c.a.sentence[:400], c.a.chunk_id, c.b.short(), c.b.sentence[:400], c.b.chunk_id, c.label, c.explanation])
    (ROOT / "results/contradiction_distribution.json").write_text(json.dumps({"n_pairs": len(comps), "labels": dict(dist)}, indent=1))
    print("wrote", OUT, "- fill the human_label column, then run --score")


def score():
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    rows = [r for r in rows if r["human_label"].strip()]
    if not rows:
        print("no human labels yet"); return
    ext_err = [r for r in rows if r["human_label"].strip() == "extraction_error"]
    ok = [r for r in rows if r["human_label"].strip() != "extraction_error"]
    acc = sum(r["human_label"].strip() == r["system_label"] for r in ok) / len(ok) if ok else None
    per = {}
    for lab in LABELS:
        pred = [r for r in ok if r["system_label"] == lab]
        if pred:
            per[lab] = {"n_predicted": len(pred), "precision": round(sum(r["human_label"].strip() == lab for r in pred) / len(pred), 3)}
    res = {"n_labelled": len(rows), "extraction_error_rate": round(len(ext_err) / len(rows), 3),
           "cascade_accuracy_on_correct_extractions": round(acc, 3) if acc is not None else None, "per_label": per,
           "confusions": Counter(f"{r['system_label']} -> {r['human_label'].strip()}" for r in ok if r["human_label"].strip() != r["system_label"]).most_common(10)}
    (ROOT / "results/contradiction_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--export", action="store_true"); ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.export:
        export()
    if a.score:
        score()
