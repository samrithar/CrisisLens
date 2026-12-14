"""Build the knowledge base from data/raw/manifest.csv.

1. trains + cross-validates the document-type classifier on the manifest labels
   (weak supervision from the source of each file) -> results/classification.json
2. ingests every document (parse, dedup, classify, chunk, NER, facts, index)
3. saves the store to data/store/  and an ingestion log to results/ingestion.json

Usage: python scripts/build_index.py [--no-dense] [--chunk-words 120] [--store data/store]
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crisislens.config import Config, STORE, DATA          # noqa: E402
from crisislens.kb import KnowledgeBase                    # noqa: E402
from crisislens import parsers                             # noqa: E402

RESULTS = ROOT / "results"
TYPE_MAP = {"official_report": "official_report", "official_data": "official_data",
            "encyclopedia_snapshot": "encyclopedia", "news_article": "news"}


def load_manifest(raw: Path):
    rows = list(csv.DictReader(open(raw / "manifest.csv", encoding="utf-8")))
    for r in rows:
        r["doc_type"] = TYPE_MAP.get(r["source_type"], "other")
        r["path"] = raw / r["file"]
    return [r for r in rows if r["path"].exists()]


def train_classifier(rows, texts):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
    from crisislens.classify import DocClassifier, rule_classify, strip_provenance
    y = [r["doc_type"] for r in rows]
    X = [t for t, _ in texts]
    clf = DocClassifier().fit(X, y)
    res = {"n": len(y), "labels": sorted(set(y)), "class_counts": {l: y.count(l) for l in sorted(set(y))}}
    k = min(5, min(y.count(l) for l in set(y)))
    if k >= 2:
        cv = DocClassifier().fit(X, y).model
        pred = cross_val_predict(cv, [strip_provenance(x)[:3000] for x in X], y,
                                 cv=StratifiedKFold(k, shuffle=True, random_state=0))
        res.update({"cv_folds": k, "cv_accuracy": accuracy_score(y, pred),
                    "cv_report": classification_report(y, pred, output_dict=True, zero_division=0),
                    "confusion": {"labels": sorted(set(y)), "matrix": confusion_matrix(y, pred, labels=sorted(set(y))).tolist()}})
    rule = [rule_classify(strip_provenance(t), f) for t, f in texts]
    res["rule_baseline_accuracy"] = accuracy_score(y, rule)
    return clf, res


def build(cfg: Config, raw: Path, store: Path, use_dense=True, verbose=True, train_clf=True):
    rows = load_manifest(raw)
    texts = [parsers.parse_file(r["path"]) for r in rows]
    kb = KnowledgeBase(cfg, use_dense=use_dense)
    clf_res = None
    if train_clf:
        kb.classifier, clf_res = train_classifier(rows, texts)
    t0 = time.perf_counter()
    for r, (text, fmt) in zip(rows, texts):
        meta = {"doc_id": Path(r["file"]).stem[:80], "event": r["event"], "published": r.get("published", ""),
                "source_url": r["url"], "licence": r["licence"]}
        # NOTE: doc_type is NOT passed, so the classifier's prediction is used (as for uploads)
        rec = kb.ingest_text(r["file"], text, fmt, meta)
        if verbose:
            print(f"{rec['status']:15s} {rec.get('doc_type','-'):16s} chunks={rec.get('chunks','-'):>4} facts={rec.get('facts','-'):>4} {r['file']}"
                  + (f"  ~near-dup of {rec['near_duplicate_of']} ({rec['similarity']})" if rec.get("near_duplicate_of") else ""))
    build_s = time.perf_counter() - t0
    kb.save(store)
    return kb, clf_res, build_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--chunk-words", type=int, default=None)
    ap.add_argument("--raw", default=str(DATA / "raw"))
    ap.add_argument("--store", default=str(STORE))
    args = ap.parse_args()
    cfg = Config()
    if args.chunk_words:
        cfg.chunk_words = args.chunk_words
    kb, clf_res, secs = build(cfg, Path(args.raw), Path(args.store), use_dense=not args.no_dense)
    RESULTS.mkdir(exist_ok=True)
    if clf_res:
        (RESULTS / "classification.json").write_text(json.dumps(clf_res, indent=2))
        print(f"\nclassifier: CV accuracy {clf_res.get('cv_accuracy', float('nan')):.3f} | "
              f"rule baseline {clf_res['rule_baseline_accuracy']:.3f}")
    st = kb.stats()
    (RESULTS / "ingestion.json").write_text(json.dumps({"stats": st, "build_seconds": secs, "log": kb.log}, indent=2, default=str))
    print(json.dumps(st, indent=2, default=str))
    print(f"built in {secs:.1f}s -> {args.store}")


if __name__ == "__main__":
    main()
