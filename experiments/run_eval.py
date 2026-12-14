"""Main evaluation: retrieval strategies, answer quality, baselines, ablations, runtime.

  python experiments/run_eval.py [--no-dense] [--nli] [--k 8]

Outputs results/eval_main.json and results/eval_main.md
Retrieval strategies compared: bm25 | tfidf | dense | graph | rrf_equal | adaptive
Answer systems compared:
  naive_rag        BM25 top chunk + first fact (basic RAG baseline)
  full             adaptive retrieval + decomposition + reconciliation + verification
Ablations (each removes ONE component from `full`):
  -decomposition, -verification, -router (equal-weight RRF), -temporal/entity filters, -graph retriever
"""
from __future__ import annotations
import argparse, json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crisislens.config import Config, STORE                                     # noqa
from crisislens.kb import KnowledgeBase                                         # noqa
from crisislens.retrieval.engine import RetrievalEngine, IntentModel, WEIGHTS   # noqa
from crisislens.verify import Verifier                                          # noqa
from crisislens.investigator import Investigator                                # noqa
from crisislens import evaluate as ev                                           # noqa

RES_DIR = [ROOT / "results"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def build_system(use_dense=True, use_nli=False, intent=True, store=STORE, cfg=None):
    kb = KnowledgeBase.load(store, cfg=cfg, use_dense=use_dense)
    im = IntentModel(kb.cfg.intent_model_dir) if intent else None
    eng = RetrievalEngine(kb, im)
    nli = None
    if use_nli:
        from crisislens.nli import NLI
        nli = NLI(kb.cfg.nli_model)
    inv = Investigator(kb, eng, Verifier(nli, kb.cfg.entail_threshold), nli)
    return kb, eng, inv, nli


def eval_retrieval(kb, eng, queries, k, strategies):
    out = {}
    for s in strategies:
        per, lat = [], []
        by_intent = {}
        for q in queries:
            rel = ev.relevant_chunks(kb, q)
            if not rel:
                continue
            t0 = time.perf_counter()
            ranked = [c for c, _ in eng.search(q["query"], strategy=s, k=k)]
            lat.append((time.perf_counter() - t0) * 1000)
            m = ev.retrieval_metrics(ranked, rel, k)
            per.append(m)
            by_intent.setdefault(q["intent"], []).append(m)
        out[s] = {"n": len(per), **{f"{m}@{k}": mean([p[m] for p in per]) for m in ("recall", "ndcg", "hit")},
                  "mrr": mean([p["mrr"] for p in per]), "ms_median": round(st.median(lat), 2) if lat else None,
                  "recall_by_intent": {i: mean([p["recall"] for p in v]) for i, v in by_intent.items()}}
        print(f"  {s:10s} recall@{k}={out[s][f'recall@{k}']} mrr={out[s]['mrr']} ndcg={out[s][f'ndcg@{k}']} ({out[s]['ms_median']} ms)")
    return out


def eval_answers(kb, eng, inv, queries, name, **kw):
    rows = []
    for q in queries:
        t0 = time.perf_counter()
        if name == "naive_rag":
            out = ev.naive_rag_answer(kb, eng, q["query"])
        else:
            out = inv.investigate(q["query"], **kw)
        ms = (time.perf_counter() - t0) * 1000
        sc = ev.score_answer(out, q)
        rel = ev.relevant_chunks(kb, q)
        rows.append({"id": q["id"], "query": q["query"], "type": q["type"], "intent": q["intent"], **sc, "ms": round(ms, 1),
                     "answer": out["answer"][:300], "attribution": ev.attribution_precision(kb, out, rel) if name != "naive_rag" else None,
                     "n_unsupported": len(out.get("unsupported_claims", [])),
                     "n_conflicts": len(out.get("conflicts", [])), "n_explained": len(out.get("explained_differences", [])),
                     "predicted_intent": out.get("intent"), "subquestions": out.get("subquestions"),
                     "timings": out.get("timings")})
    ans = [r for r in rows if r["kind"] != "unanswerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    summ = {"n": len(rows), "accuracy": mean([r["correct"] for r in rows]),
            "answerable_accuracy": mean([r["correct"] for r in ans]),
            "numeric_accuracy": mean([r["correct"] for r in ans if r["kind"] == "numeric"]),
            "text_keyword_accuracy": mean([r["correct"] for r in ans if r["kind"] == "text"]),
            "abstention_on_unanswerable": mean([r["correct"] for r in una]),
            "false_abstention_rate": mean([float(r["abstained"]) for r in ans]),
            "attribution_precision": mean([r["attribution"] for r in rows]),
            "by_type": {t: mean([r["correct"] for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})},
            "ms_median": round(st.median([r["ms"] for r in rows]), 1), "ms_p90": round(sorted(r["ms"] for r in rows)[int(0.9 * len(rows)) - 1], 1)}
    print(f"  {name:22s} acc={summ['accuracy']} numeric={summ['numeric_accuracy']} text={summ['text_keyword_accuracy']} "
          f"abstain_unans={summ['abstention_on_unanswerable']} false_abst={summ['false_abstention_rate']} ({summ['ms_median']} ms)")
    return summ, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--nli", action="store_true")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--queries", default=str(ROOT / "eval/queries.json"))
    ap.add_argument("--store", default=str(STORE))
    ap.add_argument("--out", default=str(RES_DIR[0]))
    args = ap.parse_args()
    queries = ev.load_queries(args.queries)
    kb, eng, inv, nli = build_system(use_dense=not args.no_dense, use_nli=args.nli, store=Path(args.store))
    RES_DIR[0] = Path(args.out)
    router = "transformer" if eng.intent_model and eng.intent_model.ok else "rules"
    print(f"{len(queries)} queries | {kb.stats()['documents']} docs | dense={kb.use_dense} | nli={bool(nli and nli.ok)} | router={router}")
    res = {"config": json.loads(kb.cfg.to_json()), "router": router, "dense": kb.use_dense, "nli": bool(nli and nli.ok)}

    print("\n[retrieval]")
    strategies = ["bm25", "tfidf"] + (["dense"] if kb.use_dense else []) + ["graph", "rrf_equal", "adaptive"]
    res["retrieval"] = {k: eval_retrieval(kb, eng, queries, k, strategies) for k in (5, args.k)}

    print("\n[answers]")
    systems = {"naive_rag": {}, "full": {}}
    abl = {"-decomposition": {"decompose": False}, "-verification": {"verify": False}, "-router(rrf_equal)": {"strategy": "rrf_equal"}}
    res["answers"], all_rows = {}, {}
    for name, kw in {**systems, **abl}.items():
        res["answers"][name], all_rows[name] = eval_answers(kb, eng, inv, queries, name, **kw)
    # ablation: no temporal/entity metadata filters (monkeypatch the filter)
    orig = eng.candidate_filter
    eng.candidate_filter = lambda a, use_temporal=True, use_entity=True: None
    res["answers"]["-metadata_filters"], all_rows["-metadata_filters"] = eval_answers(kb, eng, inv, queries, "-metadata_filters")
    eng.candidate_filter = orig
    # ablation: no structured fact index (candidate facts only from the retrieved text chunks)
    inv.use_fact_index = False
    res["answers"]["-fact_index"], all_rows["-fact_index"] = eval_answers(kb, eng, inv, queries, "-fact_index")
    inv.use_fact_index = True
    # ablation: no graph retriever
    saved = {i: dict(w) for i, w in WEIGHTS.items()}
    for w in WEIGHTS.values():
        w.pop("graph", None)
    res["answers"]["-graph"], all_rows["-graph"] = eval_answers(kb, eng, inv, queries, "-graph")
    WEIGHTS.update(saved)

    # multi-hop dependence: on multi-hop queries, compare full vs -decomposition
    mh = [q["id"] for q in queries if q["type"] in ("multi_hop", "comparative", "bridge")]
    res["multi_hop_dependence"] = {
        "n": len(mh),
        "full_accuracy": mean([r["correct"] for r in all_rows["full"] if r["id"] in mh]),
        "no_decomposition_accuracy": mean([r["correct"] for r in all_rows["-decomposition"] if r["id"] in mh]),
        "naive_rag_accuracy": mean([r["correct"] for r in all_rows["naive_rag"] if r["id"] in mh])}
    print("multi-hop dependence:", res["multi_hop_dependence"])
    # stage latency breakdown (full system)
    tk = ["route_ms", "retrieve_reconcile_ms", "nli_ms", "verify_ms", "total_ms"]
    res["latency_breakdown_ms_median"] = {t: round(st.median([r["timings"][t] for r in all_rows["full"] if r["timings"]]), 1) for t in tk}
    # intent routing accuracy on eval queries
    res["router_accuracy_on_eval"] = mean([float(r["predicted_intent"] == r["intent"]) for r in all_rows["full"]])
    RES = RES_DIR[0]
    RES.mkdir(exist_ok=True, parents=True)
    (RES / "eval_main.json").write_text(json.dumps(res, indent=1))
    (RES / "eval_rows.json").write_text(json.dumps(all_rows, indent=1))
    write_md(res)
    print("\nsaved results/eval_main.json, results/eval_rows.json, results/eval_main.md")


def write_md(res):
    L = ["# Main evaluation results", "", f"router: {res['router']} | dense: {res['dense']} | NLI: {res['nli']}", ""]
    for k, tab in res["retrieval"].items():
        L += [f"## Retrieval (k={k})", "", f"| strategy | Recall@{k} | nDCG@{k} | Hit@{k} | MRR | median ms |", "|---|---|---|---|---|---|"]
        for s, m in tab.items():
            L.append(f"| {s} | {m[f'recall@{k}']} | {m[f'ndcg@{k}']} | {m[f'hit@{k}']} | {m['mrr']} | {m['ms_median']} |")
        L.append("")
    L += ["## Answers, baselines and ablations", "", "| system | accuracy | numeric | text | abstain (unanswerable) | false abstention | attribution | median ms |",
          "|---|---|---|---|---|---|---|---|"]
    for s, m in res["answers"].items():
        L.append(f"| {s} | {m['accuracy']} | {m['numeric_accuracy']} | {m['text_keyword_accuracy']} | {m['abstention_on_unanswerable']} | "
                 f"{m['false_abstention_rate']} | {m['attribution_precision']} | {m['ms_median']} |")
    L += ["", "## Multi-hop dependence", "", json.dumps(res["multi_hop_dependence"]), "",
          "## Latency breakdown (median ms, full system)", "", json.dumps(res["latency_breakdown_ms_median"]),
          "", f"Router intent accuracy on eval queries: {res['router_accuracy_on_eval']}"]
    (RES_DIR[0] / "eval_main.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
