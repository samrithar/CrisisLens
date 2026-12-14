"""Resource-constrained optimisation experiments (requirement G).

  python experiments/exp_resources.py --all            (laptop: dense + Ollama)
  python experiments/exp_resources.py --chunk --depth --ann   (subset)

E1 chunk size        60 / 120 / 250 words  -> build time, #chunks, retrieval recall, answer accuracy, latency
E2 retrieval depth   k = 3 / 5 / 8 / 15     -> answer accuracy, attribution, latency
E3 embedding model   MiniLM-L6 (22M) / bge-small (33M) / mpnet-base (110M) -> dense recall, encode time, index MB
E4 exact vs ANN      FAISS Flat vs HNSW (efSearch 16/64) on the corpus AND on a synthetic 100k-vector index
                     -> recall overlap with exact top-10, query latency
E5 generation        Ollama qwen2.5 0.5b / 1.5b x context 2 / 4 / 8 chunks -> latency, fraction of generated
                     sentences that pass verification, answer accuracy
Each experiment writes results/resources_<name>.json
"""
import argparse, json, statistics as st, sys, time, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crisislens.config import Config, STORE, DATA
from crisislens.kb import KnowledgeBase
from crisislens.retrieval.engine import RetrievalEngine, IntentModel
from crisislens.verify import Verifier
from crisislens.investigator import Investigator
from crisislens import evaluate as ev
sys.path.insert(0, str(ROOT / "scripts"))

RES = ROOT / "results"
Q = ev.load_queries(ROOT / "eval/queries.json") if (ROOT / "eval/queries.json").exists() else []


def save(name, obj):
    RES.mkdir(exist_ok=True)
    (RES / f"resources_{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"-> results/resources_{name}.json")


def answer_acc(inv, queries, **kw):
    sc, lat, att = [], [], []
    for q in queries:
        t0 = time.perf_counter()
        out = inv.investigate(q["query"], **kw)
        lat.append((time.perf_counter() - t0) * 1000)
        sc.append(ev.score_answer(out, q)["correct"])
        a = ev.attribution_precision(inv.kb, out, ev.relevant_chunks(inv.kb, q))
        if a is not None:
            att.append(a)
    return {"accuracy": round(float(np.mean(sc)), 4), "attribution": round(float(np.mean(att)), 4) if att else None,
            "ms_median": round(st.median(lat), 1)}


def retr_recall(kb, eng, strategy="adaptive", k=5):
    r = []
    for q in Q:
        rel = ev.relevant_chunks(kb, q)
        if rel:
            r.append(ev.retrieval_metrics([c for c, _ in eng.search(q["query"], strategy=strategy, k=k)], rel, k)["recall"])
    return round(float(np.mean(r)), 4)


def e1_chunk(dense):
    from build_index import build
    out = []
    for cw, ov in ((60, 15), (120, 30), (250, 60)):
        cfg = Config(chunk_words=cw, chunk_overlap=ov)
        with tempfile.TemporaryDirectory() as d:
            kb, _, secs = build(cfg, DATA / "raw", Path(d), use_dense=dense, verbose=False)
            eng = RetrievalEngine(kb)
            inv = Investigator(kb, eng, Verifier(None))
            row = {"chunk_words": cw, "overlap": ov, "chunks": len(kb.chunks), "facts": len(kb.facts), "build_s": round(secs, 1),
                   "recall@5_adaptive": retr_recall(kb, eng), "recall@5_bm25": retr_recall(kb, eng, "bm25"),
                   **({"recall@5_dense": retr_recall(kb, eng, "dense")} if dense else {}), **answer_acc(inv, Q)}
        print(row); out.append(row)
    save("chunk_size", out)


def e2_depth(inv):
    out = []
    for k in (3, 5, 8, 15):
        row = {"k": k, **answer_acc(inv, Q, k=k)}
        print(row); out.append(row)
    save("depth", out)


def e3_embed():
    from crisislens.retrieval.dense import Embedder, DenseIndex
    kb = KnowledgeBase.load(STORE, use_dense=False)
    texts = [kb.chunks[c]["text"] for c in kb.chunk_order]
    out = []
    for name, params in (("sentence-transformers/all-MiniLM-L6-v2", 22.7), ("BAAI/bge-small-en-v1.5", 33.4),
                         ("sentence-transformers/all-mpnet-base-v2", 109.5)):
        try:
            emb = Embedder(name)
        except Exception as e:
            print("skip", name, e); continue
        t0 = time.perf_counter(); V = emb.encode(texts); enc = time.perf_counter() - t0
        idx = DenseIndex(emb.dim); idx.add(kb.chunk_order, V)
        kb.embedder, kb.dense, kb.use_dense = emb, idx, True
        eng = RetrievalEngine(kb)
        qt = []
        rec = []
        for q in Q:
            rel = ev.relevant_chunks(kb, q)
            if not rel:
                continue
            t1 = time.perf_counter(); res = eng.run("dense", q["query"], 5); qt.append((time.perf_counter() - t1) * 1000)
            rec.append(ev.retrieval_metrics([c for c, _ in res], rel, 5)["recall"])
        row = {"model": name, "params_M": params, "dim": emb.dim, "encode_s_total": round(enc, 1),
               "encode_ms_per_chunk": round(enc / len(texts) * 1000, 2), "index_MB": round(V.nbytes / 1e6, 2),
               "dense_recall@5": round(float(np.mean(rec)), 4), "query_ms_median": round(st.median(qt), 2)}
        print(row); out.append(row)
    save("embedding", out)


def e4_ann():
    import faiss
    out = {}
    kb = KnowledgeBase.load(STORE, use_dense=True) if (STORE / "kb.pkl").exists() else KnowledgeBase(Config(), use_dense=False)
    if kb.dense is None:
        print("dense index unavailable; corpus part skipped")
    rng = np.random.default_rng(0)

    def timed(index, Qv):
        index.search(Qv[:5], 10)                         # warm-up
        I, t0 = [], time.perf_counter()
        for qv in Qv:                                    # one query at a time = interactive use
            I.append(index.search(qv[None, :], 10)[1][0])
        return np.array(I), (time.perf_counter() - t0) / len(Qv) * 1000

    def compare(V, Qv, label):
        d = V.shape[1]
        flat = faiss.IndexFlatIP(d); flat.add(V)
        If, tf = timed(flat, Qv)
        rows = [{"index": "flat(exact)", "ms_per_query": round(tf, 3), "recall@10_vs_exact": 1.0}]
        t0 = time.perf_counter(); h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT); h.add(V); hb = time.perf_counter() - t0
        for ef in (16, 64, 256):
            h.hnsw.efSearch = ef
            Ih, th = timed(h, Qv)
            r = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(If, Ih)])
            rows.append({"index": f"hnsw(M=32,ef={ef})", "ms_per_query": round(th, 3), "recall@10_vs_exact": round(float(r), 4),
                         "build_s": round(hb, 2)})
        out[label] = {"n_vectors": int(V.shape[0]), "rows": rows}
        print(label, rows)
    if kb.dense is not None:
        V = kb.dense.index.reconstruct_n(0, kb.dense.index.ntotal)
        Qv = kb.embedder.encode([q["query"] for q in Q])
        compare(V, Qv, "corpus")
        d = V.shape[1]
    else:
        d = 384
    # synthetic scale-up: 100k unit vectors (clustered) to show when ANN pays off
    C = rng.normal(size=(200, d)).astype("float32")
    S = (C[rng.integers(0, 200, 100_000)] + 0.35 * rng.normal(size=(100_000, d))).astype("float32")
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    Qs = S[rng.integers(0, 100_000, 200)] + 0.05 * rng.normal(size=(200, d)).astype("float32")
    Qs = (Qs / np.linalg.norm(Qs, axis=1, keepdims=True)).astype("float32")
    compare(S, Qs, "synthetic_100k")
    save("ann", out)


def e5_generation():
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
    except Exception as e:
        print("Ollama not reachable - E5 skipped:", e); save("generation", {"skipped": str(e)}); return
    kb = KnowledgeBase.load(STORE)
    eng = RetrievalEngine(kb, IntentModel(kb.cfg.intent_model_dir))
    from crisislens.nli import NLI
    nli = NLI(kb.cfg.nli_model)
    sub = [q for q in Q if q.get("reference_values") and q.get("answerable", True)][:20]
    out = []
    for model in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        for k in (2, 4, 8):
            cfg = Config(generator="ollama", ollama_model=model, top_k=k)
            kb.cfg = cfg
            inv = Investigator(kb, eng, Verifier(nli if nli.ok else None), nli if nli.ok else None, cfg)
            lat, gen_ok, gen_n, acc = [], 0, 0, []
            for q in sub:
                t0 = time.perf_counter(); r = inv.investigate(q["query"], k=k); lat.append((time.perf_counter() - t0) * 1000)
                g = [c for c in r["supported_facts"] + r["unsupported_claims"] if c.get("generated")]
                gen_n += len(g); gen_ok += sum(c["verdict"] == "supported" for c in g)
                acc.append(ev.score_answer(r, q)["correct"])
            row = {"model": model, "context_chunks": k, "ms_median": round(st.median(lat)), "ms_p90": round(sorted(lat)[int(.9 * len(lat)) - 1]),
                   "generated_sentences": gen_n, "generated_verified_ratio": round(gen_ok / gen_n, 3) if gen_n else None,
                   "accuracy": round(float(np.mean(acc)), 3)}
            print(row); out.append(row)
    kb.cfg = Config()
    save("generation", out)


def main():
    ap = argparse.ArgumentParser()
    for f in ("all", "chunk", "depth", "embed", "ann", "gen", "no_dense"):
        ap.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    dense = not a.no_dense
    if a.all or a.chunk:
        e1_chunk(dense)
    if a.all or a.depth:
        kb = KnowledgeBase.load(STORE, use_dense=dense)
        e2_depth(Investigator(kb, RetrievalEngine(kb, IntentModel(kb.cfg.intent_model_dir)), Verifier(None)))
    if a.all or a.embed:
        e3_embed()
    if a.all or a.ann:
        e4_ann()
    if a.all or a.gen:
        e5_generation()


if __name__ == "__main__":
    main()
