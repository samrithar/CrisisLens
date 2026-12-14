"""Evaluation utilities: retrieval metrics, answer metrics, baselines.

Relevance (chunk level): a retrieved chunk is relevant to a query if it belongs
to one of the query's relevant documents (glob patterns over file names) AND it
contains evidence for the answer: one of the reference numbers (in any common
formatting) or, for text questions, at least one evidence keyword. Requiring
both prevents a long Wikipedia snapshot from counting as relevant through an
unrelated paragraph.

Retrieval metrics (binary relevance):
  Recall@k = |relevant in top k| / min(k, |relevant|)   (capped so that a query
             with 40 relevant chunks is not unwinnable at k=5)
  MRR      = 1 / rank of first relevant chunk
  nDCG@k   = DCG / IDCG with gains 1/log2(rank+1)
Answer metrics:
  numeric accuracy - an answer value within tolerance of a reference value
  token F1         - SQuAD-style overlap for text answers
  abstention       - unanswerable queries must abstain; answerable must not
"""
from __future__ import annotations
import fnmatch, json, math, re, time
from collections import Counter
from pathlib import Path
from . import crisis as cr
from .textutils import tokenize


def load_queries(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _num_variants(v: float) -> list[str]:
    out = {f"{v:,.0f}", f"{v:.0f}"}
    if v >= 1e9:
        out |= {f"{v/1e9:.1f} billion", f"{v/1e9:g} billion"}
    if not float(v).is_integer():
        out.add(f"{v:g}")
    return list(out)


def relevant_chunks(kb, q: dict) -> set[str]:
    pats = q.get("relevant_docs", [])
    docs = {d for d, meta in kb.docs.items() if any(fnmatch.fnmatch(meta["name"], p) for p in pats)}
    vals = q.get("reference_values", [])
    kws = [k.lower() for k in q.get("evidence_keywords", [])]
    rel = set()
    for cid in kb.chunk_order:
        ch = kb.chunks[cid]
        if ch["doc_id"] not in docs:
            continue
        t = ch["text"].lower()
        if vals and any(s.lower() in t for v in vals for s in _num_variants(v)):
            rel.add(cid)
        elif kws and sum(k in t for k in kws) >= min(2, len(kws)):
            rel.add(cid)
    return rel


def retrieval_metrics(ranked: list[str], rel: set[str], k: int):
    if not rel:
        return None
    top = ranked[:k]
    hits = [1 if c in rel else 0 for c in top]
    recall = sum(hits) / min(k, len(rel))
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return {"recall": recall, "mrr": rr, "ndcg": dcg / idcg if idcg else 0.0, "hit": float(any(hits))}


def token_f1(pred: str, gold: str) -> float:
    p, g = tokenize(pred), tokenize(gold)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def numeric_correct(values: list[float], refs: list[float], tol: float) -> bool:
    return any(abs(v - r) <= tol * max(abs(r), 1e-9) for v in values for r in refs)


def score_answer(out: dict, q: dict) -> dict:
    abstained = out["decision"]["action"] == "abstain"
    if not q.get("answerable", True):
        return {"correct": float(abstained), "abstained": abstained, "kind": "unanswerable"}
    if abstained:
        return {"correct": 0.0, "abstained": True, "kind": "numeric" if q.get("reference_values") else "text", "f1": 0.0}
    if q.get("answer_kind") == "location":       # ranking: the correct place must be named first
        ok = q["reference_answer"].lower() in out["answer"].lower()[:140]
        return {"correct": float(ok), "abstained": False, "kind": "numeric", "f1": token_f1(out["answer"], q["reference_answer"])}
    if q.get("reference_values"):
        vals = list(out.get("answer_values", []))
        ok = numeric_correct(vals, q["reference_values"], q.get("tolerance", 0.0))
        return {"correct": float(ok), "abstained": False, "kind": "numeric",
                "f1": token_f1(out["answer"], q["reference_answer"])}
    text = " ".join(c["claim"] for c in out["supported_facts"][:3]) or out["answer"]
    f1 = token_f1(text, q["reference_answer"])
    kw = [k.lower() for k in q.get("evidence_keywords", [])]
    kw_hit = sum(k in text.lower() for k in kw) / len(kw) if kw else f1
    return {"correct": float(kw_hit >= 0.5), "abstained": False, "kind": "text", "f1": f1, "keyword_recall": kw_hit}


def attribution_precision(kb, out: dict, rel: set[str]) -> float | None:
    """Fraction of supported claims whose cited evidence includes a relevant chunk."""
    cl = [c for c in out["supported_facts"] if c.get("evidence")]
    if not cl or not rel:
        return None
    return sum(any(e in rel for e in c["evidence"]) for c in cl) / len(cl)


# ------------------------------------------------------------------ naive single-pass baseline
def naive_rag_answer(kb, engine, q: str, k: int = 5) -> dict:
    """Baseline = 'basic RAG': BM25 top-k chunks, take the first sentence-level fact
    of the asked metric from the top chunk that has one; no decomposition, no
    temporal logic, no reconciliation, no verification, never abstains unless
    nothing is found."""
    from .retrieval.engine import analyse
    a = analyse(q)
    metric = a.metrics[0] if a.metrics else None
    res = engine.run("bm25", q, k)
    vals, ans = [], ""
    for cid, _ in res:
        fs = [f for f in kb.facts if f.chunk_id == cid and (metric is None or f.metric == metric)]
        if fs:
            vals, ans = [fs[0].value], fs[0].short()
            break
    if not ans and res:
        ans = kb.chunks[res[0][0]]["text"][:300]
    action = "answer" if (vals or ans) else "abstain"
    return {"answer": ans, "answer_values": vals, "decision": {"action": action},
            "supported_facts": [{"claim": ans, "evidence": [res[0][0]] if res else []}]}
