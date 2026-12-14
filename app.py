"""CrisisLens - Streamlit interface.

  streamlit run app.py

Tabs: Investigate | Compare retrieval strategies | Upload documents | Knowledge base
"""
import os, sys, time, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # macOS: torch + faiss OpenMP conflict -> segfault
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from crisislens.config import Config, STORE
from crisislens.kb import KnowledgeBase
from crisislens.retrieval.engine import RetrievalEngine, IntentModel
from crisislens.verify import Verifier
from crisislens.investigator import Investigator

st.set_page_config(page_title="CrisisLens", layout="wide")


@st.cache_resource(show_spinner="Loading knowledge base and models ...")
def load(use_dense: bool, use_nli: bool):
    kb = KnowledgeBase.load(STORE, use_dense=use_dense) if (STORE / "kb.pkl").exists() else KnowledgeBase(Config(), use_dense=use_dense)
    nli = None
    if use_nli:
        from crisislens.nli import NLI
        nli = NLI(kb.cfg.nli_model)
        if not nli.ok:
            nli = None
    eng = RetrievalEngine(kb, IntentModel(kb.cfg.intent_model_dir))
    inv = Investigator(kb, eng, Verifier(nli, kb.cfg.entail_threshold), nli)
    return kb, eng, inv


with st.sidebar:
    st.title("CrisisLens")
    st.caption("Evidence intelligence for disaster reporting")
    use_dense = st.checkbox("Dense retrieval (MiniLM)", True)
    use_nli = st.checkbox("NLI verification (DeBERTa)", True)
    kb, eng, inv = load(use_dense, use_nli)
    gen = st.radio("Answer wording", ["extractive", "ollama"], help="Ollama output is re-verified claim by claim")
    inv.cfg.generator = gen
    inv.cfg.ollama_model = st.selectbox("Ollama model", ["qwen2.5:1.5b", "qwen2.5:0.5b"]) if gen == "ollama" else inv.cfg.ollama_model
    k = st.slider("Evidence depth k", 3, 15, kb.cfg.top_k)
    s = kb.stats()
    st.metric("Documents", s["documents"]); st.metric("Chunks", s["chunks"]); st.metric("Impact facts", s["facts"])
    st.caption(f"Router: {'fine-tuned transformer' if eng.intent_model and eng.intent_model.ok else 'rules'} | "
               f"NLI: {'on' if inv.nli else 'off'} | dense: {'on' if kb.use_dense else 'off'}")

t1, t2, t3, t4 = st.tabs(["Investigate", "Compare retrieval strategies", "Upload documents", "Knowledge base"])

EXAMPLES = ["How many people died in the 2026 Nepal flash flood?",
            "How did the reported death toll of the 2025 Myanmar earthquake change over time?",
            "Which district had the most deaths from the 2026 Nepal flash flood?",
            "Did the Myanmar earthquake or the Venezuela earthquakes cause more deaths?",
            "How many people are missing after the Bhote Koshi flood?",
            "How many people had died in the Nepal floods by August 30, 2026?",
            "Why did so many buildings collapse in the Venezuela earthquakes?"]

with t1:
    q = st.text_input("Question", EXAMPLES[0])
    st.caption("Examples: " + " · ".join(EXAMPLES[1:]))
    c1, c2 = st.columns(2)
    decomp = c1.checkbox("Multi-step decomposition", True)
    verify = c2.checkbox("Verification", True)
    if st.button("Investigate", type="primary") and q:
        with st.spinner("Investigating ..."):
            r = inv.investigate(q, decompose=decomp, verify=verify, k=k)
        act = r["decision"]["action"]
        colour = {"answer": "green", "answer_with_missing": "orange", "abstain": "red"}[act]
        st.markdown(f"### :{colour}[{act.replace('_', ' ').upper()}]")
        st.markdown(f"**Answer:** {r['answer']}")
        if r.get("summary"):
            st.info(r["summary"])
        st.caption(f"intent: {r['intent']} ({r['intent_source']}) · time mode: {r['time_mode']} · "
                   f"support ratio {r['decision']['support_ratio']} · coverage {r['decision']['coverage']} · {r['timings']['total_ms']} ms")
        with st.expander(f"Reasoning steps ({len(r['hops'])} hop(s))", expanded=len(r["hops"]) > 1):
            for h in r["hops"]:
                st.markdown(f"**Hop {h['hop']}** ({h['kind']}): {h['subquestion']} → `{h.get('answer')}`")
        a, b = st.columns(2)
        with a:
            st.subheader("✅ Supported facts")
            for c in r["supported_facts"]:
                st.markdown(f"- {c['claim']}  \n  <small>sources: {', '.join(c['evidence'])}</small>", unsafe_allow_html=True)
            st.subheader("🔎 Inferences")
            for x in r["inferences"]:
                st.markdown(f"- {x['text']}  \n  <small>derived from: {', '.join(x['depends_on'])}</small>", unsafe_allow_html=True)
            st.subheader("❓ Missing information")
            for x in r["missing"] or ["none"]:
                st.markdown(f"- {x}")
        with b:
            st.subheader("❗ Genuine conflicts")
            for x in r["conflicts"] or []:
                st.error(f"{x['explanation']}\n\nA: {x['a']} [{x['a_source']}]\n\nB: {x['b']} [{x['b_source']}]")
            if not r["conflicts"]:
                st.markdown("- none detected")
            st.subheader("⚠️ Explained differences")
            for x in r["explained_differences"]:
                st.warning(f"**{x['label'].replace('_', ' ')}** - {x['explanation']}\n\nA: {x['a']} [{x['a_source']}]\n\nB: {x['b']} [{x['b_source']}]")
            st.subheader("📉 Uncertainty")
            for x in r["uncertainty"] or ["none"]:
                st.markdown(f"- {x}")
        if r["unsupported_claims"]:
            with st.expander(f"Claims rejected by the verifier ({len(r['unsupported_claims'])})"):
                for c in r["unsupported_claims"]:
                    st.markdown(f"- ~~{c['claim']}~~ → {c['verdict']}: {'; '.join(c['reasons'])}")
        with st.expander("Evidence passages"):
            for e in r["evidence"]:
                st.markdown(f"**{e['chunk_id']}** · {e['doc']} · {e['doc_type']} · as of {e['as_of']}")
                st.text(e["text"][:1200])

with t2:
    q2 = st.text_input("Query for strategy comparison", "How many people died in the 2026 Venezuela earthquakes?")
    if st.button("Compare"):
        strategies = ["bm25", "tfidf"] + (["dense"] if kb.use_dense else []) + ["graph", "rrf_equal", "adaptive"]
        cols = st.columns(len(strategies))
        for col, s_ in zip(cols, strategies):
            t0 = time.perf_counter()
            res, dbg = eng.search(q2, strategy=s_, k=k, return_debug=True)
            col.markdown(f"**{s_}**  \n{(time.perf_counter()-t0)*1000:.0f} ms")
            if s_ == "adaptive":
                col.caption(f"intent={dbg['analysis']['intent']} weights={dbg['weights']} filtered_to={dbg['filtered_to']}")
            for cid, sc in res:
                ch = kb.chunks[cid]
                col.markdown(f"`{sc:.3f}` **{cid}**  \n<small>{kb.docs[ch['doc_id']]['name'][:40]} · {ch['as_of']}</small>  \n"
                             f"<small>{ch['text'][:160]}...</small>", unsafe_allow_html=True)

with t3:
    st.write("Add documents incrementally (PDF, DOCX, HTML, TXT, CSV, JSON). Indexes are appended - no rebuild.")
    files = st.file_uploader("Documents", accept_multiple_files=True,
                             type=["pdf", "docx", "html", "htm", "txt", "md", "csv", "json"])
    pub = st.text_input("Publication / reporting date (YYYY-MM-DD, optional)", "")
    if st.button("Ingest") and files:
        for f in files:
            rec = kb.ingest_bytes(f.name, f.getvalue(), {"published": pub} if pub else {})
            st.json(rec)
        if st.checkbox("Persist to disk", True):
            kb.save(STORE)
            st.success("Saved.")

with t4:
    st.json(kb.stats())
    import pandas as pd
    st.dataframe(pd.DataFrame(kb.docs.values())[["name", "format", "doc_type", "type_conf", "event", "as_of", "words", "near_duplicate_of", "near_dup_similarity"]],
                 width="stretch")
    ev_sel = st.selectbox("Facts for event", sorted({f.event for f in kb.facts if f.event}))
    st.dataframe(pd.DataFrame([f.as_dict() for f in kb.facts if f.event == ev_sel])[
        ["metric", "definition", "value", "qualifier", "location", "as_of", "source_type", "raw", "chunk_id"]], width="stretch")
