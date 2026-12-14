"""Knowledge base: document store + all indexes, with incremental ingestion.

ingest() pipeline per document:
  parse (format-specific) -> exact / near-duplicate check (MinHash-LSH)
  -> source-type classification -> metadata (event, reporting date "as_of")
  -> sentence-aligned chunking -> NER + relation + impact-fact extraction
  -> append to BM25, TF-IDF, dense (FAISS), entity graph, fact table.
Every index supports append, so a new document costs O(|doc|), never a rebuild.

Near-duplicates are *kept but flagged* (not dropped): two Wikipedia revisions a
day apart are near-identical, but the few sentences that differ are exactly the
updated casualty figures we need for temporal reasoning. Exact duplicates are
rejected. Near-duplicate chunks are down-weighted in answer composition so one
source is not counted as independent corroboration twice.
"""
from __future__ import annotations
import hashlib, json, pickle, time
from collections import defaultdict, Counter
from pathlib import Path

from .config import Config, STORE
from . import parsers, crisis as cr, entities as ent
from .textutils import chunk_text, sentences
from .dedup import MinHashLSH
from .classify import DocClassifier
from .retrieval.bm25 import BM25
from .retrieval.tfidf import TfIdf


import re
HAZARD = re.compile(r"\b(flood\w*|landslide\w*|mudslide\w*|debris flow|glacier|glacial|avalanche|earthquake\w*|quake\w*|"
                    r"tremor\w*|aftershock\w*|shock|hurricane|storm\w*|cyclone|rain\w*|surge|collaps\w*|rubble|disaster|toll)\b", re.I)
OFF_TOPIC = re.compile(r"\b(encephalitis|cholera|dengue|outbreak|epidemic|disease|virus|shooting|gunman|airstrike\w*|"
                       r"bombing|war|crash|collision|fire at|explosion|election)\b", re.I)


def infer_as_of(text: str, fmt: str) -> str:
    """Reporting date of a document if no metadata is given. For official
    reports the *latest* date on the title page is the report/revision date;
    otherwise the first date mentioned."""
    head = text[:1500]
    ds = cr.find_dates(head)
    if not ds:
        return ""
    return max(ds) if fmt == "pdf" else ds[0]


class KnowledgeBase:
    def __init__(self, cfg: Config | None = None, use_dense: bool = True):
        self.cfg = cfg or Config()
        self.docs: dict[str, dict] = {}
        self.chunks: dict[str, dict] = {}
        self.chunk_order: list[str] = []
        self.facts: list[cr.Fact] = []
        self.entity_index: dict[str, set] = defaultdict(set)     # entity norm (lower) -> chunk ids
        self.graph: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))  # h -> t -> [(rel, cid)]
        self.dedup = MinHashLSH(self.cfg.minhash_perms, self.cfg.minhash_bands,
                                self.cfg.shingle_size, self.cfg.near_dup_threshold)
        self.classifier = DocClassifier()
        self.bm25 = BM25(self.cfg.bm25_k1, self.cfg.bm25_b)
        self.tfidf = TfIdf()
        self.use_dense = use_dense
        self.embedder = None
        self.dense = None
        self.log: list[dict] = []

    # ------------------------------------------------------------ dense lazy init
    def _ensure_dense(self):
        if not self.use_dense:
            return False
        if self.dense is not None:
            return True
        try:
            from .retrieval.dense import Embedder, DenseIndex
            self.embedder = Embedder(self.cfg.embed_model)
            self.dense = DenseIndex(self.embedder.dim, self.cfg.ann_index)
            # back-fill chunks indexed before dense became available
            if self.chunk_order:
                self.dense.add(self.chunk_order, self.embedder.encode([self.chunks[c]["text"] for c in self.chunk_order]))
            return True
        except Exception as e:  # model not available offline
            print(f"[kb] dense retrieval disabled: {e}")
            self.use_dense = False
            return False

    # ------------------------------------------------------------ ingestion
    def ingest_file(self, path, meta: dict | None = None) -> dict:
        p = Path(path)
        return self.ingest_bytes(p.name, p.read_bytes(), meta)

    def ingest_bytes(self, name: str, data: bytes, meta: dict | None = None) -> dict:
        t0 = time.perf_counter()
        try:
            text, fmt = parsers.parse_bytes(name, data)
        except Exception as e:
            return {"status": "rejected", "reason": f"parse error: {e}", "name": name}
        return self.ingest_text(name, text, fmt, dict(meta or {}), t0)

    def ingest_text(self, name, text, fmt, meta, t0=None):
        t0 = t0 or time.perf_counter()
        if len(text.split()) < 20:
            return {"status": "rejected", "reason": "fewer than 20 words of text extracted", "name": name}
        doc_id = meta.get("doc_id") or hashlib.md5(name.encode()).hexdigest()[:10]
        if doc_id in self.docs:
            return {"status": "skipped", "reason": "doc_id already indexed", "doc_id": doc_id, "name": name}
        if self.use_dense and self.dense is None:
            self._ensure_dense()
        status, match, sim, h, sig = self.dedup.check(doc_id, text)
        if status == "exact":
            return {"status": "duplicate", "of": match, "similarity": 1.0, "doc_id": doc_id, "name": name}
        dtype, conf = self.classifier.predict(text, fmt)
        if meta.get("doc_type"):
            dtype, conf = meta["doc_type"], 1.0
        evs = Counter(e for s in sentences(text[:30000]) for e in cr.find_events(s))
        event = meta.get("event")
        if event and evs and event not in evs and fmt not in ("csv", "json"):
            # metadata says X but the text never mentions X (e.g. an off-topic search hit): trust the text
            event = evs.most_common(1)[0][0] if evs.most_common(1)[0][1] >= 2 else None
        if not event:
            event = evs.most_common(1)[0][0] if evs else None
        as_of = meta.get("published") or infer_as_of(text, fmt)
        doc = {"doc_id": doc_id, "name": name, "format": fmt, "doc_type": dtype, "type_conf": conf,
               "event": event, "as_of": as_of, "source_url": meta.get("source_url", ""),
               "licence": meta.get("licence", ""), "words": len(text.split()),
               "near_duplicate_of": match if status == "near" else None,
               "near_dup_similarity": round(sim, 3) if status == "near" else None}
        self.docs[doc_id] = doc
        self.dedup.add(doc_id, text, h, sig)
        new_ids, new_texts, n_facts = [], [], 0
        for i, ch in enumerate(chunk_text(text, self.cfg.chunk_words, self.cfg.chunk_overlap)):
            cid = f"{doc_id}#{i}"
            ents = ent.extract_entities(ch, event)
            c = {"chunk_id": cid, "doc_id": doc_id, "text": ch, "event": event, "as_of": as_of,
                 "events": sorted({e["norm"] for e in ents if e["label"] == "EVENT"} | ({event} if event else set())),
                 "locations": sorted({e["norm"] for e in ents if e["label"] == "LOC"}),
                 "doc_type": dtype, "entities": ents, "near_dup": doc["near_duplicate_of"] is not None}
            self.chunks[cid] = c
            self.chunk_order.append(cid)
            for e in ents:
                self.entity_index[e["norm"].lower()].add(cid)
            if event:
                self.entity_index[event].add(cid)
            for s in sentences(ch):
                if OFF_TOPIC.search(s) and not HAZARD.search(s):
                    facts_ok = False   # topic guard: "Japanese encephalitis ... six deaths" is not a flood casualty figure
                else:
                    facts_ok = True
                for f in (cr.extract_facts(s, event, as_of, dtype) if facts_ok else []):
                    f.chunk_id, f.doc_id = cid, doc_id
                    self.facts.append(f); n_facts += 1
                for h_, r, t_ in ent.extract_relations(s, event):
                    self.graph[h_][t_].append((r, cid))
                    self.graph[t_][h_].append((r, cid))
            idx_text = self._index_text(c)
            self.bm25.add_document(cid, idx_text)
            self.tfidf.add_document(cid, idx_text)
            new_ids.append(cid); new_texts.append(ch)
        if self.dense is not None and new_ids:
            self.dense.add(new_ids, self.embedder.encode(new_texts))
        dt = time.perf_counter() - t0
        rec = {"status": "near_duplicate" if status == "near" else "indexed", "doc_id": doc_id, "name": name,
               "format": fmt, "doc_type": dtype, "type_conf": None if conf is None else round(conf, 3),
               "event": event, "as_of": as_of, "chunks": len(new_ids), "facts": n_facts, "seconds": round(dt, 3),
               "near_duplicate_of": doc["near_duplicate_of"], "similarity": doc["near_dup_similarity"]}
        self.log.append(rec)
        return rec

    @staticmethod
    def _index_text(c):
        """Lexically indexed text = chunk + metadata expansion (event name, year,
        reporting date), so 'Helene 2024' matches a chunk that only says 'the storm'."""
        extra = []
        for e in c["events"]:
            if e in cr.EVENTS:
                extra.append(cr.EVENTS[e]["name"])
        if c["as_of"]:
            extra.append(c["as_of"][:4])
        return c["text"] + " " + " ".join(extra)

    # ------------------------------------------------------------ persistence
    def save(self, path: Path = STORE):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        dense, emb = self.dense, self.embedder
        if dense is not None:
            import faiss
            faiss.write_index(dense.index, str(path / "dense.faiss"))
            (path / "dense_ids.json").write_text(json.dumps(dense.ids))
        g, ei = self.graph, self.entity_index
        self.dense, self.embedder = None, None
        self.graph = {h: dict(t) for h, t in g.items()}
        self.entity_index = dict(ei)
        try:
            with open(path / "kb.pkl", "wb") as f:
                pickle.dump(self, f)
        finally:
            self.dense, self.embedder, self.graph, self.entity_index = dense, emb, g, ei

    @classmethod
    def load(cls, path: Path = STORE, cfg: Config | None = None, use_dense: bool | None = None) -> "KnowledgeBase":
        path = Path(path)
        with open(path / "kb.pkl", "rb") as f:
            kb = pickle.load(f)
        if cfg is not None:
            kb.cfg = cfg
        g = defaultdict(lambda: defaultdict(list))
        for h, t in kb.graph.items():
            for k, v in t.items():
                g[h][k] = v
        kb.graph = g
        kb.entity_index = defaultdict(set, kb.entity_index)
        kb.dense, kb.embedder = None, None
        if use_dense is not None:
            kb.use_dense = use_dense
        if kb.use_dense and (path / "dense.faiss").exists():
            try:
                from .retrieval.dense import Embedder, DenseIndex   # imports torch first (macOS OpenMP)
                import faiss
                kb.embedder = Embedder(kb.cfg.embed_model)
                di = DenseIndex.__new__(DenseIndex)
                di.index = faiss.read_index(str(path / "dense.faiss"))
                di.ids = json.loads((path / "dense_ids.json").read_text())
                di.kind = "flat"
                kb.dense = di
            except Exception as e:
                print(f"[kb] dense index not loaded: {e}")
                kb.use_dense = False
        return kb

    # ------------------------------------------------------------ helpers
    def facts_for(self, event=None, metric=None, definition=None, location="*"):
        return [f for f in self.facts if (event is None or f.event == event)
                and (metric is None or f.metric == metric)
                and (definition is None or f.definition == definition)
                and (location == "*" or f.location == location)]

    def stats(self):
        return {"documents": len(self.docs), "chunks": len(self.chunks), "facts": len(self.facts),
                "entities": len(self.entity_index), "graph_nodes": len(self.graph),
                "by_type": dict(Counter(d["doc_type"] for d in self.docs.values())),
                "by_format": dict(Counter(d["format"] for d in self.docs.values())),
                "by_event": dict(Counter(d["event"] for d in self.docs.values())),
                "near_duplicates": sum(1 for d in self.docs.values() if d["near_duplicate_of"])}
