"""TF-IDF cosine retrieval (vector-space model, Salton & Buckley 1988) with an
incremental vocabulary: term statistics are kept as counts, IDF is recomputed
at query time, so adding documents never requires re-fitting.

w(t,d) = (1 + ln tf(t,d)) * idf(t),  idf(t) = ln((1+N)/(1+df(t))) + 1
score(q,d) = cos(w_q, w_d)

Used as a classic lexical baseline next to BM25 (BM25 adds tf saturation and
length normalisation; the difference is measured in experiments).
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
import numpy as np
from ..textutils import tokenize


class TfIdf:
    def __init__(self):
        self.postings: dict[str, dict[int, float]] = defaultdict(dict)  # term -> {doc: 1+ln tf}
        self.doc_terms: list[dict[str, float]] = []
        self.ids: list[str] = []
        self._norm_cache = None

    def add_document(self, doc_id, text):
        idx = len(self.ids)
        self.ids.append(doc_id)
        tf = {t: 1 + math.log(c) for t, c in Counter(tokenize(text)).items()}
        self.doc_terms.append(tf)
        for t, w in tf.items():
            self.postings[t][idx] = w
        self._norm_cache = None

    def idf(self, t):
        N = len(self.ids)
        return math.log((1 + N) / (1 + len(self.postings.get(t, ())))) + 1

    def _norms(self):
        if self._norm_cache is None:
            idf = {t: self.idf(t) for t in self.postings}
            self._norm_cache = np.array([math.sqrt(sum((w * idf[t]) ** 2 for t, w in d.items())) or 1.0
                                         for d in self.doc_terms])
        return self._norm_cache

    def search(self, query, k=10, allowed=None):
        if not self.ids:
            return []
        q = Counter(tokenize(query))
        norms = self._norms()
        scores = defaultdict(float)
        qn = 0.0
        for t, c in q.items():
            if t not in self.postings:
                continue
            idf = self.idf(t)
            wq = (1 + math.log(c)) * idf
            qn += wq * wq
            for d, w in self.postings[t].items():
                if allowed is not None and d not in allowed:
                    continue
                scores[d] += wq * w * idf
        qn = math.sqrt(qn) or 1.0
        top = sorted(((d, s / (norms[d] * qn)) for d, s in scores.items()), key=lambda x: -x[1])[:k]
        return [(self.ids[d], s) for d, s in top]
