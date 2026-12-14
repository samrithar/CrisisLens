"""Okapi BM25, implemented from scratch with an incremental inverted index.

Mathematical basis (Robertson & Zaragoza, 2009, "The Probabilistic Relevance
Framework: BM25 and Beyond"):

  score(q, d) = sum_{t in q} IDF(t) * tf(t,d) * (k1 + 1)
                                   / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )

  IDF(t) = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

* IDF comes from the Robertson-Sparck Jones relevance weight under the
  assumption of no relevance information; the "+1" (Lucene variant) keeps IDF
  positive for terms occurring in more than half the documents.
* The tf part is a saturating function (2-Poisson "eliteness" model
  approximation): the contribution of repeated terms grows sub-linearly and is
  bounded by (k1+1). k1 controls saturation speed.
* b in [0,1] controls document length normalisation: b=1 fully normalises by
  |d|/avgdl (long documents are penalised for having more term occurrences by
  chance), b=0 disables it.

Incremental property: N, df(t), the postings and total length are additive,
so add_document() is O(|d|); IDF/avgdl are evaluated lazily at query time.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from ..textutils import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {doc_idx: tf}
        self.doc_len: list[int] = []
        self.ids: list[str] = []
        self.total_len = 0

    @property
    def N(self):
        return len(self.doc_len)

    def add_document(self, doc_id: str, text: str):
        toks = tokenize(text)
        idx = len(self.doc_len)
        self.ids.append(doc_id)
        self.doc_len.append(len(toks))
        self.total_len += len(toks)
        for t, c in Counter(toks).items():
            self.postings[t][idx] = c

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, k: int = 10, allowed: set[int] | None = None):
        if self.N == 0:
            return []
        avgdl = self.total_len / self.N
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf(t)
            for d, tf in post.items():
                if allowed is not None and d not in allowed:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[d] / avgdl)
                scores[d] += idf * tf * (self.k1 + 1) / norm
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.ids[d], s) for d, s in top]
