"""Exact and near-duplicate detection (implemented from scratch).

Exact duplicates: SHA-256 of normalised text.

Near duplicates: MinHash + Locality-Sensitive Hashing (Broder 1997; Leskovec et al.,
Mining of Massive Datasets ch. 3).
* A document is represented by its set S of word 5-shingles.
* For a random hash h, P[min h(S1) == min h(S2)] = Jaccard(S1, S2).
  With P independent hashes, the fraction of agreeing minima is an unbiased
  estimator of Jaccard with std ~ sqrt(J(1-J)/P).
* LSH: split the P-signature into b bands of r rows. Two docs become candidates
  if any band is identical: P[candidate] = 1 - (1 - J^r)^b, an S-curve with
  threshold ~ (1/b)^(1/r). With P=128, b=32, r=4 the threshold is ~0.42, so
  pairs with J>=0.85 are found with probability > 0.9999; candidates are then
  confirmed with the estimated Jaccard >= threshold.
Incremental: adding a document only hashes the new document and inserts it
into the band buckets - no rebuild.
"""
from __future__ import annotations
import hashlib
import numpy as np
from .textutils import normalise_for_hash

_MERSENNE = (1 << 61) - 1


class MinHashLSH:
    def __init__(self, num_perm=128, bands=32, shingle=5, threshold=0.85, seed=13):
        assert num_perm % bands == 0
        self.num_perm, self.bands, self.rows = num_perm, bands, num_perm // bands
        self.shingle, self.threshold = shingle, threshold
        rng = np.random.default_rng(seed)
        # universal hashing h(x) = (a*x + b) mod p
        self.a = rng.integers(1, _MERSENNE, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE, num_perm, dtype=np.uint64)
        self.buckets: list[dict] = [dict() for _ in range(bands)]
        self.signatures: dict[str, np.ndarray] = {}
        self.exact: dict[str, str] = {}

    def _shingles(self, text):
        w = normalise_for_hash(text).split()
        if len(w) < self.shingle:
            return {" ".join(w)}
        return {" ".join(w[i:i + self.shingle]) for i in range(len(w) - self.shingle + 1)}

    def signature(self, text) -> np.ndarray:
        sh = self._shingles(text)
        x = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=7).digest(), "little")
                      for s in sh], dtype=np.uint64)
        # (a*x + b) mod p, computed in Python ints via object arrays to avoid overflow
        a = self.a.astype(object)[:, None]; b = self.b.astype(object)[:, None]
        hv = (a * x.astype(object)[None, :] + b) % _MERSENNE
        return np.array(hv.min(axis=1), dtype=np.uint64)

    @staticmethod
    def jaccard_est(s1, s2) -> float:
        return float(np.mean(s1 == s2))

    def check(self, doc_id: str, text: str):
        """Return (status, matched_doc_id, similarity) without inserting.
        status in {'exact', 'near', 'unique'}"""
        h = hashlib.sha256(normalise_for_hash(text).encode()).hexdigest()
        if h in self.exact:
            return "exact", self.exact[h], 1.0, h, None
        sig = self.signature(text)
        best, best_sim = None, 0.0
        for bi in range(self.bands):
            key = sig[bi * self.rows:(bi + 1) * self.rows].tobytes()
            for other in self.buckets[bi].get(key, ()):
                sim = self.jaccard_est(sig, self.signatures[other])
                if sim > best_sim:
                    best, best_sim = other, sim
        if best is not None and best_sim >= self.threshold:
            return "near", best, best_sim, h, sig
        return "unique", best, best_sim, h, sig

    def add(self, doc_id: str, text: str, h=None, sig=None):
        if h is None:
            h = hashlib.sha256(normalise_for_hash(text).encode()).hexdigest()
        if sig is None:
            sig = self.signature(text)
        self.exact.setdefault(h, doc_id)
        self.signatures[doc_id] = sig
        for bi in range(self.bands):
            key = sig[bi * self.rows:(bi + 1) * self.rows].tobytes()
            self.buckets[bi].setdefault(key, []).append(doc_id)
