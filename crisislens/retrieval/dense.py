"""Dense (semantic) retrieval: bi-encoder embeddings + FAISS index.

* Encoder: a sentence-transformers bi-encoder (default all-MiniLM-L6-v2,
  6 layers, 384-d, 22M params) - mean-pooled token embeddings trained with a
  contrastive objective so cosine similarity ~ semantic similarity.
* Vectors are L2-normalised, so inner product == cosine similarity.
* Index: "flat" = exact exhaustive search O(N*d);
         "hnsw" = Hierarchical Navigable Small World graph (Malkov & Yashunin 2018),
                  approximate, ~O(log N) per query. Compared in experiments.
* Incremental: FAISS indexes support .add(); no rebuild needed.
"""
from __future__ import annotations
import numpy as np
try:                      # import torch BEFORE faiss (macOS OpenMP conflict, see crisislens/__init__.py)
    import torch  # noqa: F401
    torch.set_num_threads(1)
except Exception:
    pass


class Embedder:
    _cache: dict = {}

    def __init__(self, model_name: str):
        self.model_name = model_name
        if model_name not in Embedder._cache:
            from sentence_transformers import SentenceTransformer
            Embedder._cache[model_name] = SentenceTransformer(model_name, device="cpu")
        self.model = Embedder._cache[model_name]
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False, convert_to_numpy=True)
        return v.astype("float32")


class DenseIndex:
    def __init__(self, dim: int, kind: str = "flat"):
        import faiss
        self.kind = kind
        if kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = 64
        else:
            self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []

    def add(self, ids: list[str], vecs: np.ndarray):
        if len(ids):
            self.index.add(vecs)
            self.ids.extend(ids)

    def search(self, qvec: np.ndarray, k: int = 10):
        if not self.ids:
            return []
        D, I = self.index.search(qvec.reshape(1, -1).astype("float32"), min(k, len(self.ids)))
        return [(self.ids[i], float(d)) for d, i in zip(D[0], I[0]) if i >= 0]
