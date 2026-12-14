"""Natural Language Inference (transformer cross-encoder).

Model: cross-encoder/nli-deberta-v3-xsmall (22M backbone params, DeBERTa-v3
with disentangled attention), trained on SNLI+MultiNLI. A cross-encoder
attends jointly over (premise, hypothesis), which is what entailment needs;
a bi-encoder (cosine of two independent embeddings) cannot tell
"revenue rose" from "revenue fell" reliably because both are topically similar.

Used for: (1) claim verification (entailment of a generated claim by its cited
evidence), (2) textual contradiction detection between evidence sentences.
"""
from __future__ import annotations
import numpy as np

_model = {}


class NLI:
    def __init__(self, model_name: str):
        self.ok = False
        self.name = model_name
        try:
            if model_name not in _model:
                from sentence_transformers import CrossEncoder
                _model[model_name] = CrossEncoder(model_name, device="cpu")
            self.model = _model[model_name]
            cfg = self.model.model.config
            self.labels = [cfg.id2label[i].lower() for i in range(len(cfg.id2label))]
            self.ok = True
        except Exception as e:
            print(f"[nli] unavailable: {e}")

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Return [{'entailment': p, 'contradiction': p, 'neutral': p}, ...]"""
        if not pairs:
            return []
        if not self.ok:
            return [{"entailment": float("nan"), "contradiction": float("nan"), "neutral": float("nan")} for _ in pairs]
        logits = np.asarray(self.model.predict(pairs, batch_size=16, show_progress_bar=False))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return [{lab: float(row[i]) for i, lab in enumerate(self.labels)} for row in p]
