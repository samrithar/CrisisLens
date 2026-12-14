"""Central configuration. Every experiment in experiments/ overrides these values
explicitly, so the final configuration in the report is traceable to this file."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STORE = DATA / "store"          # persisted index + metadata (sqlite, numpy, pickles)
MODELS = ROOT / "models"


@dataclass
class Config:
    # --- chunking (justified in report section 3.2; tuned in experiments/exp_resources.py)
    chunk_words: int = 120
    chunk_overlap: int = 30

    # --- retrieval
    top_k: int = 8                 # final evidence passed to answer composer
    candidate_k: int = 30          # per-retriever candidate depth before fusion
    rrf_k: int = 60                # Reciprocal Rank Fusion constant (Cormack et al., 2009)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # --- dense retrieval
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ann_index: str = "flat"        # "flat" (exact) | "hnsw" (approximate)

    # --- transformer components
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    intent_model_dir: str = str(MODELS / "intent_minilm")
    intent_base_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- near-duplicate detection
    minhash_perms: int = 128
    minhash_bands: int = 32
    shingle_size: int = 5
    near_dup_threshold: float = 0.85

    # --- verification
    entail_threshold: float = 0.5
    min_support_ratio: float = 0.5   # below this fraction of supported claims -> abstain
    max_extra_retrievals: int = 1

    # --- generation
    generator: str = "extractive"    # "extractive" | "ollama"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_url: str = "http://localhost:11434"

    def to_json(self):
        return json.dumps(asdict(self), indent=2)


DEFAULT = Config()
