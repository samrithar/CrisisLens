"""Ask the built knowledge base questions from the command line: python tests/ask.py "question" ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crisislens.kb import KnowledgeBase
from crisislens.retrieval.engine import RetrievalEngine, IntentModel
from crisislens.verify import Verifier
from crisislens.investigator import Investigator
kb = KnowledgeBase.load(use_dense="--dense" in sys.argv)
inv = Investigator(kb, RetrievalEngine(kb, IntentModel(kb.cfg.intent_model_dir)), Verifier(None))
for q in [a for a in sys.argv[1:] if not a.startswith("--")]:
    r = inv.investigate(q)
    print("\n### Q:", q, "| intent:", r["intent"], "| hops:", r["subquestions"])
    print("ANSWER:", r["answer"], "| decision:", r["decision"]["action"], "|", r["timings"]["total_ms"], "ms")
    for c in r["supported_facts"][:4]: print("  + ", c["claim"][:150])
    for c in r["unsupported_claims"][:3]: print("  x ", c["claim"][:100], c["reasons"])
    for x in r["inferences"]: print("  => ", x["text"][:160])
    for x in r["conflicts"][:3]: print("  !! ", x["explanation"][:170])
    for x in r["explained_differences"][:5]: print("  ~  ", x["label"], ":", x["explanation"][:130])
    for x in r["missing"]: print("  ? ", x)
    for x in r["uncertainty"][:4]: print("  u ", x[:140])
