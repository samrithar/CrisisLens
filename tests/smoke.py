"""Offline smoke test on tiny fixtures: python tests/smoke.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crisislens.config import Config
from crisislens.kb import KnowledgeBase
from crisislens.retrieval.engine import RetrievalEngine
from crisislens.verify import Verifier
from crisislens.investigator import Investigator

F = Path(__file__).parent / "fixtures"
import csv
META = {r["file"]: {"event": r["event"], "published": r["published"]} for r in csv.DictReader(open(F / "manifest.csv"))}
kb = KnowledgeBase(Config(), use_dense=False)
for p in sorted(F.iterdir()):
    if p.name in META:
        r = kb.ingest_file(p, META.get(p.name)); print(r["status"], r["name"], r["doc_type"], r.get("near_duplicate_of"))
inv = Investigator(kb, RetrievalEngine(kb), Verifier(None))
QS = sys.argv[1:] or ["How many people died in the 2026 Nepal flash flood?",
      "How many people had died in the Nepal floods by August 30, 2026?",
      "How did the reported death toll of the Bhote Koshi flood change over time?",
      "Which district had the most deaths from the 2026 Nepal flash flood?",
      "Compare deaths in Nepal and Tibet from the 2026 Nepal flash flood",
      "How many people are missing after the Bhote Koshi flood?",
      "How many people died in the Nepal floods?",
      "What was the magnitude of the Venezuela earthquake?",
      "How many people died in the Venezuela earthquakes?",
      "Which organisations helped survivors in Nuwakot after the Nepal flash flood?",
      "How many people died in Hurricane Katrina?"]
for q in QS:
    r = inv.investigate(q)
    print("\n### Q:", q, "| intent:", r["intent"], "| hops:", r["subquestions"])
    print("ANSWER:", r["answer"], "| decision:", r["decision"]["action"])
    for c in r["supported_facts"][:4]: print("  + ", c["claim"][:140])
    for c in r["unsupported_claims"][:3]: print("  x ", c["claim"][:100], c["reasons"])
    for x in r["inferences"]: print("  => ", x["text"][:150])
    for x in r["explained_differences"][:4]: print("  ~ ", x["label"], ":", x["explanation"][:120])
    for x in r["conflicts"][:3]: print("  !! ", x["explanation"][:150])
    for x in r["missing"]: print("  ? ", x)
    for x in r["uncertainty"][:3]: print("  u ", x[:120])
