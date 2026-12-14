"""Self-evaluating response generation: claim verification (requirement F).

The verifier never asks the generator whether it is right. Each claim of a
draft answer is checked against the evidence chunks it cites, with three
independent signals:

  1. Numeric grounding  - every number in the claim must occur (after
     normalisation: '1,234', '1.2 billion', 'at least') in the cited evidence.
  2. Slot consistency   - if the claim states a location or a counting
     definition (direct/indirect) together with a number, there must be an
     evidence fact with that number AND that location/definition. This catches
     the classic RAG error of copying a real number onto the wrong place.
  3. Entailment (NLI)   - a cross-encoder judges P(evidence entails claim);
     max over the cited evidence sentences most similar to the claim.
     Without an NLI model, lexical coverage is used as a weaker fallback.

Claim verdicts: supported | unsupported | contradicted.
Inference claims (derived numbers, e.g. a percentage) are verified by
recomputing them from the facts they were derived from.

Answer-level decision:
  * coverage = fraction of sub-questions with >= 1 supported claim
  * missing sub-questions -> one extra retrieval round with a broadened query
    (handled by the Investigator), then reported as MISSING information
  * support ratio < min_support_ratio  -> ABSTAIN
The verifier is evaluated independently on perturbed claims
(experiments/exp_verifier.py): wrong number / wrong place / wrong definition /
wrong event, against lexical-overlap and NLI-only baselines.
"""
from __future__ import annotations
import re
from . import crisis as cr
from .textutils import sentences, tokenize


_NOISE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\S+\.(?:pdf|txt|html?|csv|json|docx)\b|\b\d{1,2}:\d{2}\b|#\d+")


def numbers_in(text: str) -> list[float]:
    """Quantities in a text. Dates, clock times, file names and chunk ids are not quantities."""
    vals = []
    for v in cr.parse_numbers(_NOISE.sub(" ", cr.normalise_numbers(text))):
        if 1900 <= v <= 2100 and float(v).is_integer():   # years are not claims about quantities
            continue
        vals.append(v)
    return vals


def _best_sentences(claim: str, evidence_texts: list[str], n: int = 3) -> list[str]:
    ct = set(tokenize(claim))
    sents = [s for t in evidence_texts for s in sentences(t)]
    scored = sorted(sents, key=lambda s: -len(ct & set(tokenize(s))) / (1 + 0.01 * len(s.split())))
    return scored[:n] or evidence_texts[:1]


class Verifier:
    def __init__(self, nli=None, entail_threshold: float = 0.5, use_numeric=True, use_slots=True, use_nli=True,
                 nli_on_numeric: bool = False):
        # nli_on_numeric=False (final configuration): claims containing numbers are judged by the numeric + slot
        # rules only; NLI judges claims without numbers. Chosen from the independent verifier experiment, where
        # NLI vetoes rejected ~41 % of TRUE numeric claims (templated claim vs. infobox/table evidence).
        self.nli_on_numeric = nli_on_numeric
        self.nli = nli
        self.tau = entail_threshold
        self.use_numeric, self.use_slots, self.use_nli = use_numeric, use_slots, use_nli

    # ------------------------------------------------------------------ one claim
    def check_claim(self, claim: str, evidence: list[dict]) -> dict:
        """evidence: [{'chunk_id', 'text'}] cited by this claim."""
        texts = [e["text"] for e in evidence]
        joined = " ".join(texts)
        reasons, verdict = [], "supported"
        # 0 event consistency: a claim about event X cannot be supported by evidence about event Y
        c_ev = set(cr.find_events(claim))
        e_ev = {e.get("event") for e in evidence if e.get("event")} | set(cr.find_events(joined))
        if self.use_slots and c_ev and e_ev and not (c_ev & e_ev):
            verdict = "unsupported"
            reasons.append(f"claim is about {', '.join(sorted(c_ev))} but the evidence is about {', '.join(sorted(e_ev))}")
        # 1 numeric grounding
        c_nums = numbers_in(claim)
        e_nums = numbers_in(joined)
        if self.use_numeric and c_nums:
            missing = [v for v in c_nums if not any(cr.numbers_match(v, e) for e in e_nums)]
            if missing:
                verdict = "unsupported"
                reasons.append("number(s) not found in cited evidence: " + ", ".join(f"{v:,.0f}" for v in missing))
        # 2 slot consistency (location / definition attached to the number)
        if self.use_slots and c_nums and verdict == "supported":
            c_locs = {l for l, _ in cr.find_locations(cr._mask_events(claim))}
            c_def = next((d for d, rx in cr.DEFINITIONS if re.search(rx, claim, re.I)), None)
            ev_facts = [f for s in sentences(joined) for f in cr.extract_facts(s, None, "")]
            for v in c_nums:
                matching = [f for f in ev_facts if cr.numbers_match(f.value, v)]
                if not matching:
                    continue   # number present but not as an extracted fact: rely on NLI
                if c_locs and not any((f.location in c_locs) or (f.location is None and any(l in f.sentence for l in c_locs))
                                      for f in matching):
                    verdict = "unsupported"
                    reasons.append(f"{v:g} appears in the evidence for "
                                   f"{', '.join(sorted({f.location or 'an unspecified place' for f in matching}))}, "
                                   f"not for {', '.join(sorted(c_locs))}")
                if c_def in ("direct", "indirect") and not any(f.definition == c_def for f in matching):
                    verdict = "unsupported"
                    reasons.append(f"{v:,.0f} is not described as {c_def} deaths in the evidence")
        # 3 entailment
        p_ent = p_con = None
        if self.use_nli:
            best = _best_sentences(claim, texts)
            if self.nli is not None and getattr(self.nli, "ok", False):
                preds = self.nli.predict([(s, claim) for s in best])
                p_ent = max(p["entailment"] for p in preds)
                p_con = max(p["contradiction"] for p in preds)
                if verdict == "supported" and (self.nli_on_numeric or not c_nums):
                    if p_con > 0.8 and p_ent < 0.2:
                        verdict = "contradicted"; reasons.append(f"evidence contradicts claim (NLI p={p_con:.2f})")
                    elif p_ent < self.tau and (self.nli_on_numeric or not c_nums):
                        verdict = "unsupported"; reasons.append(f"not entailed by evidence (NLI p={p_ent:.2f})")
            else:   # lexical fallback
                ct = set(tokenize(claim))
                cov = max((len(ct & set(tokenize(s))) / max(1, len(ct)) for s in best), default=0)
                p_ent = cov
                if verdict == "supported" and not c_nums and cov < 0.5:
                    verdict = "unsupported"; reasons.append(f"low lexical coverage ({cov:.2f})")
        return {"claim": claim, "verdict": verdict, "reasons": reasons,
                "p_entail": None if p_ent is None else round(p_ent, 3),
                "p_contradict": None if p_con is None else round(p_con, 3),
                "evidence": [e["chunk_id"] for e in evidence]}

    def check_inference(self, claim: str, value: float, recomputed: float) -> dict:
        ok = abs(value - recomputed) <= 0.01 * max(1.0, abs(recomputed))
        return {"claim": claim, "verdict": "supported" if ok else "unsupported",
                "reasons": [] if ok else [f"recomputed value {recomputed:.3g} != stated {value:.3g}"],
                "p_entail": None, "p_contradict": None, "evidence": []}

    # ------------------------------------------------------------------ whole answer
    def decide(self, checks: list[dict], subq_supported: list[bool], min_support_ratio: float = 0.5) -> dict:
        n = len(checks)
        sup = sum(c["verdict"] == "supported" for c in checks)
        ratio = sup / n if n else 0.0
        coverage = sum(subq_supported) / len(subq_supported) if subq_supported else 0.0
        if n == 0 or ratio < min_support_ratio or coverage == 0:
            action = "abstain"
        elif coverage < 1.0:
            action = "answer_with_missing"
        else:
            action = "answer"
        return {"support_ratio": round(ratio, 3), "coverage": round(coverage, 3), "action": action,
                "n_claims": n, "n_supported": sup}
