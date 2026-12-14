# CrisisLens: defence cheat sheet
**30-second pitch:** "Humanitarian analysts get conflicting disaster figures from many sources. A normal RAG system grabs one passage and states its number as fact. CrisisLens turns every figure into a structured fact (event, metric, definition, value, place, date, reporter). It explains *why* figures differ: different date, place, definition or shock. Only an unexplained difference counts as a genuine contradiction. It verifies every claim and abstains when the evidence is weak. On 61 verified questions it reaches 69 % accuracy, against 13 % for basic RAG."

## A. Data

- **Why news/disasters?** Requirement E wants period, entity, scope and terminology differences. Disaster tolls naturally have all four: rising counts, Nepal vs Tibet, district vs country, dead vs missing, count vs estimate.
- **Why Wikipedia snapshots?** They give a real, time-stamped history of how figures changed, and natural near-duplicates for testing dedup. The licence is CC BY-SA.
- **Legal?** USGS and NOAA works are public domain; Wikipedia is CC BY-SA. The manifest records URL, licence, date and SHA-256 for every file. No personal data.
- **Ground truth?** Each reference cites its source sentence (NHC report, USGS, dated revision). One label turned out wrong (Brazil) and we corrected and documented it.
- **Weaknesses?** 50 documents, 5 events, English only, Wikipedia is a secondary source, the eval set is small and was also used for debugging.

## B. Retrieval

- **BM25 formula:** IDF · tf(k1+1)/(tf + k1(1−b+b·|d|/avgdl)), with k1 = 1.5 and b = 0.75.
  - IDF: rare terms matter more.
  - k1: term-frequency saturation.
  - b: length normalisation.
- **BM25 vs TF-IDF:** TF-IDF has linear tf and no length normalisation, so long chunks win.
- **Why dense retrieval too?** It finds synonyms and paraphrases ("killed" vs "fatalities"). It's weak on exact numbers and names, which is BM25's strength.
- **Why RRF?** It uses ranks only, so no score calibration between BM25 (unbounded) and cosine scores is needed. k = 60 is the standard from Cormack 2009.
- **How does the router work?** Query features → intent (fine-tuned MiniLM, rules as fallback) → retriever weights → weighted RRF, plus date and event filters.
- **Temporal queries?** "by DATE" keeps only sources published up to that date: what was known then.
- **The graph hurt accuracy, why keep it?** It's honest to report. Encyclopedia text produces dense co-mention edges. The graph is weighted only for relational questions; the fix is typed-only edges.
- **Incremental indexing?** Additive counts (N, df, avgdl), FAISS `add()`, append-only facts and edges. Cost is O(|doc|), with no rebuild.

## C. Transformers

- **Three tasks:** intent classification (*fine-tuned*), NLI contradiction detection, semantic similarity (embeddings), plus ambiguity resolution.
- **Why MiniLM?** 22M parameters, 6 layers, under 10 ms on CPU. The router runs on every query.
- **Cross- vs bi-encoder?** A cross-encoder reads both texts jointly, which entailment needs. A bi-encoder allows pre-computed vectors, which retrieval needs.
- **Training data leakage?** Training questions are about *other* disasters. The script checks for zero overlap with the eval queries.
- **Fine-tuning settings:** AdamW, lr 5e-5, 4 epochs, batch 16, linear warm-up/decay. Baselines: rules and TF-IDF + LR.

## D. Multi-hop

- **Types:** comparison, bridge ("the country where Melissa made landfall" → Jamaica → 45), ranking, timeline.
- **Proof it matters:** on multi-hop questions, accuracy is 0.67 with decomposition, 0.56 without, and 0.00 for naive RAG.
- **Why rule-based decomposition, not an LLM?** It's deterministic, testable and adds no latency. An LLM decomposer would itself need verification.

## E. Contradictions (key slide)

- **The cascade:** entity → scope → definition → scope-ambiguity → period → bound → *genuine*.
- **Examples:**
  - Nepal 5,366 vs Tibet 43 → different entity.
  - Chitwan vs Nepal → scope.
  - 6,509 counted vs > 10,000 PAGER → definition (estimate vs count).
  - 160 → 5,366 → period.
  - NDRRMA vs Police on the same day → genuine (source disagreement).
  - 7.2 vs 7.5 magnitude at 22:04 vs 22:05 UTC → different shock.
  - NHC 93 vs Wikipedia 95 → NHC removed the Dominican Republic and Cuba deaths.
- **Why not just NLI?** NLI says *that* texts conflict, not *why*. The exam asks for the *why*. NLI is still used for text-only statements.

## F. Verification

- **Not self-judging:** the checks are event, numeric grounding, slot (place and definition) and NLI entailment. No LLM grades itself.
- **Independent evaluation:** 584 claims (true + 4 kinds of corruption). Rules reach 93 % accuracy with 99.8 % precision. Lexical overlap rejects 97 % of *true* claims.
- **Weak spot:** a wrong place is caught only 66 % of the time, when the evidence gives the number without a place.
- **Abstention:** support below 50 % or no coverage → abstain; an unknown event (Katrina) → abstain. Result: 83 % abstention on unanswerable questions.

## G. Resources

- **Chunk size:** 60 words is most accurate (0.74), 250 has the best recall, we chose 120 as the compromise (half the index of 60, fits the NLI window).
- **k:** hardly matters for numbers, because of the fact index. It matters for LLM context length and latency.
- **Flat vs HNSW:** at 2k vectors, Flat is under 1 ms, so it stays. At 100k, Flat takes 17.6 ms vs HNSW 0.4 ms with 0.91 recall (ef = 256).
- **Embeddings and Ollama size:** see the laptop results (`resources_embedding.json`, `resources_generation.json`).

## Failures to admit (shows maturity)

- **Missing-person counts fall over time** (people are found), but the selector assumes counts only grow, so it picked an old peak (3,915 instead of 1,370). This is the biggest lesson.
- Foreshock and aftershock magnitudes are not modelled.
- The PAGER estimate is a chart in the PDF.
- The "according to the UN" reporter filter is missing.
- The Argentina question fell back to the event total; it should have said "missing".
- Semantic and relational answers are weak without the dense model.
- **Held-out set: 13/13**, but it is small and lookup-heavy. The 61-query dev set (69 %) is the realistic estimate.

## If she asks "what would you do with more time?"

1. A learned fact extractor trained on silver labels.
2. Structured PAGER data.
3. A shock-role slot and a reporter filter.
4. A held-out second evaluation set.
5. Fine-tune NLI on the human-labelled contradiction pairs.
