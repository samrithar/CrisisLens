# CrisisLens: evidence intelligence for conflicting disaster reports
**Technical report, NLP Examination WS 2026**

> Numbers marked † were measured on the development server without transformer components: rule router, no dense retrieval, no NLI. The final configuration (fine-tuned router, dense retrieval and NLI) was run on a laptop CPU, and its numbers replace † in the tables (`results/`).

## 1. Problem and use case
**Use case.** After a disaster, situation analysts at an international humanitarian organisation must answer time-critical questions: How many people died? Where? Is the toll still rising? Who is responding? Their answers decide where aid, money and rescue teams go.

**The problem.** The sources they read disagree constantly:

- Official agencies and the police report different figures on the same day.
- Tolls rise daily.
- National and regional figures are mixed together.
- Confirmed counts sit next to model estimates.

Disaster-fatality data are interpreted, classified, attributed, verified and revised before they become "the" number (Srikanth & Petley, n.d.). Humanitarian decisions are routinely taken on incomplete, outdated or conflicting information (Johns Hopkins Center for Humanitarian Health, 2025).

**Real examples from our corpus:**

- **Same day, two agencies (Nepal–Tibet floods).** In the days after 26 August 2026, news reports quoted Nepal's disaster authority and the Nepal Police with different death tolls on the same day (AP, 28 Aug 2026).
- **Rising toll.** The figure went from 160 (26 Aug) to at least 5,366 in Nepal (Dec 2026).
- **Count vs estimate (Venezuela).** Officials counted 6,509 deaths, while the USGS PAGER model (red alert) suggested the toll could exceed 10,000.
- **Revision and scope (Hurricane Melissa).** The NHC counts 93 deaths, while Wikipedia counts 95. The NHC report explains that its revision removed the deaths in the Dominican Republic and Cuba.

A basic RAG system retrieves one passage and reports its number as the answer. It cannot tell a revision from a contradiction, it cannot say what is missing, and it never abstains.

**Goal.** CrisisLens answers analysts' questions with a structured *evidence report*. Every answer separates:

- supported facts
- genuine conflicts
- explained differences (period, entity, scope, terminology)
- inferences
- missing information
- uncertainty

Each element carries source references. Every claim is verified before it is shown, and the system abstains when the evidence is insufficient.

## 2. Dataset
**Events.**

- Nepal–Tibet flash flood (26 Aug 2026)
- Venezuela doublet earthquakes (24 Jun 2026)
- Myanmar earthquake (28 Mar 2025)
- Hurricane Melissa (Oct 2025)
- October 2025 Nepal floods: kept as a near-empty event to test missing information and ambiguity

| Source | Format | Files | Role | Licence |
|---|---|---|---|---|
| Wikipedia article revisions at 4–7 fixed dates per event | HTML | 25 | how figures evolved (time-stamped) | CC BY-SA 4.0 |
| Wikipedia *Portal:Current events* daily pages, items about the event | TXT | 14 | dated news summaries | CC BY-SA 4.0 |
| USGS event detail of each M ≥ 6.5 shock | JSON | 4 | official seismological data | public domain |
| USGS catalogue, 30 days after the main shock | CSV | 2 | tabular data, aftershocks | public domain |
| USGS PAGER impact estimate | PDF | 4 | modelled fatality / loss estimate | public domain |
| NOAA/NHC Tropical Cyclone Report, Melissa (19 May 2026) | PDF | 1 | official post-event figures | public domain |

**Provenance.**

- All 50 files are downloaded by `scripts/download_corpus.py` through official APIs. The script uses a polite rate limit and can resume an interrupted run.
- `manifest.csv` records the URL, licence, retrieval time, SHA-256 hash and publication date of every file.
- Wikinews is read-only since May 2026, and the ReliefWeb API now requires a pre-approved app name, so neither could be used.
- No personal data is processed: all casualty figures are aggregates.

**Wikipedia snapshots by design.** Downloading the same article at several dates gives a real record of how reported figures changed over time. It also yields natural near-duplicates (three were detected, with Jaccard 0.87–0.91).

**Limitations.**

- English sources only; Wikipedia is a secondary source.
- The "news" layer consists of short Current-events items, because copyrighted news is not redistributed.
- The October 2025 Nepal floods have no dedicated article. The search returned a cyclone-season article, which we removed because it would attach unrelated deaths to the event.

## 3. Architecture
```
upload ─► parse (PDF, DOCX, HTML, TXT, CSV, JSON) ─► exact/near-dup (SHA-256, MinHash-LSH) ─► classify type
       ─► metadata (event, reporting date) ─► sentence-aligned chunks ─► NER + relations + impact facts
       ─► append to BM25 | TF-IDF | FAISS | entity graph | fact index          (incremental, no rebuild)

question ─► query analysis + intent (fine-tuned MiniLM) ─► ambiguity / scope check ─► decomposition into hops
         ─► per hop: adaptive retrieval (weighted RRF + metadata filters) + fact-index lookup
         ─► fact selection ─► discrepancy cascade (facts) + NLI (sentences) ─► inferences across hops
         ─► claims with citations (extractive, or Ollama wording re-verified) ─► verifier
         ─► answer / answer-with-missing / abstain ─► Facts | Conflicts | Explained | Inferences | Missing | Uncertainty
```

### 3.1 Document processing (A)

- **Parsing.** Each format has its own parser.
  - HTML: citation and navigation apparatus is removed.
  - PDF: lines are re-joined inside paragraphs.
- **Table verbalisation.** Key–value tables (infoboxes) become "Deaths: 5,409+."; grids become "row – column: value"; USGS rows become sentences. A number only has meaning together with its row and column labels, and both lexical and neural retrieval operate on text.
- **Classification.** Document type (official report, official data, encyclopedia, news) uses TF-IDF (word 1–2-grams + character 3–5-grams) with logistic regression.
  - Labels come for free from the source of each file (weak supervision).
  - The provenance headers our downloader adds are stripped first, so the model cannot cheat.
  - **5-fold CV accuracy 0.96**, vs 0.32 for a keyword-rule baseline.
- **Duplicates.**
  - Exact: SHA-256 over normalised text.
  - Near: MinHash (word 5-shingles, 128 permutations) with LSH (32 bands × 4 rows), confirmed at estimated Jaccard ≥ 0.85.
  - Near-duplicates are *kept but flagged*. They hold exactly the updated figures, so they are useful, but they are never counted as independent corroboration.
- **Entities and relations.**
  - Gazetteers + regex cover 5 events, a location hierarchy (district/region → country), about 50 agencies and dates; spaCy NER is optional.
  - Typed relations: `reported`, `landfall_in`, `affected`, `responded_in`, `part_of`, plus `co_mentioned` as a fallback.
- **Impact facts.** Each fact records event, metric, definition (total/direct/indirect/confirmed/estimated), value, qualifier (exact/at least/up to/about), location, reporting date and reporter (e.g. "Nepal Police").
  - Written numbers ("seven deaths") and ranges ("10,000 to 100,000") are handled.
  - This gave 2,043 facts in the corpus.
- **Incremental ingestion.** BM25/TF-IDF keep additive counts (IDF is computed at query time), FAISS uses `add()`, and LSH buckets, graph edges and the fact table all append.
- **Text representation.**
  - Lower-cased tokens that keep decimals and IDs ("7.5", "us6000t7zp").
  - No stemming, because "direct" vs "indirect" must stay distinct.
  - Stop words are removed only for the lexical indexes.
  - Chunks are sentence-aligned windows of 120 words with 30 words of overlap (section 7).

### 3.2 Adaptive retrieval (B)
**Retrievers.**

- **BM25**, from scratch (3.2.1)
- **TF-IDF** cosine similarity
- **Dense:** all-MiniLM-L6-v2 with FAISS (Flat or HNSW)
- **Entity graph:** a chunk's score is the sum of the weights of edges incident to the query's entities. Weights: 0.3 for a co-mention, 1 for a typed relation, 2 if the relation type matches the question cue (e.g. "respond" → `responded_in`), and +1 if both endpoints are query entities.

**Query analysis.** The analyser extracts events, locations, agencies, dates, metrics, definitions, quoted terms and cue words. An **intent** (exact lookup, semantic, temporal, relational, comparative) selects the retriever weights. Results are fused with **weighted Reciprocal Rank Fusion**, RRF(d) = Σ_r w_r/(60 + rank_r(d)). RRF needs no score calibration between BM25 (unbounded) and cosine scores.

**Temporal and event logic.**

- "by/as of DATE" keeps only sources published up to that date, i.e. what was known then.
- "latest/final" boosts recent and official sources.
- The event filter removes other events.
- Every filter relaxes automatically if fewer than k candidates remain.

**Fact index.** For questions about a number, the facts in the retrieved chunks are combined with all facts of the same event and metric from the structured fact index. A headline figure in an infobox is often not among the top-k text chunks, so this hybrid text + structured retrieval matters (ablation in section 6).

#### 3.2.1 BM25: mathematical basis
score(q,d) = Σ_{t∈q} IDF(t) · tf(t,d)(k1+1) / (tf(t,d) + k1(1 − b + b·|d|/avgdl)),  IDF(t) = ln((N − df + 0.5)/(df + 0.5) + 1).

- IDF is the Robertson–Spärck Jones relevance weight without relevance information.
- The tf term saturates, bounded by k1 + 1. This approximates the 2-Poisson eliteness model.
- b normalises for document length.
- We use k1 = 1.5 and b = 0.75 (Robertson & Zaragoza, 2009).
- Postings store tf; N, df and avgdl are additive, which keeps the index incremental.

### 3.3 Transformer components (C)
| Task | Model | Training | Baseline(s) |
|---|---|---|---|
| Intent classification | all-MiniLM-L6-v2 + linear head (22.7M) | **fine-tuned**: 600 template questions about *other* disasters (Katrina, Haiyan, Gorkha …), AdamW lr 5e-5, 4 epochs, batch 16, linear warm-up/decay | rules; TF-IDF + LR |
| NLI / contradiction detection | cross-encoder/nli-deberta-v3-xsmall | pretrained (SNLI + MNLI) | lexical overlap; rules |
| Semantic similarity | all-MiniLM-L6-v2 bi-encoder | pretrained | BM25 / TF-IDF |

**Why these architectures.**

- The router runs on every query and queries are short, so a 6-layer distilled encoder (< 10 ms on CPU) is enough.
- Entailment needs joint attention over premise and hypothesis, hence a cross-encoder.
- Retrieval needs vectors that can be computed in advance, hence a bi-encoder.

**Contextual ambiguity resolution.** "Nepal floods" matches two events. The system disambiguates using a year or month in the question; otherwise it answers each candidate separately and reports the ambiguity.

**Separation from evaluation.** The training questions never mention a corpus event, and the script asserts zero overlap with the evaluation queries.

### 3.4 Multi-step retrieval (D)
Rule-based decomposition:

- **Comparisons** of events or places: one hop each, plus a comparison inference.
- **Bridge questions** ("deaths in the country where Melissa made landfall"): hop 1 resolves the place through `landfall_in` relations at the requested level (country vs region), and hop 2 is rewritten with that place.
- **Ranking** ("which parish had the most deaths"): place-level facts within the dominant country are collected and ranked.
- **Evolution** ("how did the toll change"): a timeline is built over reporting dates.

Each hop keeps its own evidence. Each inference records the chunks it depends on and is recomputed by the verifier.

### 3.5 Contradiction and evidence intelligence (E)
The **discrepancy cascade** compares two facts about the same event and metric:

1. **Different entity:** different places (Nepal vs Tibet), or different shocks identified by origin time (22:04 vs 22:05 UTC).
2. **Scope:** a region vs its country (Chitwan vs Nepal).
3. **Definition:** direct/indirect/total, or a *reported count vs a modelled estimate* (PAGER).
4. **Scope ambiguity:** one figure has no stated place.
5. **Reporting period:** different dates. The cascade reports whether the figure rose or was revised down.
6. **Bounds:** "at least N" is compatible with larger values; "about N" within 5 %.
7. Otherwise a **genuine contradiction**. When the two figures are attributed to different reporters on the same day, it is labelled a *source disagreement*.

**Ordering rationale.** The most specific and certain explanation is reported first. Text claims without numbers are screened with the NLI cross-encoder, and the same entity and period checks are then applied.

**Corpus-wide result.** Over the first 100,000 fact pairs, the cascade explained 43,821 as scope, 27,599 as period, 13,023 as entity and 6,097 as definition differences. It labelled 4,803 as genuine contradictions. A stratified sample was labelled by hand (section 6.4).

### 3.6 Self-evaluating response generation (F)
Each claim is checked against the evidence it cites, using independent signals:

- **Event consistency:** a claim about one event cannot be supported by evidence about another.
- **Numeric grounding:** after normalisation, every number in the claim must appear in the evidence. Dates, clock times and file names are ignored.
- **Slot consistency:** the number must be attached to the same place and definition in the evidence.
- **NLI entailment:** τ = 0.5, fixed a priori.

Inference claims are recomputed from their source facts.

The answer-level decision follows from these checks:

- An unsupported hop triggers one broadened retrieval round.
- A hop that is still unsupported is reported as *missing*.
- A support ratio below 0.5, or zero coverage, leads to *abstention*.
- Questions about events that are not in the corpus are refused.

Optional Ollama wording (qwen2.5) is verified sentence by sentence like any other claim.

## 4. Evaluation methodology

- **Queries.** 61 queries in `eval/queries.json`:
  - 21 exact, 12 temporal, 6 comparative, 5 semantic, 5 relational, 2 multi-hop, 1 bridge, 1 ranking, 1 ambiguous, 1 exact-text
  - 6 unanswerable
- **Ground truth.** Each reference answer cites the exact sentence of the source it was verified against (`verified_by`): the NHC report, USGS record, or the dated Wikipedia revision or Current-events item. During evaluation one reference turned out to be wrong: "deaths in Brazil" was labelled unanswerable, but the source lists 2. It was corrected and the correction is documented in the file.
- **Relevance.** A chunk counts as relevant if it belongs to a relevant document and contains the reference value or ≥ 2 evidence keywords.
- **Metrics:**
  - Recall@k (capped at the number of relevant chunks), MRR, nDCG@k and Hit@k;
  - answer accuracy: numeric within tolerance, ≥ 50 % keyword recall for text answers, and abstention on unanswerable queries;
  - false-abstention rate;
  - attribution precision: the share of supported claims citing a relevant chunk;
  - latency per stage.
- **Development vs held-out.** The 61 queries were used *during development* to find extraction bugs. Thirteen further queries (`eval/queries_heldout.json`) were written after the code was frozen and were never used for any change. Both results are reported.
- **Baseline.** *Naive RAG*: BM25 top chunk, first fact of the asked metric, no decomposition, temporal logic, reconciliation or verification.

## 5. Results
**Retrieval (k = 8)†**
| Strategy | Recall@8 | nDCG@8 | Hit@8 | MRR | ms |
|---|---|---|---|---|---|
| BM25 | 0.21 | 0.21 | 0.45 | 0.28 | 1.1 |
| TF-IDF | 0.21 | 0.21 | 0.49 | 0.28 | 1.1 |
| Graph | 0.19 | 0.19 | 0.57 | 0.31 | 1.3 |
| RRF equal weights | 0.21 | 0.23 | 0.58 | 0.39 | 3.6 |
| **Adaptive** | **0.30** | **0.28** | **0.68** | **0.42** | 2.2 |

Adaptive routing improves every retrieval metric over each single retriever and over equal-weight fusion. Most of the gain comes from the event and reporting-date filters. Absolute recall is modest because a question can have dozens of relevant chunks (one per snapshot).

**Answers by question type (full system†):**

- 1.00 for ambiguous, bridge and ranking (one query each)
- 0.86 exact, 0.83 comparative, 0.83 unanswerable
- 0.67 temporal
- 0.40 semantic, 0.20 relational
- 0.00 multi-hop and exact-text

Median end-to-end latency is 6 ms without transformers: routing 0.3 ms, retrieval and reconciliation 3 ms, verification 2 ms.

**Held-out queries (13, written after the code freeze)†:** full system **13/13**, naive RAG 1/13.

This set is small and dominated by "as of DATE" and place-level lookups (10 of 13), the system's strongest type. It shows that the fixes generalise to unseen wording and figures. It does not show that the system is error-free. The 61-query set, with its failure analysis, is the more realistic estimate.

## 6. Baselines, ablations, verifier, contradiction engine
### 6.1 Baseline and ablations (61 queries)†
| System | Accuracy | Numeric | Text | Abstain on unanswerable | Attribution |
|---|---|---|---|---|---|
| Naive RAG | 0.13 | 0.16 | 0.09 | 0.00 | – |
| **Full system** | **0.69** | **0.77** | 0.27 | **0.83** | 0.69 |
| − decomposition | 0.66 | 0.73 | 0.27 | 0.83 | 0.72 |
| − router (equal RRF) | 0.67 | 0.77 | 0.18 | 0.83 | 0.71 |
| − metadata filters | 0.69 | 0.77 | 0.27 | 0.83 | 0.70 |
| − fact index | 0.49 | 0.50 | 0.27 | 0.83 | 0.47 |
| − graph retriever | 0.72 | 0.77 | 0.45 | 0.83 | 0.72 |
| − verification | 0.69 | 0.77 | 0.27 | 0.83 | 0.69 |

- **Multi-hop dependence.** On the 9 multi-hop, comparative and bridge queries, accuracy falls from 0.67 to 0.56 without decomposition. Naive RAG scores 0.00 on them. Answers to these questions depend on combining hops.
- **Fact index.** It is the single most important component (0.69 → 0.49).
- **Graph retriever.** It slightly *hurts* on this corpus: graph edges are dense co-mentions across long encyclopedia articles. We keep it only for relational intents, where it is weighted.
- **Verification.** Removing it does not change accuracy in extractive mode, because claims are built from facts that already exist. Its value lies in catching unsupported LLM wording and in abstention (6.3, 7).

### 6.2 Intent router
Rule router accuracy on the evaluation queries: 0.92†. The fine-tuned MiniLM and TF-IDF + LR results are in `results/intent.json`.

### 6.3 Verifier, evaluated independently
**Test set.** 584 claims built from 120 corpus facts: 120 true claims and 464 perturbations (wrong number, place, definition or event), each paired with the original evidence chunk.

| Verifier | Accuracy | Precision (unsupported) | Recall (unsupported) | True claims kept |
|---|---|---|---|---|
| Lexical overlap (≥ 0.7) | 0.80 | 0.80 | 1.00 | **0.03** |
| Rules: event + numeric + slot† | **0.93** | **0.998** | 0.91 | 0.99 |

**By perturbation type (rules):** number 0.99, definition 1.00, event 1.00, **location 0.66**.

Lexical overlap looks strong on recall only because it rejects almost everything, including 97 % of true claims. The rules almost never reject a true claim. Their weakness is a wrong place when the evidence states the figure without an explicit location.

### 6.4 Contradiction cascade (human check)
A stratified random sample of 56 pairs (8 per label) was labelled by hand without seeing the system label. The results (agreement, per-label precision, extraction-error rate) are in `results/contradiction_eval.json`.

## 7. Resource-constrained optimisation
**E1 – Chunk size†**
| Words (overlap) | Chunks | Recall@5 (adaptive) | Accuracy | Attribution | ms |
|---|---|---|---|---|---|
| 60 (15) | 3,923 | 0.19 | **0.74** | 0.70 | 7.3 |
| **120 (30)** | 1,985 | 0.27 | 0.69 | 0.69 | 6.2 |
| 250 (60) | 959 | 0.37 | 0.69 | 0.73 | 7.5 |

Larger chunks raise recall, partly because more chunks then contain the reference value. Small chunks give the best answer accuracy because each fact keeps a tighter context.

We keep **120 words** as the compromise. It halves the index compared with 60 words and is the size that fits a cross-encoder's 512-token window for NLI with margin.

**E2 – Retrieval depth k†**
| k | 3 | 5 | 8 | 15 |
|---|---|---|---|---|
| Accuracy | 0.70 | 0.69 | 0.69 | 0.72 |

Depth hardly matters for numeric answers because the fact index supplies the candidates. For LLM generation, k sets the context length and the latency (E5).

**E4 – Exact vs approximate nearest-neighbour search**

On the corpus (about 2,000 vectors), exact Flat search costs well under 1 ms, so ANN brings nothing. On a synthetic 100,000-vector index (clustered, 384 dimensions):
| Index | ms/query | Recall@10 vs exact |
|---|---|---|
| Flat (exact) | 17.6 | 1.00 |
| HNSW M=32, ef=16 | 0.11 | 0.62 |
| HNSW M=32, ef=64 | 0.18 | 0.76 |
| HNSW M=32, ef=256 | 0.40 | 0.91 |

HNSW is about 45–160× faster, at a recall cost controlled by efSearch.

**Decision.** Use exact search up to roughly 50,000 chunks, and HNSW with ef ≥ 256 beyond that.

**E3 – Embedding model and E5 – generation model / context length:** measured on the laptop; see `results/resources_embedding.json` and `results/resources_generation.json`.

**Final configuration:** 120-word chunks, k = 8, MiniLM-L6 embeddings, Flat index, extractive answers by default, Ollama qwen2.5 optional with re-verification.

## 8. Failure analysis
These are the 19 failures of the full system on the development set†, grouped by cause.

| # | Example query | What went wrong | Cause | Fix |
|---|---|---|---|---|
| 1 | Missing persons in Nepal (latest) | 3,915 instead of 1,370 | Selection takes the *largest* figure of the latest report, which is right for cumulative deaths. Missing-person counts *fall* as people are found, and the latest revision still mentions an earlier peak | metric-specific monotonicity (deaths ↑, missing ↓), or prefer infobox/summary lines for every metric |
| 2 | Foreshock magnitude (Venezuela, 7.2); aftershock (Myanmar, 6.7) | answered with the main shock | the magnitude rule picks the official maximum; foreshock/aftershock roles are not modelled | a shock-role slot from origin-time order |
| 3 | PAGER fatality estimate | "1 estimated death" | the PAGER PDF stores the estimate as a probability chart; the Wikipedia sentences give ranges with probabilities | read PAGER's structured loss product; model ranges with probability as their own fact type |
| 4 | UN damage estimate | $37 bn instead of $6.7 bn | the "according to X" filter only knows NHC/USGS/Wikipedia; another estimate wins | general reporter filter (the reporter slot already exists in the facts) |
| 5 | Myanmar toll by 31 Mar 2025 | 6 instead of 3,050 | "the death toll … rises to over 3,050 people" puts more than 6 words between "death toll" and the number | longer-range toll pattern, or a learned extractor |
| 6 | Toll evolution (Myanmar, Venezuela) | 11,404 "deaths"; "3 confirmed deaths" | an injury count was attached to the wrong metric in a semicolon list, and the timeline took a sub-count as the last point | per-field parsing of infobox lists; timeline restricted to summary sentences |
| 7 | "Which was stronger, Myanmar or Venezuela?" | text answer | "stronger" is not mapped to the magnitude metric, so no decomposition | add comparative-adjective → metric mapping |
| 8 | Relational and semantic questions (8 of 10 failed) | descriptive instead of causal sentences | lexical sentence ranking on the server (no dense/NLI) | dense and NLI ranking (laptop run), causal-cue weighting |
| 9 | Deaths in Argentina (unanswerable) | answered with the Venezuela total | the place filter found nothing and fell back to the event-level total | if a named place has no figure, report it as *missing* instead of falling back |

Failures 1 and 9 are the most dangerous for analysts, because they produce a confident but wrong number. Both come from fallback and selection heuristics, not from retrieval.

## 9. Limitations and recommendations
**Limitations.**

- Rule-based fact extraction is precise but brittle against new phrasings (failures 5 and 6).
- The development evaluation set (61 queries) was also used to find extraction bugs, so its accuracy is optimistic. The held-out set (13 queries) is small and skewed towards lookups.
- The relevance definition favours chunks containing the reference number.
- The corpus is small and English-only.
- The graph retriever adds little on encyclopedia text.

**Recommendations.**

1. Train a small token-classification model on the extracted facts (silver labels) to replace the regexes.
2. Read structured products (PAGER JSON) rather than rendered PDFs.
3. Add a shock-role slot and a reporter filter.
4. Use the human-labelled contradiction sample as a seed for an NLI fine-tune on disaster figures.
5. For deployment, keep extractive answers as the default and treat LLM wording as optional, because every generated sentence must pass verification anyway.

## References

- Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Found. Trends IR* 3(4).
- Cormack, G., Clarke, C., Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Broder, A. (1997). On the resemblance and containment of documents. *SEQUENCES*.
- Leskovec, J., Rajaraman, A., Ullman, J. *Mining of Massive Datasets*, ch. 3.
- Malkov, Y., Yashunin, D. (2018). Efficient and robust approximate nearest neighbor search using HNSW graphs. *IEEE TPAMI*.
- Wang, W. et al. (2020). MiniLM. *NeurIPS*.  Reimers, N., Gurevych, I. (2019). Sentence-BERT. *EMNLP*.
- He, P. et al. (2021). DeBERTaV3. *arXiv:2111.09543*.
- Srikanth, L., Petley, D. (n.d.). How many people died? Why counting disaster fatalities is harder than it looks. *Eos / PreventionWeb*.
- Johns Hopkins Center for Humanitarian Health (2025). Data interpretation in humanitarian crises. *Frontiers in Public Health*.
- NOAA National Hurricane Center (2026). Tropical Cyclone Report: Hurricane Melissa (AL132025).
