# CrisisLens: evidence intelligence for disaster reporting

CrisisLens is an NLP investigation platform for humanitarian situation analysts. It answers questions about disasters, such as death tolls, damage, affected regions and responding agencies. It does this from heterogeneous, conflicting sources: official reports (PDF), seismological data (JSON/CSV), encyclopedia revisions (HTML) and news (TXT).

Every answer comes back in separate sections: **supported facts, genuine conflicts, explained differences, inferences, missing information and uncertainty**. Each part carries source references, and every claim is verified before it is shown.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_corpus.py      # 50 files from NOAA/NHC, USGS and Wikipedia (+ manifest.csv); then remove nepal_flood_2025__wikipedia__* (wrong article, see report section 2)
python scripts/build_index.py          # parse, dedup, classify, extract, index  -> data/store/
python -m crisislens.train_intent      # fine-tune the intent classifier          -> models/intent_minilm/
streamlit run app.py                   # UI: investigate, compare strategies, upload, inspect KB
```
To reproduce every number in the report, run `./run_all.sh` (Windows: `run_all.bat`). It takes about 30–60 minutes on a laptop CPU.
Optional LLM wording: install [Ollama](https://ollama.com), then run `ollama pull qwen2.5:1.5b` and `ollama pull qwen2.5:0.5b`.
Offline smoke test without any downloads: `python tests/make_fixtures.py && python tests/smoke.py`.

## Results at a glance
These come from the final laptop run with the full transformer stack (`results/`, `docs/report.pdf`).

| | Naive RAG | **CrisisLens** |
|---|---|---|
| Answer accuracy, 61 development queries | 0.13 | **0.69** |
| Answer accuracy, 13 held-out queries | 0.08 | **1.00** |
| Multi-hop / comparative / bridge queries | 0.00 | **0.67** |
| Abstention on unanswerable queries | 0.00 | **0.83** |

Verifier (independent, 583 claims): accuracy 0.93, and 99 % of true claims are kept.

**Final configuration:**
- 120-word chunks, k = 8
- MiniLM-L6 embeddings with a FAISS Flat index
- weighted RRF router
- rules verify numeric claims; NLI verifies claims without numbers
- extractive answers, with optional qwen2.5:0.5b wording that is re-verified

**macOS note:** PyTorch and FAISS each ship an OpenMP runtime. `crisislens/__init__.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`, which prevents the segmentation fault that otherwise happens on start-up.

## Architecture

CrisisLens has four layers. You build the knowledge base once, store it, answer every question from it, and measure how well it works.

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 1 BUILD  (offline, once · scripts/ · about 71 s on a laptop CPU)                        │
│                                                                                         │
│  4 sources            download_corpus.py         build_index.py                         │
│  Wikipedia revisions ─> polite crawler,     ─> KnowledgeBase.ingest_text() per file:    │
│  Current events         SHA-256 manifest       parse ─> dedup ─> classify ─> date/event │
│  USGS · NHC             data/raw/ (50 files)   ─> chunk ─> extract ─> index             │
│                                                                                         │
│  train_intent.py: fine-tune MiniLM intent router (480 template questions)               │
└────────────────────────────────────────────┬────────────────────────────────────────────┘
                                             ▼ writes
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 2 KNOWLEDGE BASE  (data/store/ · crisislens/kb.py · all indexes append-only)            │
│                                                                                         │
│   BM25 (from scratch) │ TF-IDF │ FAISS (MiniLM vectors) │ entity graph │ fact table     │
│   + intent model (models/intent_minilm/)                                                │
│   Upload in the app: kb.ingest_bytes() ─> same steps ─> appended here, no rebuild       │
└────────────────────────────────────────────┬────────────────────────────────────────────┘
                                             ▼ read by
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 3 ANSWER  (online, every question · app.py ─> Investigator.investigate())               │
│                                                                                         │
│  app.py ─> engine.py ─────────────> investigator.py ─> contradiction.py ─> verify.py    │
│  UI        route (5 intents)        decompose            conflict cascade     + nli.py  │
│            filter (event, date)     candidate facts      entity · scope ·     check     │
│            4 retrievers + RRF       select best fact     definition · period  claims ─> │
│                                                          · bound · genuine    answer /  │
│                                                                               abstain   │
└────────────────────────────────────────────┬────────────────────────────────────────────┘
                                             ▼ measured by
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 4 PROVE  (experiments/ ─> results/ ─> docs/report.pdf)                                  │
│   61 test + 13 held-out questions ─> run_eval.py (baselines, ablation),                 │
│   exp_verifier.py, exp_resources.py ─> accuracy 0.69 vs naive RAG 0.13                  │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

### Build pipeline (one document)
`scripts/build_index.py` calls `KnowledgeBase.ingest_text()` once per file. The app's upload tab uses the same path through `ingest_bytes()`.

```
file
 │
 ├─1 READ        parsers.parse_file / parse_bytes      PDF, HTML, DOCX, TXT, CSV, JSON → text
 │                                                     tables verbalised: "Deaths: 250."
 ├─2 TWIN-CHECK  dedup.MinHashLSH.check                SHA-256 exact copy → rejected
 │                                                     MinHash 128 + LSH 32×4, ≥ 0.85 → kept, flagged
 ├─3 LABEL       classify.DocClassifier.predict        TF-IDF + logistic regression → document type
 ├─4 DATE/EVENT  kb.infer_as_of, crisis.find_events    every fact inherits the reporting date
 ├─5 CUT         textutils.chunk_text                  120 words, 30 overlap, sentence-aligned
 ├─6 EXTRACT     entities.extract_entities             EVENT · LOC · AGENCY · DATE
 │               crisis.extract_facts                  Fact = event, metric, definition, value,
 │                                                     qualifier, place, date (+ reporter)
 │               entities.extract_relations            graph edges (reported, landfall_in, ...)
 └─7 STORE       bm25 / tfidf .add_document,           append to all indexes
                 dense.add(Embedder.encode(...))       → KnowledgeBase.save() → data/store/
```

### Question pipeline
```
analyst question
 │
 ▼ app.py:72 ─> Investigator.investigate()                       investigator.py:165
 │
 ├─ route()            analyse() + IntentModel.predict()         engine.py:200
 │                     → event, metric, place, date, intent      (rules = fallback)
 ├─ out-of-scope / ambiguity check                               investigator.py:177, 180
 ├─ decompose()        compare · bridge · rank · timeline        investigator.py:65
 │
 ├─ for every sub-question:
 │    ├─ _retrieve() ─> search()                                 engine.py:223
 │    │     ├─ candidate_filter()  event + "as of" date          engine.py:209
 │    │     ├─ run()  BM25 · TF-IDF · dense · graph, top 30      engine.py:149
 │    │     └─ weighted RRF:  score = Σ weight / (60 + rank)     weights: engine.py:35
 │    ├─ _candidates()  facts in top-k chunks + fact table       investigator.py:109
 │    ├─ _select()      place → definition → summary/latest      investigator.py:129
 │    └─ compare_facts(best, other)  → conflict label            contradiction.py:67
 │
 ├─ check_claim() per claim: event · number · slots · NLI*       verify.py:68
 ├─ decide()  answer · answer_with_missing · abstain (< 50 %)    verify.py:136
 ▼
answer + evidence + conflicts + explained differences + decision → app.py
                                     * NLI only for claims without numbers
```

### Models
| Component | Model | Why |
|---|---|---|
| Dense retrieval | `all-MiniLM-L6-v2` (384-dim) + FAISS Flat | best Recall@5 of 3 tested (0.34 vs bge-small 0.33, mpnet 0.20); fast on CPU |
| Intent router | MiniLM-L6, **fine-tuned** (4 epochs, 480 template questions) | Part C fine-tuning; trained on other disasters, so no test leakage; rules are the fallback |
| Verification | `cross-encoder/nli-deberta-v3-xsmall` | small NLI cross-encoder on CPU; used only for claims without numbers |
| Document type | TF-IDF + logistic regression | 50 documents are too few for a transformer; 0.96 vs 0.32 for rules |
| Optional wording | `qwen2.5` 0.5B / 1.5B (Ollama) | local; output is re-verified; extractive answers are the default |

The full architecture (every step with its function and line number, model rationale, and where each function is called) is in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Repository layout
| Path | Content |
|---|---|
| `crisislens/parsers.py` | PDF, DOCX, HTML, TXT, CSV, JSON parsers; table verbalisation; USGS GeoJSON/CSV |
| `crisislens/kb.py` | incremental knowledge base (all indexes append-only) |
| `crisislens/dedup.py` | SHA-256 exact and MinHash-LSH near-duplicate detection (from scratch) |
| `crisislens/classify.py` | document-type classifier (TF-IDF + LR) and rule baseline |
| `crisislens/crisis.py` | domain layer: events, location hierarchy, impact-fact extraction |
| `crisislens/entities.py` | NER (gazetteers + optional spaCy) and typed relation extraction |
| `crisislens/retrieval/bm25.py` | **BM25 from scratch** (maths in the docstring) |
| `crisislens/retrieval/tfidf.py`, `dense.py` | TF-IDF and dense (MiniLM + FAISS Flat/HNSW) retrieval |
| `crisislens/retrieval/engine.py` | query analysis, intent router, weighted RRF, temporal/event filters, graph retriever |
| `crisislens/train_intent.py` | fine-tuning of the MiniLM intent classifier, with baselines |
| `crisislens/nli.py` | DeBERTa-v3 NLI cross-encoder |
| `crisislens/investigator.py` | multi-step decomposition, per-hop retrieval, reconciliation, inference, answer |
| `crisislens/contradiction.py` | discrepancy cascade (entity / scope / definition / period / bound / genuine) |
| `crisislens/verify.py` | claim verifier (event, numeric, slot, NLI) and answer/abstain decision |
| `crisislens/evaluate.py` | metrics and the naive-RAG baseline |
| `eval/queries.json` | 50+ evaluation queries with verified reference answers and evidence |
| `experiments/` | `run_eval.py`, `exp_verifier.py`, `exp_resources.py`, `exp_contradiction.py`, `make_figures.py` |
| `results/` | all measured results (JSON/MD/CSV) and figures |
| `docs/` | technical report (`report.pdf`, generated from `report_template.md` + `results/` by `build_report.py`), AI usage declaration, defence notes |
| `CrisisLens_walkthrough.ipynb` | walkthrough notebook with saved outputs |
| `eval/queries_heldout.json` | 13 held-out queries written after the code freeze |

## Data provenance
`data/raw/manifest.csv` records, for every file: URL, licence, retrieval time and SHA-256 hash.
| Source | Format | Licence |
|---|---|---|
| NOAA/NHC Tropical Cyclone Report (Hurricane Melissa) | PDF | US federal work, public domain |
| USGS PAGER impact estimates | PDF | US federal work, public domain |
| Wikipedia Portal:Current events (daily items) | TXT | CC BY-SA 4.0 |
| USGS earthquake event detail and catalogue | JSON, CSV | US federal work, public domain |
| Wikipedia article revisions at fixed dates | HTML | CC BY-SA 4.0 |
| Wikinews articles | TXT | CC BY 2.5 (project read-only since 4 May 2026) |

No personal data is processed: casualty figures are aggregates.

## Configuration
All parameters are in `crisislens/config.py`. The final values are justified by the measured results in `results/resources_*.json` (report section 7).
