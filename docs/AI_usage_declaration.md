# AI usage declaration: CrisisLens (NLP Examination WS 2026)

> **Students: check every line and edit it so that it is true for your group.** Delete anything that did not happen, and add anything that is missing. An honest declaration is required by the examination rules.

**Tool used:** Claude (Anthropic), a large language model assistant, used through the claude.ai interface on 13 December 2026.

## What the AI assistant was used for
| Area | How AI was used | What we did ourselves |
|---|---|---|
| Use case and problem statement | Discussed domain options (finance, sustainability, news) and drafted the problem statement | Chose the domain (disaster news, 2025–2026 events) and decided on the final scope |
| Data acquisition | Generated `scripts/download_corpus.py` (APIs, rate limiting, provenance manifest) | Ran the script, checked the downloaded files, and decided to drop the wrongly matched October 2025 Nepal article |
| System code | Generated most of the source code (parsers, BM25, MinHash-LSH, retrieval engine, fact extraction, contradiction cascade, verifier, investigator, Streamlit app, experiment scripts) | Ran, tested and reviewed the code; we can explain every module (see the defence notes) |
| Evaluation set | Drafted the 61 queries and proposed reference answers from the corpus documents | Checked every reference answer against the cited source sentence (`verified_by`), and corrected one wrong label (Brazil) |
| Experiments | Ran the non-transformer experiments in its sandbox and wrote the experiment scripts | Ran the transformer experiments (fine-tuning, NLI, embeddings, Ollama) on our own laptop; all numbers in the report come from these runs |
| Contradiction evaluation | Generated the stratified sample | **Labelled the sample by hand** without seeing the system labels |
| Report and documentation | Drafted the report, README and these notes | Reviewed, edited and approved the text; inserted our measured results |

## What the AI assistant was NOT used for

- No results were invented. Every number in the report comes from files in `results/` produced by the scripts in this repository.
- The AI was not used to judge the correctness of the system's answers at runtime. The verifier uses rules and an NLI model, never an LLM's opinion of itself.
- No personal data was given to the AI.

## Significant prompts (summary)

1. "Here is the exam PDF … we have 5–6 hours … simple dataset but complex innovation": led to the overall plan and the requirement-by-requirement architecture.
2. Choice of domain (finance → sustainability → news), and "I want recent news like the Nepal flood, 2025 and 2026": led to the 2025–2026 disaster corpus.
3. "Need a strong use case, problem statement and solution first": led to the problem statement in section 1.
4. "Teach me what and why … she will ask why X and not Y": led to the explanations that became the defence cheat sheet.
5. "Do we need .py or can we use .ipynb?": led to the `.py` package plus a walkthrough notebook.

## Verification steps and corrections

- **Every reference answer** was checked against the quoted source sentence (`verified_by` field).
- **Corrected ground truth.** "Deaths in Brazil" was drafted as unanswerable, but the source lists 2 deaths. The label was fixed and the fix is documented.
- **Corrected data.** The automatic Wikipedia search mapped the October 2025 Nepal floods to an unrelated cyclone-season article. Those 4 files were removed.
- **Corrected the download script.** It failed with HTTP 429 (rate limit) and was rewritten with back-off, a contact User-Agent and resume support.
- **Corrected extraction bugs found during evaluation:**
  - agency names read as locations ("Nepal Police" → Nepal);
  - subgroup counts read as totals ("213 Indians");
  - PAGER probabilities read as counts;
  - PDF line breaks splitting sentences;
  - a missing event alias ("Venezuela mainshock").
- **Held-out test set.** Because these fixes were found with the development queries, a separate held-out set was written after the code freeze (report section 5).
- **Results.** All numbers in the report were re-generated with the final code.

## Runtime use of language models inside CrisisLens

- Optional answer wording with a local Ollama model (qwen2.5 0.5B/1.5B). Every generated sentence is re-verified against the evidence, and unsupported sentences are shown as rejected.
- Pretrained transformer models (MiniLM, DeBERTa-v3 NLI) are open models from Hugging Face. The intent classifier was fine-tuned by us.

## Responsibility
We take full responsibility for the submitted system, results and report.

Names / signatures: ______________________   Date: ____________
