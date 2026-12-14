# Laptop run (transformer parts) - about 30-45 min on a CPU
Run from the `crisislens 2` folder with the venv active. Copy the new code over your old folder but KEEP your `data/raw`.

1. python scripts/build_index.py                      # now WITH dense embeddings (downloads MiniLM ~90 MB)
2. python -m crisislens.train_intent                  # fine-tunes the intent classifier (~5-10 min)
3. python experiments/run_eval.py --nli               # main evaluation with transformer router + dense + NLI
3b. python experiments/run_eval.py --nli --queries eval/queries_heldout.json --out results/heldout   # held-out set (never used for tuning)
4. python experiments/exp_verifier.py --nli           # verifier: lexical vs rules vs NLI vs full
5. python experiments/exp_resources.py --embed --chunk --depth --ann   # resource experiments with dense
6. python experiments/exp_resources.py --gen          # only if Ollama is running (qwen2.5 0.5b + 1.5b)
7. python experiments/make_figures.py
8. streamlit run app.py                               # check the UI; take 2-3 screenshots for the report
Then zip the `results` folder (and models/intent_minilm/train_log.json if present) and send it back.

Manual task (15 min, while step 2-5 run): open results/contradiction_sample.csv in Excel/Numbers,
HIDE the columns system_label and system_explanation, and fill human_label for each row with one of:
consistent | different_entity | scope_difference | definition_difference | period_difference |
compatible_bound | genuine_contradiction | extraction_error
Then: python experiments/exp_contradiction.py --score
