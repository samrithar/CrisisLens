#!/usr/bin/env bash
# Reproduce every result of the report (Linux/macOS). Windows: run_all.bat
set -e
python scripts/download_corpus.py          # skip if data/raw already exists
python scripts/build_index.py              # + document classifier CV -> results/classification.json
python -m crisislens.train_intent          # fine-tune MiniLM intent classifier vs baselines -> results/intent.json
python experiments/run_eval.py --nli       # retrieval + answers + baselines + ablations -> results/eval_main.md
python experiments/run_eval.py --nli --queries eval/queries_heldout.json --out results/heldout
python experiments/exp_verifier.py --nli   # independent verifier evaluation -> results/verifier.json
python experiments/exp_resources.py --all  # chunk size, depth, embeddings, ANN, generation -> results/resources_*.json
python experiments/exp_contradiction.py --export   # then label results/contradiction_sample.csv and run --score
python experiments/make_figures.py         # figures for the report
