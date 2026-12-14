@echo off
REM Reproduce every result of the report (Windows)
python scripts\download_corpus.py || exit /b 1
python scripts\build_index.py || exit /b 1
python -m crisislens.train_intent || exit /b 1
python experiments\run_eval.py --nli || exit /b 1
python experiments\run_eval.py --nli --queries eval\queries_heldout.json --out results\heldout || exit /b 1
python experiments\exp_verifier.py --nli || exit /b 1
python experiments\exp_resources.py --all || exit /b 1
python experiments\exp_contradiction.py --export || exit /b 1
python experiments\make_figures.py
