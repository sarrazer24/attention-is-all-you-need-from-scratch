# Run order

Times are rough estimates, not measurements. "Local" = your Windows PC (code and CPU tests only);
Kaggle is used for training.

| # | What | Where | Command / action | Produces | Verify before moving on | Depends on | Resources |
|---|---|---|---|---|---|---|---|
| 1 | Create environment | Local | `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1` | `.venv/` | Prompt shows `(.venv)` | none | negligible |
| 2 | Install | Local | `pip install -r requirements.txt` then `pip install -e .` | package `transformer_lab` | `python -c "import transformer_lab"` prints nothing | 1 | a few minutes, ~1-2 GB disk (torch) |
| 3 | Run tests | Local, CPU | `python -m pytest -q` | pass/fail report | all pass; read test files to see what each one checks | 2 | seconds (est. under 1 min) |
| 4 | Notebook 01 attention mechanics | Local, CPU | `jupyter lab` then open `notebooks/01_attention_mechanics.ipynb`, Run All | 3 figures in `figures/` (`01_*.png`) | no errors; all printed checks say True/passed; fill in the two "My observations" cells | 3 | seconds on CPU (est. under 1 min) |
| 5 | Notebook 02 multi-head attention | Local, CPU | open `notebooks/02_multi_head_attention.ipynb`, Restart & Run All | `figures/02_heads_untrained.png` | no errors; checks print True; `python -m pytest -q` now gives 39 passed | 4 | seconds on CPU (est. under 1 min) |
| 6 | Notebook 03 components | Local, CPU | open `notebooks/03_transformer_components.ipynb`, Restart & Run All | `figures/03_positional_encoding.png` | no errors; `python -m pytest -q` gives 40 passed | 5 | seconds on CPU (est. under 1 min) |
| 7 | Data, training, evaluation modules | | *not yet generated* | | | 3 | |
| 8 | Train baseline | Kaggle | *not yet generated* | | | 7 | |
| 9 | Experiments A-E, results, demo, blog | | *not yet generated* | | | 8 | |

Rows marked "not yet generated" will be filled in as each batch is delivered.