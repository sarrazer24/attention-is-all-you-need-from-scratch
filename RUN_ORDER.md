# Run order

Times are rough estimates, not measurements. "Local" = your Windows PC (code and CPU tests only);
Kaggle is used for training.

| # | What | Where | Command / action | Produces | Verify before moving on | Depends on | Resources |
|---|---|---|---|---|---|---|---|
| 1 | Create environment | Local | `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1` | `.venv/` | Prompt shows `(.venv)` | none | negligible |
| 2 | Install | Local | `pip install -r requirements.txt` then `pip install -e .` | package `transformer_lab` | `python -c "import transformer_lab"` prints nothing | 1 | a few minutes, ~1-2 GB disk (torch) |
| 3 | Run tests | Local, CPU | `python -m pytest -q` | pass/fail report | all pass; read test files to see what each one checks | 2 | seconds (est. under 1 min) |
| 4 | Notebook 01 attention mechanics | Local, CPU | *not yet generated* | | | 3 | |
| 5 | Notebook 02 multi-head attention | Local, CPU | *not yet generated* | | | 4 | |
| 6 | Notebook 03 components | Local, CPU | *not yet generated* | | | 5 | |
| 7 | Data, training, evaluation modules | | *not yet generated* | | | 3 | |
| 8 | Train baseline | Kaggle | *not yet generated* | | | 7 | |
| 9 | Experiments A-E, results, demo, blog | | *not yet generated* | | | 8 | |

Rows marked "not yet generated" will be filled in as each batch is delivered.
