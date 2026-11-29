# Quickstart (Windows PowerShell, CPU only)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```
Expected: all tests pass (36 in the current batch). Training, experiments and the demo are not generated yet.
