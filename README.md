# AnomalyProject

This repository contains a simple anomaly detection web app (Flask) with:

- `app.py` and `demo.py`
- `templates/` and `static/` assets
- `trained_models/` for persisting trained models

Getting started

1. Create a virtual environment and install dependencies (example):

   ```powershell
   python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
   ```

2. Run the app:

   ```powershell
   python app.py
   ```

How to push to GitHub

- Option A (recommended if you have `gh` CLI installed and authenticated):
  - `gh repo create <repo-name> --public --source . --remote origin --push`

- Option B (manual via GitHub web):
  1. Create a new repository on GitHub (do not initialize with a README).
  2. Add the remote and push:

     ```powershell
     git remote add origin https://github.com/<your-username>/<repo-name>.git
     git branch -M main
     git push -u origin main
     ```

If you want, I can create the remote repo automatically using `gh` (I'll check if it's installed).