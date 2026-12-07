# DAY 1 — Setup, data collection, hill-data generation, EDA

Read `AGENTS.md` fully first and follow every rule in it. Work through the tasks in order. After each task run `python scripts/verify.py` (create it in Task 2) and tick the task in `PROGRESS.md`.

## Task 1 — Project skeleton and environment
- Create the folder structure from AGENTS.md section 6 (inside the current folder). Create `PROGRESS.md` listing every task of Day 1 as a checkbox.
- Check `py -3.12 --version`. If missing, tell the user to run `winget install -e --id Python.Python.3.12` (write it in `docs/NEEDS_FROM_USER.md`), then continue with whatever Python 3.10+ exists.
- Create `.venv`, activate it, and install: pandas numpy scipy scikit-learn xgboost shap matplotlib seaborn joblib flask flask-sqlalchemy flask-login requests python-docx pytest black tqdm. Install PyTorch CPU with `pip install torch --index-url https://download.pytorch.org/whl/cpu`. Then write the exact versions to `requirements.txt` (`pip freeze`, torch line noted as CPU).
- Create `config.py`: SEED=42, all folder paths with pathlib, API base URLs, column names.

## Task 2 — Helper scripts
- `scripts/verify.py`: (a) `python -m compileall` on src, app, scripts; (b) run `pytest -q`; (c) scan all `.py` files for `TODO`, `FIXME`, `NotImplementedError`, `lorem`, and functions whose body is only `pass`; (d) check that every file listed in `results/` references exists. Print a clear PASS or FAIL list and exit non-zero on failure. Also write one example test file in `tests/` for config.
- `scripts/make_notes_docx.py`: converts a notes `.md` file into a clean `.docx` with python-docx. Support `#`/`##` headings, bullets, numbered lists, simple tables, bold text, and a shaded "Key words" box (a markdown block starting with `> KEY WORDS`). Font Calibri 13 pt, spacing 1.3, page margins 2 cm. Test it on a small sample and open the result with python-docx to confirm headings exist.

## Task 3 — Crop recommendation dataset
- `src/data/fetch_crop_dataset.py`: try to download `Crop_recommendation.csv` automatically. Search the web for public mirrors of the "Crop Recommendation Dataset" by Atharva Ingle (for example GitHub raw links) and try them one by one; the Kaggle site itself needs a login, so use the `kaggle` CLI only if it is already configured. Save to `data/raw/Crop_recommendation.csv`.
- Validate: 2200 rows, 22 crops x 100 rows, columns N, P, K, temperature, humidity, ph, rainfall, label, no nulls. Print a summary.
- If every download fails, write the exact request in `docs/NEEDS_FROM_USER.md` ("Download Crop_recommendation.csv from Kaggle and put it at data/raw/"), and **continue with Tasks 4 and 5**. Check for the file again before Task 6.

## Task 4 — Locations (expandable)
- `data/knowledge/locations.json` with: Coimbatore (11.0168, 76.9558), Ooty (11.4064, 76.6932), Coonoor (11.3530, 76.7959), Kodaikanal (10.2381, 77.4892), Yercaud (11.7753, 78.2092), Kolli Hills (11.2467, 78.3367), Valparai (10.3270, 76.9510). Fields: id, name, lat, lon, district, elevation_m, type ("plain" for Coimbatore, "hill" for the others).
- Fill `elevation_m` from the Open-Meteo elevation API (`https://api.open-meteo.com/v1/elevation?latitude=..&longitude=..`), not from memory.
- The code must read this JSON everywhere, so a new location is added by editing the JSON only. Add a test for it.

## Task 5 — Real climate history (NASA POWER)
- `src/data/nasa_power.py`: download daily data 2015-01-01 to 2024-12-31 for each location from `https://power.larc.nasa.gov/api/temporal/daily/point` (community AG). Parameters: T2M, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, ALLSKY_SFC_SW_DWN, WS2M. Save `data/raw/nasa_power/<location_id>.csv`.
- Replace -999 by NaN, interpolate gaps of up to 3 days, flag longer gaps. Add a cached-download check so reruns do not download again. Save a data quality table to `results/nasa_power_quality.csv`.
- Add `src/data/terrain.py` with: slope class (gentle < 8 degrees, moderate 8-20, steep > 20), elevation band (<500, 500-1000, 1000-1500, 1500-2000, >2000 m), and the lapse-rate correction function from AGENTS.md section 7. Unit-test them.

## Task 6 — Hill-crop extension of the dataset (synthetic, clearly labelled)
- Research real cultivation ranges (temperature, humidity, rainfall, soil pH, N-P-K needs, altitude range) from TNAU Agritech Portal, ICAR, Spices Board / Tea Board / Coffee Board of India and agronomy literature for these 10 hill crops: tea, cardamom, potato, carrot, cabbage, cauliflower, garden peas, ginger, turmeric, black pepper. Save every range with its source URL in `data/knowledge/hill_crop_ranges.json` and `docs/SOURCES.md`.
- `src/data/hill_augment.py`: generate 150 rows per hill crop with truncated normal sampling inside those ranges (seed 42), in the same columns and units as the Kaggle file. Mark every generated row with `source = "synthetic_hill"` and every Kaggle row with `source = "kaggle"`.
- Add terrain columns `elevation_m` and `slope_deg` to ALL rows, sampled from each crop's real altitude range from literature (wide and overlapping, not tidy bands), plus a slope distribution that fits (flat crops mostly gentle slopes, hill crops moderate to steep). Add `slope_class` and `elevation_band`.
- Write the honest limitation into `docs/LIMITATIONS.md`: terrain columns are assigned from crop altitude ranges, so any gain from terrain features in the ablation study partly reflects this link. The paper must say so.
- Save `data/processed/crop_hill_dataset.csv` (about 3700 rows, 32 crops). Run schema tests.

## Task 7 — Exploratory data analysis
`src/data/eda.py` saves into `results/figures/`: class balance, correlation heatmap, feature distributions Kaggle vs synthetic_hill, monthly rainfall and temperature of all 7 locations from NASA POWER, and elevation vs temperature scatter (check it follows about -6.5 C per km; report the fitted slope in `results/eda_summary.json`). Write 3 plain-English findings per figure into the daily log.

## Task 8 — Day 1 documentation
Create `docs/daily_logs/day1_log.txt`, `docs/notes/day1_notes.md` and `docs/notes/day1_notes.docx` as described in AGENTS.md section 4. Notes topics: what is a project plan, what is a dataset, what is synthetic data and why we label it, what is an API, what is EDA, what is a virtual environment.
Also create `README.md` (title, purpose, setup steps for Windows, how to run) and update `PROGRESS.md`.

## Day 1 acceptance checks (the GitHub push is included)
`python scripts/verify.py` passes; `data/processed/crop_hill_dataset.csv` exists with the expected shape; 7 NASA POWER files exist; at least 6 EDA figures exist; both documentation files exist.

## Final task of Day 1 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 1: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day1_log.txt` and `PROGRESS.md`. This is the first day, so also do the one-time git setup and create .gitignore. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Then immediately open `prompts/day2.md` and start Day 2.**
