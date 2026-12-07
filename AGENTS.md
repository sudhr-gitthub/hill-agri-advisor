# AGENTS.md — HillAgri Advisor (read this at the start of EVERY session)

## 1. What this project is
A 3rd-year B.E. CSE mini project (Kamaraj College of Engineering and Technology, team of 3).
Title: **Implementation of Smart Agriculture for Efficient Cultivation in Hilly Regions**.

A software-only decision-support web app for hill farmers. For one plot (latitude, longitude, soil test values) it gives:
1. a recommended crop (stacked Bi-LSTM + tree ensemble),
2. today's irrigation advice (Deep Q-Network trained in a slope-aware soil-water simulator, plus a rain-forecast rule),
3. a fertilizer dose (regression model),
4. a SHAP explanation for each recommendation, in plain words,
5. hill-specific alerts and practices (erosion, frost, terracing, mulching).

The team's IEEE-style paper (design only, no results) was rejected. The reviewers' scores were 4.80, 5.20 and 6.60 out of 10.
**The main reason: no measured results.** This project must produce REAL, measured results so the paper can be revised.

## 2. Reviewer comments we must answer (each maps to a task)
| # | Reviewer comment | Where we answer it |
|---|---|---|
| R1 | Report preliminary experimental results (accuracy, F1, water saving, learning curves) | Days 2, 3 -> `results/` |
| R2 | Explain how terrain enters the Bi-LSTM input and the DQN state/reward, beyond concatenation | Day 2 (terrain branch + lapse-rate correction), Day 3 (slope-aware state and reward) |
| R3 | Lowland-data to hill-data domain gap: mitigate (transfer / adaptation) | Day 2 `results/domain_gap.csv` |
| R4 | Baseline comparisons, hyperparameter tuning results | Days 2, 3 |
| R5 | Ablation with quantitative metrics (no terrain / no Bi-LSTM / no rain rule) | Days 2, 3 |
| R6 | Simulator calibration and sensitivity | Day 3 `results/sensitivity.csv` |
| R7 | API latency, caching, missing soil-moisture handling | Day 3 `results/api_latency.json`, state estimator |
| R8 | How farmers interact with SHAP explanations | Days 4, 5 (plain-language explanation + feedback button) |

## 3. Non-negotiable rules
1. **Honesty.** Every number in logs, notes, reports or the web UI must come from a real run and be saved in `results/`. Never invent metrics. If a result is bad, report it and try to improve it honestly. Anything synthetic must be labelled "synthetic" everywhere (code comments, docs, UI).
2. **Working code only.** No placeholders, no `TODO`, no `pass`-only functions, no `NotImplementedError`, no lorem ipsum, no functions that return fixed fake values. If an external API is down, fall back to a real cache or a real offline method.
3. **Verify after every task.** Run `python scripts/verify.py` after finishing each task and after adding or changing files. Fix every failure before moving on. Record failures and fixes in the daily log.
4. **Looks like a clean student project.** Small modules, simple names, short plain-English docstrings, comments that explain WHY, consistent formatting (black, line length 100). No giant files (keep under about 300 lines). No clever tricks.
5. **Windows first.** Commands are for PowerShell. Use `pathlib`. Virtual environment in `.venv`. Python 3.12. Open text files with `encoding="utf-8"`.
6. **Reproducible.** Seed = 42 in `config.py`. Every script runs from the project root, for example `python -m src.models.crop_models`.
7. **Free only.** No paid service. Open-Meteo, NASA POWER and Open-Meteo Elevation need no API key. Put every source (dataset, agronomy numbers, papers) with its URL in `docs/SOURCES.md`.
8. **Never delete the user's files** and never run destructive commands outside this project folder.
9. **If you need something from the user** (for example the dataset file), write it clearly in `docs/NEEDS_FROM_USER.md`, then **keep working on every other task**. Do not stop.
10. **Auto-continue.** When a day's acceptance checks all pass, immediately open the next `prompts/dayN.md` and start it. Do not wait for the user.
11. **Resume support.** Keep `PROGRESS.md` updated (checkbox per task, with the time done). If a session restarts, read `PROGRESS.md` and the latest daily log, then continue from the first unchecked task.
12. **Real dates.** Daily logs use the true date and time of the work. Never back-date or fake dates.
13. **GitHub push at the end of every day** (section 9). Never put a password or token in any file, command history or commit.

## 4. Daily documentation (mandatory, every day)
Create both files at the end of each day's work, using only real results:

**a) `docs/daily_logs/dayN_log.txt`** (plain text, for the guide):
```
PROJECT DAILY LOG - DAY N
Date and time completed:
Today's goal:
What was done (numbered list, plain English):
Files created or changed:
How it was checked (commands run and what they printed):
Results obtained (real numbers copied from results/ files):
Problems faced and how they were solved:
Pending work / plan for the next day:
```

**b) `docs/notes/dayN_notes.md` -> converted to `docs/notes/dayN_notes.docx`** with `python scripts/make_notes_docx.py docs/notes/dayN_notes.md` (created on Day 1, uses python-docx).
These are the notes the student copies by hand for the guide, so write for **slow learners**:
- very short sentences; one idea per sentence; every technical word explained the first time in simple words and added to a "Key words" box;
- real-life examples (for example: "soil is like a sponge", "DQN is like a student who learns by trial and error");
- sections in this order: 1) What we did today (3-6 lines); 2) Why we did it; 3) Key words; 4) Step by step; 5) Simple diagram made with text; 6) Today's results in a small table; 7) 5 possible viva questions with easy answers; 8) "Explain to a friend in 5 lines";
- no copied code blocks longer than 5 lines; explain what the code does in words instead.

## 5. Tech stack
Python 3.12 · pandas, numpy, scipy · scikit-learn, XGBoost · PyTorch (CPU) for Bi-LSTM and DQN · SHAP · matplotlib, seaborn
Flask, Flask-SQLAlchemy, Flask-Login · SQLite by default; MySQL by setting `DATABASE_URL` (the paper says MySQL; the SQLAlchemy code is identical) · Bootstrap 5 and Chart.js, **downloaded into `app/static/`** so the demo works offline
requests · python-docx · pytest · black
Data and APIs: Crop Recommendation dataset (Kaggle, Atharva Ingle) · NASA POWER (history) · Open-Meteo (forecast and elevation)

## 6. Folder structure to create
```
hill-agri-advisor/
  AGENTS.md  PROGRESS.md  README.md  requirements.txt  config.py  run.py  run.bat
  prompts/                      day1.md ... day6.md
  data/raw/  data/processed/  data/knowledge/   (locations.json, crop_knowledge.json)
  src/data/       fetch_crop_dataset.py  hill_augment.py  nasa_power.py  terrain.py  preprocess.py
  src/models/     crop_baselines.py  bilstm_stack.py  fertilizer.py  rain_model.py
                  irrigation_env.py  dqn_agent.py  irrigation_baselines.py
  src/explain/    shap_utils.py  plain_words.py
  src/services/   weather_api.py  elevation_api.py  cache.py  advisory.py  alerts.py
  app/            __init__.py  models.py  routes.py  forms.py  templates/  static/  strings/en.json
  models/         (saved .joblib / .pt files)
  results/        (csv, json) and results/figures/
  tests/
  scripts/        verify.py  make_notes_docx.py
  docs/           daily_logs/  notes/  final/  SOURCES.md  NEEDS_FROM_USER.md
```

## 7. Terrain: how it enters the models (the reviewers asked)
- **Lapse-rate correction:** weather from a grid with mean height z_grid is corrected to the plot height: `T_plot = T_grid + 0.0065 * (z_grid - z_plot)` (degrees C, metres).
- **Bi-LSTM:** the 7-day weather window goes through the Bi-LSTM. Soil values and terrain (elevation band, slope class, slope degrees) go through a small separate dense branch. The two outputs are joined **before** the classifier, so terrain can change how the weather pattern is read.
- **DQN state** includes the runoff coefficient (from slope class) and the elevation band.
- **DQN reward:** `R = -a*water - b*stress - c*runoff_loss - e*pump_minutes - d*overflow`, where `runoff_loss = rho_s * eta * water`. This is the slope-aware term.

## 8. Standard "done" test for any task
Code runs from a clean terminal -> `python scripts/verify.py` passes -> result files exist in `results/` -> logged in `PROGRESS.md` -> no placeholders anywhere.

## 9. GitHub push (end of EVERY day)
Repository: https://github.com/sudhr-gitthub/hill-agri-advisor (branch `main`).

**First time only (Day 1):**
- `git init` (if there is no `.git`), `git branch -M main`, `git remote add origin https://github.com/sudhr-gitthub/hill-agri-advisor.git`.
- Set `git config user.name` and `user.email` only if they are empty; if empty, ask via `docs/NEEDS_FROM_USER.md` and use a neutral placeholder only for the local repo config until the user answers.
- Create `.gitignore` with: `.venv/`, `__pycache__/`, `*.pyc`, `instance/`, `.env`, `*.db`, `.pytest_cache/`, `.coverage`, `data/raw/nasa_power/` (large, re-downloadable), `*.zip`. **Do commit** small useful files: code, tests, `requirements.txt`, `data/knowledge/*.json`, `data/processed/crop_hill_dataset.csv`, `models/` (only if the total is under 50 MB; otherwise ignore the large ones and say how to retrain), `results/` (csv, json, figures), `docs/` (daily logs, notes `.md` and `.docx`, final documents, SOURCES.md, LIMITATIONS.md), `README.md`, `AGENTS.md`, `PROGRESS.md`, `prompts/`.
- If the remote already has commits (for example a README), run `git pull origin main --rebase` first. Never use `--force`.

**Every day, after the acceptance checks pass and the daily log and notes exist:**
1. Run `python scripts/verify.py` one more time.
2. `git status`, then check that no file over 50 MB and no secret (`.env`, key, token) is staged.
3. `git add` the files, `git commit -m "Day N: <short real summary of what was done>"` (plain, human wording).
4. `git push -u origin main`.
5. Run `git log -1 --stat` and `git status`, and write the commit hash and the push result into that day's log (`dayN_log.txt`, "Files created or changed") and into `PROGRESS.md`. Commit this small log update with `git commit --amend --no-edit` only before pushing, otherwise make a second tiny commit and push it.
6. Day 6 only: also `git tag v1.0` and `git push origin v1.0`.

**Authentication:** the user's PC handles it (Git Credential Manager opens a browser sign-in on the first push, or `gh auth login`). Never ask for or store a token. If the push fails (login, network, permission), write the exact error and the fix in `docs/NEEDS_FROM_USER.md`, keep the commit locally, **continue with the next day's work**, and retry the push at the end of the next day (one push then sends all pending commits).
