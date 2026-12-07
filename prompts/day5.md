# DAY 5 — Flask backend and farmer-facing web application (English)

Read `AGENTS.md` and `PROGRESS.md` first. Finish any unfinished earlier day. Run `python scripts/verify.py` after every task.

## Task 1 — App skeleton and database
- Application factory in `app/__init__.py`, config from environment (`DATABASE_URL`, default SQLite file `instance/hillagri.db`; MySQL works by changing this one variable). `run.py` starts the server; `run.bat` activates `.venv` and runs it.
- `app/models.py` (Flask-SQLAlchemy), the five table groups from the paper's Table IV: `User` (name, email, hashed password), `Plot` (name, lat, lon, elevation, slope_deg, slope_class, current_crop), `SoilInput` (timestamped N, P, K, pH, moisture), `WeatherRecord` (observed and forecast values), `Advice` (full advice JSON, SHAP values, created time) and `Feedback` (advice id, helpful yes/no, comment).
- Passwords use salted hashes (`werkzeug.security`). Flask-Login for sessions. CSRF-safe forms (Flask-WTF or manual token). Session cookie flags set. No secrets in code (generate a `SECRET_KEY` file into `instance/` on first run).

## Task 2 — Pages (Bootstrap 5, mobile responsive)
Download Bootstrap 5 and Chart.js into `app/static/vendor/` so the app works offline. All text comes from `app/strings/en.json` through one helper `t("key")` (this keeps other languages easy to add later; only English is built now).
1. **Home**: what the system does, 3 benefit cards, sign-up button.
2. **Register / Login / Logout**.
3. **Dashboard** (the main screen, follows the wireframe in the paper, Fig. 3): plot selector (preset location dropdown from `locations.json`, or custom lat/lon), summary strip (elevation, slope class, data quality badge Live / Stale / Offline), soil form (N, P, K, pH, optional moisture, a "use typical values for this area" button, server-side range validation with friendly messages), then cards: Recommended crop (top 3 with probability bars), Why this crop (SHAP bar chart + sentences), Today's irrigation advice, Fertilizer dose (N, P, K, product quantities, split schedule), 7-day weather chart (Chart.js) and the alerts list with colour levels.
4. **My plots** and **History** (earlier advice, open one again).
5. **Feedback** buttons on each advice ("Was this useful?" plus comment) and a short guide on how to read the explanation (reviewer R8).
6. **Model performance** page: reads the real files in `results/` and shows tables and figures (crop comparison, ablation, domain gap, irrigation water saving, learning curve). Every table carries a one-line "what this means" in plain English and a note that part of the data is synthetic.
7. **How it works** page with the architecture picture and the 13 steps of Algorithm 1 in simple words.
8. **Printable report** for one advice (clean print CSS), 404 and 500 pages.

## Task 3 — Routes and API
- Routes in `app/routes.py` (split into blueprints if it grows beyond about 300 lines). The advice route calls `src/services/advisory.py`, stores everything, and redirects to the result page.
- JSON endpoints: `GET /api/locations`, `POST /api/advice` (needs login), `GET /api/health` (reports whether models and results are loaded and the API cache state).
- Long operations (advice) should respond within a few seconds: load models once at startup, not per request. Show a "working..." state on the button.

## Task 4 — Visual polish (looks hand-made, not template spam)
Consistent green and earth colour palette, one font stack, spacing, icons from Bootstrap Icons (downloaded locally), card shadows used lightly, no emoji clutter, clear empty states ("No plots yet"), accessible contrast, labels on all inputs. Check the layout at phone width (375 px) and desktop. If a browser tool is available, open each page and take screenshots into `docs/final/screenshots/`; fix any overlap or broken layout you see.

## Task 5 — Tests
`tests/test_app.py` with the Flask test client: register, login, wrong password rejected, dashboard needs login, advice flow for 3 locations (API monkeypatched to fail once to show the stale badge), validation errors on bad soil input, history page, feedback saved, results page renders every table, `/api/health`. Also start the real server in a subprocess and request `/` and `/api/health` with `requests` (expect 200). Fix every problem found.

## Task 6 — Day 5 documentation
Daily log, notes and `.docx`. Notes topics: what Flask is (a "waiter" taking orders from the browser to the kitchen), frontend vs backend, what a database table is, hashed passwords (why we never store a password), REST API in simple words, how one click on "Get advice" travels through the system (text diagram). Update `README.md` (full run instructions: create venv, install, run `run.bat`, open `http://127.0.0.1:5000`) and `PROGRESS.md`.

## Day 5 acceptance checks (the GitHub push is included)
`verify.py` passes; the server starts with `run.bat`; the whole farmer journey works (register -> add plot -> soil input -> advice -> feedback -> history -> print); results page shows real numbers; screenshots saved if possible.

## Final task of Day 5 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 5: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day5_log.txt` and `PROGRESS.md`. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Then immediately open `prompts/day6.md` and start Day 6.**
