# DAY 4 — Crop knowledge base, fertilizer model, SHAP, hill alerts, advisory engine

Read `AGENTS.md` and `PROGRESS.md` first. Finish any unfinished earlier day. Run `python scripts/verify.py` after every task.

## Task 1 — Crop knowledge base (`data/knowledge/crop_knowledge.json`)
For all 32 crops: nutrient requirement N, P2O5, K2O in kg/ha, season and best sowing months for the hills of Tamil Nadu, growth stage lengths (days) for the irrigation simulator, total water need (mm), suitable pH range, frost sensitivity (minimum safe temperature), erosion-friendly practices. Sources: TNAU Agritech Portal, ICAR, crop boards. Put each source URL in `docs/SOURCES.md`; where a value is a rough average, say "approximate" in a `notes` field. A loader `src/services/knowledge.py` validates the JSON schema (test it: every crop in the dataset has an entry).

## Task 2 — Fertilizer model (`src/models/fertilizer.py`)
- Data: generate 20,000 rows (crop, soil N, P, K, slope class, forecast rain) and compute the dose with an explicit agronomic rule: `deficit = max(0, requirement - soil_supply)`, `dose = deficit / efficiency`, where the efficiency drops with steeper slope and heavy rain (leaching and runoff loss; state the factors and why). Convert to products: urea (46 % N), single super phosphate (16 % P2O5), muriate of potash (60 % K2O).
- Model: Random Forest and XGBoost regressors (one per nutrient or multi-output). Also a "rule only" row for reference. Metrics: MAE, RMSE, R2 on a held-out set and with 5-fold CV. Save `results/fertilizer_results.csv`.
- **Be honest in `docs/LIMITATIONS.md` and in the notes:** the labels come from an agronomic rule, so the model learns that rule; it is a fast, smooth surrogate and it can be explained with SHAP, but it is not validated against field trials.
- Output also: number of split applications (1 on gentle, 2 on moderate, 3 on steep slopes) and a warning to delay fertilizer if rain >= 25 mm is forecast within 48 h.
- Service: `fertilizer_advice(crop, N, P, K, slope_class, forecast) -> dict`. Tests for each.

## Task 3 — SHAP explanations (`src/explain/shap_utils.py`, `plain_words.py`)
- Global SHAP summary plots for the crop model and for the fertilizer model: `results/figures/shap_crop_global.png`, `shap_fert_global.png`. Handle the different SHAP output shapes across versions (list per class vs 3-D array) and test it.
- For the crop model: explain the tabular meta-learner features. Show the Bi-LSTM probabilities as one grouped factor named "weather pattern of the last week" so a farmer sees understandable names.
- Local explanation for one recommendation: the top 5 factors with direction (pushed up or down) and size. `plain_words.py` converts them into sentences a farmer can read, for example: "Your soil nitrogen (90) is close to what potato needs, which made potato more likely." Each factor needs a unit and a friendly name defined in a small dictionary. Keep sentences short.
- Also export a Chart.js-ready JSON (labels and values) used later by the web page.
- Quick sanity check saved to `results/shap_sanity.csv`: for 50 random rows, confirm that the SHAP values plus the base value reproduce the model output within a tolerance.

## Task 4 — Hill-specific alerts and practices (`src/services/alerts.py`)
Rules with their thresholds written in `config.py` or a JSON file and sourced in `docs/SOURCES.md`:
- Erosion risk = simple index from forecast rain intensity (mm/day) and slope degrees (a simplified RUSLE-style product of rainfall erosivity and slope factor, with low / medium / high bands); suggest terracing, contour ridges, mulching, cover crops by band and slope.
- Frost alert if forecast minimum temperature is below the crop's safe minimum or below 2 C at elevation >= 1500 m.
- Heavy-rain alert (>= 25 mm/day): postpone irrigation and fertilizer; check drainage.
- Heat or dry-spell alert (no rain 7 days and ET0 high).
- Each alert returns: level, short title, one-sentence reason, one-sentence action. Tests for each rule, including boundary values.

## Task 5 — Advisory engine (`src/services/advisory.py`)
Implement the paper's Algorithm 1 exactly:
1. fetch forecast, read soil values; 2. validate and fill (use cached data and mark stale); 3. add terrain features (slope class, elevation band, lapse-rate corrected temperature); 4. if no crop is chosen, recommend a crop (top 3); 5. build the DQN state and get the action; 6. if heavy rain is forecast, skip irrigation; 7. compute the fertilizer dose; 8. compute SHAP explanations in plain words; 9. compute alerts; 10. return one clean dictionary (JSON-serialisable) with sections: plot, weather, crop, irrigation, fertilizer, explanation, alerts, practices, data_quality (live/stale/offline per source, with ages), and the time taken.
- `data_quality` must say whether weather was live, cached (stale) or from the offline rain model. The advisory must never crash because an API is down; test that with simulated failures.
- A CLI helper: `python -m src.services.advisory --location ooty --N 90 --P 42 --K 43 --ph 6.0` prints a readable report.
- End-to-end test: run the engine for Coimbatore, Ooty and Kodaikanal with the same soil values and show that the advice differs sensibly (save `results/scenario_comparison.md`, real output).

## Task 6 — Terrain-effect study (reviewer R5, quantitative)
Using the advisory model components, quantify the effect of terrain on recommendations: for 200 random plots, vary slope from 2 to 35 degrees with everything else fixed and record how the fertilizer dose, irrigation minutes and erosion risk change. Save `results/terrain_effect.csv` and a figure `results/figures/terrain_effect.png`.

## Task 7 — Day 4 documentation
Daily log, notes and `.docx`. Notes topics: what a knowledge base is, how a fertilizer dose is worked out (a step-by-step with a real example using numbers), why slope changes fertilizer and water advice, what SHAP means (the "team members each get credit for the goal" analogy), erosion and terraces, the advisory algorithm as a simple flowchart in text. Update `README.md` and `PROGRESS.md`.

## Day 4 acceptance checks (the GitHub push is included)
`verify.py` passes; the engine runs from the CLI for 3 locations; with the internet disconnected (or the API monkeypatched to fail) it still returns advice marked stale or offline; all result files exist with real numbers.

## Final task of Day 4 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 4: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day4_log.txt` and `PROGRESS.md`. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Then immediately open `prompts/day5.md` and start Day 5.**
