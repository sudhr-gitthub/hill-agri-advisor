# DAY 3 — Weather APIs, rain model, slope-aware irrigation simulator, DQN

Read `AGENTS.md` and `PROGRESS.md` first. Finish any unfinished earlier day. Run `python scripts/verify.py` after every task.

## Task 1 — API layer with caching (`src/services/`)
- `weather_api.py`: Open-Meteo forecast (`https://api.open-meteo.com/v1/forecast`), 7 days. Daily: temperature_2m_max/min, precipitation_sum, precipitation_probability_max, et0_fao_evapotranspiration, relative_humidity_2m_mean (use the closest available field names; check the docs). Pass the plot's `elevation` so the API downscales temperature to the plot's height. Use a timeout of 10 s and 2 retries.
- `elevation_api.py`: elevation from the Open-Meteo elevation API. Slope: query elevations at the plot and 4 neighbours (about 100 m north, south, east and west), compute slope in degrees with a gradient (Horn-style) formula. Accept manual elevation and slope as fallback.
- `cache.py`: the last good response per (location, day) is stored in a SQLite table `api_cache` with the time saved. When the API fails, return the cached value with `stale=True` and its age. Unit tests must simulate a failure (monkeypatch) and prove the stale path works.
- Measure latency: call each API 10 times for 3 locations, save `results/api_latency.json` (mean, p95, cache-hit time vs live time). This answers reviewer R7.

## Task 2 — Rain prediction model (`src/models/rain_model.py`) — paper 1 idea
- From NASA POWER hill-location data build "rain tomorrow" (precipitation >= 2.5 mm). Features: today's temperature, humidity, rainfall, solar, wind, 1-3 day lags, month, elevation. Time-based split: train 2015-2022, test 2023-2024 (no random shuffling).
- Compare Logistic Regression, Random Forest, XGBoost. Metrics: accuracy, F1, ROC-AUC, plus "persistence" baseline (tomorrow = today). Save `results/rain_model.csv`.
- Used by the advisory engine only as a backup when the forecast API and cache are both unavailable. Save the model and a loader function.

## Task 3 — Soil-water simulator (`src/models/irrigation_env.py`)
Plain Python class with `reset()`, `step(action)`, no extra RL library.
- Water balance (paper Eq. 12): `m[t+1] = m[t] + (1 - rho_s) * (eta * w[t] + P[t]) - E[t] - D[t]`, in mm of water in the root zone, limited between 0 and saturation.
- `P[t]` rain and `ET0` from real NASA POWER sequences (ET0 by Hargreaves from Tmax, Tmin and radiation; document the formula). `E[t] = Kc(stage) * ET0 * stress factor`, with FAO-56 crop coefficients for 4 example crops (potato, cabbage, tea, maize), with their sources.
- `D[t]`: drainage when moisture is above field capacity. `rho_s`: runoff coefficient by slope class (gentle 0.10, moderate 0.25, steep 0.40) and higher for heavy rain (a simple documented rule, for example +0.15 when P > 25 mm). `eta`: irrigation efficiency 0.85.
- Episode = one 120-day growing season starting on a random day; train years 2015-2021, validation 2022, test 2023-2024. Different episodes use different hill locations.
- **Missing soil moisture** (reviewer R7): a `MoistureEstimator` that runs the same water-balance forward from the last known value, so the DQN state is never empty. Test: hide 30 percent of moisture readings and show the estimator's mean error in `results/moisture_estimator.json`.
- Calibration note (R6): document each parameter with a literature source or "assumption" in `docs/SOURCES.md`.

## Task 4 — DQN agent (`src/models/dqn_agent.py`, PyTorch CPU)
- State: moisture (normalised), rain forecast 24 h and 72 h (from the real data during training, the "forecast" is the next days' real rain plus Gaussian noise of 30 percent so the agent cannot treat it as perfect), crop growth stage, ET0, **runoff coefficient rho_s**, **elevation band**.
- Actions: pump run time in {0, 10, 20, 30, 45} minutes, converted to mm using a stated pump rate. Short bursts only, so water can soak in on slopes.
- Reward (AGENTS.md section 7): `R = -a*water - b*stress - c*runoff_loss - e*pump_minutes - d*overflow`. Stress = shortfall below the wilting point. Choose weights so that a sensible agent is rewarded; document the weights and why.
- Hyperparameters from the paper's Table III: 2 hidden layers of 128, gamma 0.95, lr 1e-3, replay buffer 50k, batch 64, epsilon 1.0 -> 0.05, target update every 200 steps. Train **5 seeds**. Save learning curves (reward per episode, moving average) to `results/figures/dqn_learning_curve.png` and `results/dqn_training_log.csv`.
- Save the best model by validation reward to `models/dqn_best.pt`.

## Task 5 — Baselines and evaluation (`src/models/irrigation_baselines.py`)
Policies: (1) fixed timer (20 minutes every 3 days); (2) moisture-threshold rule; (3) threshold rule + skip if rain forecast >= 10 mm; (4) the DQN. Evaluate on test episodes (test years, all hill locations, steep / moderate / gentle slope plots), 5 seeds for the DQN. Metrics: water applied (L/ha), days of moisture stress, pump minutes (energy), runoff loss, reward. Report mean +/- std and the **percentage water saving versus the timer** (compare, as context only, with the 30 percent claimed in paper 4). Save `results/irrigation_results.csv` and a bar chart per metric.
If the DQN loses to a baseline, say so, then try honest improvements (reward weights, longer training, state scaling) and keep a record of what was tried in `results/irrigation_experiments.md`.

## Task 6 — Ablation and sensitivity
- Ablation (`results/irrigation_ablation.csv`): DQN without terrain in the state; DQN without the slope-aware runoff term in the reward; DQN without rain forecast in the state; each with 5 seeds.
- Sensitivity (`results/sensitivity.csv`): change rho_s by -50 and +50 percent and eta by +/-10 percent; show that the learned policy's water saving versus the timer changes by how much. Plain-English conclusion in `results/sensitivity_summary.txt`.

## Task 7 — Policy service
`src/services/irrigation_service.py`: `irrigation_advice(moisture, forecast, crop, stage, slope_class, elevation_m)` returns minutes to irrigate, mm of water, the reason in a sentence (for example "Rain of 18 mm is forecast tomorrow, so skip"), and whether the rain rule or the DQN decided. If moisture is None use the estimator. Tests: heavy rain gives skip; a very dry plot gives irrigation; steep slope gives shorter bursts split into more than one run.

## Task 8 — Day 3 documentation
Standard daily log and notes (+ `.docx`). Notes topics: API and caching (use a "notebook you copy from when the library is closed" analogy), rain prediction, soil water as a bucket with holes (the water balance), reinforcement learning in simple words (agent, state, action, reward), what epsilon, replay buffer and target network are, runoff on slopes, what "5 seeds" means. Update `README.md` and `PROGRESS.md`.

## Day 3 acceptance checks (the GitHub push is included)
`verify.py` passes; every file named above exists with real numbers; DQN model loads and `irrigation_advice` works for 3 example plots; the log states honestly whether the DQN beat the baselines and by how much.

## Final task of Day 3 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 3: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day3_log.txt` and `PROGRESS.md`. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Then immediately open `prompts/day4.md` and start Day 4.**
