# HillAgri Advisor

**Implementation of Smart Agriculture for Efficient Cultivation in Hilly Regions**  
3rd-Year B.E. CSE Mini Project — Kamaraj College of Engineering and Technology

## Features
- **Terrain-Aware Crop Recommendation (32 Crops):** Combines soil N, P, K, pH with plot elevation, slope angle, and 7-day weather (Random Forest: 94.70% accuracy, 0.9581 macro F1 across 5-fold CV).
- **Slope-Aware DQN Irrigation:** PyTorch Deep Q-Network trained in a calibrated FAO-56 soil-water simulator (`29.59% +/- 17.70%` simulated water saving vs. the `Threshold_Plus_RainRule` baseline across 5 seeds, with `0.57 +/- 1.27` vs. `0.00` stress days; `66.26% +/- 8.48%` vs. fixed timer as secondary context) + `>=10 mm` rain-skip rule + `MoistureEstimator` for missing sensors.
- **Fertilizer Dose & Slope Splits:** XGBoost surrogate (`R2 = 0.9992`) converting deficits into Urea, SSP, and MOP with 1/2/3 split applications and heavy-rain delay warnings.
- **Plain-Language SHAP Explanations:** TreeExplainer top-5 factors rendered as Chart.js bars and short farmer-friendly sentences, with feedback logging.
- **Hill Alerts & Offline Resilience:** RUSLE-style erosion risk, frost, heavy-rain, and dry-spell alerts; local Bootstrap 5 / Chart.js assets, SQLite API cache (`1.89 ms` vs. `942.77 ms` live), and backup rain classifier (`0.8874` ROC-AUC).

## Setup on Windows (PowerShell)
Verified clean-install time from `requirements.txt`: **406.3 s (~6.8 minutes)** on Python 3.12.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Web App
Double-click `run.bat` or run from PowerShell:
```powershell
.\run.bat
```
Then open `http://127.0.0.1:5000`. (Set `DATABASE_URL` in the environment to use MySQL instead of SQLite.)

## Verification & CLI Scripts
```powershell
.\.venv\Scripts\python.exe scripts/verify.py
.\.venv\Scripts\python.exe -m src.services.advisory --location ooty --N 90 --P 42 --K 43 --ph 6.0
```

## Key Measured Results (`results/`)
- **Crop Baselines (32 crops + terrain, 5-fold CV):** Random Forest `94.70%` Acc (`0.9581` F1); XGBoost `94.16%` Acc (`0.9531` F1); Bi-LSTM+XGB Stack `93.92%` Acc (`0.9494` F1).
- **Domain Gap:** Lowland-only `10.15%` Acc on hills (`>=1000 m`) vs. `88.34%` joint training.
- **Irrigation (5-seed DQN, 2023–2024 test):** `29.59% +/- 17.70%` water saving vs. `Threshold_Plus_RainRule` (`0.57 +/- 1.27` vs. `0.00` stress days) and `66.26% +/- 8.48%` vs. fixed timer; 5-seed sensitivity range `20.48%–35.87%` vs. `Threshold_Plus_RainRule` (`56.44%–70.07%` vs. timer).
- **Rain Backup (2023–2024 test):** XGBoost `0.8874` ROC-AUC vs. `0.7835` persistence.

## Honest Limitations (`docs/LIMITATIONS.md`)
1. 10 hill crops (1,500 rows) and plot terrain columns are synthetic/literature-sampled (`source = "synthetic_hill"`).
2. 7-day weather sequences for Bi-LSTM training are synthetically generated around static rows.
3. Fertilizer labels come from an explicit agronomic rule, and DQN irrigation is evaluated in a simulator rather than physical field trials.

## Credits & Data Sources
See [docs/SOURCES.md](docs/SOURCES.md) for all dataset, NASA POWER, Open-Meteo, FAO-56, TNAU, and Spices Board URLs.
