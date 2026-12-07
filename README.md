# HillAgri Advisor

**Implementation of Smart Agriculture for Efficient Cultivation in Hilly Regions**  
3rd-Year B.E. CSE Mini Project — Kamaraj College of Engineering and Technology

## Purpose
HillAgri Advisor is a software-only decision-support web application for hill farmers. Given a plot's location (latitude, longitude, elevation, slope) and soil test values (N, P, K, pH), it provides:
1. **Crop Recommendation** (stacked Bi-LSTM + tree ensemble with terrain branch and lapse-rate correction),
2. **Daily Irrigation Advice** (Deep Q-Network trained in a slope-aware soil-water simulator + rain-forecast rule),
3. **Fertilizer Dose Recommendation** (regression model),
4. **Plain-Language SHAP Explanations** with farmer feedback logging,
5. **Hill-Specific Alerts & Practices** (erosion, frost, terracing, mulching).

## Setup on Windows (PowerShell)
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
Then open `http://127.0.0.1:5000` in your browser. (To use MySQL instead of SQLite, set the `DATABASE_URL` environment variable before running.)

## Verification & Running
```powershell
# Run full project verification (compileall, pytest, placeholder scan, results check)
.\.venv\Scripts\python.exe scripts/verify.py

# Run data pipeline scripts (from project root)
.\.venv\Scripts\python.exe -m src.data.fetch_crop_dataset
.\.venv\Scripts\python.exe -m src.data.locations
.\.venv\Scripts\python.exe -m src.data.nasa_power
.\.venv\Scripts\python.exe -m src.data.hill_augment
.\.venv\Scripts\python.exe -m src.data.eda

# Day 2 crop recommendation training, ablation, and domain-gap experiments
.\.venv\Scripts\python.exe -m src.models.crop_baselines
.\.venv\Scripts\python.exe -m src.models.bilstm_stack
.\.venv\Scripts\python.exe -m src.models.crop_ablation
.\.venv\Scripts\python.exe -m src.models.domain_gap
.\.venv\Scripts\python.exe -m src.models.train_final_crop
.\.venv\Scripts\python.exe -m src.models.location_check

# Day 3 API latency, rain model, DQN irrigation, and ablation/sensitivity
.\.venv\Scripts\python.exe -m src.services.measure_latency
.\.venv\Scripts\python.exe -m src.models.rain_model
.\.venv\Scripts\python.exe -m src.models.irrigation_env
.\.venv\Scripts\python.exe -m src.models.dqn_agent
.\.venv\Scripts\python.exe -m src.models.irrigation_baselines
.\.venv\Scripts\python.exe -m src.models.irrigation_ablation

# Day 4 fertilizer model, SHAP, terrain effect, and CLI advisory
.\.venv\Scripts\python.exe -m src.models.fertilizer
.\.venv\Scripts\python.exe -m src.explain.shap_utils
.\.venv\Scripts\python.exe -m src.models.terrain_effect
.\.venv\Scripts\python.exe -m src.services.advisory --location ooty --N 90 --P 42 --K 43 --ph 6.0
```
