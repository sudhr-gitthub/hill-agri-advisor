# HillAgri Advisor — Final Project Report

**Title:** Implementation of Smart Agriculture for Efficient Cultivation in Hilly Regions  
**Institution:** Department of Computer Science and Engineering, Kamaraj College of Engineering and Technology  
**Team:** 3rd-Year B.E. CSE Mini Project (Team of 3)

---

## 1. Abstract
Hill farmers face steep slopes, rapid temperature drops with altitude, soil erosion, and unreliable rural internet. HillAgri Advisor is a software-only decision-support web application tailored for hilly regions. Using plot coordinates, elevation, slope, and soil test values (N, P, K, pH), it provides: (1) 32-crop recommendation (Random Forest achieving 94.70% accuracy and 0.9581 macro F1 across 5-fold CV), (2) slope-aware Deep Q-Network (DQN) irrigation scheduling (saving 29.59% +/- 17.70% simulated water vs. the threshold+rain-skip rule with 0.57 +/- 1.27 vs. 0.00 stress days, and 66.26% +/- 8.48% vs. a fixed timer across 5 seeds), (3) fertilizer dose regression (XGBoost R2 = 0.9992), (4) plain-language SHAP explanations, and (5) frost, heavy-rain, and erosion alerts. The Flask web app works offline using local Bootstrap/Chart.js assets, SQLite caching, and a backup rainfall classifier (0.8874 ROC-AUC).

## 2. Introduction & Problem Statement
Standard smart-agriculture tools are built for flat plains and fail on hills because they ignore elevation lapse rates (-6.5 C/km), slope runoff, and hill crops such as tea, cardamom, potato, carrot, cabbage, and spices. Our earlier IEEE design paper was rejected mainly because it lacked measured experimental results. This project implements the complete software pipeline and produces reproducible, honest benchmarks for every module.

## 3. Objectives
1. Build a combined 32-crop dataset (2,200 Kaggle lowland + 1,500 clearly labelled synthetic hill-crop rows) with 10 years of NASA POWER climate history (2015–2024) for 7 Tamil Nadu locations.
2. Evaluate baseline ML models, a terrain-aware Bi-LSTM stack, ablation studies, and lowland-to-hill domain-gap transfer learning.
3. Build a calibrated FAO-56 slope-aware soil-water simulator and train a 5-seed DQN irrigation agent.
4. Provide fertilizer dosing, plain-language SHAP explanations, and hill alerts inside an offline-capable Flask web app.

## 4. Literature Review Summary
1. **Paper 1 (Rainfall & Crop ML):** Used standard classifiers on plain-land weather/soil; lacked hill terrain and slope-aware irrigation.
2. **Paper 2 (Bi-LSTM Crop Prediction):** Showed sequence models help temporal weather, motivating our Bi-LSTM + terrain branch comparison.
3. **Paper 3 (SHAP in Agriculture):** Highlighted explainability for trust, motivating our farmer-friendly sentence translator and feedback loop.
4. **Paper 4 (RL Irrigation):** Reported ~30% water saving with RL in flat fields; we extend this to steep hill slopes with runoff loss `rho_s` and burst splitting.
5. **Paper 5 (IoT Hill Farming):** Relied on hardware sensors; our software-only approach uses free Open-Meteo/NASA APIs and a `MoistureEstimator` when sensors are absent.

## 5. System Architecture
```
[Plot Lat/Lon + Soil N, P, K, pH]
   |--> Open-Meteo Elevation & 4-Neighbour Slope (+ SQLite Cache)
   |--> Open-Meteo 7-Day Forecast (+ SQLite Cache / Offline Rain Model)
   v
[Terrain Features: Slope Class, Elevation Band, Lapse-Rate Temp]
   |--> Crop Recommender (32 Crops) --> Plain-Words SHAP + Chart.js
   |--> Slope-Aware DQN Irrigation + Rain Rule + MoistureEstimator
   |--> Fertilizer Regressor (Urea/SSP/MOP + Splits + Rain Delay)
   |--> Erosion, Frost, Heavy-Rain & Dry-Spell Alerts
   v
[Flask Web Dashboard + Printable Report + Feedback Database]
```

## 6. Datasets & Methodology
- **Crop-Hill Dataset (`data/processed/crop_hill_dataset.csv`):** 3,700 rows, 32 crops (`2,200` Kaggle + `1,500` `synthetic_hill` from TNAU, Spices Board, NHB, Tocklai ranges).
- **Climate History:** 7 Tamil Nadu locations x 3,653 days (2015–2024) from NASA POWER (`results/nasa_power_quality.csv`, 0 missing cells).
- **Crop Models:** 5-fold stratified CV (seed 42) comparing 6 baselines, `RandomizedSearchCV`, and PyTorch Bi-LSTM + XGBoost/RF stacking.
- **Irrigation Simulator & DQN:** FAO-56 Hargreaves ET0, `Kc` for potato/cabbage/tea/maize, runoff `rho_s` (0.10/0.25/0.40 + 0.15 heavy rain), 2x128 DQN trained over 5 seeds.
- **Fertilizer & SHAP:** 20,000-row agronomic rule surrogate (XGBoost) and TreeExplainer SHAP with 50-row exactness verification.

## 7. Results Summary
| Module | Key Metric | Measured Value |
|---|---|---|
| Crop Recommender (Random Forest, 32 crops + terrain) | 5-Fold CV Accuracy / Macro F1 | 94.70% / 0.9581 (tuned 0.9602) |
| Crop Ablation (Terrain vs. No Terrain) | Macro F1 Delta | +0.0130 (p = 0.0104) |
| Domain Gap (Lowland-only vs. Joint Hill) | Accuracy on Hills (>=1000 m) | 10.15% -> 88.34% |
| Backup Rain Classifier (XGBoost, 2023–2024 test) | ROC-AUC / Accuracy | 0.8874 / 82.01% |
| DQN Irrigation (5 Seeds, 2023–2024 test) | Saving vs. Threshold+RainRule / Timer | 29.59% +/- 17.70% (0.57 vs. 0.00 stress days) / 66.26% +/- 8.48% |
| Sensitivity (+/-50% rho_s, +/-10% eta, 5 seeds) | Saving Range vs. Threshold+RainRule / Timer | 20.48%–35.87% / 56.44%–70.07% |
| Fertilizer Surrogate (XGBoost, 20k rows) | Holdout R2 / CV MAE | 0.9992 / 0.858 kg/ha |
| API Caching (SQLite vs. Live Open-Meteo) | Mean Latency | 1.89 ms vs. 942.77 ms |

*Figure Captions:*
- `results/figures/class_balance.png`: Sample counts across 32 Kaggle and synthetic hill crops.
- `results/figures/elevation_vs_temperature.png`: Coarse NASA POWER temperature vs. elevation (-1.088 C/km), showing why lapse-rate correction is required.
- `results/figures/crop_confusion.png`: 5-fold out-of-fold confusion matrix for the best crop classifier.
- `results/figures/domain_gap.png`: Transfer-learning recovery from lowland-only to hill plots.
- `results/figures/dqn_learning_curve.png`: 5-seed DQN reward convergence over 120-day hill seasons.
- `results/figures/irrigation_comparison.png`: Water, stress, runoff, and reward comparison across 4 policies.
- `results/figures/terrain_effect.png`: Quantitative effect of 2–35 deg slope across 200 plots.

## 8. Limitations
1. 10 hill crops (1,500 rows) and plot terrain columns are synthetic/assigned from literature ranges.
2. 7-day weather sequences for Bi-LSTM training are synthetically generated around static rows.
3. Fertilizer labels come from an explicit agronomic rule, and DQN irrigation is evaluated in a simulator rather than physical field trials.

## 9. Conclusion & Future Work
HillAgri Advisor delivers a complete, tested, and honest software prototype answering all 8 reviewer comments. Future work includes partnering with Tamil Nadu hill-station farms (Ooty/Coonoor) for multi-season soil-test and lysimeter field validation, plus Tamil language translation via `app/strings/`.

## 10. References
- Atharva Ingle, Crop Recommendation Dataset (Kaggle).
- NASA POWER Agroclimatology API: https://power.larc.nasa.gov/
- Open-Meteo Weather & Elevation APIs: https://open-meteo.com/
- Allen et al., FAO Irrigation and Drainage Paper 56: https://www.fao.org/3/x0490e/x0490e0b.htm
- TNAU Agritech Portal: https://agritech.tnau.ac.in/
- Spices Board of India: https://www.indianspices.com/
