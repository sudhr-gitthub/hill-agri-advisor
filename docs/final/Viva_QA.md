# HillAgri Advisor — Viva Questions & Answers (42 Questions)

## A. Project Overview & Data (Q1–Q10)
1. **What is the title and goal of your project?**  
   "Implementation of Smart Agriculture for Efficient Cultivation in Hilly Regions" — a software-only web app giving hill farmers crop, irrigation, fertilizer, SHAP, and alert advice.
2. **Why was your earlier paper rejected, and how did you fix it?**  
   It had only design and no measured results (scores 4.80, 5.20, 6.60/10). We built the full system and produced real benchmarks in `results/`.
3. **What is in `crop_hill_dataset.csv`?**  
   3,700 rows across 32 crops: 2,200 real Kaggle rows (22 crops) + 1,500 `synthetic_hill` rows (10 hill crops).
4. **How did you choose the ranges for the 10 synthetic hill crops?**  
   From TNAU Agritech Portal, Spices Board of India, ICAR-IISR, NHB, and Tocklai Tea Research Institute (`docs/SOURCES.md`).
5. **Why did you label the 1,500 rows as `synthetic_hill`?**  
   For complete honesty, so anyone reading the data, paper, or UI knows which rows are real and which are literature-sampled.
6. **Which 7 locations did you study?**  
   Coimbatore (plain, 431 m) and 6 Tamil Nadu hill stations: Valparai (1,061 m), Kolli Hills (1,093 m), Yercaud (1,412 m), Coonoor (1,830 m), Kodaikanal (2,085 m), and Ooty (2,236 m).
7. **Where did you get the elevations?**  
   From the live Open-Meteo Elevation API, not from memory.
8. **How much weather history did you download?**  
   10 years (2015–2024, 3,653 days/location) from NASA POWER with 0 missing cells.
9. **What is the lapse-rate equation and why did you need it?**  
   `T_plot = T_grid + 0.0065 * (z_grid - z_plot)`. Raw NASA POWER temperature only dropped -1.088 C/km because coarse ~55 km grid cells average hills and valleys.
10. **What is the honest limitation of your terrain columns?**  
    They were assigned from crop altitude/slope ranges, so terrain ablation gains partly reflect that link (`docs/LIMITATIONS.md`).

## B. Crop Recommendation, Bi-LSTM & Domain Gap (Q11–Q20)
11. **Why do you use Macro F1 as well as Accuracy?**  
    Macro F1 gives equal importance to all 32 crops instead of letting easier crops hide errors on harder ones.
12. **How did you prevent data leakage during scaling?**  
    `StandardScaler` is fitted only inside each training fold, never on the validation/test fold.
13. **Which crop model won on 5-fold CV?**  
    Random Forest with 94.70% accuracy and 0.9581 macro F1 (0.9602 after RandomizedSearchCV tuning).
14. **How does terrain enter the Bi-LSTM?**  
    A Bi-LSTM reads the 7-day weather window, a dense branch reads soil + terrain, and their outputs are concatenated before the classifier.
15. **Did the Bi-LSTM stack beat Random Forest?**  
    Honestly, no: Bi-LSTM+XGBoost got 0.9494 macro F1 vs. 0.9595 for Random Forest alone, because the 7-day windows were synthetically generated from static rows.
16. **What did the crop ablation prove?**  
    Removing terrain dropped stack F1 from 0.9494 to 0.9364 (p=0.0104), proving terrain helps.
17. **What is the lowland-to-hill domain gap?**  
    A model trained only on lowland plots (<700 m) scored just 10.15% accuracy on hill plots (>=1000 m), while joint hill-augmented training reached 88.34%.
18. **How does `crop_service.py` validate inputs?**  
    It checks every feature against physical limits (e.g., pH 3–10, humidity 0–100) and raises a clear `ValueError` for bad inputs.
19. **What happens if live 7-day weather is unavailable for `crop_service.py`?**  
    It falls back to the synthetic 7-day window method and marks `weather_window_source = "synthetic_7day"`.
20. **What did `location_check.py` show?**  
    Using real NASA POWER monthly weather, Coimbatore leaned toward rice while hill stations leaned toward coffee and garden peas.

## C. APIs, Rain Model, Simulator & DQN (Q21–Q32)
21. **How do you compute slope from Open-Meteo Elevation?**  
    We query elevations at the plot and 4 neighbours 100 m N/S/E/W and apply a central-difference gradient formula.
22. **How fast is your SQLite API cache?**  
    Live Open-Meteo takes ~943 ms; SQLite cache takes ~1.89 ms (~500x faster) and serves `stale=True` offline.
23. **How does your backup rain model perform?**  
    Trained on 2015–2022 and tested on 2023–2024, XGBoost achieved 0.8874 ROC-AUC vs. 0.7835 for persistence.
24. **What is the soil-water balance equation?**  
    `m[t+1] = m[t] + (1 - rho_s)*(eta*w[t] + P[t]) - E[t] - D[t]`, using Hargreaves ET0 and FAO-56 `Kc`.
25. **How does slope enter the DQN state and reward?**  
    `rho_s` (0.10/0.25/0.40, +0.15 for heavy rain) and elevation band are in the state, and `-c*rho_s*eta*water` penalizes runoff in the reward.
26. **What are the DQN actions and why short bursts?**  
    0, 10, 20, 30, 45 minutes (max 27 mm); short bursts let water soak in on steep slopes, and steep slopes split >=20 min into 2 bursts.
27. **What are the DQN hyperparameters?**  
    2 hidden layers of 128 units, gamma=0.95, lr=1e-3, 50k replay buffer, batch 64, epsilon 1.0->0.05, target update every 200 steps.
28. **Why did you train 5 seeds?**  
    To report honest mean +/- std (-45.90 +/- 9.00 reward) and prove results are not due to a lucky seed.
29. **How much water did the DQN save?**  
    Across 5 seeds, 29.59% +/- 17.70% vs. the Threshold+RainRule baseline (with 0.57 +/- 1.27 vs. 0.00 stress days) and 66.26% +/- 8.48% vs. the fixed timer (1,619,333 vs. 4,800,000 L/ha), with lower runoff loss (37.16 vs. 54.40 and 103.02 mm).
30. **What did the DQN ablation show?**  
    Removing terrain state (-46.57), runoff reward (-48.91), or rain forecast (-50.91) all hurt reward compared to full DQN.
31. **What did the 5-seed sensitivity analysis show?**  
    Perturbing `rho_s` by +/-50% and `eta` by +/-10% across all 5 seeds kept water saving steady at 20.48%–35.87% vs. Threshold+RainRule (56.44%–70.07% vs. fixed timer).
32. **How do you handle missing soil-moisture sensors?**  
    `MoistureEstimator` propagates the water-balance equation forward from the last known value (0.0 mm MAE under known weather).

## D. Fertilizer, SHAP, Alerts & Web App (Q33–Q42)
33. **How is the fertilizer dose calculated?**  
    `deficit = max(0, requirement - soil_supply)`, `dose = deficit / (0.70 * slope_factor * rain_factor)`, converted to Urea (46% N), SSP (16% P2O5), and MOP (60% K2O).
34. **Why split fertilizer on steep slopes?**  
    Steep slopes get 3 splits (moderate 2, gentle 1) to reduce nutrient wash-off; rain >=25 mm in 48h triggers a delay warning.
35. **What is the honest limitation of the fertilizer model?**  
    Its 20,000 training rows come from an agronomic rule, so XGBoost (R2=0.9992) is a fast, SHAP-explainable surrogate of that rule.
36. **How does SHAP explain crop recommendations to farmers?**  
    `shap_utils.py` computes TreeExplainer contributions (verified with 0.00 error on 50 rows), and `plain_words.py` turns top 5 into short sentences + Chart.js bars.
37. **What alerts does `alerts.py` generate?**  
    RUSLE-style erosion risk (low/medium/high), frost risk, heavy rain (>=25 mm/day), and dry spell (low 7d rain + high ET0).
38. **What happens if all APIs fail during a live web request?**  
    `advisory.py` falls back to SQLite cache (`stale=True`), then to the offline `rain_model`, so the web app never crashes.
39. **How is the web app secured?**  
    Salted password hashes (`werkzeug.security`), Flask-Login sessions, `HttpOnly` cookies, CSRF tokens, and an auto-generated `SECRET_KEY` in `instance/`.
40. **Can the app switch from SQLite to MySQL?**  
    Yes, by setting the `DATABASE_URL` environment variable; SQLAlchemy code stays identical.
41. **Does the web app work without internet in the demo room?**  
    Yes — Bootstrap 5, Bootstrap Icons, and Chart.js are stored locally in `app/static/vendor/`.
42. **Why is this project different from the 5 reference papers?**  
    Unlike the 5 papers (which focus on lowland plains, single tasks, or hardware IoT), we unify terrain-aware crop classification, slope-aware DQN irrigation, fertilizer dosing, plain-language SHAP, and offline-resilient web deployment in one tested system.
