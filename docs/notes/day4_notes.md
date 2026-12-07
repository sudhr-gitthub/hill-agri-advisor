# Day 4 Notes — Knowledge Base, Fertilizer Model, SHAP, Alerts, and Advisory Engine

## 1. What we did today
Today we created a 32-crop agronomic knowledge base and trained a fertilizer dose regressor. We also added SHAP explainability that turns AI math into plain-English sentences for farmers. Then we built hill-specific alerts (erosion, frost, heavy rain, dry spell) and combined every module into one complete advisory engine.

## 2. Why we did it
A farmer does not just want a crop name. They need to know how much Urea, SSP, and MOP to buy, whether rain will wash fertilizer away, why the AI picked that crop, and how to protect steep slopes from erosion.

## 3. Key words
> KEY WORDS
> **Knowledge Base (JSON)**: A structured digital handbook storing trusted facts (nutrient needs, safe temperatures, seasons) for all 32 crops.
> **Fertilizer Surrogate Model**: A machine learning model trained on an agronomic formula so it gives fast, smooth, and SHAP-explainable fertilizer doses.
> **SHAP (SHapley Additive exPlanations)**: A fair way to score each input feature, like team members each getting credit for a goal in football.
> **Erosion Risk Index**: A score combining rainfall strength and slope steepness to warn when soil may wash downhill.
> **Advisory Engine**: The central brain (Algorithm 1) that calls weather, terrain, crop, irrigation, fertilizer, SHAP, and alerts in one clean flow.

## 4. Step by step
1. **Built the 32-crop knowledge base**: Stored NPK needs, pH limits, sowing months, and frost limits in `crop_knowledge.json` and validated it with tests.
2. **Worked out fertilizer doses with a real example**: Suppose potato needs `120 kg/ha` of N, soil has `60 kg/ha` (`deficit = 60`), and on a steep slope efficiency is `0.70 * 0.75 = 0.525`. Then `dose = 60 / 0.525 = 114.3 kg/ha N`, which equals `114.3 / 0.46 = 248.5 kg/ha` of Urea applied in 3 splits!
3. **Trained fertilizer regressors**: XGBoost learned the rule over 20,000 rows with R2 = 0.9992 and CV MAE = 0.858 kg/ha.
4. **Added plain-language SHAP**: Checked 50 rows for exact math (`max_abs_diff = 0.0`) and converted top 5 SHAP factors into short farmer sentences.
5. **Built hill alerts & Algorithm 1**: Added erosion, frost, heavy-rain, and dry-spell alerts, then connected everything in `advisory.py` with offline fallback.
6. **Measured slope effects across 200 plots**: Steeper slopes increased fertilizer need (from 434 to 574 kg/ha due to runoff), shortened irrigation bursts (20 min to 10 min), and raised erosion index (5.0 to 27.5).

## 5. Simple diagram made with text
```
[Plot Lat/Lon + Soil N,P,K,pH]
       |
       v
[1. Weather & Slope APIs (or Cache/Offline)]
       |
       +---> [2. Crop Recommender] ---> [5. Plain-Words SHAP]
       +---> [3. DQN Irrigation + Rain Rule]
       +---> [4. Fertilizer Dose + Splits]
       +---> [6. Erosion / Frost / Rain Alerts]
       |
       v
[Complete Farmer Advisory JSON + Dashboard]
```

## 6. Today's results in a small table
| Component / Study | Measured Result |
|---|---|
| Fertilizer XGBoost (20k rows, 5-fold CV) | R2 = 0.9992, MAE = 0.858 kg/ha |
| SHAP 50-row Sanity Check | Max reconstruction error = 0.00 |
| Terrain Effect (Gentle <8 deg, 200 plots) | Fert 433.5 kg/ha, Irrig 20.0 min, Erosion 4.98 |
| Terrain Effect (Moderate 8-20 deg) | Fert 485.9 kg/ha, Irrig 16.4 min, Erosion 14.02 |
| Terrain Effect (Steep >20 deg) | Fert 574.0 kg/ha, Irrig 10.0 min, Erosion 27.54 |

## 7. 5 possible viva questions with easy answers
1. **Why does slope change fertilizer advice?**
   Steeper slopes lose more nutrients to surface runoff, so efficiency drops and we recommend splitting the dose into 2 or 3 smaller applications instead of all at once.
2. **What is the honest limitation of your fertilizer model?**
   The 20,000 training rows come from an explicit agronomic deficit-and-efficiency formula, so the XGBoost model is a fast, SHAP-explainable surrogate of that rule rather than a field-trial model.
3. **Explain SHAP in simple words.**
   SHAP gives each feature (like nitrogen, pH, or elevation) a fair score showing how much it pushed a crop recommendation up or down, just like crediting players for a team goal.
4. **How does your system handle soil erosion?**
   It multiplies rain intensity by slope angle to get an erosion risk band (low, medium, high) and recommends bench terraces, contour ridges, and mulching.
5. **What happens in `advisory.py` if the internet goes down?**
   It automatically falls back to the SQLite cache (marking `stale=True`), and if no cache exists, it uses our offline `rain_model` and NASA climatology so it never crashes.

## 8. Explain to a friend in 5 lines
Today we built the complete brain of HillAgri Advisor. We added a 32-crop handbook, a fertilizer calculator that adjusts for steep slopes and heavy rain, and hill alerts for frost and soil erosion. We also added SHAP so the AI explains every crop choice in simple sentences a farmer can trust. Testing across 200 plots proved that steeper slopes trigger shorter irrigation bursts, split fertilizer doses, and higher erosion warnings.
