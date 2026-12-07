# Known Limitations and Honest Disclosures

1. **Synthetic Hill-Crop Rows (`source = "synthetic_hill"`):**
   The original Kaggle Crop Recommendation Dataset (Atharva Ingle, 2200 rows, 22 crops) does not include hill-specific crops such as tea, cardamom, potato, carrot, cabbage, cauliflower, garden peas, ginger, turmeric, and black pepper. To evaluate multi-crop recommendation in hilly regions, 150 rows per hill crop (1500 rows total) were generated using truncated normal sampling within published agronomy ranges (TNAU, ICAR-IISR, Spices Board, NHB, Tocklai). Every generated row is explicitly tagged `source = "synthetic_hill"`.

2. **Assigned Terrain Columns (`elevation_m`, `slope_deg`):**
   Neither the Kaggle dataset nor a public hill-farm soil-test survey provides plot-level elevation and slope measurements. Therefore, `elevation_m` and `slope_deg` were sampled from each crop's literature-based altitude and slope ranges (kept wide and overlapping across crops rather than narrow bands). Because terrain columns were assigned conditional on crop type, any accuracy improvement from terrain features in the ablation study partly reflects this construction link. The revised IEEE paper and viva presentation must state this clearly.

3. **Synthetic 7-Day Weather Windows & Soil-Water Simulator:**
   The Kaggle and synthetic hill-crop tables contain one static row per sample rather than a 7-day time series. For Bi-LSTM training and single-row fallback, 7-day weather windows are generated synthetically around each row's values: daily temperature `~ row.temperature + N(0, 1.5)`, daily humidity `~ clip(row.humidity + N(0, 4.0), 0, 100)`, and daily rainfall `~ (row.rainfall * 7 / 120) * Dirichlet/Gamma(1.5)` summing to the weekly scaled rainfall (seed 42). In Day 3, the DQN irrigation agent is trained inside a physics-based soil-water balance simulator rather than multi-year field lysimeter trials. All simulated results are labelled as simulation/preliminary results.

4. **Fertilizer Surrogate Model:**
   The 20,000-row fertilizer training dataset is generated from an explicit agronomic deficit-and-efficiency rule (`deficit = max(0, requirement - soil_supply)`, `dose = deficit / efficiency`). Therefore, the trained Random Forest / XGBoost regressor acts as a fast, smooth, SHAP-explainable surrogate of that agronomic rule rather than an empirically fitted field-trial yield-response model.
