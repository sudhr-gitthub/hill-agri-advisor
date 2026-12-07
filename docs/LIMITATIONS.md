# Known Limitations and Honest Disclosures

1. **Synthetic Hill-Crop Rows (`source = "synthetic_hill"`):**
   The original Kaggle Crop Recommendation Dataset (Atharva Ingle, 2200 rows, 22 crops) does not include hill-specific crops such as tea, cardamom, potato, carrot, cabbage, cauliflower, garden peas, ginger, turmeric, and black pepper. To evaluate multi-crop recommendation in hilly regions, 150 rows per hill crop (1500 rows total) were generated using truncated normal sampling within published agronomy ranges (TNAU, ICAR-IISR, Spices Board, NHB, Tocklai). Every generated row is explicitly tagged `source = "synthetic_hill"`.

2. **Assigned Terrain Columns (`elevation_m`, `slope_deg`):**
   Neither the Kaggle dataset nor a public hill-farm soil-test survey provides plot-level elevation and slope measurements. Therefore, `elevation_m` and `slope_deg` were sampled from each crop's literature-based altitude and slope ranges (kept wide and overlapping across crops rather than narrow bands). Because terrain columns were assigned conditional on crop type, any accuracy improvement from terrain features in the ablation study partly reflects this construction link. The revised IEEE paper and viva presentation must state this clearly.

3. **Synthetic Weather Sequences and Soil-Water Simulator:**
   Later days in this project generate 7-day weather windows from NASA POWER statistics and train the DQN irrigation agent inside a physics-based soil-water balance simulator rather than on multi-year field lysimeter trials. All simulated results are labelled as simulation/preliminary results.
