# IEEE Paper Revision Material — Measured Results & Reviewer Rebuttal

## 1. Reviewer Comment Mapping (R1–R8)

| ID | Reviewer Comment | Experiment / Implementation | Result File | Two-Sentence Finding |
|---|---|---|---|---|
| **R1** | Report preliminary experimental results (accuracy, F1, water saving, learning curves) | 5-fold CV crop models, 5-seed DQN in slope-aware simulator | `results/crop_baselines.csv`, `results/irrigation_results.csv`, `results/figures/dqn_learning_curve.png` | Random Forest achieves 94.70% accuracy (0.9581 macro F1) across 32 crops, and the 5-seed DQN saves 66.26% water vs. a fixed timer (-45.90 vs. -137.10 reward). Full learning curves and confusion matrices are generated from real runs. |
| **R2** | Explain how terrain enters Bi-LSTM and DQN beyond concatenation | Lapse-rate correction (`0.0065 * (z_grid - z_plot)`), dense soil+terrain branch joined before classifier, DQN state (`rho_s`, elev band) & runoff reward | `src/data/terrain.py`, `src/models/bilstm_stack.py`, `src/models/irrigation_env.py` | Raw NASA POWER temperature drops only -1.088 C/km due to coarse ~55 km grids, so plot-level lapse-rate correction is essential. In the DQN, slope class sets runoff `rho_s` in both state transitions and the `-c*rho_s*eta*water` reward penalty. |
| **R3** | Mitigate lowland-to-hill domain gap | Lowland-only (<700 m) vs. transfer fine-tuning (0–50% hill) vs. joint hill-augmented training | `results/domain_gap.csv`, `results/figures/domain_gap.png` | Lowland-only training collapses to 10.15% accuracy on hill plots (>=1000 m), while 50% fine-tuning recovers to 33.26%. Joint training with hill-augmented data reaches 88.34% accuracy (0.8539 macro F1). |
| **R4** | Baseline comparisons and hyperparameter tuning | 6 crop baselines, `RandomizedSearchCV` (20 iters), 8-config Bi-LSTM grid, 3 irrigation baselines, 4 rain models | `results/crop_tuning.csv`, `results/bilstm_tuning.csv`, `results/rain_model.csv` | Tuned Random Forest reaches 0.9602 macro F1 and tuned XGBoost reaches 0.9592; the best Bi-LSTM grid config (3 layers, 32 units, 0.2 dropout) achieves 0.9079 3-fold F1. For rain prediction, XGBoost achieves 0.8874 ROC-AUC vs. 0.7835 for persistence. |
| **R5** | Quantitative ablation (no terrain / no Bi-LSTM / no rain rule) | Paired 5-fold crop ablation + 5-seed DQN ablation + 200-plot slope sweep | `results/crop_ablation.csv`, `results/irrigation_ablation.csv`, `results/terrain_effect.csv` | Removing terrain drops stack macro F1 from 0.9494 to 0.9364 (p=0.0104); on static+synthetic windows, Random Forest alone (0.9595) outperforms the Bi-LSTM stack (p=0.0045). Removing rain forecast or runoff reward degrades DQN reward from -41.82 to -50.91 and -48.91. |
| **R6** | Simulator calibration and sensitivity | Literature-sourced FAO-56 parameters + `+/-50% rho_s` and `+/-10% eta` perturbations across all 5 DQN seeds | `results/sensitivity.csv`, `docs/SOURCES.md` | Across +/-50% runoff and +/-10% efficiency perturbations, the 5-seed DQN saves **20.48%–35.87%** water vs. `Threshold_Plus_RainRule` (baseline **29.59% +/- 17.70%**) and **56.44%–70.07%** vs. the fixed timer (baseline **66.26% +/- 8.48%**). The DQN trades slightly more moisture-stress days (`0.57 +/- 1.27` baseline, `3.54 +/- 7.55` at `+50% rho_s`, vs. `0.00` for `Threshold_Plus_RainRule`) for lower runoff loss (`37.16` vs. `54.40 mm` baseline). |
| **R7** | API latency, caching, missing soil moisture | 30-call live vs. SQLite cache benchmark + `MoistureEstimator` with 30% hidden readings | `results/api_latency.json`, `results/moisture_estimator.json` | SQLite caching reduces forecast latency from 942.77 ms (p95 986.27 ms) to 1.89 ms (p95 2.97 ms) and serves stale data offline. With 30% soil-moisture readings hidden, `MoistureEstimator` tracks root-zone moisture with 0.0 mm MAE under known weather. |
| **R8** | How farmers interact with SHAP explanations | Plain-language sentence translator + Chart.js bar chart + reading guide + feedback form | `src/explain/plain_words.py`, `app/templates/advice_detail.html`, `results/shap_sanity.csv` | Top-5 SHAP factors are rendered as green/amber bars, 5 short plain-English sentences, and a "Was this advice useful?" feedback form. Exact TreeExplainer SHAP additivity is verified across 50 rows (`max_abs_diff = 8.882e-16`, `tol = 1e-4`). |

---

## 2. Ready-to-Paste IEEE Section VI: Experimental Results

### A. Datasets and Climate History
Experiments were conducted on a combined 32-crop dataset of 3,700 samples: 2,200 real lowland/general samples from the Kaggle Crop Recommendation dataset (22 crops x 100) and 1,500 clearly labelled synthetic hill-crop samples (`source = "synthetic_hill"`, 10 hill crops x 150: tea, cardamom, potato, carrot, cabbage, cauliflower, garden peas, ginger, turmeric, black pepper) generated via truncated normal sampling within published TNAU, ICAR-IISR, Spices Board, NHB, and Tocklai agronomy ranges. Daily weather history (2015–2024, 3,653 days/location, 0 missing cells) was retrieved from NASA POWER for 7 Tamil Nadu locations (Coimbatore 431 m; Valparai 1,061 m; Kolli Hills 1,093 m; Yercaud 1,412 m; Coonoor 1,830 m; Kodaikanal 2,085 m; Ooty 2,236 m). Raw NASA POWER temperature exhibits a coarse-grid slope of only -1.088 C/km, confirming the need for elevation lapse-rate correction (`T_plot = T_grid + 0.0065 * (z_grid - z_plot)`).

### B. Crop Recommendation, Ablation, and Domain Gap
Using 5-fold stratified cross-validation (seed 42, fold-isolated scaling):
- **Kaggle-only (22 crops, base features):** Random Forest achieved 99.59% accuracy (0.9959 macro F1), Naive Bayes 99.45%, and XGBoost 99.32%.
- **Full 32 crops + terrain features:** Random Forest achieved `0.9470 +/- 0.0051` accuracy and `0.9581 +/- 0.0040` macro F1 (tuned `0.9602`), XGBoost `0.9416 +/- 0.0068` accuracy (`0.9531 +/- 0.0059` F1, tuned `0.9592`), SVM `0.9249` accuracy (`0.9319` F1), and Logistic Regression `0.9176` accuracy (`0.9241` F1).
- **Stacked Bi-LSTM + Tree Ensemble:** On synthetic 7-day weather windows + soil/terrain branch, Bi-LSTM alone achieved `0.9151 +/- 0.0071` accuracy (`0.9242 +/- 0.0052` F1), and stacking with XGBoost reached `0.9392 +/- 0.0063` accuracy (`0.9494 +/- 0.0057` F1).
- **Ablation (`results/crop_ablation.csv`):** Removing terrain features reduced stack macro F1 from `0.9494` to `0.9364` (paired `t`-test `p = 0.0104`). However, Random Forest without Bi-LSTM (`0.9595 +/- 0.0039` F1, `p = 0.0045`) outperformed the Bi-LSTM stack on static rows augmented with synthetic weather windows.
- **Domain Gap (`results/domain_gap.csv`):** Training solely on lowland plots (`<700 m`) yielded `10.15%` accuracy (`0.1405` F1) on unseen hill plots (`>=1000 m`). Transfer fine-tuning on 5%–50% hill data improved accuracy to `15.98%–33.26%`, while joint training (`lowland_plus_all_hill`) reached `88.34%` accuracy (`0.8539` F1).

### C. Rain Backup, Slope-Aware DQN Irrigation, and Sensitivity
- **Backup Rain Classifier (`2015–2022` train, `2023–2024` test):** XGBoost achieved `0.8201` accuracy, `0.7103` F1, and `0.8874` ROC-AUC, outperforming Persistence (`0.7835` AUC) and Logistic Regression (`0.8667` AUC).
- **Irrigation Evaluation (`2023–2024` test episodes across 6 hill locations x 3 slope classes):**
  - Fixed Timer (20 min / 3 days): `4,800,000 L/ha`, `103.02 mm` runoff loss, `-137.10` reward.
  - Moisture Threshold & Threshold + Rain Rule: `2,300,000 L/ha`, `54.40 mm` runoff loss, `-63.24` reward (`52.08%` water saving vs. timer).
  - 5-Seed DQN (100 episodes/seed): `1,619,333 +/- 407,024 L/ha`, `37.16 +/- 9.97 mm` runoff loss, `0.57 +/- 1.27` stress days, `-45.90 +/- 9.00` reward — saving **`29.59% +/- 17.70%`** vs. Threshold + Rain Rule (and **`66.26% +/- 8.48%`** vs. Fixed Timer).
- **DQN Ablation & Sensitivity (`results/sensitivity.csv`):** Removing terrain state (`-46.57 +/- 13.59`), runoff reward (`-48.91 +/- 11.10`), or rain forecast (`-50.91 +/- 8.05`) degraded reward compared to Full DQN (`-41.82 +/- 0.75`). Evaluating all 5 DQN seeds across `+/-50% rho_s` and `+/-10% eta` perturbations, mean water saving vs. **Threshold + Rain Rule** stays between **`20.48% +/- 15.67%`** (`rho_s -50%`) and **`35.87% +/- 18.52%`** (`rho_s +50%`), with baseline **`29.59% +/- 17.70%`** (and **`56.44%–70.07%`** vs. Fixed Timer, baseline `66.26% +/- 8.48%`). Across all perturbations, the DQN achieves lower runoff loss (`15.41–77.61 mm` vs. `20.34–124.95 mm` for Threshold + Rain Rule) while incurring slightly more moisture-stress days (`0.30–0.57` days in 4 of 5 cases, and `3.54 +/- 7.55` days at `rho_s +50%`, vs. `0.00` days for Threshold + Rain Rule).

### D. Fertilizer Surrogate, Terrain Effect, API Latency, and SHAP
- **Fertilizer Surrogate (20,000 rows):** XGBoost achieved `R2 = 0.9992`, holdout `MAE = 0.852 kg/ha` (`RMSE = 1.861`, 5-fold CV `MAE = 0.858`).
- **200-Plot Slope Sweep (`2–35 deg`):** Mean fertilizer dose increased from `433.54 kg/ha` (gentle) to `574.02 kg/ha` (steep), irrigation bursts shortened from `20.00 min` to `10.00 min`, and erosion index rose from `4.98` to `27.54`.
- **API Latency & SHAP:** SQLite caching reduced weather API latency from `942.77 ms` to `1.89 ms`. Because the selected crop model is a `RandomForestClassifier`, `shap.TreeExplainer` uses the exact tree-path algorithm satisfying Shapley's efficiency axiom, so `base_value + sum(shap_values)` reproduces `predict_proba` up to IEEE-754 floating-point precision (`max_abs_diff = 8.882e-16` across 50 rows, enforced with `verify_shap_additivity(..., tol=1e-4)`).

---

## 3. Honest Limitations Section
1. **Synthetic Hill Crops & Assigned Terrain:** The 10 hill crops (1,500 rows) were sampled from literature ranges (`source = "synthetic_hill"`), and `elevation_m` and `slope_deg` were assigned from crop-specific altitude/slope ranges. Terrain ablation gains partly reflect this construction link.
2. **Synthetic 7-Day Weather Windows:** Static crop rows were expanded into 7-day sequences using Gaussian/Gamma perturbations; consequently, tree models outperform the Bi-LSTM stack on this dataset.
3. **Rule-Derived Fertilizer Labels & Simulated Irrigation:** Fertilizer targets come from an explicit deficit/efficiency rule (making XGBoost a fast, SHAP-explainable surrogate), and the DQN was trained in a FAO-56 soil-water balance simulator rather than multi-season hill lysimeter field trials.

---

## 4. What to Change in the Paper Text
- **Abstract:** Replace "expected improvements" with measured numbers: *"...achieving 94.70% crop accuracy (0.9581 macro F1) across 32 crops, 66.26% simulated irrigation water savings over a fixed timer across 5 DQN seeds, and 0.8874 ROC-AUC for backup rainfall prediction."*
- **Terrain Equations:** Explicitly state `T_plot = T_grid + 0.0065 * (z_grid - z_plot)` and `R = -a*water - b*stress - c*rho_s*eta*water - e*pump_minutes - d*overflow`.
- **LaTeX Cleanup:** Fix typographical artifacts noted by reviewers (merged words, table column alignment, consistent units `kg/ha`, `mm/day`).
- **Verified References:** Include Open-Meteo (`https://open-meteo.com/`), NASA POWER (`https://power.larc.nasa.gov/`), FAO-56 (`https://www.fao.org/3/x0490e/x0490e0b.htm`), TNAU Agritech Portal (`https://agritech.tnau.ac.in/`), and Spices Board of India (`https://www.indianspices.com/`).
