# DAY 2 — Crop recommendation: baselines, Bi-LSTM stack, ablation, domain gap

Read `AGENTS.md` and `PROGRESS.md` first. If Day 1 is incomplete, finish it. Run `python scripts/verify.py` after every task.

## Task 1 — Preprocessing (`src/data/preprocess.py`)
- Drop or flag values outside physical limits (for example pH outside 3-10, humidity outside 0-100). Report how many rows were affected.
- Z-score scaling: the scaler is fitted **on training folds only** (no leakage). Label-encode the crops.
- Feature sets: `base` = N, P, K, temperature, humidity, ph, rainfall. `terrain` = base + elevation_m, slope_deg, slope_class, elevation_band.

## Task 2 — Baseline models (`src/models/crop_baselines.py`)
- Logistic Regression, Decision Tree, Naive Bayes, SVM, Random Forest, XGBoost.
- Stratified 5-fold cross-validation, seed 42. Metrics per model: accuracy, macro precision, macro recall, macro F1 (mean and std over folds).
- Run it three ways and save all three to `results/crop_baselines.csv`: (a) Kaggle-only rows, base features, to compare with the literature numbers in the paper's Table VI; (b) the full 32-crop dataset, base features; (c) the full dataset, terrain features.
- Small hyperparameter search for RF and XGBoost with `RandomizedSearchCV` (20 iterations). Save `results/crop_tuning.csv`.
- Save the confusion matrix of the best model as `results/figures/crop_confusion.png`.

## Task 3 — Stacked Bi-LSTM + tree ensemble (`src/models/bilstm_stack.py`, PyTorch CPU)
The Kaggle data has one row per sample, not a time series, so build the 7-day weather window **synthetically** and say so everywhere:
- For each row, create 7 daily values of temperature, humidity and rainfall around the row's values (temperature +/- N(0, 1.5), humidity +/- N(0, 4) clipped to 0-100, rainfall split over the days with a gamma distribution so the 7-day pattern sums to the row's rainfall scaled to a weekly amount). Seed 42. Document the exact method in `docs/LIMITATIONS.md`.
- Model: Bi-LSTM (2 layers, 64 units, dropout 0.3, window 7) reads the weather window. A separate dense branch reads soil + terrain features. Their outputs are **concatenated before the classifier** (this is how terrain enters; see AGENTS.md section 7).
- Stacking: 5-fold out-of-fold class probabilities from the Bi-LSTM are fed, with the tabular features, to a meta-learner (XGBoost with 300 trees, depth 6, learning rate 0.05, and also Random Forest). The meta-learner is never trained on probabilities of rows the Bi-LSTM saw in training.
- Also try the 3-layer variant. Save a small grid (layers 2 or 3, units 32 or 64, dropout 0.2 or 0.3) in `results/bilstm_tuning.csv`. Keep the whole thing fast on CPU (a few minutes per run). Use early stopping and print a progress line every few epochs.
- Save the learning curve (loss vs epoch) as `results/figures/bilstm_curve.png`.

## Task 4 — Ablation study (`results/crop_ablation.csv`)
Under identical folds, compare: (1) full stack, (2) stack **without terrain features**, (3) tree models **without Bi-LSTM**, (4) Bi-LSTM alone. Report mean +/- std for accuracy and macro F1. Run a paired Wilcoxon (or t) test over folds for (1) vs each other row. Write the honest conclusion in `results/crop_ablation_summary.txt`, including if the Bi-LSTM does NOT help. Do not tune just to make it look good.

## Task 5 — Domain-gap experiment (reviewer R3)
Train on lowland rows only (Kaggle rows with elevation < 700 m); test on hill rows (elevation >= 1000 m, including the synthetic hill crops that can appear). Compare:
(a) train on lowland only; (b) train on lowland + all hill training rows; (c) transfer learning: train on lowland, then fine-tune on a small fraction of hill rows, with the fraction in {0, 5, 10, 20, 50 percent}.
Save `results/domain_gap.csv` and the plot `results/figures/domain_gap.png`. Explain in plain words what the numbers say.

## Task 6 — Real-climate plausibility check
For each of the 7 locations, take the real NASA POWER monthly averages (temperature corrected with the lapse-rate function, humidity, rainfall) and the location's elevation, use typical soil values (median N, P, K, pH of the dataset), and ask the final model for its top 3 crops per month. Save `results/location_crops.csv` and comment honestly on whether the results are agronomically sensible (for example Ooty and Coonoor should lean to potato, cabbage, carrot, tea; Coimbatore to plain-land crops). This is evidence that does not depend on the synthetic data alone.

## Task 7 — Final model and service
- Choose the best model **by cross-validated macro F1 on the full dataset with terrain features** and save it to `models/` (joblib and .pt) together with scaler, encoders and a `models/crop_model_card.json` (training date, data size, metrics, feature order).
- `src/services/crop_service.py`: `recommend_crop(features: dict) -> list of top-3 {crop, probability}`; validates the input ranges and raises a clear error for bad input. For a single row, the weather window is built from the live 7-day weather where available; otherwise from the synthetic-window method (state which was used in the returned dict).
- Tests in `tests/test_crop_service.py` (valid input, out-of-range input, determinism).

## Task 8 — Day 2 documentation
`day2_log.txt`, `day2_notes.md` and `.docx`. Notes topics: classification, accuracy vs F1, cross-validation, overfitting, ensemble and stacking, what an LSTM remembers (use an easy story analogy), why we compare with and without a feature (ablation), domain gap. Put the real result tables in the notes in simplified form. Update `README.md` and `PROGRESS.md`.

## Day 2 acceptance checks (the GitHub push is included)
`verify.py` passes; `results/crop_baselines.csv`, `crop_ablation.csv`, `domain_gap.csv`, `location_crops.csv`, `bilstm_tuning.csv` exist and contain real numbers; the saved model loads and `recommend_crop` works on one example per location.

## Final task of Day 2 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 2: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day2_log.txt` and `PROGRESS.md`. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Then immediately open `prompts/day3.md` and start Day 3.**
