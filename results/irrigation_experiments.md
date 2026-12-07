# Irrigation Experiments & Protocol Notes

1. **Why `Moisture_Threshold` and `Threshold_Plus_RainRule` give identical results (`2,300,000 L/ha`) in `results/irrigation_results.csv`:**
   Across all `2,160` test days (`18` test episodes x `120` days across 6 hill locations and 3 slope classes), `count_rain_skip_overrides()` found only **`1` day out of `2,160`** where both `moisture < 58.0 mm` and `rain_24h >= 10.0 mm` occurred simultaneously. Because heavy-rain days in the 2023–2024 NASA POWER sequences usually followed wet periods where soil moisture was already above `58.0 mm`, skipping that single 20-minute event simply deferred the `12 mm` application to the next dry day, leaving total seasonal water (`230.0 mm = 2,300,000 L/ha`) unchanged.

2. **Unified 100-Episode Protocol Across Main & Ablation Tables:**
   Both `DQN_5Seeds` in `results/irrigation_results.csv` and `full_dqn` in `results/irrigation_ablation.csv` now use the identical 5-seed, 100-episode training protocol and 18-episode test set, giving the exact same `full_dqn` baseline (`reward = -45.90 +/- 9.00`, `water = 1,619,333.3 L/ha`, `runoff = 37.16 mm`, `stress = 0.57 days`).
