# Day 3 Notes — APIs, Rain Prediction, Soil-Water Simulator, and DQN Irrigation

## 1. What we did today
Today we built the live weather and terrain API services with a fast SQLite cache. We also trained a backup rain-tomorrow predictor using 8 years of NASA data. Then we created a slope-aware soil-water simulator and trained a Reinforcement Learning (DQN) agent over 5 random seeds to decide daily irrigation. Finally, we tested our DQN against simple rules, ran ablation and sensitivity checks, and built `irrigation_service.py`.

## 2. Why we did it
Hill farmers cannot waste water or pump electricity, and heavy water on steep slopes washes away soil. Reviewers asked us to prove how slope and runoff enter the DQN, how our system handles slow/broken internet or missing soil sensors, and how sensitive our simulator is to parameter guesses.

## 3. Key words
> KEY WORDS
> **API Caching**: Saving the latest answer in a local database, like keeping a notebook you copy from when the library is closed.
> **Soil-Water Balance**: Treating soil like a bucket with holes: rain and irrigation pour water in, while crop evaporation, drainage, and slope runoff let water out.
> **Reinforcement Learning (RL)**: Learning by trial and error, like a student trying actions in a game and getting rewards or penalties.
> **Agent, State, Action, Reward**: The **agent** (DQN) sees the **state** (soil moisture, rain forecast, slope), picks an **action** (pump minutes), and gets a **reward** (high if crops stay healthy with little water and runoff).
> **Epsilon (Exploration)**: A random-try rate that starts at 1.0 (100% exploring) and drops to 0.05 so the agent first explores and later uses what it learned.
> **Replay Buffer & Target Network**: A memory notebook of past experiences (replay buffer) and a slowly updated reference teacher (target network) that keep DQN learning stable.
> **Runoff on Slopes**: Water sliding downhill instead of soaking in; steeper slopes lose more water (`rho_s` = 0.10 gentle, 0.25 moderate, 0.40 steep).
> **5 Seeds**: Running the whole training 5 times with different random starting numbers to prove the result is reliable and not luck.

## 4. Step by step
1. **Built cached APIs**: We connected Open-Meteo for 7-day forecasts (with elevation downscaling) and 4-neighbour slope calculation, backed by a SQLite cache that cuts response time from ~943 ms to ~1.9 ms.
2. **Trained backup rain model**: On 2015-2022 NASA POWER data, XGBoost reached 0.8874 ROC-AUC on 2023-2024 test years (beating the persistence baseline 0.7835).
3. **Built the soil-water simulator**: We coded FAO-56 Hargreaves ET0, crop coefficients (`Kc`), slope runoff (`rho_s`), drainage, and a `MoistureEstimator` for missing sensors.
4. **Trained 5-seed DQN**: Each seed trained for 120-day hill seasons; the best model (`dqn_best.pt`, seed 43) was saved by validation reward (-31.08).
5. **Compared against baselines**: On 2023-2024 test episodes, the 5-seed DQN beat the fixed timer and moisture-threshold rules on reward and runoff loss, saving 66.26% water vs. the timer.
6. **Ran ablation & sensitivity**: Removing terrain, runoff reward, or rain forecast all lowered reward. Changing `rho_s` by +/-50% and `eta` by +/-10% kept water saving steady between 71.5% and 77.2%.

## 5. Simple diagram made with text
```
[Moisture + Forecast + Slope (rho_s) + Elev Band] ---> [DQN Agent] ---> [0/10/20/30/45 min]
        ^                                                                       |
        |                                                                       v
[Soil-Water Bucket Simulator: +Rain +Irrigation -ET0 -Drainage -Runoff] ---> [Reward]
```

## 6. Today's results in a small table
| Policy / Experiment | Water (L/ha) | Runoff Loss (mm) | Reward | Water Saving vs Timer |
|---|---|---|---|---|
| Fixed Timer (20 min / 3 days) | 4,800,000 | 103.02 | -137.10 | 0.00% |
| Moisture Threshold (+ Rain Rule) | 2,300,000 | 54.40 | -63.24 | 52.08% |
| DQN (5 Seeds, Mean +/- Std) | 1,619,333 +/- 407,024 | 37.16 +/- 9.97 | -45.90 +/- 9.00 | 66.26% |
| Ablation: No Rain Forecast | 1,568,333 | 34.48 | -50.91 | (worse reward) |
| Sensitivity (+/-50% rho_s, +/-10% eta) | — | — | — | 71.53% to 77.22% |

## 7. 5 possible viva questions with easy answers
1. **Why do you cache API responses in SQLite?**
   Live API calls take ~943 ms and fail if internet drops in the hills. Our SQLite cache responds in ~1.9 ms and serves the last saved forecast with a `stale=True` warning when offline.
2. **How does the soil-water simulator work?**
   It tracks root-zone water like a bucket: rain and efficient irrigation add water (minus slope runoff `rho_s`), while crop evapotranspiration (`Kc * ET0`) and excess drainage remove water.
3. **Why did you limit DQN actions to short bursts (0–45 min) and split steep-slope runs?**
   On steep hill slopes, pouring a lot of water at once causes runoff and soil erosion. Short bursts let water soak into the soil.
4. **Did the DQN beat the simpler threshold baselines?**
   Yes: across 5 seeds on unseen 2023-2024 weather, DQN achieved higher reward (-45.90 vs. -63.24), lower runoff (37.16 mm vs. 54.40 mm), and 66.26% water saving vs. the fixed timer.
5. **What happens if a farmer's soil-moisture sensor is missing?**
   Our `MoistureEstimator` runs the water-balance equation forward from the last known reading using daily weather, keeping the DQN state complete.

## 8. Explain to a friend in 5 lines
Today we connected live weather and slope APIs with an offline SQLite cache so the app stays fast even on weak hill networks. We trained a backup rain predictor and built a soil-water simulator that models how water runs off steep slopes. Inside this simulator, we trained a Reinforcement Learning (DQN) agent over 5 seeds to pick smart irrigation bursts. The DQN beat both timer and threshold rules, cutting water use by 66% compared to a fixed timer while keeping runoff low.
