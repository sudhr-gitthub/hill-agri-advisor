# HillAgri Advisor — 5-Minute Live Demo Script

1. **Minute 0:00–0:45 — Start & Home Page**
   - Double-click `run.bat` and open `http://127.0.0.1:5000`.
   - Say: *"HillAgri Advisor is a software-only decision-support web app for hill farmers, built with Python, Flask, PyTorch, and SHAP. All assets work offline."*
2. **Minute 0:45–1:30 — Register / Login & Dashboard**
   - Click **Register**, create a demo farmer account, and land on the **Dashboard**.
   - Select **Ooty (Nilgiris, 2236 m, hill)** and click **Use Typical Values for This Area**.
   - Say: *"Instead of needing hardware sensors, we fetch elevation and 4-neighbour slope from Open-Meteo and downscale the 7-day forecast to the plot's altitude."*
3. **Minute 1:30–3:00 — Advisory Report (Crop, SHAP, Irrigation, Fertilizer, Alerts)**
   - Click **Get Advisory**.
   - Point to the top summary strip (elevation, slope class, Live/Stale badge).
   - Point to the **Top 3 Crops** and **Why This Crop (SHAP)** Chart.js bar chart + plain-English sentences.
   - Point to **Today's Irrigation Advice** (DQN + rain-skip rule + steep-slope burst splitting) and **Fertilizer Dose** (Urea/SSP/MOP + slope splits).
4. **Minute 3:00–4:00 — Feedback, Print & History**
   - Submit **"Yes, helpful"** in the **Farmer Feedback** box, click **Print Report** to show the clean print view, and open **History** and **My Plots**.
5. **Minute 4:00–5:00 — Model Performance & Honesty**
   - Open **Model Performance** and **How It Works**.
   - Say: *"Every number on this page comes from real runs in `results/` — 94.70% crop accuracy, 66.26% simulated water saving across 5 DQN seeds, and honest disclosure of synthetic hill-crop and simulator assumptions."*
