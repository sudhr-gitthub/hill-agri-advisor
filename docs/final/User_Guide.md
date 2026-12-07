# HillAgri Advisor — Farmer & Extension Officer User Guide

## 1. Getting Started
1. Open `http://127.0.0.1:5000` in your phone or computer browser.
2. Click **Register**, enter your name, email, and a password (at least 6 characters).
3. You will be taken directly to the **Farmer Advisory Dashboard**.

## 2. Getting Advice for Your Plot
1. **Choose Your Region:** Select your nearest hill station (Ooty, Coonoor, Kodaikanal, Yercaud, Kolli Hills, Valparai) or Coimbatore, or select **Custom Coordinates** and enter your plot's latitude and longitude.
2. **Enter Soil Test Values:** Type your soil **Nitrogen (N)**, **Phosphorus (P)**, **Potassium (K)** in kg/ha, and **Soil pH** (3.0–10.0). If you do not have a lab test yet, click **Use Typical Values for This Area**.
3. **Soil Moisture (Optional):** Leave blank if you do not have a soil moisture sensor; the system automatically estimates root-zone moisture.
4. Click **Get Advisory**.

## 3. Reading Your Advisory Report
- **Data Quality Badge (Top Right):** Green (`Live Open-Meteo`) means fresh forecast data; Amber (`Stale/Offline`) means the app used your saved offline cache or backup rain predictor because internet was unavailable.
- **Recommended Crop & Why (SHAP):** Shows the top 3 suitable crops and 5 short sentences explaining which soil or weather factors helped or hurt the recommendation.
- **Today's Irrigation Advice:** Shows pump run time in minutes and mm of water. On steep slopes, longer runs are split into 2 short bursts so water soaks in instead of washing soil away. If heavy rain (>=10 mm) is forecast tomorrow, irrigation is skipped automatically.
- **Fertilizer Dose:** Lists exact bags/weights of **Urea**, **SSP**, and **MOP** in kg/ha, split into 1 (gentle), 2 (moderate), or 3 (steep) applications.
- **Alerts & Practices:** Highlights frost, heavy-rain, dry-spell, or erosion risks with practical steps like contour ridges, bench terraces, and mulching.

## 4. Saving Plots, Printing, and Feedback
- Use **My Plots** to save your regular fields, **History** to reopen past reports, **Print Report** to print a paper copy, and the **Feedback** box to tell us if the advice was clear and useful.
