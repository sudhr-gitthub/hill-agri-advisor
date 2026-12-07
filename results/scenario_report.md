# Scenario Demonstration Report (Coimbatore, Coonoor, Ooty, Kodaikanal)

## Coimbatore (431.0 m, 2.0 deg gentle)
- **Soil Input:** N=80, P=45, K=40, pH=6.7
- **Weather Source:** open_meteo_forecast (stale=False), 7-day mean temp=24.71 C, 7-day rain=0.0 mm
- **Top 3 Crops:** [('jute', 0.27), ('watermelon', 0.21), ('maize', 0.18)]
- **Irrigation:** 0 min (0.0 mm, 0 burst(s)) — Soil moisture (67.0 mm) is adequate; no irrigation needed today.
- **Fertilizer:** N=0.0, P2O5=0.0, K2O=0.8 kg/ha (Urea=0.0, SSP=0.0, MOP=1.3 kg/ha, 1 splits)
- **Alerts (1):** ['Dry Spell & High Evaporation Alert']
- **SHAP Plain-Words Explanation:**
  - Your soil potassium (40.0 kg/ha) made jute more likely.
  - Your soil nitrogen (80.0 kg/ha) made jute more likely.
  - Your soil phosphorus (45.0 kg/ha) made jute more likely.
  - Your seasonal rainfall (50.0 mm) made jute less likely.
  - Your slope angle (2.0 deg) made jute more likely.

## Coonoor (1830.0 m, 16.0 deg moderate)
- **Soil Input:** N=95, P=55, K=85, pH=5.4
- **Weather Source:** open_meteo_forecast (stale=False), 7-day mean temp=16.14 C, 7-day rain=0.0 mm
- **Top 3 Crops:** [('potato', 0.185), ('chickpea', 0.155), ('carrot', 0.13)]
- **Irrigation:** 0 min (0.0 mm, 0 burst(s)) — Soil moisture (67.2 mm) is adequate; no irrigation needed today.
- **Fertilizer:** N=41.3, P2O5=300.4, K2O=58.6 kg/ha (Urea=89.8, SSP=1877.5, MOP=97.7 kg/ha, 2 splits)
- **Alerts (0):** []
- **SHAP Plain-Words Explanation:**
  - Your soil pH (5.4 pH) made potato more likely.
  - Your soil phosphorus (55.0 kg/ha) made potato less likely.
  - Your soil potassium (85.0 kg/ha) made potato more likely.
  - Your seasonal rainfall (50.0 mm) made potato more likely.
  - Your plot elevation (1830.0 m) made potato more likely.

## Ooty (2236.0 m, 18.0 deg moderate)
- **Soil Input:** N=100, P=110, K=110, pH=5.8
- **Weather Source:** open_meteo_forecast (stale=False), 7-day mean temp=16.01 C, 7-day rain=0.0 mm
- **Top 3 Crops:** [('potato', 0.535), ('chickpea', 0.16), ('grapes', 0.075)]
- **Irrigation:** 0 min (0.0 mm, 0 burst(s)) — Soil moisture (67.0 mm) is adequate; no irrigation needed today.
- **Fertilizer:** N=31.7, P2O5=212.3, K2O=16.8 kg/ha (Urea=68.9, SSP=1326.9, MOP=28.0 kg/ha, 2 splits)
- **Alerts (0):** []
- **SHAP Plain-Words Explanation:**
  - Your soil potassium (110.0 kg/ha) made potato more likely.
  - Your soil phosphorus (110.0 kg/ha) made potato more likely.
  - Your soil pH (5.8 pH) made potato more likely.
  - Your plot elevation (2236.0 m) made potato more likely.
  - Your plot temperature (16.0 C) made potato more likely.

## Kodaikanal (2085.0 m, 14.0 deg moderate)
- **Soil Input:** N=90, P=65, K=80, pH=5.9
- **Weather Source:** open_meteo_forecast (stale=False), 7-day mean temp=14.41 C, 7-day rain=0.0 mm
- **Top 3 Crops:** [('carrot', 0.19), ('potato', 0.18), ('chickpea', 0.15)]
- **Irrigation:** 0 min (0.0 mm, 0 burst(s)) — Soil moisture (67.4 mm) is adequate; no irrigation needed today.
- **Fertilizer:** N=1.9, P2O5=42.8, K2O=16.1 kg/ha (Urea=4.1, SSP=267.5, MOP=26.8 kg/ha, 2 splits)
- **Alerts (0):** []
- **SHAP Plain-Words Explanation:**
  - Your soil nitrogen (90.0 kg/ha) made carrot more likely.
  - Your soil potassium (80.0 kg/ha) made carrot more likely.
  - Your soil pH (5.9 pH) made carrot less likely.
  - Your plot temperature (14.4 C) made carrot more likely.
  - Your seasonal rainfall (50.0 mm) made carrot less likely.

## Why Recommendations Differ Across Locations
Coimbatore (431 m, gentle 2 deg slope) receives warmer plain-land temperatures and a 1-split fertilizer schedule with low erosion risk.
By contrast, Coonoor (1830 m), Kodaikanal (2085 m), and Ooty (2236 m) experience cooler elevation-downscaled temperatures and steeper slopes (14-18 deg), shifting crop probabilities toward cool/hill crops and triggering 2-split fertilizer schedules.
On steep plots or under heavy rain forecasts, the advisory splits irrigation into shorter bursts or skips irrigation completely to prevent nutrient leaching and topsoil erosion.
