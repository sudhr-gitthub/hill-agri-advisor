# Data, API, and Agronomy Sources

All datasets, external APIs, and agronomic reference ranges used in HillAgri Advisor are free and publicly accessible.

## 1. Datasets and Climate APIs
- **Crop Recommendation Dataset (22 lowland/general crops, 2200 rows):** Atharva Ingle, Kaggle — https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
- **NASA POWER Daily Agroclimatology (2015–2024):** NASA Langley Research Center POWER Project (AG Community) — https://power.larc.nasa.gov/api/temporal/daily/point
- **Open-Meteo Elevation API:** Open-Meteo — https://api.open-meteo.com/v1/elevation
- **Open-Meteo Weather Forecast API:** Open-Meteo — https://api.open-meteo.com/v1/forecast

## 2. Hill Crop Agronomy Ranges (for synthetic hill-crop extension)
- **Tea (*Camellia sinensis*):** Tocklai Tea Research Institute / Tea Board of India — https://www.tocklai.org/activities/tea-cultivation/
- **Cardamom (*Elettaria cardamomum*):** Spices Board of India — https://www.indianspices.com/sites/default/files/cardamom_pop.pdf
- **Potato (*Solanum tuberosum*):** National Horticulture Board (NHB) — https://nhb.gov.in/report_files/potato/POTATO.htm
- **Carrot (*Daucus carota*):** TNAU Agritech Portal — https://agritech.tnau.ac.in/horticulture/horti_vegetables_carrot.html
- **Cabbage (*Brassica oleracea var. capitata*):** TNAU Agritech Portal — https://agritech.tnau.ac.in/horticulture/horti_vegetables_cabbage.html
- **Cauliflower (*Brassica oleracea var. botrytis*):** TNAU Agritech Portal — https://agritech.tnau.ac.in/horticulture/horti_vegetables_cauliflower.html
- **Garden Peas (*Pisum sativum*):** TNAU Agritech Portal — https://agritech.tnau.ac.in/horticulture/horti_vegetables_peas.html
- **Ginger (*Zingiber officinale*):** ICAR-Indian Institute of Spices Research (IISR) — https://www.spices.res.in/sites/default/files/Ginger.pdf
- **Turmeric (*Curcuma longa*):** Spices Board of India — https://www.indianspices.com/sites/default/files/turmeric_pop.pdf
- **Black Pepper (*Piper nigrum*):** Spices Board of India — https://www.indianspices.com/sites/default/files/black_pepper_pop.pdf

## 3. Soil-Water Simulator & Irrigation Parameters (Reviewer R6)
- **FAO-56 Reference Evapotranspiration (Hargreaves Eq. 52) & Crop Coefficients (`Kc` for potato, cabbage, tea, maize):** Allen et al., FAO Irrigation and Drainage Paper 56 — https://www.fao.org/3/x0490e/x0490e0b.htm
- **Soil Root-Zone Bounds (`wilting_point_mm=40`, `field_capacity_mm=100`, `saturation_mm=130` for 400 mm hill loam):** Assumption calibrated to typical sandy-loam/clay-loam available water capacity (~150 mm/m).
- **Slope Runoff Coefficients (`gentle=0.10`, `moderate=0.25`, `steep=0.40`, `+0.15` for `P > 25 mm`):** Assumption based on USDA-SCS runoff curve number principles for terraced/sloping hill plots.
- **Irrigation Efficiency (`eta=0.85`) & Pump Rate (`0.6 mm/min`):** Assumption for micro-sprinkler/drip hill irrigation bursts.
