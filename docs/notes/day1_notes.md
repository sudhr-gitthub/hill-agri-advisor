# Day 1 Notes — Setup, Data Collection, Hill Data, and EDA

## 1. What we did today
Today we built the starting structure of the HillAgri Advisor project. We created a clean Python workspace and installed all needed libraries. We downloaded real crop data and 10 years of real weather history for 7 Tamil Nadu places. We also added 10 hill crops using trusted farming guides and drew 6 charts to understand the data.

## 2. Why we did it
Before we can train any AI model, we need clean and honest data. The public Kaggle dataset only has lowland crops like rice and cotton, not hill crops like tea, cardamom, or carrot. So we carefully added hill crops and real mountain weather data first.

## 3. Key words
> KEY WORDS
> **Project Plan**: A step-by-step map that tells us what to build each day and how to check it.
> **Virtual Environment (.venv)**: A private box for Python tools so this project does not clash with other projects on the same computer.
> **Dataset**: A big table of rows and columns (like an Excel sheet) used to teach a computer.
> **Synthetic Data**: Data created by a computer program using real-world rules when real field data is missing.
> **API (Application Programming Interface)**: A polite messenger that lets our Python program ask another website (like NASA) for weather data.
> **EDA (Exploratory Data Analysis)**: Looking at data with numbers and charts before training any model, just like checking ingredients before cooking.
> **Lapse Rate**: The natural rule that air gets cooler by about 6.5 degrees Celsius for every 1,000 metres you climb up a hill.

## 4. Step by step
1. **Set up the project plan and folders**: We created separate folders for data, source code, tests, results, and notes so nothing gets messy.
2. **Created a virtual environment**: We made `.venv` and saved exact library versions in `requirements.txt` so anyone can run our code on Windows.
3. **Built helper scripts**: We wrote `verify.py` to automatically check our code for errors and `make_notes_docx.py` to turn these notes into Word files.
4. **Collected the crop dataset**: We downloaded the Kaggle Crop Recommendation table (2,200 rows, 22 crops) and checked that zero values were missing.
5. **Fetched elevations using an API**: We asked the Open-Meteo API for the exact height above sea level of Coimbatore and 6 hill stations.
6. **Downloaded 10 years of NASA weather**: We used the NASA POWER API to get daily temperature, rain, humidity, wind, and sunlight from 2015 to 2024.
7. **Added synthetic hill crops honestly**: We used TNAU and Spices Board ranges to generate 1,500 rows for 10 hill crops, and tagged every row as `synthetic_hill`.
8. **Ran EDA**: We drew 6 charts to check crop balance, feature links, monthly rain, and how temperature changes with height.

## 5. Simple diagram made with text
```
[Kaggle 22 Crops] ----+
                      +---> [Combined Table: 3,700 rows, 32 crops] ---> [6 EDA Charts]
[10 Hill Crops] ------+          |
(synthetic_hill)                 v
[Open-Meteo Heights] ---> [NASA POWER 10-Year Weather] ---> [Lapse-Rate Check (-1.088 C/km raw)]
```

## 6. Today's results in a small table
| Item | Measured Value |
|---|---|
| Total rows in combined dataset | 3,700 (2,200 Kaggle + 1,500 synthetic_hill) |
| Total crops covered | 32 (22 lowland + 10 hill crops) |
| Locations registered | 7 (1 plain + 6 hill stations) |
| NASA POWER weather days per location | 3,653 days (2015-2024), 0 missing cells |
| Raw NASA elevation-temperature slope | -1.088 C per km (proves coarse grid needs correction) |
| Verification (`verify.py`) | PASS (17 unit tests passed) |

## 7. 5 possible viva questions with easy answers
1. **What is a virtual environment and why did you use it?**
   It is an isolated Python folder (`.venv`) for this project. It keeps our exact library versions safe so updates in other projects do not break our app.
2. **Why did you add synthetic hill-crop data, and how did you keep it honest?**
   The Kaggle dataset had no hill crops like tea or cardamom. We generated 150 rows per hill crop from TNAU and Spices Board ranges and labelled every row `synthetic_hill` in the table and in `LIMITATIONS.md`.
3. **What is an API? Give two examples from your project.**
   An API lets our code fetch live data from a server. We used the Open-Meteo Elevation API for heights and the NASA POWER API for 10-year daily weather.
4. **What did your EDA show about NASA POWER temperature on hills?**
   Raw NASA POWER temperature only dropped by 1.088 C per km of elevation because one NASA grid box covers ~55 km and averages hills with valleys. That is why we apply a -6.5 C/km lapse-rate correction in Day 2.
5. **What is EDA and why do it before machine learning?**
   EDA means checking data tables and charts first. It helps us catch missing values, imbalanced classes, and physical errors before training models.

## 8. Explain to a friend in 5 lines
Today we set up our HillAgri Advisor project and installed all Python tools in a clean virtual environment. We downloaded 2,200 real crop records and added 1,500 clearly labelled synthetic records for 10 hill crops using Indian farming guides. We also fetched 10 years of daily weather from NASA for 7 Tamil Nadu places. Our charts showed that coarse satellite weather does not cool down enough on high hills, proving why our Day 2 height correction is needed. Everything passed our automatic tests.
