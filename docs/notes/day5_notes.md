# Day 5 Notes — Flask Backend and Farmer-Facing Web Application

## 1. What we did today
Today we built the complete web application for HillAgri Advisor using Flask, Bootstrap 5, and Chart.js. Farmers can register, log in, save hill plots, enter soil values, and view full crop, irrigation, fertilizer, SHAP, and alert reports. We also saved Bootstrap and Chart.js locally so the website works even offline, and tested the live server end to end.

## 2. Why we did it
Machine learning models in Python scripts cannot be used directly by farmers or demonstrated easily in a college viva. A clean, mobile-friendly web dashboard turns all our Day 1–4 models into an interactive tool with saved history and farmer feedback.

## 3. Key words
> KEY WORDS
> **Flask**: A lightweight Python web framework that acts like a waiter taking orders from the browser (customer) to the Python AI models (kitchen).
> **Frontend vs. Backend**: The frontend is what the user sees in the browser (HTML, CSS, Chart.js); the backend is the Python server and database doing the thinking.
> **Database Table**: A structured sheet in SQLite/MySQL (like `User`, `Plot`, `Advice`, `Feedback`) that remembers data even after the server restarts.
> **Hashed Password**: A one-way scrambled version of a password (`werkzeug.security`); we never store raw passwords so user accounts stay safe.
> **REST API**: Simple web addresses (like `/api/health` or `/api/locations`) that return structured JSON data instead of full HTML pages.

## 4. Step by step
1. **Built the database models**: Created 6 SQLAlchemy tables (`User`, `Plot`, `SoilInput`, `WeatherRecord`, `Advice`, `Feedback`) in `app/models.py`.
2. **Configured security & offline assets**: Added salted password hashing, Flask-Login sessions, CSRF tokens, auto-generated `SECRET_KEY`, and local Bootstrap 5 + Chart.js files.
3. **Created 13 responsive pages**: Built Home, Register/Login, Dashboard, Advisory Report (with SHAP & 7-day weather charts), Printable Report, My Plots, History, Model Performance, and How It Works.
4. **Connected the advisory engine**: Submitting the Dashboard form validates inputs, runs `run_advisory()`, saves everything to SQLite, and opens the report.
5. **Tested everything**: Ran 38 tests including a real Flask server subprocess check and simulated internet outage (`Stale/Offline` badge).

## 5. Simple diagram made with text
```
[Farmer clicks "Get Advisory" in Browser]
        |
        v (POST /dashboard + CSRF token)
[Flask Route: validates N, P, K, pH]
        |
        v
[run_advisory() -> Weather/Slope APIs -> Crop + DQN + Fertilizer + SHAP + Alerts]
        |
        v
[Save to SQLite: Plot, SoilInput, WeatherRecord, Advice]
        |
        v (Redirect /advice/<id>)
[Browser renders Cards + Chart.js SHAP & Weather Charts + Feedback Form]
```

## 6. Today's results in a small table
| Check / Feature | Result |
|---|---|
| Total automated tests (`verify.py`) | 38 passed (including Flask & live server) |
| Offline vendor assets | Bootstrap 5.3.3, Chart.js 4.4.3, Bootstrap Icons |
| Database tables | 6 tables (`User`, `Plot`, `SoilInput`, `WeatherRecord`, `Advice`, `Feedback`) |
| JSON endpoints | `/api/locations`, `/api/advice`, `/api/health` (HTTP 200) |
| Offline resilience test | Simulated outage renders advisory with `Stale/Offline` badge |

## 7. 5 possible viva questions with easy answers
1. **Why do you hash passwords instead of storing them as plain text?**
   If someone ever sees the database file, hashed passwords cannot be reversed to read the farmer's real password.
2. **How does your web app work if the demo room has no internet?**
   We downloaded Bootstrap 5, Bootstrap Icons, and Chart.js into `app/static/vendor/`, and our backend falls back to SQLite cache and the offline rain model.
3. **Can your app use MySQL as mentioned in the paper?**
   Yes: `app/__init__.py` reads `DATABASE_URL` from the environment, defaulting to SQLite, and switching to MySQL only requires setting `DATABASE_URL`.
4. **How do farmers interact with SHAP explanations on the site?**
   They see a colour-coded Chart.js bar chart, 5 short plain-English sentences, a one-line reading guide, and a "Was this advice useful?" feedback form (answering Reviewer R8).
5. **What happens when a farmer clicks "Get Advisory"?**
   Flask validates the soil numbers, calls `run_advisory()` (Algorithm 1), saves the plot and advice to the database, and redirects to the report page.

## 8. Explain to a friend in 5 lines
Today we built the complete HillAgri Advisor website using Flask and Bootstrap 5. Farmers can create an account, enter their plot and soil test values, and see crop, irrigation, fertilizer, and alert advice with interactive Chart.js graphs. All CSS and JavaScript libraries are saved locally so the demo works even without internet. Every advice is saved in a database with a printable report and a farmer feedback form. All 38 automated tests, including a live server check, passed.
