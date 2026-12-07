"""Flask routes and JSON API endpoints for HillAgri Advisor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from flask import (
    Blueprint,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user

import config
from app.models import Advice, Feedback, Plot, SoilInput, User, WeatherRecord, db
from src.data.locations import get_location_by_id, load_locations
from src.data.preprocess import PHYSICAL_LIMITS
from src.services.advisory import run_advisory

bp = Blueprint("main", __name__)


def _validate_soil_form(form: Any) -> tuple[dict[str, float] | None, list[str]]:
    errors: list[str] = []
    parsed: dict[str, float] = {}
    for key, label in [
        ("N", "Nitrogen (N)"),
        ("P", "Phosphorus (P)"),
        ("K", "Potassium (K)"),
        ("ph", "Soil pH"),
    ]:
        raw = form.get(key, "").strip()
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{label} must be a valid number.")
            continue
        low, high = PHYSICAL_LIMITS[key]
        if not (low <= val <= high):
            errors.append(f"{label} ({val}) must be between {low} and {high}.")
        else:
            parsed[key] = val

    moist_raw = form.get("moisture_mm", "").strip()
    if moist_raw:
        try:
            m_val = float(moist_raw)
            if not (0.0 <= m_val <= 130.0):
                errors.append("Soil moisture must be between 0 and 130 mm.")
            else:
                parsed["moisture_mm"] = m_val
        except ValueError:
            errors.append("Soil moisture must be a valid number.")
    return (None if errors else parsed), errors


@bp.route("/")
def home():
    return render_template("home.html")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or len(password) < 6:
            flash("Please provide name, email, and a password of at least 6 characters.", "danger")
            return render_template("register.html"), 400
        if User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "warning")
            return render_template("register.html"), 400
        user = User(name=name, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("Welcome to HillAgri Advisor!", "success")
        return redirect(url_for("main.dashboard"))
    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user is None or not user.check_password(password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html"), 401
        login_user(user)
        return redirect(url_for("main.dashboard"))
    return render_template("login.html")


@bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("main.home"))


@bp.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    locations = load_locations()
    user_plots = (
        Plot.query.filter_by(user_id=current_user.id).order_by(Plot.created_at.desc()).all()
    )

    if request.method == "POST":
        soil, errors = _validate_soil_form(request.form)
        if errors or soil is None:
            for err in errors:
                flash(err, "danger")
            return render_template("dashboard.html", locations=locations, plots=user_plots), 400

        loc_id = request.form.get("location_id", "").strip() or None
        custom_lat = request.form.get("lat", "").strip()
        custom_lon = request.form.get("lon", "").strip()
        custom_elev = request.form.get("elevation_m", "").strip()
        custom_slope = request.form.get("slope_deg", "").strip()
        chosen_crop = request.form.get("chosen_crop", "").strip() or None

        lat = float(custom_lat) if custom_lat else None
        lon = float(custom_lon) if custom_lon else None
        elev = float(custom_elev) if custom_elev else None
        slope = float(custom_slope) if custom_slope else None

        adv = run_advisory(
            N=soil["N"],
            P=soil["P"],
            K=soil["K"],
            ph=soil["ph"],
            location_id=loc_id if loc_id != "custom" else None,
            lat=lat,
            lon=lon,
            elevation_m=elev,
            slope_deg=slope,
            moisture_mm=soil.get("moisture_mm"),
            chosen_crop=chosen_crop,
        )

        p_info = adv["plot"]
        plot = Plot(
            user_id=current_user.id,
            name=p_info["location_name"],
            location_id=p_info["location_id"],
            lat=p_info["lat"],
            lon=p_info["lon"],
            elevation_m=p_info["elevation_m"],
            slope_deg=p_info["slope_deg"],
            slope_class=p_info["slope_class"],
            current_crop=adv["crop"]["selected_crop"],
        )
        db.session.add(plot)
        db.session.flush()

        db.session.add(
            SoilInput(
                plot_id=plot.id,
                N=soil["N"],
                P=soil["P"],
                K=soil["K"],
                ph=soil["ph"],
                moisture_mm=soil.get("moisture_mm"),
            )
        )
        db.session.add(
            WeatherRecord(
                plot_id=plot.id,
                location_id=p_info["location_id"],
                mean_temp_c=adv["weather"]["mean_temp_c"],
                mean_humidity_pct=adv["weather"]["mean_humidity_pct"],
                rain_7d_mm=adv["weather"]["rain_7d_mm"],
                source=adv["data_quality"]["weather_source"],
                stale=adv["data_quality"]["weather_stale"],
            )
        )
        advice_row = Advice(
            user_id=current_user.id,
            plot_id=plot.id,
            selected_crop=adv["crop"]["selected_crop"],
            advice_json=json.dumps(adv),
            shap_json=json.dumps(adv["explanation"]),
        )
        db.session.add(advice_row)
        db.session.commit()
        return redirect(url_for("main.advice_detail", advice_id=advice_row.id))

    return render_template("dashboard.html", locations=locations, plots=user_plots)


@bp.route("/advice/<int:advice_id>")
@login_required
def advice_detail(advice_id: int):
    row = db.session.get(Advice, advice_id)
    if row is None or row.user_id != current_user.id:
        abort(404)
    adv = json.loads(row.advice_json)
    feedbacks = (
        Feedback.query.filter_by(advice_id=row.id).order_by(Feedback.created_at.desc()).all()
    )
    return render_template("advice_detail.html", advice_row=row, adv=adv, feedbacks=feedbacks)


@bp.route("/advice/<int:advice_id>/print")
@login_required
def advice_print(advice_id: int):
    row = db.session.get(Advice, advice_id)
    if row is None or row.user_id != current_user.id:
        abort(404)
    adv = json.loads(row.advice_json)
    return render_template("advice_print.html", advice_row=row, adv=adv)


@bp.route("/advice/<int:advice_id>/feedback", methods=["POST"])
@login_required
def submit_feedback(advice_id: int):
    row = db.session.get(Advice, advice_id)
    if row is None or row.user_id != current_user.id:
        abort(404)
    helpful = request.form.get("helpful") == "yes"
    comment = request.form.get("comment", "").strip()
    db.session.add(
        Feedback(advice_id=row.id, user_id=current_user.id, helpful=helpful, comment=comment)
    )
    db.session.commit()
    flash("Thank you! Your feedback has been saved.", "success")
    return redirect(url_for("main.advice_detail", advice_id=row.id))


@bp.route("/plots", methods=["GET", "POST"])
@login_required
def plots():
    locations = load_locations()
    if request.method == "POST":
        loc_id = request.form.get("location_id", "ooty")
        loc = get_location_by_id(loc_id)
        slope_deg = float(request.form.get("slope_deg", 12.0))
        from src.data.terrain import classify_slope

        p = Plot(
            user_id=current_user.id,
            name=request.form.get("name", loc["name"]).strip() or loc["name"],
            location_id=loc["id"],
            lat=loc["lat"],
            lon=loc["lon"],
            elevation_m=loc["elevation_m"],
            slope_deg=slope_deg,
            slope_class=classify_slope(slope_deg),
        )
        db.session.add(p)
        db.session.commit()
        flash("Plot added successfully.", "success")
        return redirect(url_for("main.plots"))
    user_plots = (
        Plot.query.filter_by(user_id=current_user.id).order_by(Plot.created_at.desc()).all()
    )
    return render_template("plots.html", plots=user_plots, locations=locations)


@bp.route("/history")
@login_required
def history():
    advices = (
        Advice.query.filter_by(user_id=current_user.id).order_by(Advice.created_at.desc()).all()
    )
    items = []
    for a in advices:
        data = json.loads(a.advice_json)
        items.append({"row": a, "adv": data})
    return render_template("history.html", items=items)


def _read_csv_records(filename: str) -> list[dict[str, Any]]:
    p = config.RESULTS_DIR / filename
    if not p.exists():
        return []
    return pd.read_csv(p).to_dict(orient="records")


@bp.route("/performance")
def performance():
    crop_base = [
        r
        for r in _read_csv_records("crop_baselines.csv")
        if r.get("regime") == "full_32_crops" and r.get("feature_set") == "terrain"
    ]
    crop_abl = _read_csv_records("crop_ablation.csv")
    domain_gap = _read_csv_records("domain_gap.csv")
    irrig_res = _read_csv_records("irrigation_results.csv")
    fert_res = _read_csv_records("fertilizer_results.csv")
    return render_template(
        "performance.html",
        crop_base=crop_base,
        crop_abl=crop_abl,
        domain_gap=domain_gap,
        irrig_res=irrig_res,
        fert_res=fert_res,
    )


@bp.route("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html")


@bp.route("/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(config.FIGURES_DIR, filename)


@bp.route("/api/locations")
def api_locations():
    return jsonify(load_locations())


@bp.route("/api/advice", methods=["POST"])
@login_required
def api_advice():
    payload = request.get_json(silent=True) or {}
    try:
        adv = run_advisory(
            N=float(payload["N"]),
            P=float(payload["P"]),
            K=float(payload["K"]),
            ph=float(payload["ph"]),
            location_id=payload.get("location_id"),
            lat=payload.get("lat"),
            lon=payload.get("lon"),
            elevation_m=payload.get("elevation_m"),
            slope_deg=payload.get("slope_deg"),
            moisture_mm=payload.get("moisture_mm"),
            chosen_crop=payload.get("chosen_crop"),
        )
        return jsonify(adv), 200
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400


@bp.route("/api/health")
def api_health():
    models_ok = all(
        (config.MODELS_DIR / m).exists()
        for m in [
            "crop_recommender.joblib",
            "dqn_best.pt",
            "fertilizer_model.joblib",
            "rain_model.joblib",
        ]
    )
    results_count = len(list(config.RESULTS_DIR.glob("*.csv"))) + len(
        list(config.RESULTS_DIR.glob("*.json"))
    )
    cache_exists = (config.DATA_DIR / "api_cache.db").exists()
    return jsonify(
        {
            "status": "ok" if models_ok else "degraded",
            "models_loaded": models_ok,
            "results_files": results_count,
            "api_cache_ready": cache_exists,
        }
    )
