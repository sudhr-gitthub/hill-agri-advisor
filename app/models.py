"""SQLAlchemy database models for HillAgri Advisor (Paper Table IV)."""

from __future__ import annotations

from datetime import datetime, timezone

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(180), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    plots = db.relationship("Plot", backref="owner", lazy=True)
    advices = db.relationship("Advice", backref="user", lazy=True)

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


class Plot(db.Model):
    __tablename__ = "plots"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    name = db.Column(db.String(120), nullable=False)
    location_id = db.Column(db.String(64), nullable=True)
    lat = db.Column(db.Float, nullable=False)
    lon = db.Column(db.Float, nullable=False)
    elevation_m = db.Column(db.Float, nullable=False)
    slope_deg = db.Column(db.Float, nullable=False)
    slope_class = db.Column(db.String(32), nullable=False)
    current_crop = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)


class SoilInput(db.Model):
    __tablename__ = "soil_inputs"

    id = db.Column(db.Integer, primary_key=True)
    plot_id = db.Column(db.Integer, db.ForeignKey("plots.id"), nullable=False)
    N = db.Column(db.Float, nullable=False)
    P = db.Column(db.Float, nullable=False)
    K = db.Column(db.Float, nullable=False)
    ph = db.Column(db.Float, nullable=False)
    moisture_mm = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)


class WeatherRecord(db.Model):
    __tablename__ = "weather_records"

    id = db.Column(db.Integer, primary_key=True)
    plot_id = db.Column(db.Integer, db.ForeignKey("plots.id"), nullable=False)
    location_id = db.Column(db.String(64), nullable=True)
    mean_temp_c = db.Column(db.Float, nullable=False)
    mean_humidity_pct = db.Column(db.Float, nullable=False)
    rain_7d_mm = db.Column(db.Float, nullable=False)
    source = db.Column(db.String(64), nullable=False)
    stale = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)


class Advice(db.Model):
    __tablename__ = "advices"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    plot_id = db.Column(db.Integer, db.ForeignKey("plots.id"), nullable=False)
    selected_crop = db.Column(db.String(64), nullable=False)
    advice_json = db.Column(db.Text, nullable=False)
    shap_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    plot = db.relationship("Plot", lazy=True)
    feedbacks = db.relationship("Feedback", backref="advice", lazy=True)


class Feedback(db.Model):
    __tablename__ = "feedbacks"

    id = db.Column(db.Integer, primary_key=True)
    advice_id = db.Column(db.Integer, db.ForeignKey("advices.id"), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    helpful = db.Column(db.Boolean, nullable=False)
    comment = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
