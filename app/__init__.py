"""Flask application factory for HillAgri Advisor."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

from flask import Flask, abort, render_template, request, session
from flask_login import LoginManager

import config
from app.models import User, db

login_manager = LoginManager()
login_manager.login_view = "main.login"
login_manager.login_message_category = "warning"


def _load_or_create_secret_key(instance_dir: Path) -> str:
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    instance_dir.mkdir(parents=True, exist_ok=True)
    key_file = instance_dir / "secret_key.txt"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    new_key = secrets.token_hex(32)
    key_file.write_text(new_key, encoding="utf-8")
    return new_key


def _load_strings() -> dict[str, str]:
    str_path = config.APP_DIR / "strings" / "en.json"
    return json.loads(str_path.read_text(encoding="utf-8"))


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application."""
    instance_dir = config.ROOT_DIR / "instance"
    instance_dir.mkdir(parents=True, exist_ok=True)

    app = Flask(
        __name__,
        template_folder=str(config.APP_DIR / "templates"),
        static_folder=str(config.APP_DIR / "static"),
        instance_path=str(instance_dir),
    )

    default_db_url = f"sqlite:///{(instance_dir / 'hillagri.db').as_posix()}"
    app.config.from_mapping(
        SECRET_KEY=_load_or_create_secret_key(instance_dir),
        SQLALCHEMY_DATABASE_URI=os.environ.get("DATABASE_URL", default_db_url),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        CSRF_ENABLED=True,
    )
    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str) -> User | None:
        return db.session.get(User, int(user_id))

    strings = _load_strings()

    def t(key: str) -> str:
        return strings.get(key, key)

    def get_csrf_token() -> str:
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_hex(16)
        return session["_csrf_token"]

    app.jinja_env.globals["t"] = t
    app.jinja_env.globals["csrf_token"] = get_csrf_token

    @app.before_request
    def _check_csrf() -> None:
        if not app.config.get("CSRF_ENABLED", True):
            return
        if request.method == "POST" and not request.path.startswith("/api/"):
            token = session.get("_csrf_token")
            form_token = request.form.get("csrf_token")
            if not token or token != form_token:
                abort(400, description="Invalid or missing CSRF token.")

    from app.routes import bp as main_bp

    app.register_blueprint(main_bp)

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def server_error(_err):
        return render_template("500.html"), 500

    with app.app_context():
        db.create_all()

    return app
