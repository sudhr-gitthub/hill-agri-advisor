"""Tests for end-to-end advisory engine including simulated API outage."""

import pytest
import requests

import config
from src.services.advisory import run_advisory


def test_advisory_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (config.MODELS_DIR / "crop_recommender.joblib").exists():
        return

    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("Simulated full network outage")

    monkeypatch.setattr(requests, "get", fail_get)
    adv = run_advisory(N=90, P=42, K=43, ph=6.0, location_id="ooty")
    assert adv["crop"]["selected_crop"]
    assert len(adv["crop"]["top3"]) == 3
    assert adv["data_quality"]["weather_stale"] is True
    assert "irrigation" in adv and "fertilizer" in adv and "explanation" in adv
