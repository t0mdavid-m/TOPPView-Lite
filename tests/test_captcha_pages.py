"""Online, the captcha and the tracking consent guard TOPPView-Lite's pages.

The template's version tests its explaining pages (Quick Start,
Documentation), which TOPPView-Lite does not have; this one tests the
Upload page."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def _online(page, monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    # AppTest resolves a relative path against the calling file, not the
    # working directory, so pass the page's absolute path.
    app = AppTest.from_file(Path(page).resolve())
    settings = json.loads(Path("settings.json").read_text())
    settings["online_deployment"] = True
    for tracker in settings["analytics"].values():
        tracker["enabled"] = False
    app.session_state.settings = settings
    return app






def test_workflow_page_still_asks(monkeypatch, tmp_path):
    monkeypatch.delenv("CAPTCHA_ENABLED", raising=False)
    app = _online("content/upload.py", monkeypatch, tmp_path)
    app.run(timeout=30)
    assert not app.exception
    # the captcha was asked and is not solved yet
    assert app.session_state["controllo"] is False


def test_captcha_setting_and_environment():
    from src.common.captcha_ import captcha_enabled

    assert captcha_enabled({}, environ={})
    assert not captcha_enabled({"captcha": {"enabled": False}}, environ={})
    # the environment variable decides per deployment
    for off in ("false", "0", "no", "OFF"):
        assert not captcha_enabled({}, environ={"CAPTCHA_ENABLED": off})
    assert captcha_enabled(
        {"captcha": {"enabled": False}}, environ={"CAPTCHA_ENABLED": "true"}
    )
    # empty means unset
    assert not captcha_enabled(
        {"captcha": {"enabled": False}}, environ={"CAPTCHA_ENABLED": ""}
    )


def test_workflow_page_without_captcha(monkeypatch, tmp_path):
    monkeypatch.setenv("CAPTCHA_ENABLED", "false")
    app = _online("content/upload.py", monkeypatch, tmp_path)
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["controllo"] is True
    assert not any("robot" in t.value for t in app.title)


def _with_matomo(page, monkeypatch, tmp_path, online=True):
    app = _online(page, monkeypatch, tmp_path)
    app.session_state.settings["online_deployment"] = online
    app.session_state.settings["analytics"]["matomo"]["enabled"] = True
    return app


def test_analysis_page_waits_for_consent(monkeypatch, tmp_path):
    """A page with the captcha shows nothing, not even the captcha, until the
    visitor answered the consent banner."""
    app = _with_matomo("content/upload.py", monkeypatch, tmp_path)
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["tracking_consent"] is None
    assert not app.title
    assert "controllo" not in app.session_state


def test_consent_answered_asks_for_captcha(monkeypatch, tmp_path):
    """Once the consent banner is answered, the page goes on to the captcha."""
    monkeypatch.delenv("CAPTCHA_ENABLED", raising=False)
    app = _with_matomo("content/upload.py", monkeypatch, tmp_path)
    app.session_state.tracking_consent = {"matomo": True}
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["tracking_consent"] == {"matomo": True}
    assert app.session_state["controllo"] is False


def test_tracking_services():
    from src.common.captcha_ import tracking_services

    settings = {
        "online_deployment": True,
        "analytics": {
            "google-analytics": {"enabled": False},
            "piwik-pro": {"enabled": False},
            "matomo": {"enabled": True},
        },
    }
    assert tracking_services(settings) == {
        "google_analytics": False, "piwik_pro": False, "matomo": True,
    }
    settings["online_deployment"] = False
    assert not any(tracking_services(settings).values())
    assert not any(tracking_services({}).values())
