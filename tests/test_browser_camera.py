"""Tests for the request-driven browser camera path."""
import numpy as np
import pytest


def test_browser_frame_is_processed_without_opening_host_webcam(services):
    engine = services.engine
    engine.start_enrollment(student_id=123, target=2)

    jpeg = engine.process_browser_frame(np.zeros((480, 640, 3), dtype=np.uint8))

    assert jpeg.startswith(b"\xff\xd8")
    assert engine.mode == "enroll"
    assert services.camera._users == 0


def test_browser_frame_requires_an_active_session(services):
    with pytest.raises(RuntimeError, match="Start a lecture or enrollment session"):
        services.engine.process_browser_frame(np.zeros((480, 640, 3), dtype=np.uint8))


def test_hosted_enrollment_page_uses_browser_camera(services, monkeypatch):
    from app import create_app

    monkeypatch.setenv("SA_BROWSER_CAMERA", "1")
    monkeypatch.setenv("SA_REQUIRE_AUTH", "1")
    monkeypatch.setenv("SA_ADMIN_USERNAME", "test-admin")
    monkeypatch.setenv("SA_ADMIN_PASSWORD", "test-password-at-least-16")
    monkeypatch.setenv("SA_SECRET_KEY", "test-secret-key-for-flask-session")

    student_id = services.db.add_student(
        "Demo Student",
        "DEMO-001",
        services.clock.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    app = create_app(services=services, resume=False)
    client = app.test_client()

    response = client.get(f"/enroll/{student_id}/capture", base_url="https://localhost")
    assert response.status_code == 302
    client.post(
        "/login",
        data={"username": "test-admin", "password": "test-password-at-least-16"},
        base_url="https://localhost",
    )
    response = client.get(f"/enroll/{student_id}/capture", base_url="https://localhost")

    assert response.status_code == 200
    assert b"const BROWSER_CAMERA = true;" in response.data
    assert b'id="browser-video"' in response.data
