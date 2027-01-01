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
