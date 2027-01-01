"""Shared test fixtures for database and attendance unit tests."""
from __future__ import annotations

import pytest

from app import build_services
from app.config import Config
from app.utils import FakeClock


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def config(tmp_path):
    return Config(tmp_path / "data", overrides={
        "enroll_samples": 6,
        "enroll_max_similarity_between_samples": 0.995,
        "consistency_window": 6,
        "consistency_frames": 4,
        "min_track_seconds": 0.5,
        "duplicate_cooldown_seconds": 5,
    })


@pytest.fixture
def services(config, clock):
    service = build_services(config, clock)
    service.engine.background = False
    yield service
    service.shutdown()
