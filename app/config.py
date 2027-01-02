"""Application configuration.

Defaults live in ``DEFAULTS``. Values the administrator changes on the
Settings page are persisted to ``data/settings.json`` (or the configured
data directory) and override the defaults on the next start. In hosted
browser-camera mode, camera frames are sent to the server for processing.
"""
from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
MODEL_NAME = "sface_2021dec"

DEFAULTS: dict = {
    # --- camera -----------------------------------------------------------
    # An integer selects a webcam (0 = built-in). A path to a video file,
    # an image, or a folder of images can be used for demos without a camera.
    "camera_source": 0,
    "camera_width": 640,
    "camera_height": 480,
    # --- detection ----------------------------------------------------------
    "detection_score_threshold": 0.80,
    "min_face_size": 60,            # pixels (shorter side of the face box)
    # --- recognition --------------------------------------------------------
    # Cosine similarity of SFace embeddings. OpenCV's published operating
    # point for SFace is 0.363; we default a little stricter.
    "recognition_threshold": 0.42,
    # Best match must beat the runner-up student by at least this much,
    # otherwise the face is treated as ambiguous -> Unknown.
    "recognition_margin": 0.05,
    # --- temporal consistency ----------------------------------------------
    "consistency_window": 8,        # frames kept per tracked face
    "consistency_frames": 5,        # same identity needed in the window
    "min_track_seconds": 1.0,       # face must be seen at least this long
    "duplicate_cooldown_seconds": 30,
    # --- lecture ------------------------------------------------------------
    "default_duration_minutes": 60,
    "initial_window_minutes": 15,   # first check-in accepted in this window
    "final_window_minutes": 10,     # second check-in window after the lecture
    "allow_late_initial_checkin": False,
    # --- enrollment ---------------------------------------------------------
    "enroll_samples": 12,
    "enroll_min_sharpness": 40.0,   # variance of Laplacian of the face crop
    "enroll_max_similarity_between_samples": 0.97,  # skip near-duplicates
    # --- incremental dataset updates ---------------------------------------
    "auto_update_enabled": True,
    "auto_update_min_similarity": 0.55,
    "auto_update_max_per_student": 10,   # auto-added samples per student
    "max_samples_per_student": 40,       # hard cap including enrollment
    # --- liveness (basic, optional) ----------------------------------------
    "liveness_enabled": False,
    "liveness_min_yaw_range": 0.12,
    # --- server -------------------------------------------------------------
    "host": "127.0.0.1",
    "port": 5000,
    "processing_fps": 10,
}

# Validation rules used by the Settings page: key -> (type, min, max)
RULES: dict = {
    "detection_score_threshold": (float, 0.3, 0.99),
    "min_face_size": (int, 20, 400),
    "recognition_threshold": (float, 0.2, 0.95),
    "recognition_margin": (float, 0.0, 0.5),
    "consistency_window": (int, 1, 60),
    "consistency_frames": (int, 1, 60),
    "min_track_seconds": (float, 0.0, 30.0),
    "duplicate_cooldown_seconds": (int, 0, 3600),
    "default_duration_minutes": (int, 1, 600),
    "initial_window_minutes": (int, 1, 600),
    "final_window_minutes": (int, 1, 120),
    "allow_late_initial_checkin": (bool, None, None),
    "enroll_samples": (int, 3, 60),
    "enroll_min_sharpness": (float, 0.0, 1000.0),
    "enroll_max_similarity_between_samples": (float, 0.5, 1.0),
    "auto_update_enabled": (bool, None, None),
    "auto_update_min_similarity": (float, 0.2, 0.99),
    "auto_update_max_per_student": (int, 0, 100),
    "max_samples_per_student": (int, 1, 200),
    "liveness_enabled": (bool, None, None),
    "liveness_min_yaw_range": (float, 0.02, 1.0),
    "camera_width": (int, 160, 1920),
    "camera_height": (int, 120, 1080),
    "processing_fps": (int, 1, 30),
}


class Config:
    """Thread-safe settings store backed by a JSON file."""

    def __init__(self, data_dir: Path | str | None = None, overrides: dict | None = None):
        self.data_dir = Path(data_dir or os.environ.get("SA_DATA_DIR", BASE_DIR / "data"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "faces").mkdir(exist_ok=True)
        (self.data_dir / "backups").mkdir(exist_ok=True)
        self.settings_path = self.data_dir / "settings.json"
        self._lock = threading.Lock()
        self._values = deepcopy(DEFAULTS)
        if self.settings_path.exists():
            try:
                stored = json.loads(self.settings_path.read_text(encoding="utf-8"))
                for k, v in stored.items():
                    if k in DEFAULTS:
                        self._values[k] = v
            except (OSError, json.JSONDecodeError):
                pass  # a corrupt settings file must never stop the app
        if overrides:
            self._values.update(overrides)

    # paths --------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "attendance.db"

    @property
    def faces_dir(self) -> Path:
        return self.data_dir / "faces"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    # access -------------------------------------------------------------
    def __getitem__(self, key):
        with self._lock:
            return self._values[key]

    def get(self, key, default=None):
        with self._lock:
            return self._values.get(key, default)

    def as_dict(self) -> dict:
        with self._lock:
            return deepcopy(self._values)

    def update(self, changes: dict) -> dict:
        """Validate and persist changes. Returns {key: error} for bad values."""
        errors: dict = {}
        clean: dict = {}
        for key, raw in changes.items():
            if key == "camera_source":
                clean[key] = parse_camera_source(raw)
                continue
            if key not in RULES:
                continue
            typ, lo, hi = RULES[key]
            try:
                if typ is bool:
                    val = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "on", "yes")
                else:
                    val = typ(raw)
                    if (lo is not None and val < lo) or (hi is not None and val > hi):
                        raise ValueError(f"must be between {lo} and {hi}")
            except (TypeError, ValueError) as exc:
                errors[key] = str(exc) if "between" in str(exc) else "invalid value"
                continue
            clean[key] = val
        merged = {**self.as_dict(), **clean}
        if merged["consistency_frames"] > merged["consistency_window"]:
            errors["consistency_frames"] = "cannot exceed consistency_window"
        if errors:
            return errors
        with self._lock:
            self._values.update(clean)
            stored = {k: v for k, v in self._values.items() if DEFAULTS.get(k) != v}
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(stored, indent=2), encoding="utf-8")
            tmp.replace(self.settings_path)
        return {}


def parse_camera_source(raw):
    """'0' -> 0 (webcam index); anything else is treated as a path."""
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text
