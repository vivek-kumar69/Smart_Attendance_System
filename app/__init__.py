"""Smart Attendance System - application factory and service wiring."""
from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from datetime import timedelta

from flask import Flask

from .attendance import AttendanceService
from .camera import CameraManager
from .config import Config
from .database import Database
from .dataset import DatasetManager
from .recognition import RecognitionEngine, VisionPipeline
from .session import LectureManager
from .utils import Clock

__version__ = "1.1.0"


@dataclass
class Services:
    config: Config
    db: Database
    clock: Clock
    camera: CameraManager
    pipeline: VisionPipeline
    dataset: DatasetManager
    lectures: LectureManager
    attendance: AttendanceService
    engine: RecognitionEngine

    def shutdown(self):
        self.engine.shutdown()
        self.camera.shutdown()


def build_services(config: Config | None = None, clock: Clock | None = None) -> Services:
    config = config or Config()
    clock = clock or Clock()
    db = Database(config.db_path)
    camera = CameraManager(config)
    pipeline = VisionPipeline(config)
    dataset = DatasetManager(db, config, clock)
    lectures = LectureManager(db, config, clock)
    attendance = AttendanceService(db, config, lectures)
    engine = RecognitionEngine(config, camera, pipeline, dataset, lectures, attendance, db, clock)
    return Services(config, db, clock, camera, pipeline, dataset, lectures, attendance, engine)


def create_app(services: Services | None = None, resume: bool = True) -> Flask:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    services = services or build_services()
    browser_camera = os.environ.get("SA_BROWSER_CAMERA", "0").strip().lower() in ("1", "true", "yes")
    require_auth = browser_camera or os.environ.get("SA_REQUIRE_AUTH", "0").strip().lower() in ("1", "true", "yes")

    # In browser-camera deployments, OpenCV receives frames from the logged-in
    # operator's HTTPS browser. Never try to open a webcam attached to the host.
    if browser_camera:
        services.engine.background = False

    if require_auth:
        missing = [key for key in ("SA_ADMIN_USERNAME", "SA_ADMIN_PASSWORD", "SA_SECRET_KEY")
                   if not os.environ.get(key)]
        if missing:
            raise RuntimeError("Secure deployment is missing required environment variable(s): " +
                               ", ".join(missing))
        if len(os.environ["SA_ADMIN_PASSWORD"]) < 16:
            raise RuntimeError("SA_ADMIN_PASSWORD must contain at least 16 characters.")

    app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    app.secret_key = os.environ.get("SA_SECRET_KEY") if require_auth else secrets.token_hex(32)
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SECURE=require_auth,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    app.permanent_session_lifetime = timedelta(hours=8)
    app.config["SA_BROWSER_CAMERA"] = browser_camera
    app.config["SA_REQUIRE_AUTH"] = require_auth
    app.extensions["sa"] = services

    from .web import register
    register(app)
    if resume:
        services.engine.resume_active_lecture()
    return app
