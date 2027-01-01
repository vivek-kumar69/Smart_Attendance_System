"""Smart Attendance System - application factory and service wiring."""
from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass

from flask import Flask

from .attendance import AttendanceService
from .camera import CameraManager
from .config import Config
from .database import Database
from .dataset import DatasetManager
from .recognition import RecognitionEngine, VisionPipeline
from .session import LectureManager
from .utils import Clock

__version__ = "1.0.0"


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
    app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024   # uploads
    app.secret_key = secrets.token_hex(16)  # only used for flash messages
    app.extensions["sa"] = services

    from .web import register
    register(app)
    if resume:
        services.engine.resume_active_lecture()
    return app
