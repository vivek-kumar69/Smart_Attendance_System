"""Face dataset (gallery) management: stores embeddings + face crops, keeps
the in-memory gallery in sync, and enforces growth limits.

Incremental learning here means *adding vectors*, not retraining: the
embedding network is frozen, so a new student or a new sample is usable
immediately after it is inserted into the gallery.
"""
from __future__ import annotations

import logging
import shutil
import threading
import uuid

import cv2
import numpy as np

from .config import MODEL_NAME
from .database import blob_to_vec
from .utils import fmt_ts
from .vision.matcher import Gallery

log = logging.getLogger(__name__)


class DatasetManager:
    def __init__(self, db, config, clock):
        self.db = db
        self.config = config
        self.clock = clock
        self.gallery = Gallery()
        self._lock = threading.RLock()
        self.reload()

    def reload(self):
        with self._lock:
            rows = self.db.list_embeddings(model=MODEL_NAME)
            self.gallery.load((r["student_id"], blob_to_vec(r["vector"])) for r in rows)
            log.info("Gallery loaded: %d samples, %d students", self.gallery.size, self.gallery.num_students)

    def student_vectors(self, student_id) -> np.ndarray:
        rows = self.db.list_embeddings(student_id=student_id, model=MODEL_NAME)
        if not rows:
            return np.zeros((0, 128), np.float32)
        return np.vstack([blob_to_vec(r["vector"]) for r in rows])

    def is_near_duplicate(self, student_id, vec, limit: float) -> bool:
        existing = self.student_vectors(student_id)
        return existing.size > 0 and float((existing @ vec).max()) >= limit

    def can_add(self, student_id, source) -> tuple[bool, str]:
        total = self.db.count_embeddings(student_id)
        if total >= self.config["max_samples_per_student"]:
            return False, f"sample limit reached ({total})"
        if source == "auto" and self.db.count_embeddings(student_id, "auto") >= self.config["auto_update_max_per_student"]:
            return False, "auto-update limit reached"
        return True, ""

    def add_sample(self, student_id: int, vec: np.ndarray, aligned: np.ndarray | None,
                   source: str, quality: float | None) -> int | None:
        with self._lock:
            ok, why = self.can_add(student_id, source)
            if not ok:
                log.info("Not adding sample for %s: %s", student_id, why)
                return None
            rel = None
            if aligned is not None:
                folder = self.config.faces_dir / str(student_id)
                folder.mkdir(parents=True, exist_ok=True)
                name = f"{source}_{uuid.uuid4().hex[:12]}.jpg"
                if cv2.imwrite(str(folder / name), aligned):
                    rel = f"{student_id}/{name}"
            eid = self.db.add_embedding(student_id, vec, MODEL_NAME, source,
                                        None if quality is None else round(float(quality), 2),
                                        rel, fmt_ts(self.clock.now()))
            self.gallery.add(student_id, vec)
            return eid

    def delete_sample(self, embedding_id: int) -> bool:
        with self._lock:
            row = self.db.get_embedding(embedding_id)
            if row is None:
                return False
            self.db.delete_embedding(embedding_id)
            if row["image_path"]:
                path = self.config.faces_dir / row["image_path"]
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.warning("Could not delete %s", path)
            self.reload()
            return True

    def delete_biometrics(self, student_id: int):
        """Erase every embedding and face image of a student (keeps attendance)."""
        with self._lock:
            self.db.delete_embeddings_for_student(student_id)
            shutil.rmtree(self.config.faces_dir / str(student_id), ignore_errors=True)
            self.db.log(fmt_ts(self.clock.now()), "biometrics_deleted", student_id=student_id)
            self.reload()

    def delete_student(self, student_id: int):
        """Remove a student entirely (biometrics + attendance via ON DELETE CASCADE)."""
        with self._lock:
            shutil.rmtree(self.config.faces_dir / str(student_id), ignore_errors=True)
            self.db.delete_student(student_id)
            self.db.log(fmt_ts(self.clock.now()), "student_deleted", details=f"student_id={student_id}")
            self.reload()
