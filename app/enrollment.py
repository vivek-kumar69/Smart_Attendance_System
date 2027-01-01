"""Student enrollment: guided capture of good-quality, diverse face samples.

For every candidate frame the following *quality gates* are applied before
a sample is accepted (bad enrollment data is the #1 cause of recognition
errors, so we are strict here):

1. exactly one face in view (avoids enrolling a bystander)
2. detector confidence and minimum face size
3. sharpness (variance of Laplacian) and sane brightness
4. diversity - reject samples nearly identical to ones already taken, so the
   gallery covers several poses/expressions instead of 12 copies of one
5. identity conflict - if the face already matches *another* enrolled
   student, refuse it (prevents one person enrolled under two roll numbers)
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from .vision.embedder import brightness, sharpness


@dataclass
class FaceObservation:
    det: object
    embedding: np.ndarray
    aligned: np.ndarray
    sharpness: float
    brightness: float


@dataclass
class EnrollmentSession:
    student_id: int
    target: int
    source: str = "enroll"
    accepted: int = 0
    rejected: int = 0
    message: str = "Look at the camera"
    done: bool = False
    last_accept_t: float = -1e9
    vectors: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def as_dict(self):
        return {"student_id": self.student_id, "target": self.target, "accepted": self.accepted,
                "rejected": self.rejected, "message": self.message, "done": self.done}


def check_quality(obs: FaceObservation, config) -> str | None:
    """Returns a rejection reason, or None if the sample is good enough."""
    if obs.det.score < config["detection_score_threshold"]:
        return "Face not clear - look at the camera"
    if obs.det.size < config["min_face_size"]:
        return "Move closer to the camera"
    if obs.sharpness < config["enroll_min_sharpness"]:
        return "Image blurry - hold still"
    if obs.brightness < 40:
        return "Too dark - improve lighting"
    if obs.brightness > 225:
        return "Too bright - avoid strong backlight"
    return None


class Enroller:
    def __init__(self, config, dataset):
        self.config = config
        self.dataset = dataset

    def conflict(self, student_id, vec) -> int | None:
        """Another student this face already matches confidently, if any."""
        res = self.dataset.gallery.match(vec[None, :], self.config["recognition_threshold"], 0.0)[0]
        if res.known and res.student_id != student_id:
            return res.student_id
        return None

    def offer(self, session: EnrollmentSession, faces: list[FaceObservation], t: float,
              min_interval: float = 0.25) -> tuple[str, bool]:
        """Consider one frame. Returns (guidance message, accepted?)."""
        with session.lock:
            if session.done:
                return "Enrollment complete", False
            if not faces:
                session.message = "No face detected"
                return session.message, False
            if len(faces) > 1:
                session.message = "Only the student being enrolled should be in view"
                return session.message, False
            if t - session.last_accept_t < min_interval:
                return session.message, False
            obs = faces[0]
            reason = check_quality(obs, self.config)
            if reason is None:
                limit = self.config["enroll_max_similarity_between_samples"]
                if session.vectors and max(float(v @ obs.embedding) for v in session.vectors) >= limit:
                    reason = "Turn your head slightly / change expression"
                elif self.dataset.is_near_duplicate(session.student_id, obs.embedding, limit):
                    reason = "Turn your head slightly / change expression"
            if reason is None:
                other = self.conflict(session.student_id, obs.embedding)
                if other is not None:
                    reason = f"This face is already enrolled as another student (ID {other})"
            if reason is not None:
                session.rejected += 1
                session.message = reason
                return reason, False
            eid = self.dataset.add_sample(session.student_id, obs.embedding, obs.aligned,
                                          session.source, obs.sharpness)
            if eid is None:
                session.done = True
                session.message = "Sample limit reached for this student"
                return session.message, False
            session.vectors.append(obs.embedding)
            session.accepted += 1
            session.last_accept_t = t
            if session.accepted >= session.target:
                session.done = True
                session.message = f"Done - {session.accepted} samples captured"
            else:
                session.message = f"Captured {session.accepted}/{session.target} - slowly turn your head"
            return session.message, True

    def enroll_image(self, student_id: int, faces: list[FaceObservation]) -> tuple[bool, str]:
        """Enroll from an uploaded photo (one face expected)."""
        if not faces:
            return False, "no face detected"
        if len(faces) > 1:
            return False, "more than one face in the photo"
        obs = faces[0]
        if obs.det.size < self.config["min_face_size"]:
            return False, "face too small"
        if self.dataset.is_near_duplicate(student_id, obs.embedding, 0.995):
            return False, "this photo is already in the dataset"
        other = self.conflict(student_id, obs.embedding)
        if other is not None:
            return False, f"face matches another enrolled student (ID {other})"
        eid = self.dataset.add_sample(student_id, obs.embedding, obs.aligned, "upload", obs.sharpness)
        if eid is None:
            return False, "sample limit reached"
        return True, "added"


def observe(pipeline, frame) -> list[FaceObservation]:
    """Run detection + embedding on a frame (shared by enrollment and recognition)."""
    out = []
    for det in pipeline.detect(frame):
        try:
            emb, aligned = pipeline.embedder.embed(frame, det)
        except Exception:  # noqa: BLE001 - a bad crop must not crash the loop
            continue
        out.append(FaceObservation(det, emb, aligned, sharpness(aligned), brightness(aligned)))
    return out
