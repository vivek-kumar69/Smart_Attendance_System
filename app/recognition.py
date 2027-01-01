"""Real-time face recognition and attendance orchestration."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import cv2
import numpy as np

from .config import DETECTOR_MODEL, RECOGNIZER_MODEL
from .enrollment import EnrollmentSession, Enroller, FaceObservation, observe
from .session import PHASE_ENDED, PHASE_FINAL, PHASE_INITIAL, PHASE_IN_PROGRESS
from .utils import encode_jpeg, placeholder_frame
from .vision.detector import FaceDetector
from .vision.embedder import FaceEmbedder
from .vision.liveness import HeadMovementLiveness
from .vision.matcher import enforce_unique_identities
from .vision.tracker import FaceTracker

log = logging.getLogger(__name__)
GREEN, AMBER, RED, BLUE, WHITE = (60, 180, 75), (0, 170, 255), (60, 60, 220), (220, 140, 40), (255, 255, 255)


class VisionPipeline:
    def __init__(self, config):
        self.config = config
        self.detector = FaceDetector(DETECTOR_MODEL, config["detection_score_threshold"])
        self.embedder = FaceEmbedder(RECOGNIZER_MODEL)
        self._lock = threading.Lock()

    def detect(self, frame):
        self.detector.set_score_threshold(self.config["detection_score_threshold"])
        return self.detector.detect(frame, min_size=self.config["min_face_size"])

    def observe(self, frame) -> list[FaceObservation]:
        with self._lock:
            return observe(self, frame)


def _ascii(text: str) -> tuple[str, bool]:
    check = "✓" in text
    return text.replace(" ✓", "").replace("✓", "").encode("ascii", "replace").decode(), check


def draw_label(img, box, lines, color):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    scale = max(0.5, img.shape[0] / 960)
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(scale * 2))
    labels = [_ascii(t) for t in lines]
    sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t, _ in labels]
    bw = max((s[0] + (14 if check else 0) for s, (_, check) in zip(sizes, labels)), default=0) + 12
    bh = sum(s[1] + 8 for s in sizes) + 8
    top = y - bh - 2 if y >= bh else min(img.shape[0] - bh, y + h + 2)
    left = min(max(0, x), max(0, img.shape[1] - bw))
    overlay = img.copy()
    cv2.rectangle(overlay, (left, top), (left + bw, top + bh), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cy = top + 4
    for (label, check), size in zip(labels, sizes):
        cy += size[1] + 4
        cv2.putText(img, label, (left + 5, cy), font, scale, WHITE, thick, cv2.LINE_AA)
        if check:
            cx = left + 5 + size[0] + 5
            cv2.polylines(img, [np.array([[cx, cy - 5], [cx + 4, cy], [cx + 11, cy - 10]], np.int32)],
                          False, WHITE, 2, cv2.LINE_AA)
        cy += 4


def draw_banner(img, text, color):
    text, _ = _ascii(text)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), color, -1)
    cv2.putText(img, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)


class RecognitionEngine:
    def __init__(self, config, camera, pipeline, dataset, lectures, attendance, db, clock):
        self.config, self.camera, self.pipeline = config, camera, pipeline
        self.dataset, self.lectures, self.attendance, self.db, self.clock = dataset, lectures, attendance, db, clock
        self.enroller = Enroller(config, dataset)
        self.tracker = FaceTracker(config["consistency_window"])
        self.liveness = HeadMovementLiveness(config["liveness_min_yaw_range"])
        self._lock = threading.RLock()
        self.mode, self.lecture_id, self.enrollment = "idle", None, None
        self._cooldown, self._last_phase, self._state = {}, None, {}
        self._names, self._names_t = {}, 0.0
        self.events = deque(maxlen=30)
        self.latest_jpeg = encode_jpeg(placeholder_frame("Camera idle"))
        self.latest_faces, self.fps = [], 0.0
        self._thread, self._stop = None, threading.Event()
        self._jpeg_cond, self._jpeg_id = threading.Condition(), 0
        self.background = True

    def start_lecture(self, lecture_id: int):
        with self._lock:
            self._set_mode("lecture")
            self.lecture_id = lecture_id
            self._cooldown.clear()
            self.events.clear()
            self._last_phase = None
            self._load_state()
            self.tracker.reset()

    def start_enrollment(self, student_id: int, target: int | None = None) -> EnrollmentSession:
        with self._lock:
            if self.mode == "lecture":
                raise RuntimeError("A lecture is running - end it before enrolling students.")
            self.enrollment = EnrollmentSession(student_id, int(target or self.config["enroll_samples"]))
            self._set_mode("enroll")
            return self.enrollment

    def stop(self):
        with self._lock:
            self._set_mode("idle")
            self.lecture_id = None
            self.enrollment = None
            self.tracker.reset()

    def _set_mode(self, mode: str):
        was_running = self.mode != "idle"
        self.mode = mode
        if not self.background:
            return
        if mode != "idle" and not was_running:
            self.camera.acquire()
            self._start_thread()
        elif mode == "idle" and was_running:
            self.camera.release()
            self._publish(placeholder_frame("Camera idle"), [])

    def resume_active_lecture(self):
        lec = self.lectures.active()
        if lec is not None:
            log.info("Resuming active lecture %s", lec["lecture_id"])
            self.start_lecture(lec["lecture_id"])

    def _load_state(self):
        self._state = {}
        if self.lecture_id is None:
            return
        for row in self.db.lecture_attendance(self.lecture_id):
            self._state[row["student_id"]] = {
                "initial": row["initial_checkin_time"] is not None,
                "final": row["final_checkin_time"] is not None,
                "value": row["attendance_value"],
            }

    def _name(self, sid):
        now = time.monotonic()
        if sid not in self._names or now - self._names_t > 5:
            self._names = {s["student_id"]: (s["name"], s["roll_number"]) for s in self.db.list_students()}
            self._names_t = now
        return self._names.get(sid, (f"Student {sid}", "?"))

    def _status_text(self, sid, phase) -> str:
        state = self._state.get(sid, {})
        if phase == PHASE_INITIAL:
            return "First Attendance ✓" if state.get("initial") else "Checking in..."
        if phase == PHASE_FINAL:
            if state.get("final"):
                return "Final Attendance ✓" if state.get("initial") else "Final only ✓ (0.5)"
            return "Final check..."
        if phase == PHASE_IN_PROGRESS:
            if state.get("initial"):
                return "First Attendance ✓"
            return "Late check-in..." if self.config["allow_late_initial_checkin"] else "Missed first check"
        return "Lecture ended"

    def process_frame(self, frame: np.ndarray, t: float):
        with self._lock:
            if self.mode == "enroll":
                return self._process_enroll(frame, t)
            if self.mode == "lecture":
                return self._process_lecture(frame, t)
            return frame, []

    def _process_enroll(self, frame, t):
        faces = self.pipeline.observe(frame)
        message, accepted = self.enroller.offer(self.enrollment, faces, t)
        image = frame.copy()
        color = GREEN if accepted else (AMBER if len(faces) == 1 else RED)
        for face in faces:
            x, y, w, h = face.det.box
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        draw_banner(image, f"{self.enrollment.accepted}/{self.enrollment.target}  {message}", color)
        return image, [{"box": f.det.box, "message": message} for f in faces]

    def _process_lecture(self, frame, t):
        cfg = self.config
        self.tracker.set_window(cfg["consistency_window"])
        self.liveness.min_yaw_range = cfg["liveness_min_yaw_range"]
        lecture = self.db.get_lecture(self.lecture_id) if self.lecture_id else None
        phase = self.lectures.phase(lecture) if lecture else PHASE_ENDED
        if lecture is not None and lecture["status"] == "active" and phase == PHASE_ENDED:
            self.lectures.tick()
        if phase != self._last_phase:
            self.tracker.reset()
            self._last_phase = phase
        faces = self.pipeline.observe(frame)
        image = frame.copy()
        if not faces:
            self.tracker.update([], None, t)
            return image, []
        probes = np.vstack([f.embedding for f in faces])
        matches = enforce_unique_identities(
            self.dataset.gallery.match(probes, cfg["recognition_threshold"], cfg["recognition_margin"]))
        tracks = self.tracker.update([f.det.box for f in faces], [f.embedding for f in faces], t)
        output = []
        for face, match, track in zip(faces, matches, tracks):
            track.add_vote(match.student_id, match.similarity)
            self.liveness.observe(track, face.det.landmarks)
            sid, mean_similarity, votes = track.consensus(cfg["consistency_frames"], cfg["min_track_seconds"])
            lead_sid, lead_votes = track.leading()
            info = {"box": list(face.det.box), "track": track.track_id,
                    "similarity": round(match.similarity, 3), "reason": match.reason}
            if match.known and lead_sid == match.student_id:
                best = track.label.get("best")
                if best is None or match.similarity > best[0]:
                    track.label["best"] = (match.similarity, face.embedding, face.aligned, face.sharpness)
            if sid is None:
                if lead_sid is not None and match.known:
                    name, roll = self._name(lead_sid)
                    lines = [name, f"Roll: {roll}", f"Match: {match.similarity * 100:.0f}%",
                             f"Verifying {lead_votes}/{cfg['consistency_frames']}"]
                    color = AMBER
                    info.update(student_id=lead_sid, name=name, roll=roll, status="verifying")
                else:
                    lines, color = ["Unknown Student", f"Best: {match.similarity * 100:.0f}%"], RED
                    info.update(student_id=None, name="Unknown Student", status="unknown")
            else:
                name, roll = self._name(sid)
                status, color = self._status_text(sid, phase), GREEN
                if cfg["liveness_enabled"] and not self.liveness.is_live(track):
                    status = f"Turn head slightly ({self.liveness.progress(track) * 100:.0f}%)"
                    color = BLUE
                elif lecture is not None and phase != PHASE_ENDED:
                    status = self._try_check_in(sid, mean_similarity, t, track, phase) or status
                lines = [name, f"Roll: {roll}", f"Match: {mean_similarity * 100:.0f}%", f"Status: {status}"]
                info.update(student_id=sid, name=name, roll=roll, status=status,
                            similarity=round(mean_similarity, 3))
            draw_label(image, face.det.box, lines, color)
            output.append(info)
        return image, output

    def _try_check_in(self, sid, similarity, t, track, phase) -> str | None:
        last = self._cooldown.get((sid, phase))
        if last is not None and t - last < self.config["duplicate_cooldown_seconds"]:
            return None
        state = self._state.get(sid, {})
        if (phase == PHASE_INITIAL and state.get("initial")) or (phase == PHASE_FINAL and state.get("final")):
            return None
        if phase == PHASE_IN_PROGRESS and (state.get("initial") or not self.config["allow_late_initial_checkin"]):
            return None
        self._cooldown[(sid, phase)] = t
        result = self.attendance.check_in(self.lecture_id, sid, similarity)
        if result.recorded:
            row = self.db.get_attendance(self.lecture_id, sid)
            self._state[sid] = {"initial": row["initial_checkin_time"] is not None,
                                "final": row["final_checkin_time"] is not None,
                                "value": row["attendance_value"]}
            name, roll = self._name(sid)
            self.events.appendleft({"time": self.clock.now().strftime("%H:%M:%S"), "name": name, "roll": roll,
                                    "message": result.message, "similarity": round(similarity, 3)})
            self._maybe_update_dataset(sid, track)
            return result.message
        return None

    def _maybe_update_dataset(self, sid, track):
        cfg, best = self.config, track.label.get("best")
        if not cfg["auto_update_enabled"] or not best:
            return
        similarity, embedding, aligned, sharp = best
        if similarity < cfg["auto_update_min_similarity"] or sharp < cfg["enroll_min_sharpness"]:
            return
        if self.dataset.is_near_duplicate(sid, embedding, cfg["enroll_max_similarity_between_samples"]):
            return
        if self.dataset.add_sample(sid, embedding, aligned, "auto", sharp):
            log.info("Auto-added a sample for student %s (similarity %.3f)", sid, similarity)

    def process_browser_frame(self, frame: np.ndarray) -> bytes:
        """Process one frame supplied by an authenticated browser camera.

        Unlike the local-camera worker, this method is request-driven so the
        web process never attempts to open a webcam attached to the host.
        """
        started = time.monotonic()
        with self._lock:
            if self.mode not in ("lecture", "enroll"):
                raise RuntimeError("Start a lecture or enrollment session before sending camera frames.")
            image, faces = self.process_frame(frame, started)
            self._publish(image, faces)
            elapsed = max(time.monotonic() - started, 0.001)
            self.fps = round(1.0 / elapsed, 1)
            return self.latest_jpeg

    def _start_thread(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="recognition", daemon=True)
        self._thread.start()

    def _publish(self, image, faces):
        jpeg = encode_jpeg(image)
        with self._jpeg_cond:
            self.latest_jpeg, self.latest_faces = jpeg, faces
            self._jpeg_id += 1
            self._jpeg_cond.notify_all()

    def wait_jpeg(self, last_id: int, timeout: float = 1.0):
        with self._jpeg_cond:
            if self._jpeg_id == last_id:
                self._jpeg_cond.wait(timeout)
            return self.latest_jpeg, self._jpeg_id

    def _loop(self):
        last_frame_id, frame_count, t0 = -1, 0, time.monotonic()
        while not self._stop.is_set():
            if self.mode == "idle":
                time.sleep(0.1)
                continue
            frame, frame_id, stamp = self.camera.wait_for_frame(last_frame_id, timeout=1.0)
            if frame is None:
                message = "Camera unavailable" if self.camera.status == "error" else "Waiting for camera..."
                detail = (self.camera.error or "")[:70]
                self._publish(placeholder_frame(f"{message}\n{detail}"), [])
                continue
            last_frame_id = frame_id
            started = time.monotonic()
            try:
                image, faces = self.process_frame(frame, stamp)
                self._publish(image, faces)
            except Exception:
                log.exception("Frame processing failed")
                time.sleep(0.2)
            frame_count += 1
            if time.monotonic() - t0 >= 2:
                self.fps = frame_count / (time.monotonic() - t0)
                frame_count, t0 = 0, time.monotonic()
            budget = 1.0 / max(1, self.config["processing_fps"])
            spent = time.monotonic() - started
            if spent < budget:
                time.sleep(budget - spent)

    def shutdown(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def summary(self) -> dict:
        with self._lock:
            return {"mode": self.mode, "lecture_id": self.lecture_id, "fps": round(self.fps, 1),
                    "camera_status": self.camera.status, "camera_error": self.camera.error,
                    "camera": self.camera.description, "faces": self.latest_faces,
                    "events": list(self.events),
                    "enrollment": self.enrollment.as_dict() if self.enrollment else None}
