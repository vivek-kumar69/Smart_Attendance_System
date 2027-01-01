"""Lecture/session management: lifecycle, timeline phases, timer and live status.

See ``attendance.py`` for the rules applied at each check-in.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta

from .utils import Clock, fmt_duration, fmt_ts, parse_ts

log = logging.getLogger(__name__)

PHASE_INITIAL = "initial"
PHASE_IN_PROGRESS = "in_progress"
PHASE_FINAL = "final"
PHASE_ENDED = "ended"

PHASE_LABELS = {
    PHASE_INITIAL: "First attendance open",
    PHASE_IN_PROGRESS: "Lecture in progress",
    PHASE_FINAL: "Final attendance open",
    PHASE_ENDED: "Lecture ended",
}


class LectureManager:
    def __init__(self, db, config, clock: Clock | None = None):
        self.db = db
        self.config = config
        self.clock = clock or Clock()
        self._lock = threading.RLock()

    # ------------------------------------------------------------ timeline
    @staticmethod
    def boundaries(lecture) -> dict:
        start = parse_ts(lecture["start_time"])
        initial_end = start + timedelta(minutes=min(lecture["initial_window_minutes"],
                                                    lecture["duration_minutes"]))
        lecture_end = start + timedelta(minutes=lecture["duration_minutes"])
        final_end = lecture_end + timedelta(minutes=lecture["final_window_minutes"])
        return {"start": start, "initial_end": initial_end, "lecture_end": lecture_end, "final_end": final_end}

    def phase(self, lecture, now: datetime | None = None) -> str:
        if lecture["status"] != "active":
            return PHASE_ENDED
        now = now or self.clock.now()
        b = self.boundaries(lecture)
        if now < b["initial_end"]:
            return PHASE_INITIAL
        if now < b["lecture_end"]:
            return PHASE_IN_PROGRESS
        if now < b["final_end"]:
            return PHASE_FINAL
        return PHASE_ENDED

    # ------------------------------------------------------------ lifecycle
    def start(self, subject: str, lecture_name: str, lecturer: str = "", duration_minutes: int | None = None):
        subject, lecture_name = (subject or "").strip(), (lecture_name or "").strip()
        errors = {}
        if not subject:
            errors["subject"] = "Subject is required."
        if not lecture_name:
            errors["lecture_name"] = "Lecture name is required."
        try:
            duration = int(duration_minutes or self.config["default_duration_minutes"])
            if not 1 <= duration <= 600:
                raise ValueError
        except (TypeError, ValueError):
            errors["duration"] = "Duration must be a whole number of minutes between 1 and 600."
            duration = 0
        if errors:
            raise ValueError(errors)
        with self._lock:
            self.tick()
            if self.db.get_active_lecture() is not None:
                raise ValueError({"lecture": "Another lecture is already running. End it first."})
            now = self.clock.now()
            lid = self.db.create_lecture(subject[:100], lecture_name[:100], (lecturer or "").strip()[:100],
                                         now.strftime("%Y-%m-%d"), fmt_ts(now), duration,
                                         int(self.config["initial_window_minutes"]),
                                         int(self.config["final_window_minutes"]))
            self.db.log(fmt_ts(now), "lecture_started", lecture_id=lid,
                        details=f"{subject} / {lecture_name} ({duration} min)")
            log.info("Lecture %s started", lid)
            return lid

    def active(self):
        """The running lecture (auto-closes it if its final window has passed)."""
        self.tick()
        return self.db.get_active_lecture()

    def tick(self):
        """Close the active lecture once the final window is over."""
        with self._lock:
            lec = self.db.get_active_lecture()
            if lec is None:
                return
            now = self.clock.now()
            if self.phase(lec, now) == PHASE_ENDED:
                end = self.boundaries(lec)["final_end"]
                self._close(lec, min(now, end), "closed", "lecture_closed")

    def end_now(self, lecture_id: int, cancel: bool = False):
        with self._lock:
            lec = self.db.get_lecture(lecture_id)
            if lec is None or lec["status"] != "active":
                return False
            self._close(lec, self.clock.now(), "cancelled" if cancel else "closed",
                        "lecture_cancelled" if cancel else "lecture_ended_manually")
            return True

    def _close(self, lec, end_time, status, event):
        self.db.close_lecture(lec["lecture_id"], fmt_ts(end_time), status)
        if status == "closed":
            self.db.mark_absentees(lec["lecture_id"])
        self.db.log(fmt_ts(self.clock.now()), event, lecture_id=lec["lecture_id"])
        log.info("Lecture %s %s", lec["lecture_id"], status)

    # ------------------------------------------------------------ status
    def status(self, lecture_id: int | None = None) -> dict | None:
        lec = self.db.get_lecture(lecture_id) if lecture_id else self.active()
        if lec is None:
            return None
        if lec["status"] == "active":
            self.tick()
            lec = self.db.get_lecture(lec["lecture_id"])
        now = self.clock.now()
        b = self.boundaries(lec)
        phase = self.phase(lec, now)
        rows = self.db.lecture_attendance(lec["lecture_id"])
        if phase == PHASE_INITIAL:
            remaining, phase_remaining = b["lecture_end"] - now, b["initial_end"] - now
        elif phase == PHASE_IN_PROGRESS:
            remaining, phase_remaining = b["lecture_end"] - now, b["lecture_end"] - now
        elif phase == PHASE_FINAL:
            remaining, phase_remaining = timedelta(0), b["final_end"] - now
        else:
            remaining = phase_remaining = timedelta(0)
        return {
            "lecture_id": lec["lecture_id"],
            "subject": lec["subject"],
            "lecture_name": lec["lecture_name"],
            "lecturer": lec["lecturer"],
            "status": lec["status"],
            "phase": phase,
            "phase_label": PHASE_LABELS[phase],
            "start_time": lec["start_time"],
            "lecture_end": fmt_ts(b["lecture_end"]),
            "final_end": fmt_ts(b["final_end"]),
            "duration_minutes": lec["duration_minutes"],
            "now": fmt_ts(now),
            "remaining_seconds": int(remaining.total_seconds()),
            "remaining": fmt_duration(remaining.total_seconds()),
            "phase_remaining": fmt_duration(phase_remaining.total_seconds()),
            "elapsed": fmt_duration((now - b["start"]).total_seconds()),
            "progress": min(1.0, max(0.0, (now - b["start"]) / (b["final_end"] - b["start"]))),
            "count_initial": sum(1 for r in rows if r["initial_checkin_time"]),
            "count_final": sum(1 for r in rows if r["final_checkin_time"]),
            "count_full": sum(1 for r in rows if r["attendance_value"] == 1.0),
            "students": [
                {"student_id": r["student_id"], "name": r["name"], "roll_number": r["roll_number"],
                 "initial": r["initial_checkin_time"], "final": r["final_checkin_time"],
                 "initial_confidence": r["initial_confidence"], "final_confidence": r["final_confidence"],
                 "value": r["attendance_value"]}
                for r in rows if r["attendance_value"] > 0 or lec["status"] != "active"
            ],
        }
