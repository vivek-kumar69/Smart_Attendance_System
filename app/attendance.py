"""Attendance rules and lecture-session management.

Timeline of one lecture (S = start, D = duration, I = initial window,
F = final window; defaults D = 60 min, I = 15 min, F = 10 min):

    S ───── I ─────────────────────── S+D ───── F ───── S+D+F
    |  INITIAL  |      IN PROGRESS      |   FINAL   | -> CLOSED
    0.0 -> 0.5     (recognised, shown,     0.5 -> 1.0
                    but not re-recorded)   (0.0 -> 0.5 if the student
                                            missed the first check)

* First check-in (INITIAL):  creates the row with value 0.5.
* Second check-in (FINAL):   0.5 -> 1.0 only for students who have the
  first check-in. A student seen only at the end gets 0.5 with just a
  final timestamp ("attended one stage").
* Nothing ever converts 0.5 to 1.0 automatically.
* At close, every active student without a row gets an explicit 0.0.
"""
from __future__ import annotations

from dataclasses import dataclass

from .session import PHASE_FINAL, PHASE_IN_PROGRESS, PHASE_INITIAL
from .utils import fmt_ts


@dataclass
class CheckInResult:
    outcome: str          # recorded_initial | recorded_full | recorded_final_only |
                          # already_initial | already_final | not_open
    message: str
    value: float | None = None

    @property
    def recorded(self) -> bool:
        return self.outcome.startswith("recorded")


class AttendanceService:
    """Applies the two-stage attendance rules to a recognised student."""

    def __init__(self, db, config, lectures):
        self.db = db
        self.config = config
        self.lectures = lectures

    def check_in(self, lecture_id: int, student_id: int, similarity: float) -> CheckInResult:
        # share the session lock so a check-in cannot race the lecture closing
        with self.lectures._lock:
            lec = self.db.get_lecture(lecture_id)
            if lec is None:
                return CheckInResult("not_open", "Lecture not found")
            now = self.lectures.clock.now()
            phase = self.lectures.phase(lec, now)
            ts = fmt_ts(now)
            conf = round(float(similarity), 4)

            allow_initial = phase == PHASE_INITIAL or (
                phase == PHASE_IN_PROGRESS and self.config["allow_late_initial_checkin"])
            if allow_initial:
                if self.db.record_initial(lecture_id, student_id, ts, conf):
                    self.db.log(ts, "initial_checkin", lecture_id, student_id, f"similarity={conf}")
                    return CheckInResult("recorded_initial", "First attendance ✓ (0.5)", 0.5)
                return CheckInResult("already_initial", "First attendance already recorded", 0.5)

            if phase == PHASE_FINAL:
                outcome = self.db.record_final(lecture_id, student_id, ts, conf)
                if outcome == "full":
                    self.db.log(ts, "final_checkin", lecture_id, student_id, f"similarity={conf} value=1.0")
                    return CheckInResult("recorded_full", "Final attendance ✓ (1.0)", 1.0)
                if outcome == "final_only":
                    self.db.log(ts, "final_checkin", lecture_id, student_id, f"similarity={conf} value=0.5")
                    return CheckInResult("recorded_final_only", "Final attendance ✓ (no first check: 0.5)", 0.5)
                row = self.db.get_attendance(lecture_id, student_id)
                return CheckInResult("already_final", "Final attendance already recorded",
                                     row["attendance_value"] if row else None)

            row = self.db.get_attendance(lecture_id, student_id)
            if phase == PHASE_IN_PROGRESS:
                msg = "Checked in (0.5) - final check opens at lecture end" if row else \
                    "Missed first check - come back for final check"
                return CheckInResult("not_open", msg, row["attendance_value"] if row else 0.0)
            return CheckInResult("not_open", "Lecture ended", row["attendance_value"] if row else 0.0)

