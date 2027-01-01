"""Two-stage attendance rules and the lecture timer, using a fake clock so
the full one-hour lecture is verified without waiting an hour."""
import pytest

from app.session import PHASE_ENDED, PHASE_FINAL, PHASE_IN_PROGRESS, PHASE_INITIAL


@pytest.fixture
def setup(services):
    db = services.db
    a = db.add_student("Ali Mohammad Imam", "2430077", "2026-01-01 08:00:00")
    b = db.add_student("Bina Roy", "2430078", "2026-01-01 08:00:00")
    c = db.add_student("Chen Wu", "2430079", "2026-01-01 08:00:00")
    lid = services.lectures.start("CVPR", "Lecture 1", "Dr. X", 60)
    return services, lid, a, b, c


def value(services, lid, sid):
    row = services.db.get_attendance(lid, sid)
    return None if row is None else row["attendance_value"]


def test_initial_checkin_sets_half(setup, clock):
    s, lid, a, *_ = setup
    clock.advance(minutes=2)
    res = s.attendance.check_in(lid, a, 0.83)
    assert res.outcome == "recorded_initial" and res.value == 0.5
    row = s.db.get_attendance(lid, a)
    assert row["attendance_value"] == 0.5
    assert row["initial_checkin_time"] == "2026-01-05 09:02:00"
    assert row["initial_confidence"] == pytest.approx(0.83)
    assert row["final_checkin_time"] is None
    lec = s.db.get_lecture(lid)
    assert lec["date"] == "2026-01-05"


def test_no_duplicate_initial_records(setup, clock):
    s, lid, a, *_ = setup
    for i in range(20):
        clock.advance(seconds=10)
        s.attendance.check_in(lid, a, 0.8)
    rows = [r for r in s.db.lecture_attendance(lid) if r["student_id"] == a]
    assert len(rows) == 1 and rows[0]["attendance_value"] == 0.5
    assert rows[0]["initial_checkin_time"] == "2026-01-05 09:00:10"
    events = [e for e in s.db.recent_events(lid, 100) if e["event"] == "initial_checkin"]
    assert len(events) == 1


def test_timer_and_phases_exactly_one_hour(setup, clock):
    s, lid, *_ = setup
    st = s.lectures.status(lid)
    assert st["phase"] == PHASE_INITIAL and st["remaining"] == "01:00:00"
    clock.advance(minutes=14, seconds=59)
    assert s.lectures.status(lid)["phase"] == PHASE_INITIAL
    clock.advance(seconds=1)
    assert s.lectures.status(lid)["phase"] == PHASE_IN_PROGRESS
    clock.advance(minutes=44, seconds=59)
    st = s.lectures.status(lid)
    assert st["phase"] == PHASE_IN_PROGRESS and st["remaining"] == "00:00:01"
    clock.advance(seconds=1)
    st = s.lectures.status(lid)
    assert st["phase"] == PHASE_FINAL and st["remaining"] == "00:00:00"
    assert st["phase_remaining"] == "00:10:00"
    clock.advance(minutes=10)
    st = s.lectures.status(lid)
    assert st["phase"] == PHASE_ENDED and st["status"] == "closed"
    assert s.db.get_lecture(lid)["end_time"] == "2026-01-05 10:10:00"


def test_midlecture_recognition_does_not_record(setup, clock):
    s, lid, a, b, _ = setup
    s.attendance.check_in(lid, a, 0.8)
    clock.advance(minutes=30)
    res = s.attendance.check_in(lid, a, 0.8)
    assert res.outcome == "not_open" and value(s, lid, a) == 0.5
    res = s.attendance.check_in(lid, b, 0.8)
    assert res.outcome == "not_open" and value(s, lid, b) is None


def test_full_two_stage_flow(setup, clock):
    s, lid, a, b, c = setup
    clock.advance(minutes=1)
    s.attendance.check_in(lid, a, 0.81)
    s.attendance.check_in(lid, b, 0.77)
    assert value(s, lid, a) == value(s, lid, b) == 0.5
    clock.advance(minutes=59)
    assert s.lectures.status(lid)["phase"] == PHASE_FINAL
    assert value(s, lid, a) == 0.5
    res = s.attendance.check_in(lid, a, 0.79)
    assert res.outcome == "recorded_full"
    row = s.db.get_attendance(lid, a)
    assert row["attendance_value"] == 1.0
    assert row["final_checkin_time"] == "2026-01-05 10:00:00"
    assert row["final_confidence"] == pytest.approx(0.79)
    assert s.attendance.check_in(lid, a, 0.9).outcome == "already_final"
    clock.advance(minutes=11)
    s.lectures.tick()
    assert value(s, lid, a) == 1.0
    assert value(s, lid, b) == 0.5
    assert value(s, lid, c) == 0.0
    assert s.attendance.check_in(lid, b, 0.9).outcome == "not_open"


def test_final_only_gives_half(setup, clock):
    s, lid, a, *_ = setup
    clock.advance(minutes=61)
    res = s.attendance.check_in(lid, a, 0.7)
    assert res.outcome == "recorded_final_only" and value(s, lid, a) == 0.5
    row = s.db.get_attendance(lid, a)
    assert row["initial_checkin_time"] is None and row["final_checkin_time"] is not None


def test_late_checkin_option(setup, clock, config):
    s, lid, a, *_ = setup
    config.update({"allow_late_initial_checkin": True})
    clock.advance(minutes=40)
    assert s.attendance.check_in(lid, a, 0.7).outcome == "recorded_initial"


def test_manual_end_marks_absent(setup, clock):
    s, lid, a, b, c = setup
    s.attendance.check_in(lid, a, 0.8)
    clock.advance(minutes=20)
    assert s.lectures.end_now(lid)
    assert [value(s, lid, x) for x in (a, b, c)] == [0.5, 0.0, 0.0]
    assert s.db.get_lecture(lid)["status"] == "closed"


def test_cannot_start_two_lectures_and_validation(setup):
    s, *_ = setup
    with pytest.raises(ValueError):
        s.lectures.start("CVPR", "Lecture 2", "", 60)
    with pytest.raises(ValueError):
        s.lectures.start("", "", "", "abc")


def test_status_lists_checked_in_students(setup, clock):
    s, lid, a, b, _ = setup
    s.attendance.check_in(lid, a, 0.8)
    st = s.lectures.status(lid)
    assert st["count_initial"] == 1 and [x["roll_number"] for x in st["students"]] == ["2430077"]
