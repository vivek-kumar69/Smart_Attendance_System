"""Web layer (Flask): HTML pages, JSON API, MJPEG video stream, CSV export."""
from __future__ import annotations

import csv
import io
import os
import secrets
import sqlite3
from datetime import datetime
from urllib.parse import urlparse

import cv2

from flask import (Response, abort, current_app, flash, jsonify, redirect, render_template, request,
                   send_file, send_from_directory, session, url_for)

from ..utils import clean_text, decode_image, fmt_ts, validate_student


def sa():
    return current_app.extensions["sa"]


def register(app):
    # ------------------------------------------------------------ authentication
    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok"), 200

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if not app.config["SA_REQUIRE_AUTH"]:
            return redirect(url_for("dashboard"))
        if session.get("sa_authenticated"):
            return redirect(url_for("dashboard"))
        error = None
        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            expected_user = os.environ.get("SA_ADMIN_USERNAME", "")
            expected_password = os.environ.get("SA_ADMIN_PASSWORD", "")
            if (secrets.compare_digest(username, expected_user) and
                    secrets.compare_digest(password, expected_password)):
                session.clear()
                session["sa_authenticated"] = True
                session.permanent = True
                target = request.form.get("next", "/")
                parsed = urlparse(target)
                if not target.startswith("/") or target.startswith("//") or parsed.netloc:
                    target = "/"
                return redirect(target)
            error = "Incorrect username or password."
        return render_template("login.html", error=error)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login") if app.config["SA_REQUIRE_AUTH"] else url_for("dashboard"))

    @app.before_request
    def require_login():
        if not app.config["SA_REQUIRE_AUTH"] or request.endpoint in ("login", "healthz", "static"):
            return None
        if session.get("sa_authenticated"):
            return None
        if request.path.startswith("/api/"):
            return jsonify(error="Authentication required."), 401
        return redirect(url_for("login", next=request.full_path))

    # ------------------------------------------------------------ safety
    @app.before_request
    def same_origin_only():
        """Basic CSRF protection: state-changing requests must come from this app."""
        if request.method in ("POST", "PUT", "DELETE"):
            origin = request.headers.get("Origin") or request.headers.get("Referer")
            if origin and urlparse(origin).netloc != request.host:
                abort(403)

    @app.errorhandler(404)
    def not_found(_):
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(413)
    def too_large(_):
        return render_template("error.html", code=413, message="Upload too large (max 20 MB)."), 413

    @app.errorhandler(500)
    def server_error(_):
        return render_template("error.html", code=500,
                               message="Unexpected error - see the console log for details."), 500

    @app.context_processor
    def inject():
        s = sa()
        return {"active_lecture": s.db.get_active_lecture(), "engine_mode": s.engine.mode,
                "auth_enabled": current_app.config["SA_REQUIRE_AUTH"],
                "config_browser_camera": current_app.config["SA_BROWSER_CAMERA"]}

    # ------------------------------------------------------------ dashboard
    @app.get("/")
    def dashboard():
        s = sa()
        s.lectures.tick()
        return render_template("dashboard.html", stats=s.db.stats(), lectures=s.db.list_lectures(limit=5),
                               camera=s.camera, gallery=s.dataset.gallery)

    # ------------------------------------------------------------ lectures
    @app.get("/lecture/new")
    def lecture_new():
        s = sa()
        return render_template("lecture_new.html", cfg=s.config.as_dict(), subjects=s.db.subjects(),
                               errors={}, form={})

    @app.post("/lecture/start")
    def lecture_start():
        s = sa()
        form = request.form
        try:
            lid = s.lectures.start(form.get("subject"), form.get("lecture_name"), form.get("lecturer"),
                                   form.get("duration") or None)
        except ValueError as exc:
            errors = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {"lecture": str(exc)}
            return render_template("lecture_new.html", cfg=s.config.as_dict(), subjects=s.db.subjects(),
                                   errors=errors, form=form), 400
        s.engine.stop()
        s.engine.start_lecture(lid)
        return redirect(url_for("lecture_live", lecture_id=lid))

    @app.get("/lecture/<int:lecture_id>")
    def lecture_live(lecture_id):
        s = sa()
        lec = s.db.get_lecture(lecture_id)
        if lec is None:
            abort(404)
        if lec["status"] == "active" and s.engine.lecture_id != lecture_id:
            s.engine.stop()
            s.engine.start_lecture(lecture_id)
        return render_template("lecture_live.html", lecture=lec, status=s.lectures.status(lecture_id),
                               browser_camera=current_app.config["SA_BROWSER_CAMERA"])

    @app.post("/lecture/<int:lecture_id>/end")
    def lecture_end(lecture_id):
        s = sa()
        cancel = request.form.get("cancel") == "1"
        if s.lectures.end_now(lecture_id, cancel=cancel):
            flash("Lecture cancelled." if cancel else "Lecture ended. Students without a check-in were marked absent.")
        if s.engine.lecture_id == lecture_id:
            s.engine.stop()
        return redirect(url_for("lecture_live", lecture_id=lecture_id))

    @app.get("/lectures")
    def lecture_history():
        s = sa()
        s.lectures.tick()
        return render_template("lectures.html", lectures=s.db.list_lectures())

    # ------------------------------------------------------------ enrollment
    @app.get("/enroll")
    def enroll():
        return render_template("enroll.html", errors={}, form={})

    @app.post("/enroll")
    def enroll_post():
        s = sa()
        f = request.form
        errors = validate_student(f.get("name"), f.get("roll_number"))
        if not errors and s.db.get_student_by_roll(f.get("roll_number")):
            errors["roll_number"] = "A student with this roll number already exists."
        if errors:
            return render_template("enroll.html", errors=errors, form=f), 400
        try:
            sid = s.db.add_student(f["name"], f["roll_number"], fmt_ts(s.clock.now()),
                                   clean_text(f.get("department"), 100), clean_text(f.get("email"), 100),
                                   clean_text(f.get("notes"), 500))
        except sqlite3.IntegrityError:
            return render_template("enroll.html", errors={"roll_number": "Roll number already exists."},
                                   form=f), 400
        return redirect(url_for("enroll_capture", student_id=sid))

    @app.get("/enroll/<int:student_id>/capture")
    def enroll_capture(student_id):
        s = sa()
        st = s.db.get_student(student_id)
        if st is None:
            abort(404)
        return render_template("enroll_capture.html", student=st, cfg=s.config.as_dict(),
                               samples=s.db.count_embeddings(student_id),
                               browser_camera=current_app.config["SA_BROWSER_CAMERA"])

    # ------------------------------------------------------------ students
    @app.get("/students")
    def students():
        return render_template("students.html", students=sa().db.list_students())

    @app.get("/students/<int:student_id>")
    def student_detail(student_id):
        s = sa()
        st = s.db.get_student(student_id)
        if st is None:
            abort(404)
        return render_template("student_detail.html", student=st, samples=s.db.list_embeddings(student_id),
                               history=s.db.report(student_id=student_id), cfg=s.config.as_dict(), errors={})

    @app.post("/students/<int:student_id>/edit")
    def student_edit(student_id):
        s = sa()
        st = s.db.get_student(student_id)
        if st is None:
            abort(404)
        f = request.form
        errors = validate_student(f.get("name"), f.get("roll_number"))
        other = s.db.get_student_by_roll(f.get("roll_number") or "")
        if not errors and other and other["student_id"] != student_id:
            errors["roll_number"] = "Another student has this roll number."
        if errors:
            for msg in errors.values():
                flash(msg, "error")
            return redirect(url_for("student_detail", student_id=student_id))
        s.db.update_student(student_id, name=f["name"].strip(), roll_number=f["roll_number"].strip(),
                            department=clean_text(f.get("department"), 100),
                            email=clean_text(f.get("email"), 100), notes=clean_text(f.get("notes"), 500),
                            active=1 if f.get("active") else 0)
        s.dataset.reload()
        flash("Student updated.")
        return redirect(url_for("student_detail", student_id=student_id))

    @app.post("/students/<int:student_id>/upload")
    def student_upload(student_id):
        s = sa()
        if s.db.get_student(student_id) is None:
            abort(404)
        files = request.files.getlist("photos")
        added, problems = 0, []
        for fs in files[:30]:
            img = decode_image(fs.read())
            if img is None:
                problems.append(f"{fs.filename}: not a valid image")
                continue
            scale = 960 / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale)
            ok, msg = s.engine.enroller.enroll_image(student_id, s.pipeline.observe(img))
            if ok:
                added += 1
            else:
                problems.append(f"{fs.filename}: {msg}")
        flash(f"Added {added} sample(s) from photos.")
        for p in problems:
            flash(p, "error")
        return redirect(request.form.get("next") or url_for("student_detail", student_id=student_id))

    @app.post("/samples/<int:embedding_id>/delete")
    def sample_delete(embedding_id):
        s = sa()
        row = s.db.get_embedding(embedding_id)
        if row is None:
            abort(404)
        s.dataset.delete_sample(embedding_id)
        flash("Sample removed.")
        return redirect(url_for("student_detail", student_id=row["student_id"]))

    @app.post("/students/<int:student_id>/delete-biometrics")
    def student_delete_biometrics(student_id):
        s = sa()
        if s.db.get_student(student_id) is None:
            abort(404)
        s.dataset.delete_biometrics(student_id)
        flash("All face data for this student was deleted. Attendance history was kept.")
        return redirect(url_for("student_detail", student_id=student_id))

    @app.post("/students/<int:student_id>/delete")
    def student_delete(student_id):
        s = sa()
        if s.db.get_student(student_id) is None:
            abort(404)
        if s.engine.enrollment and s.engine.enrollment.student_id == student_id:
            s.engine.stop()
        s.dataset.delete_student(student_id)
        flash("Student and all associated data deleted.")
        return redirect(url_for("students"))

    @app.get("/faces/<int:student_id>/<path:name>")
    def face_image(student_id, name):
        return send_from_directory(sa().config.faces_dir / str(student_id), name)

    # ------------------------------------------------------------ reports
    def _report_rows():
        a = request.args
        return sa().db.report(student_id=a.get("student_id", type=int), subject=a.get("subject") or None,
                              date_from=a.get("date_from") or None, date_to=a.get("date_to") or None,
                              lecture_id=a.get("lecture_id", type=int))

    @app.get("/records")
    def records():
        s = sa()
        rows = _report_rows()
        total = len(rows)
        summary = {"total": total, "full": sum(r["attendance_value"] == 1.0 for r in rows),
                   "half": sum(r["attendance_value"] == 0.5 for r in rows),
                   "absent": sum(r["attendance_value"] == 0.0 for r in rows),
                   "rate": (sum(r["attendance_value"] for r in rows) / total * 100) if total else 0}
        return render_template("records.html", rows=rows, students=s.db.list_students(),
                               subjects=s.db.subjects(), lectures=s.db.list_lectures(), args=request.args,
                               summary=summary)

    @app.get("/records.csv")
    def records_csv():
        rows = _report_rows()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["lecture_id", "subject", "lecture", "date", "student_id", "name", "roll_number",
                    "initial_checkin_time", "initial_confidence", "final_checkin_time", "final_confidence",
                    "attendance_value"])
        for r in rows:
            w.writerow([r["lecture_id"], r["subject"], r["lecture_name"], r["date"], r["student_id"], r["name"],
                        r["roll_number"], r["initial_checkin_time"] or "", r["initial_confidence"] or "",
                        r["final_checkin_time"] or "", r["final_confidence"] or "", r["attendance_value"]])
        name = f"attendance_{datetime.now():%Y%m%d_%H%M%S}.csv"
        return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename={name}"})

    # ------------------------------------------------------------ settings & backup
    @app.get("/settings")
    def settings():
        s = sa()
        return render_template("settings.html", cfg=s.config.as_dict(), errors={}, camera=s.camera,
                               integrity=s.db.integrity_ok())

    @app.post("/settings")
    def settings_post():
        s = sa()
        data = dict(request.form)
        for key in ("allow_late_initial_checkin", "auto_update_enabled", "liveness_enabled"):
            data[key] = key in request.form
        old_source = s.config["camera_source"]
        errors = s.config.update(data)
        if errors:
            return render_template("settings.html", cfg={**s.config.as_dict(), **request.form}, errors=errors,
                                   camera=s.camera, integrity=s.db.integrity_ok()), 400
        if s.config["camera_source"] != old_source:
            s.camera.restart()
        flash("Settings saved.")
        return redirect(url_for("settings"))

    @app.get("/backup/database")
    def backup_database():
        s = sa()
        dest = s.config.backups_dir / f"attendance_backup_{datetime.now():%Y%m%d_%H%M%S}.db"
        s.db.backup_to(dest)
        return send_file(dest, as_attachment=True, download_name=dest.name)

    @app.get("/export/students.csv")
    def export_students():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["student_id", "roll_number", "name", "department", "email", "enrollment_date", "active",
                    "face_samples"])
        for r in sa().db.list_students():
            w.writerow([r["student_id"], r["roll_number"], r["name"], r["department"], r["email"],
                        r["enrollment_date"], r["active"], r["sample_count"]])
        return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=students.csv"})

    # ------------------------------------------------------------ JSON API
    @app.get("/api/status")
    def api_status():
        s = sa()
        data = s.engine.summary()
        lid = request.args.get("lecture_id", type=int) or data.get("lecture_id")
        data["lecture"] = s.lectures.status(lid) if lid else None
        if data["enrollment"]:
            data["enrollment"]["total_samples"] = s.db.count_embeddings(data["enrollment"]["student_id"])
        return jsonify(data)

    @app.post("/api/enroll/<int:student_id>/start")
    def api_enroll_start(student_id):
        s = sa()
        if s.db.get_student(student_id) is None:
            return jsonify(error="Student not found"), 404
        if s.engine.mode == "lecture":
            return jsonify(error="A lecture is running - end it before enrolling students."), 409
        try:
            s.engine.stop()
            target = request.json.get("target") if request.is_json else None
            session = s.engine.start_enrollment(student_id, target)
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 409
        return jsonify(session.as_dict())

    @app.post("/api/engine/stop")
    def api_engine_stop():
        s = sa()
        if s.engine.mode != "lecture":
            s.engine.stop()
        return jsonify(mode=s.engine.mode)

    @app.post("/api/browser-frame")
    def api_browser_frame():
        if not current_app.config["SA_BROWSER_CAMERA"]:
            abort(404)
        engine = sa().engine
        if engine.mode not in ("lecture", "enroll"):
            return jsonify(error="Start a lecture or enrollment session first."), 409
        if not request.mimetype or request.mimetype.lower() != "image/jpeg":
            return jsonify(error="Send one JPEG camera frame."), 415
        frame = decode_image(request.get_data(cache=False))
        if frame is None:
            return jsonify(error="The uploaded frame is not a valid image."), 400
        height, width = frame.shape[:2]
        if height * width > 1920 * 1080:
            return jsonify(error="Camera frame is too large; use a resolution no higher than 1920x1080."), 413
        if max(height, width) > 960:
            scale = 960 / max(height, width)
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        try:
            processed = engine.process_browser_frame(frame)
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 409
        return Response(processed, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/video_feed")
    def video_feed():
        engine = sa().engine

        def stream():
            last = -1
            while True:
                jpeg, last = engine.wait_jpeg(last, timeout=1.0)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                       + jpeg + b"\r\n")

        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/snapshot.jpg")
    def snapshot():
        return Response(sa().engine.latest_jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
