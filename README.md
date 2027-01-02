# Smart Attendance System

**Webcam-based attendance using facial recognition.** A collaborative Computer Vision and Pattern Recognition academic project built with Python, OpenCV, YuNet, SFace, Flask and SQLite.

The project supports a local desktop workflow using a webcam attached to the lecturer’s computer, plus an authenticated hosted-demo mode that uses the signed-in operator’s browser webcam. Recognition and attendance matching run in the Python application using the included YuNet/SFace pipeline.

## Features

- Student registration and guided webcam face enrollment (local webcam or hosted operator-browser camera).
- YuNet face detection and SFace 128-dimensional facial embeddings.
- Face alignment and enrollment quality checks (sharpness, brightness, size and sample diversity).
- Open-set recognition: unknown or ambiguous faces are rejected rather than assigned to the nearest enrolled student.
- IoU-based face tracking and temporal consistency checks across frames.
- Two-stage attendance: initial check-in (0.5) and final check-in (another 0.5).
- Student and lecture management, attendance filters, CSV exports and local SQLite backups.
- Optional basic head-movement liveness check. This is not a robust anti-spoofing control.
- Local storage of student records, face embeddings and face crops.

## Live hosted demo

The free Render demo is available at [https://smart-attendance-system-m8qv.onrender.com/](https://smart-attendance-system-m8qv.onrender.com/). It may sleep after inactivity, and its free-tier filesystem is temporary. Use sample data only; do not rely on it for retained or official attendance records. See [DEPLOYMENT.md](DEPLOYMENT.md) for setup and limitations.

The hosted mode is currently operated by one signed-in administrator using that administrator’s browser camera. It does **not** yet provide independent student check-ins from each student’s own device.

## Technology stack

Python 3.10–3.13 (Python 3.12 recommended), OpenCV, YuNet, SFace, ONNX, NumPy, Flask, Waitress, SQLite, HTML, CSS, JavaScript and pytest.

## Quick start — Windows

1. Install 64-bit [Python 3.12](https://www.python.org/downloads/) and enable **Add Python to PATH**.
2. Download or clone this repository.
3. Double-click `start.bat`, or run this in PowerShell from the project folder:

   ```powershell
   .\start.bat
   ```

4. On first launch, the script creates `.venv`, installs `requirements.txt`, downloads the YuNet and SFace ONNX models, and verifies their SHA-256 checksums.
5. Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/). Stop the server with **Ctrl+C**.

An internet connection is required on first launch for package and model downloads. Recognition and attendance processing then run locally.

### Manual setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_models.py
python run.py
```

### Linux / macOS

```bash
bash start.sh
```

### Useful options

```text
python run.py --camera 1              # select another webcam
python run.py --port 8080 --no-browser
python run.py --data-dir ./local_data # store local records elsewhere
```

## How attendance works

The first check-in is accepted during the configured initial window and records 0.5. At the end of the lecture duration, a final window opens; students recognised again receive another 0.5. Students seen in only one window receive 0.5. Students never recognised receive 0.0 when the lecture closes. Window lengths can be adjusted in Settings.

## Architecture

```text
Local webcam or signed-in browser camera -> YuNet face detection -> face alignment -> SFace embedding
       -> cosine-similarity matching / unknown rejection
       -> IoU tracking + temporal voting
       -> attendance rules -> SQLite -> Flask dashboard / CSV
```

## Project structure

```text
app/       application services, computer-vision pipeline and Flask web UI
models/    pretrained ONNX models downloaded on first launch
scripts/   model downloader and evaluation utility
tests/     deterministic unit tests (no real-person image fixtures)
data/      runtime database, settings and biometric images (not committed)
```

## Tests

Run the included deterministic unit tests with `python -m pytest -v`. They cover attendance stages and timing, database constraints and relationships, vector matching, ambiguity rejection, tracking, and liveness logic. The original real-photo end-to-end integration tests and their face-image fixtures are not included in this public package. Model files must be downloaded before tests that build the full vision services.

## Model notices

The application uses OpenCV Zoo YuNet and SFace ONNX models. They are downloaded by `scripts/download_models.py` and validated against fixed SHA-256 checksums. See [MODEL_NOTICES.md](MODEL_NOTICES.md) for upstream links and checksums. Review current upstream model cards and terms before commercial deployment or redistribution.

# Free hosted demo (browser webcam)

This repo includes a Render Blueprint configured for a zero-cost demo deployment. Follow [DEPLOYMENT.md](DEPLOYMENT.md) for setup, required admin secrets, and the limitations of Render's free service. **Free-tier storage is temporary and will lose the SQLite database and biometric files after restarts, redeploys, or idle spin-downs. Do not use it for official attendance or retained student data.**

## Privacy and responsible use

Facial photographs and facial embeddings are sensitive biometric information. Obtain informed consent, restrict access to the computer and local data directory, and delete biometric information when it is no longer needed. This repository intentionally excludes runtime databases, face images, backups, and local settings. **Never commit them.**

The optional liveness feature is basic head-movement checking; it should not be treated as a reliable anti-spoofing or identity-verification system. Face recognition can make mistakes and should not be the sole basis for consequential decisions. Local desktop mode (the default) assumes one trusted operator and does not enable login. Hosted browser-camera mode enables a single administrator login, but does not provide lecturer/student roles, MFA, SSO or institution-level access controls. Do not expose the hosted URL for unrestricted use.

## License

No license has been added for the project source code. Unless the contributors add one, the source remains subject to applicable copyright; contact all project contributors before reuse or redistribution.
