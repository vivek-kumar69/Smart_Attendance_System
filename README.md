# Smart Attendance System

**Local, webcam-based attendance using facial recognition.** A collaborative Computer Vision and Pattern Recognition academic project built with Python, OpenCV, YuNet, SFace, Flask and SQLite.

The application runs on the lecturer’s computer. It does not require a cloud API or hosted database.

## Features

- Student registration and guided webcam face enrollment.
- YuNet face detection and SFace 128-dimensional facial embeddings.
- Face alignment and enrollment quality checks (sharpness, brightness, size and sample diversity).
- Open-set recognition: unknown or ambiguous faces are rejected rather than assigned to the nearest enrolled student.
- IoU-based face tracking and temporal consistency checks across frames.
- Two-stage attendance: initial check-in (0.5) and final check-in (another 0.5).
- Student and lecture management, attendance filters, CSV exports and local SQLite backups.
- Optional basic head-movement liveness check. This is not a robust anti-spoofing control.
- Local storage of student records, face embeddings and face crops.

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
Webcam -> YuNet face detection -> face alignment -> SFace embedding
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

# Hosted deployment (browser webcam)

The hosted mode is intended for a controlled academic demo or pilot. It changes camera input from a webcam attached to the Python host to the authenticated operator's browser camera. The browser captures a JPEG frame, sends it to Flask over HTTPS, and receives the annotated frame from the existing YuNet/SFace recognition pipeline. Attendance matching and database writes remain server-side.

## Deploy with Render

1. Merge the online-camera deployment changes into the repository's `main` branch.
2. Sign in to [Render](https://render.com/), choose **New → Blueprint**, and connect this GitHub repository. Render reads the root `render.yaml` and provisions the Python web service and a 1 GB persistent disk in Singapore.
3. Before creating the service, provide the three secret environment values requested by the Blueprint:
   - `SA_ADMIN_USERNAME`: choose a non-default administrator name.
   - `SA_ADMIN_PASSWORD`: use a unique password with at least 16 characters.
   - `SA_SECRET_KEY`: generate a separate random key, for example with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
4. Create the Blueprint and wait for the build and deploy to finish. The build installs the Python dependencies and downloads the checked YuNet and SFace model files. Render assigns the public `https://….onrender.com` address.
5. Open that HTTPS address, sign in, create a student record, and enroll face samples. For a live lecture, open its page and click **Enable camera**; allow browser camera access. Keep that tab open while taking attendance.

The manifest chooses Render's Standard compute plan (1 CPU / 2 GB RAM) and a 1 GB persistent disk. The disk is mounted at `/var/data`; the app stores its SQLite database, settings, backups, and enrolled face images there. Model files are downloaded during each build and are not stored on the data disk. Render persistent disks require a paid service and a disk-backed service runs as a single instance; this project uses SQLite and is not configured for horizontal scaling.

## Environment settings

The Blueprint sets these non-secret values:

| Variable | Value | Purpose |
|---|---|---|
| `SA_BROWSER_CAMERA` | `1` | Use frames sent from the browser; do not open a webcam on the cloud host. |
| `SA_REQUIRE_AUTH` | `1` | Require administrator sign-in for all application pages and APIs. |
| `SA_DATA_DIR` | `/var/data` | Keep app data on the persistent disk. |

The three administrator values are entered as secret Blueprint values and are never committed to Git.

## Important operating and privacy notes

- This is a **single-administrator** setup, not a multi-user institutional system. There are no lecturer/student roles, MFA, SSO, or per-course permissions. Do not publish the URL for unrestricted use.
- The signed-in operator's browser camera is used for attendance and enrollment. A cloud server cannot access a visitor's physical webcam directly. Camera access requires a secure HTTPS origin and explicit browser permission.
- Camera frames are sent to the hosted server for processing. Enrollment stores face embeddings and aligned face crops; automatic dataset updates can also add a face sample after a confident match. These are biometric data. Obtain informed consent and institutional approval before enrolling real students, limit access to trusted operators, and delete biometric samples when they are no longer required.
- The optional head-movement liveness check is basic and is **not** robust anti-spoofing. Recognition may be wrong; review attendance records and provide a correction process rather than relying on facial recognition alone for consequential decisions.
- Keep regular database backups. A persistent disk protects data across restarts/redeploys, but it is not a substitute for tested off-site backups.
- Do not use a free ephemeral web service for real attendance records: files written to its local filesystem can be lost on restarts, redeploys, or idle spin-downs.

For the local desktop workflow, leave `SA_BROWSER_CAMERA` and `SA_REQUIRE_AUTH` unset. The existing `start.bat` / `start.sh` workflow continues to use a webcam attached to the computer running the app.

## Privacy and responsible use

Facial photographs and facial embeddings are sensitive biometric information. Obtain informed consent, restrict access to the computer and local data directory, and delete biometric information when it is no longer needed. This repository intentionally excludes runtime databases, face images, backups, and local settings. **Never commit them.**

The optional liveness feature is basic head-movement checking; it should not be treated as a reliable anti-spoofing or identity-verification system. Face recognition can make mistakes and should not be the sole basis for consequential decisions. Local desktop mode (the default) assumes one trusted operator and does not enable login. Hosted browser-camera mode enables a single administrator login, but does not provide lecturer/student roles, MFA, SSO or institution-level access controls. Do not expose the hosted URL for unrestricted use.

## License

No license has been added for the project source code. Unless the contributors add one, the source remains subject to applicable copyright; contact all project contributors before reuse or redistribution.
