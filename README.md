# Smart Attendance System

**Face-recognition lecture attendance that runs locally on a normal computer with a webcam.**  
Computer Vision & Pattern Recognition academic project.

No cloud APIs or hosted database are required. Face detection and recognition run locally using OpenCV, while student, lecture, attendance, and biometric data remain on the local machine.

## Features

- Student registration with guided webcam face enrollment.
- YuNet face detection and SFace 128-dimensional facial embeddings.
- Face alignment, image-quality checks, and near-duplicate sample rejection.
- Open-set face matching: unknown or ambiguous faces are rejected rather than assigned to the nearest student.
- IoU-based tracking and temporal consistency checks across multiple frames.
- Two-stage attendance: initial check-in (0.5) and final check-in (another 0.5).
- Student and lecture management, searchable attendance records, CSV export, and local database backup.
- Optional basic head-movement liveness check. This is not a secure anti-spoofing system.
- Local SQLite storage and a browser-based Flask dashboard.

## Technology stack

Python 3.10–3.13 (3.12 recommended), OpenCV, YuNet, SFace, ONNX, NumPy, Flask, Waitress, SQLite, HTML, CSS, JavaScript, and pytest.

## Quick start — Windows

1. Install 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/) and enable **Add Python to PATH**.
2. Download or clone this repository.
3. Open the project folder and double-click `start.bat`, or run it from PowerShell:

   ```powershell
   .\start.bat
   ```

4. On first launch, the script creates `.venv`, installs `requirements.txt`, downloads the YuNet and SFace model files, and verifies their SHA-256 checksums.
5. Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/). Stop the server with **Ctrl+C**.

First launch requires internet access to install packages and download pretrained models. After setup, processing runs locally.

### Manual setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_models.py
python run.py
```

### Other operating systems

On Linux or macOS, run:

```bash
bash start.sh
```

### Useful options

```text
python run.py --camera 1              # use another webcam
python run.py --camera tests/assets   # image-folder demo (if supported by camera backend)
python run.py --port 8080 --no-browser
python run.py --data-dir ./local_data
```

Run automated tests with:

```bash
python -m pytest -v
```

## How attendance works

The default lecture flow records an initial check-in during the configured opening window (0.5). At the end of the lecture, a final check-in window opens; students recognised again receive the remaining 0.5. A student seen in only one of the two windows receives 0.5; a student never recognised receives 0.0 when the lecture is closed. These timings can be changed in Settings.

## Project structure

```text
.
├── app/                  # application services, vision pipeline, Flask web UI
├── docs/screenshots/     # cleared application screenshot(s)
├── models/               # model files downloaded at first launch
├── scripts/              # model downloader and evaluation utilities
├── tests/                # automated tests and test fixtures
├── data/                 # runtime database, face images and settings (not committed)
├── requirements.txt
├── run.py
├── start.bat
├── start.sh
└── README.md
```

## Pretrained model notices

The project uses OpenCV Zoo YuNet and SFace ONNX models. They are fetched by `scripts/download_models.py` and validated using fixed SHA-256 checksums. See [MODEL_NOTICES.md](MODEL_NOTICES.md) for upstream links, license notices, and digests. Review current upstream model cards and terms before commercial deployment or redistribution.

## Privacy and responsible use

Facial photographs and facial embeddings are sensitive biometric information. Obtain informed consent from participants, restrict access to the computer and local data directory, and delete biometric information when it is no longer needed. This repository intentionally excludes runtime databases, face images, backups, and local settings. Do not commit them.

The optional liveness function is basic head-movement checking; it should not be treated as a reliable security or identity-verification control. Face recognition can make mistakes and should not be the sole basis for consequential decisions.

## Screenshots

![Empty Smart Attendance dashboard](docs/screenshots/01_dashboard_empty.png)

## Team project

This project was developed collaboratively as an academic team project. Add the names of all team members and a brief contribution summary here before public release.

## License

No project license has been added. Unless a license is included, the source code remains protected by its applicable copyright; contact the project contributors before reuse or redistribution.