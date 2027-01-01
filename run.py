"""Start the Smart Attendance System.

    python run.py                 # webcam 0, http://127.0.0.1:5000
    python run.py --camera 1      # second camera
    python run.py --camera demo_images/   # no webcam: loop a folder of images
    python run.py --no-browser --port 8080
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser

from app import __version__, build_services, create_app
from app.config import DETECTOR_MODEL, RECOGNIZER_MODEL, Config, parse_camera_source


def main():
    ap = argparse.ArgumentParser(description="Smart Attendance System (local face recognition)")
    ap.add_argument("--camera", help="webcam index (0, 1, ...) or path to a video / image folder")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--data-dir", default=None, help="where the database and face crops are stored")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    for model in (DETECTOR_MODEL, RECOGNIZER_MODEL):
        if not model.is_file():
            print(f"Missing model file: {model}\nRun:  python scripts/download_models.py", file=sys.stderr)
            sys.exit(1)

    overrides = {}
    if args.camera is not None:
        overrides["camera_source"] = parse_camera_source(args.camera)
    config = Config(args.data_dir, overrides)
    services = build_services(config)
    app = create_app(services)

    host = args.host or config["host"]
    port = args.port or config["port"]
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}/"
    print(f"\n  Smart Attendance System v{__version__}\n  Open {url} in your browser.  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    try:
        try:
            from waitress import serve
            serve(app, host=host, port=port, threads=16, channel_timeout=30)
        except ImportError:
            app.run(host=host, port=port, threaded=True, use_reloader=False)
    finally:
        services.shutdown()


if __name__ == "__main__":
    main()
