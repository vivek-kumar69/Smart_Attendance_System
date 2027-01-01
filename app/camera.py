"""Camera handling.

``CameraManager`` owns the single capture device and reads frames on a
background thread so the web server and the recognition loop never block on
the camera. It reconnects automatically when the camera is unplugged or
fails, and reports a human-readable status to the UI.

Frame sources:
* ``WebcamSource``      - built-in / USB webcam (index 0, 1, ...)
* ``VideoFileSource``   - a recorded .mp4/.avi (looped) for demos
* ``ImageFolderSource`` - an image or a folder of images (looped)
* ``StaticSource``      - frames supplied by code (used by the tests)
"""
from __future__ import annotations

import logging
import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class CameraError(RuntimeError):
    pass


class WebcamSource:
    def __init__(self, index: int, width: int, height: int):
        self.index = index
        self.cap = None
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if platform.system() == "Windows" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ok, _ = cap.read()
                if ok:
                    self.cap = cap
                    break
                cap.release()
        if self.cap is None:
            raise CameraError(f"Could not open webcam {index}. Is it connected and not used by another app?")
        self.delay = 0.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError("Webcam stopped delivering frames")
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()

    @property
    def description(self):
        return f"Webcam #{self.index}"


class VideoFileSource:
    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise CameraError(f"Could not open video file {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.delay = 1.0 / max(1.0, min(fps, 60))

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                raise CameraError("Video file contains no readable frames")
        return frame

    def release(self):
        self.cap.release()

    @property
    def description(self):
        return f"Video file {Path(self.path).name}"


class ImageFolderSource:
    """Loops over still images. Each image is shown for ``hold`` seconds; a
    tiny random jitter makes successive frames slightly different, like a
    real camera."""

    def __init__(self, path: str, hold: float = 2.0, jitter: bool = True, width: int = 640):
        p = Path(path)
        files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        self.frames = []
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                s = width / img.shape[1]
                self.frames.append(cv2.resize(img, None, fx=s, fy=s))
        if not self.frames:
            raise CameraError(f"No readable images in {path}")
        self.path, self.hold, self.jitter = path, hold, jitter
        self.start = time.monotonic()
        self.rng = np.random.default_rng(0)
        self.delay = 1 / 15

    def read(self):
        i = int((time.monotonic() - self.start) / self.hold) % len(self.frames)
        frame = self.frames[i]
        if self.jitter:
            dx, dy = self.rng.integers(-3, 4, size=2)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            frame = cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            frame = cv2.convertScaleAbs(frame, alpha=float(self.rng.uniform(0.95, 1.05)), beta=0)
        return frame.copy()

    def release(self):
        pass

    @property
    def description(self):
        return f"Images from {Path(self.path).name}"


class StaticSource:
    """Programmatic source for tests: ``set_frame`` changes what is 'seen'."""

    def __init__(self, frame: np.ndarray | None = None):
        self.frame = frame if frame is not None else np.zeros((480, 640, 3), np.uint8)
        self.lock = threading.Lock()
        self.delay = 1 / 30
        self.fail = False

    def set_frame(self, frame):
        with self.lock:
            self.frame = frame

    def read(self):
        if self.fail:
            raise CameraError("simulated camera failure")
        with self.lock:
            return self.frame.copy()

    def release(self):
        pass

    description = "Test source"


def open_source(source, width: int, height: int):
    if isinstance(source, (StaticSource,)):
        return source
    if isinstance(source, int):
        return WebcamSource(source, width, height)
    p = Path(str(source))
    if not p.exists():
        raise CameraError(f"Camera source not found: {source}")
    if p.is_dir() or p.suffix.lower() in IMAGE_EXTS:
        return ImageFolderSource(str(p), width=width)
    return VideoFileSource(str(p))


class CameraManager:
    """Shared, reference-counted camera with a reader thread and auto-reconnect."""

    def __init__(self, config):
        self.config = config
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._users = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._source = None
        self._override = None
        self._reopen = threading.Event()
        self.status = "stopped"
        self.error: str | None = None
        self.description = ""

    def use_source(self, source):
        """Force a specific source object (tests / demos)."""
        self._override = source

    # ---------------------------------------------------------------- control
    def acquire(self):
        with self._lock:
            self._users += 1
            old = self._thread
            need_start = old is None or not old.is_alive() or self._stop.is_set()
        if not need_start:
            return
        if old is not None and old.is_alive():
            old.join(timeout=3)  # a previous reader is shutting down; let it finish
        with self._lock:
            if self._thread is old:
                self._stop.clear()
                self.status = "starting"
                self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
                self._thread.start()

    def release(self):
        with self._lock:
            self._users = max(0, self._users - 1)
            if self._users == 0:
                self._stop.set()

    def restart(self):
        """Re-open with the current settings (after the source is changed)."""
        self._reopen.set()

    def shutdown(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    # ----------------------------------------------------------------- reading
    def latest(self) -> tuple[np.ndarray | None, int, float]:
        with self._lock:
            return (None if self._frame is None else self._frame, self._frame_id, self._frame_time)

    def wait_for_frame(self, after_id: int, timeout: float = 1.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            frame, fid, ts = self.latest()
            if frame is not None and fid != after_id:
                return frame, fid, ts
            time.sleep(0.005)
        return None, after_id, 0.0

    def _run(self):
        backoff = 1.0
        while not self._stop.is_set():
            if self._reopen.is_set():
                self._reopen.clear()
                if self._source is not None:
                    self._source.release()
                    self._source = None
            if self._source is None:
                try:
                    src = self._override or self.config["camera_source"]
                    self._source = open_source(src, self.config["camera_width"], self.config["camera_height"])
                    self.description = self._source.description
                    self.status, self.error = "running", None
                    backoff = 1.0
                    log.info("Camera opened: %s", self.description)
                except Exception as exc:  # noqa: BLE001 - report any open failure to UI
                    self.status, self.error = "error", str(exc)
                    log.warning("Camera open failed: %s (retrying in %.0fs)", exc, backoff)
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 10.0)
                    continue
            src = self._source
            if src is None:
                continue
            try:
                frame = src.read()
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                    self._frame_time = time.monotonic()
                if src.delay:
                    time.sleep(src.delay)
            except Exception as exc:  # noqa: BLE001
                self.status, self.error = "error", f"{exc}. Reconnecting..."
                log.warning("Camera read failed: %s", exc)
                try:
                    src.release()
                except Exception:  # noqa: BLE001
                    pass
                self._source = None
                with self._lock:
                    self._frame = None
                self._stop.wait(1.0)
        if self._source is not None:
            self._source.release()
            self._source = None
        with self._lock:
            self._frame = None
        self.status = "stopped"
