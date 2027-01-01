"""Small shared helpers: clock, time formatting, image encoding, validation."""
from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta

import cv2
import numpy as np

TS_FMT = "%Y-%m-%d %H:%M:%S"


class Clock:
    """Wall clock. Replaced by ``FakeClock`` in tests so that a one-hour
    lecture can be verified without waiting an hour."""

    def now(self) -> datetime:
        return datetime.now().replace(microsecond=0)


class FakeClock(Clock):
    def __init__(self, start: datetime | None = None):
        self._t = (start or datetime(2026, 1, 5, 9, 0, 0)).replace(microsecond=0)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._t

    def advance(self, **kwargs) -> datetime:
        with self._lock:
            self._t = self._t + timedelta(**kwargs)
            return self._t


def fmt_ts(dt: datetime | None) -> str | None:
    return dt.strftime(TS_FMT) if dt else None


def parse_ts(text: str | None) -> datetime | None:
    return datetime.strptime(text, TS_FMT) if text else None


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("could not encode image")
    return buf.tobytes()


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode uploaded image bytes; returns None for invalid images."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def placeholder_frame(message: str, width: int = 640, height: int = 480) -> np.ndarray:
    img = np.full((height, width, 3), 32, dtype=np.uint8)
    y = height // 2 - 10 * len(message.splitlines())
    for line in message.splitlines():
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.putText(img, line, ((width - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)
        y += 28
    return img


_ROLL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\\-_/]{0,31}$")


def validate_student(name: str, roll: str) -> dict:
    errors = {}
    name = (name or "").strip()
    roll = (roll or "").strip()
    if not name:
        errors["name"] = "Name is required."
    elif len(name) > 100:
        errors["name"] = "Name must be at most 100 characters."
    if not roll:
        errors["roll_number"] = "Roll number is required."
    elif not _ROLL_RE.match(roll):
        errors["roll_number"] = "Use letters, digits, '-', '_' or '/' (max 32 characters)."
    return errors


def clean_text(value, max_len: int = 200) -> str:
    return (value or "").strip()[:max_len]
