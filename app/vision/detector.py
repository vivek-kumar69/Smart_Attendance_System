"""Stage 1 of the pipeline: face detection with YuNet (OpenCV DNN, ONNX).

YuNet is a lightweight CNN detector (~75k parameters). For every face it
returns a bounding box, five facial landmarks (both eyes, nose tip, both
mouth corners) and a confidence score. The landmarks are what the
recogniser later uses to align the face.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    raw: np.ndarray                      # 15-value YuNet row (needed for alignment)
    box: tuple[int, int, int, int]       # x, y, w, h
    score: float
    landmarks: np.ndarray = field(repr=False)  # (5, 2): r-eye, l-eye, nose, r-mouth, l-mouth

    @property
    def size(self) -> int:
        return min(self.box[2], self.box[3])


class FaceDetector:
    def __init__(self, model_path: Path | str, score_threshold: float = 0.8,
                 nms_threshold: float = 0.3, top_k: int = 50):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Face detector model missing: {model_path}. "
                                    "Run: python scripts/download_models.py")
        self.score_threshold = score_threshold
        self._net = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320),
                                              score_threshold, nms_threshold, top_k)
        self._size = (320, 320)

    def set_score_threshold(self, value: float):
        if value != self.score_threshold:
            self.score_threshold = value
            self._net.setScoreThreshold(float(value))

    def detect(self, image: np.ndarray, min_size: int = 0) -> list[Detection]:
        h, w = image.shape[:2]
        if (w, h) != self._size:
            self._net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._net.detect(image)
        results: list[Detection] = []
        if faces is None:
            return results
        for row in faces:
            x, y, bw, bh = (int(round(v)) for v in row[:4])
            # clip to the image
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + bw), min(h, y + bh)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            det = Detection(raw=row.copy(), box=(x0, y0, x1 - x0, y1 - y0), score=float(row[14]),
                            landmarks=row[4:14].reshape(5, 2).copy())
            if det.size >= min_size:
                results.append(det)
        results.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return results
