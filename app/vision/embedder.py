"""Stages 2-3: alignment and feature extraction with SFace.

SFace (Zhong et al., 2021) is a ResNet-style CNN trained with the
"sigmoid-constrained hypersphere loss" on millions of face images. Given a
112x112 aligned face it outputs a 128-D vector (an *embedding*). We
L2-normalise it so that every face lies on the unit hypersphere; the cosine
similarity of two faces is then simply their dot product.

The network is used purely for inference: enrolling a new student adds
vectors to the gallery, it never retrains the network.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detector import Detection


class FaceEmbedder:
    dim = 128

    def __init__(self, model_path: Path | str):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Face recognition model missing: {model_path}. "
                                    "Run: python scripts/download_models.py")
        self._net = cv2.FaceRecognizerSF.create(str(model_path), "")

    def align(self, image: np.ndarray, det: Detection) -> np.ndarray:
        """Similarity transform mapping the 5 landmarks to a canonical template,
        output 112x112 BGR. Removes in-plane rotation, scale and translation."""
        return self._net.alignCrop(image, det.raw)

    def embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        feat = self._net.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm == 0:
            raise ValueError("degenerate embedding")
        return feat / norm

    def embed(self, image: np.ndarray, det: Detection) -> tuple[np.ndarray, np.ndarray]:
        aligned = self.align(image, det)
        return self.embed_aligned(aligned), aligned


def sharpness(face_bgr: np.ndarray) -> float:
    """Variance of the Laplacian: a standard blur measure (low = blurry)."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(face_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).mean())
