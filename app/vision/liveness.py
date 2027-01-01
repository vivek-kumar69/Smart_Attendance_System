"""Optional, basic liveness check (head-movement challenge).

A printed photo or a phone screen held still in front of the camera shows
an almost constant head pose. We estimate a cheap yaw proxy from the five
YuNet landmarks:

    yaw ~ (nose_x - midpoint_of_eyes_x) / inter_ocular_distance

which is ~0 for a frontal face and grows as the head turns. When liveness
is enabled, attendance is only recorded after the track's yaw has varied by
at least ``min_yaw_range`` (i.e. the student turned their head a little).

This is a *basic* deterrent, NOT a secure anti-spoofing system: a video
replay or a moved photo can defeat it. It is kept in its own module so a
stronger method (blink detection, depth/IR, a trained PAD model) can be
dropped in later.
"""
from __future__ import annotations

import numpy as np


def yaw_proxy(landmarks: np.ndarray) -> float:
    r_eye, l_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_mid = (r_eye + l_eye) / 2.0
    iod = float(np.linalg.norm(l_eye - r_eye))
    if iod < 1e-6:
        return 0.0
    return float((nose[0] - eye_mid[0]) / iod)


class HeadMovementLiveness:
    name = "head_movement"

    def __init__(self, min_yaw_range: float = 0.12):
        self.min_yaw_range = min_yaw_range

    def observe(self, track, landmarks: np.ndarray):
        track.yaw.append(yaw_proxy(landmarks))

    def progress(self, track) -> float:
        if len(track.yaw) < 2:
            return 0.0
        rng = max(track.yaw) - min(track.yaw)
        return min(1.0, rng / self.min_yaw_range) if self.min_yaw_range > 0 else 1.0

    def is_live(self, track) -> bool:
        return self.progress(track) >= 1.0
