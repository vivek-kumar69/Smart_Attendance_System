"""Stage 5: temporal consistency.

A single frame is never trusted. Detections are linked across frames into
*tracks* (greedy IoU association, optionally helped by embedding
similarity). Each track keeps a sliding window of the last W per-frame
decisions; a student is *confirmed* only when the same identity wins at
least K of the last W frames and the track has existed for a minimum time.
This is a simple majority-vote filter that suppresses one-off
misclassifications caused by blur, odd poses or partial occlusion.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: tuple
    first_seen: float
    last_seen: float
    window: int
    votes: deque = field(default_factory=deque)       # (student_id|None, similarity)
    yaw: deque = field(default_factory=lambda: deque(maxlen=60))
    embedding: np.ndarray | None = None
    hits: int = 0
    # filled in by the recognition engine for display
    label: dict = field(default_factory=dict)

    def __post_init__(self):
        self.votes = deque(maxlen=self.window)

    def add_vote(self, student_id, similarity):
        self.votes.append((student_id, float(similarity)))
        self.hits += 1

    def consensus(self, min_votes: int, min_seconds: float) -> tuple[int | None, float, int]:
        """Returns (student_id or None, mean similarity of winning votes, vote count)."""
        known = [sid for sid, _ in self.votes if sid is not None]
        if not known:
            return None, 0.0, 0
        sid, count = Counter(known).most_common(1)[0]
        mean_sim = float(np.mean([s for i, s in self.votes if i == sid]))
        age = self.last_seen - self.first_seen
        if count >= min_votes and age >= min_seconds:
            return sid, mean_sim, count
        return None, mean_sim, count

    def leading(self):
        known = [sid for sid, _ in self.votes if sid is not None]
        if not known:
            return None, 0
        return Counter(known).most_common(1)[0]


class FaceTracker:
    def __init__(self, window: int = 8, iou_threshold: float = 0.25, max_age_seconds: float = 1.5):
        self.window = window
        self.iou_threshold = iou_threshold
        self.max_age = max_age_seconds
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def set_window(self, window: int):
        if window != self.window:
            self.window = window
            for t in self.tracks.values():
                t.votes = deque(t.votes, maxlen=window)

    def update(self, boxes: list[tuple], embeddings: list[np.ndarray] | None, now: float) -> list[Track]:
        """Associate this frame's boxes with existing tracks. Returns the track
        for each box, in the same order as ``boxes``."""
        # drop stale tracks
        for tid in [tid for tid, t in self.tracks.items() if now - t.last_seen > self.max_age]:
            del self.tracks[tid]

        pairs = []
        for i, box in enumerate(boxes):
            for tid, t in self.tracks.items():
                score = iou(box, t.box)
                if embeddings is not None and t.embedding is not None and score > 0:
                    # same face should also look similar; helps when people cross paths
                    score += 0.25 * max(0.0, float(embeddings[i] @ t.embedding))
                if iou(box, t.box) >= self.iou_threshold:
                    pairs.append((score, i, tid))
        pairs.sort(reverse=True)

        assigned: dict[int, Track] = {}
        used_tracks = set()
        for _, i, tid in pairs:
            if i in assigned or tid in used_tracks:
                continue
            assigned[i] = self.tracks[tid]
            used_tracks.add(tid)

        out = []
        for i, box in enumerate(boxes):
            t = assigned.get(i)
            if t is None:
                t = Track(self._next_id, box, now, now, self.window)
                self.tracks[t.track_id] = t
                self._next_id += 1
            t.box = box
            t.last_seen = now
            if embeddings is not None:
                t.embedding = embeddings[i]
            out.append(t)
        return out

    def reset(self):
        self.tracks.clear()
