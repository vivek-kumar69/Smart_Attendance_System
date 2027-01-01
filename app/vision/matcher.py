"""Stage 4: classification by nearest-neighbour matching in embedding space.

The gallery is a matrix G (N x 128) of L2-normalised enrollment embeddings
with a label vector y (student id per row). For a probe embedding q:

    s_i = G_i . q                       cosine similarity to every sample
    S(c) = max_{i : y_i = c} s_i        score of student c (1-NN per class)
    c*   = argmax_c S(c)

Open-set decision (reject unknowns instead of forcing a label):
    accept c*  iff  S(c*) >= tau  and  S(c*) - S(c_2nd) >= margin
otherwise the face is "Unknown". Without the threshold tau, a stranger
would always be assigned to whichever student is nearest.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class MatchResult:
    student_id: int | None       # None -> Unknown
    similarity: float            # best similarity (to the best candidate)
    candidate_id: int | None     # nearest student even if rejected (for diagnostics)
    second_similarity: float
    reason: str                  # 'match' | 'below_threshold' | 'ambiguous' | 'empty_gallery'

    @property
    def known(self) -> bool:
        return self.student_id is not None


class Gallery:
    def __init__(self):
        self._lock = threading.RLock()
        self._matrix = np.zeros((0, 128), dtype=np.float32)
        self._labels = np.zeros((0,), dtype=np.int64)
        self._student_ids = np.zeros((0,), dtype=np.int64)

    def load(self, rows):
        """rows: iterable of (student_id, vector)."""
        vecs, labels = [], []
        for sid, vec in rows:
            v = np.asarray(vec, dtype=np.float32)
            n = np.linalg.norm(v)
            if n > 0 and v.size == 128:
                vecs.append(v / n)
                labels.append(int(sid))
        with self._lock:
            self._matrix = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, 128), np.float32)
            self._labels = np.asarray(labels, dtype=np.int64)
            self._student_ids = np.unique(self._labels)

    def add(self, student_id: int, vec: np.ndarray):
        v = np.asarray(vec, dtype=np.float32)
        v = v / np.linalg.norm(v)
        with self._lock:
            self._matrix = np.vstack([self._matrix, v[None, :]])
            self._labels = np.append(self._labels, int(student_id))
            self._student_ids = np.unique(self._labels)

    @property
    def size(self) -> int:
        with self._lock:
            return int(self._labels.size)

    @property
    def num_students(self) -> int:
        with self._lock:
            return int(self._student_ids.size)

    def class_scores(self, probes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (student_ids[K], scores[M, K]) with per-student max similarity."""
        with self._lock:
            if self._labels.size == 0:
                return self._student_ids.copy(), np.zeros((len(probes), 0), np.float32)
            sims = probes @ self._matrix.T                       # (M, N)
            scores = np.full((len(probes), self._student_ids.size), -1.0, dtype=np.float32)
            for k, sid in enumerate(self._student_ids):
                scores[:, k] = sims[:, self._labels == sid].max(axis=1)
            return self._student_ids.copy(), scores

    def match(self, probes: np.ndarray, threshold: float, margin: float = 0.0) -> list[MatchResult]:
        probes = np.atleast_2d(np.asarray(probes, dtype=np.float32))
        ids, scores = self.class_scores(probes)
        results = []
        for m in range(len(probes)):
            if ids.size == 0:
                results.append(MatchResult(None, 0.0, None, 0.0, "empty_gallery"))
                continue
            order = np.argsort(-scores[m])
            best_k = order[0]
            best = float(scores[m, best_k])
            second = float(scores[m, order[1]]) if ids.size > 1 else -1.0
            cand = int(ids[best_k])
            if best < threshold:
                results.append(MatchResult(None, best, cand, second, "below_threshold"))
            elif best - second < margin:
                results.append(MatchResult(None, best, cand, second, "ambiguous"))
            else:
                results.append(MatchResult(cand, best, cand, second, "match"))
        return results


def enforce_unique_identities(results: list[MatchResult]) -> list[MatchResult]:
    """A person can appear only once in a frame. If two faces match the same
    student, keep the most similar one and mark the others Unknown."""
    best_for: dict[int, int] = {}
    for i, r in enumerate(results):
        if r.known:
            j = best_for.get(r.student_id)
            if j is None or r.similarity > results[j].similarity:
                best_for[r.student_id] = i
    out = []
    for i, r in enumerate(results):
        if r.known and best_for[r.student_id] != i:
            out.append(MatchResult(None, r.similarity, r.candidate_id, r.second_similarity, "duplicate_in_frame"))
        else:
            out.append(r)
    return out
