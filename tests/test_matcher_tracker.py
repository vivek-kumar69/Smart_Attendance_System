"""Pattern-recognition core with synthetic vectors: open-set matching,
ambiguity margin, one-identity-per-frame, temporal voting, liveness."""
import numpy as np

from app.vision.liveness import HeadMovementLiveness, yaw_proxy
from app.vision.matcher import Gallery, MatchResult, enforce_unique_identities
from app.vision.tracker import FaceTracker


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def make_gallery(rng):
    centers = {1: unit(rng.normal(size=128)), 2: unit(rng.normal(size=128))}
    g = Gallery()
    rows = []
    for sid, c in centers.items():
        for _ in range(5):
            rows.append((sid, unit(c + 0.25 * rng.normal(size=128) / np.sqrt(128))))
    g.load(rows)
    return g, centers


def test_nearest_neighbour_identifies_known():
    rng = np.random.default_rng(1)
    g, c = make_gallery(rng)
    probe = unit(c[2] + 0.2 * rng.normal(size=128) / np.sqrt(128))
    r = g.match(probe, threshold=0.5, margin=0.05)[0]
    assert r.student_id == 2 and r.reason == "match" and r.similarity > 0.9


def test_unknown_is_rejected_not_assigned_to_nearest():
    rng = np.random.default_rng(2)
    g, _ = make_gallery(rng)
    stranger = unit(rng.normal(size=128))
    r = g.match(stranger, threshold=0.4)[0]
    assert r.student_id is None and r.reason == "below_threshold"
    assert r.candidate_id in (1, 2)


def test_ambiguous_face_rejected_by_margin():
    rng = np.random.default_rng(3)
    g, c = make_gallery(rng)
    between = unit(c[1] + c[2])
    r = g.match(between, threshold=0.3, margin=0.2)[0]
    assert r.student_id is None and r.reason == "ambiguous"


def test_empty_gallery():
    r = Gallery().match(unit(np.ones(128)), 0.4)[0]
    assert r.student_id is None and r.reason == "empty_gallery"


def test_one_identity_per_frame():
    rs = [MatchResult(7, 0.6, 7, 0.1, "match"), MatchResult(7, 0.8, 7, 0.1, "match"),
          MatchResult(3, 0.7, 3, 0.1, "match")]
    out = enforce_unique_identities(rs)
    assert [r.student_id for r in out] == [None, 7, 3]


def test_temporal_consistency_requires_multiple_frames():
    tr = FaceTracker(window=6)
    box = (100, 100, 80, 80)
    t = 0.0
    track = tr.update([box], None, t)[0]
    track.add_vote(5, 0.7)
    assert track.consensus(min_votes=4, min_seconds=0.5)[0] is None
    for i in range(3):
        t += 0.2
        track = tr.update([(100 + i, 100, 80, 80)], None, t)[0]
        track.add_vote(5, 0.7)
    sid, sim, votes = track.consensus(4, 0.5)
    assert sid == 5 and votes == 4 and abs(sim - 0.7) < 1e-6


def test_flicker_does_not_confirm():
    tr = FaceTracker(window=6)
    t = 0.0
    for i in range(6):
        track = tr.update([(100, 100, 80, 80)], None, t)[0]
        track.add_vote(5 if i % 2 else None, 0.5)
        t += 0.3
    assert track.consensus(4, 0.5)[0] is None


def test_tracks_are_separate_and_expire():
    tr = FaceTracker(window=5, max_age_seconds=1.0)
    a, b = tr.update([(0, 0, 50, 50), (300, 0, 50, 50)], None, 0.0)
    assert a.track_id != b.track_id
    a2, b2 = tr.update([(2, 0, 50, 50), (302, 0, 50, 50)], None, 0.2)
    assert (a2.track_id, b2.track_id) == (a.track_id, b.track_id)
    c = tr.update([(2, 0, 50, 50)], None, 5.0)[0]
    assert c.track_id not in (a.track_id, b.track_id)


def test_liveness_needs_head_movement():
    live = HeadMovementLiveness(min_yaw_range=0.12)
    tr = FaceTracker()
    track = tr.update([(0, 0, 50, 50)], None, 0)[0]
    frontal = np.array([[30, 40], [60, 40], [45, 55], [35, 70], [55, 70]], np.float32)
    assert abs(yaw_proxy(frontal)) < 1e-6
    for _ in range(10):
        live.observe(track, frontal)
    assert not live.is_live(track)
    turned = frontal.copy()
    turned[2, 0] += 6
    live.observe(track, turned)
    assert live.is_live(track)
