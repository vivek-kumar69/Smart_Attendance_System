"""Offline evaluation of the recognition model on your own labelled photos.

Folder layout (one sub-folder per person, any number of photos each):

    my_eval/
        2430077_ali/      img1.jpg img2.jpg ...
        2430078_bina/     ...

Usage:
    python scripts/evaluate.py my_eval
    python scripts/evaluate.py my_eval --augment 5     # add synthetic variations

It computes every genuine pair (same person) and impostor pair (different
people), then reports, for a sweep of thresholds:
    FAR - false accept rate  (impostor pairs scored >= threshold)
    FRR - false reject rate  (genuine pairs scored <  threshold)
and the equal error rate (EER). Use it to justify the threshold you choose in
Settings for your classroom, camera and lighting.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DETECTOR_MODEL, RECOGNIZER_MODEL  # noqa: E402
from app.vision.detector import FaceDetector  # noqa: E402
from app.vision.embedder import FaceEmbedder  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def augment(img, rng):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-10, 10)), float(rng.uniform(0.9, 1.1)))
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(out, alpha=float(rng.uniform(0.75, 1.25)), beta=float(rng.uniform(-20, 20)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--augment", type=int, default=0, help="synthetic variations per photo")
    args = ap.parse_args()

    det, emb = FaceDetector(DETECTOR_MODEL, 0.7), FaceEmbedder(RECOGNIZER_MODEL)
    rng = np.random.default_rng(0)
    vecs, labels = [], []
    people = sorted(p for p in Path(args.folder).iterdir() if p.is_dir())
    for person in people:
        for f in sorted(person.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            s = 800 / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s)
            for k in range(1 + args.augment):
                im = img if k == 0 else augment(img, rng)
                faces = det.detect(im, min_size=30)
                if faces:
                    vecs.append(emb.embed(im, faces[0])[0])
                    labels.append(person.name)
    if len(set(labels)) < 2:
        sys.exit("Need at least two people with detectable faces.")
    print(f"{len(vecs)} face embeddings from {len(set(labels))} people")

    X = np.vstack(vecs)
    sims = X @ X.T
    gen, imp = [], []
    for i, j in combinations(range(len(labels)), 2):
        (gen if labels[i] == labels[j] else imp).append(sims[i, j])
    gen, imp = np.array(gen), np.array(imp)
    print(f"genuine pairs:  {gen.size:6d}  mean {gen.mean():.3f}  min {gen.min():.3f}" if gen.size else "no genuine pairs")
    print(f"impostor pairs: {imp.size:6d}  mean {imp.mean():.3f}  max {imp.max():.3f}")

    print("\nthreshold    FAR       FRR")
    best = (2.0, None)
    for t in np.arange(0.20, 0.81, 0.02):
        far = float((imp >= t).mean())
        frr = float((gen < t).mean()) if gen.size else float("nan")
        print(f"  {t:5.2f}   {far:7.3%}   {frr:7.3%}")
        if gen.size and abs(far - frr) < best[0]:
            best = (abs(far - frr), t)
    if best[1] is not None:
        print(f"\napprox. EER threshold: {best[1]:.2f}  (pick a higher value to favour fewer false accepts)")


if __name__ == "__main__":
    main()
