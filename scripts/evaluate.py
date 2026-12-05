"""Measure verification accuracy of the pipeline on a labelled face dataset.

Dataset layout (e.g. a subset of LFW - http://vis-www.cs.umass.edu/lfw/):

    dataset/
        Person_A/ img1.jpg img2.jpg ...
        Person_B/ ...

Every image is embedded once; then all genuine pairs (same person) and up to
--max-impostors impostor pairs (different people) are scored with cosine similarity.
Reports ROC-AUC, the best-accuracy threshold, and FAR/FRR at the app's configured threshold.

    python scripts/evaluate.py path/to/dataset --plot roc.png
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.main import build_engine  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def roc(genuine: np.ndarray, impostor: np.ndarray):
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    order = np.argsort(-scores)
    scores, labels = scores[order], labels[order]
    tpr = np.concatenate([[0], np.cumsum(labels) / labels.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - labels) / (1 - labels).sum()])
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, np.concatenate([[np.inf], scores]), auc


def rates_at(t: float, genuine: np.ndarray, impostor: np.ndarray) -> dict:
    far = float((impostor >= t).mean())   # false accept rate
    frr = float((genuine < t).mean())     # false reject rate
    acc = (float((genuine >= t).sum() + (impostor < t).sum())) / (len(genuine) + len(impostor))
    return {"threshold": round(t, 4), "accuracy": round(acc, 4), "FAR": round(far, 4), "FRR": round(frr, 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--max-impostors", type=int, default=20000)
    ap.add_argument("--plot", type=Path, help="save a ROC curve PNG (needs matplotlib)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    engine = build_engine(settings)
    emb, owner, no_face, t_total = [], [], 0, 0.0
    people = sorted(p for p in args.dataset.iterdir() if p.is_dir())
    for pi, person in enumerate(people):
        for f in sorted(person.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(f))
            t0 = time.perf_counter()
            face = engine.largest_face(img) if img is not None else None
            t_total += time.perf_counter() - t0
            if face is None:
                no_face += 1
                continue
            emb.append(face.embedding)
            owner.append(pi)
    if len(emb) < 2:
        sys.exit("Need at least two images with detectable faces.")
    E, owner = np.stack(emb), np.array(owner)
    sims = E @ E.T

    by_person: dict[int, list[int]] = {}
    for i, o in enumerate(owner):
        by_person.setdefault(o, []).append(i)
    gen_pairs = [p for idx in by_person.values() for p in itertools.combinations(idx, 2)]
    rng = random.Random(args.seed)
    imp_pairs: set[tuple[int, int]] = set()
    n = len(owner)
    total_imp = n * (n - 1) // 2 - len(gen_pairs)
    target = min(args.max_impostors, total_imp)
    while len(imp_pairs) < target:
        i, j = sorted(rng.sample(range(n), 2))
        if owner[i] != owner[j]:
            imp_pairs.add((i, j))

    genuine = np.array([sims[i, j] for i, j in gen_pairs])
    impostor = np.array([sims[i, j] for i, j in imp_pairs])
    if not len(genuine) or not len(impostor):
        sys.exit("Need >=2 images for some person and >=2 people.")

    fpr, tpr, thr, auc = roc(genuine, impostor)
    candidates = np.unique(np.quantile(np.concatenate([genuine, impostor]), np.linspace(0, 1, 2001)))
    best = max((rates_at(t, genuine, impostor) for t in candidates), key=lambda r: r["accuracy"])

    report = {
        "people": len(people), "images_embedded": n, "images_without_face": no_face,
        "avg_detect_embed_ms": round(1000 * t_total / max(n + no_face, 1), 1),
        "genuine_pairs": len(genuine), "impostor_pairs": len(impostor),
        "roc_auc": round(auc, 4),
        "best_threshold": best,
        "at_configured_threshold": rates_at(settings.match_threshold, genuine, impostor),
        "genuine_mean_similarity": round(float(genuine.mean()), 4),
        "impostor_mean_similarity": round(float(impostor.mean()), 4),
    }
    print(json.dumps(report, indent=2))

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
        a1.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
        a1.plot([0, 1], [0, 1], "--", color="grey")
        a1.set(xscale="log", xlim=(1e-4, 1), xlabel="False accept rate", ylabel="True accept rate", title="ROC")
        a1.legend()
        a2.hist(impostor, bins=60, alpha=.6, density=True, label="different people")
        a2.hist(genuine, bins=60, alpha=.6, density=True, label="same person")
        a2.axvline(settings.match_threshold, color="k", ls="--", label=f"threshold {settings.match_threshold}")
        a2.set(xlabel="Cosine similarity", title="Score distributions")
        a2.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
