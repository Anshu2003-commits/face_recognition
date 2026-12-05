"""Benchmark the pipeline on LFW with the standard "unrestricted" verification protocol.

LFW's official pairs.txt holds 10 folds of 300 same-person and 300 different-person
pairs (6,000 pairs in all). For each fold, the decision threshold is chosen on the
other 9 folds and accuracy is measured on the held-out fold; the mean and standard
deviation over the 10 folds is the number papers report.

Get the data (13,233 images + pairs.txt, ~230 MB) once with scikit-learn:

    python -c "from sklearn.datasets import fetch_lfw_pairs as f; f(data_home='data/sklearn', download_if_missing=True)"

then run:

    python scripts/evaluate_lfw.py --lfw data/sklearn/lfw_home --out docs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from app.config import settings  # noqa: E402
from app.face_engine import FaceEngine  # noqa: E402
from app.main import build_engine  # noqa: E402
from evaluate import rates_at, roc  # noqa: E402


def read_pairs(path: Path):
    lines = path.read_text().strip().splitlines()
    n_folds, n = map(int, lines[0].split())
    pairs, it = [], iter(lines[1:])
    for fold in range(n_folds):
        for _ in range(n):
            name, a, b = next(it).split()
            pairs.append((fold, (name, int(a)), (name, int(b)), 1))
        for _ in range(n):
            n1, a, n2, b = next(it).split()
            pairs.append((fold, (n1, int(a)), (n2, int(b)), 0))
    return pairs


def img_path(root: Path, key):
    name, i = key
    return root / "lfw" / name / f"{name}_{i:04d}.jpg"


def central_face(rows: np.ndarray, shape) -> np.ndarray | None:
    """LFW images are centred on the labelled person: pick the detection nearest the centre."""
    if len(rows) == 0:
        return None
    cy, cx = shape[0] / 2, shape[1] / 2
    centres = rows[:, :2] + rows[:, 2:4] / 2
    return rows[np.argmin(((centres - [cx, cy]) ** 2).sum(1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lfw", type=Path, default=ROOT / "data/sklearn/lfw_home")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args()

    pairs = read_pairs(args.lfw / "pairs.txt")
    keys = sorted({k for _, a, b, _ in pairs for k in (a, b)})
    print(f"{len(pairs)} pairs, {len(keys)} unique images")

    engine = build_engine(settings)
    # second detector with a low score threshold, used only when the normal one finds nothing
    loose = FaceEngine(settings.detector_model, settings.recognizer_model, score_threshold=0.3,
                       min_face_size=16)

    rows, images, misses, t_det = {}, {}, [], 0.0
    for n, key in enumerate(keys, 1):
        img = cv2.imread(str(img_path(args.lfw, key)))
        t0 = time.perf_counter()
        row = central_face(engine.detect(img), img.shape)
        if row is None:
            row = central_face(loose.detect(img), img.shape)
        t_det += time.perf_counter() - t0
        images[key] = img
        if row is None:
            misses.append(key)
        else:
            rows[key] = row
        if n % 1000 == 0:
            print(f"  detected {n}/{len(keys)}", flush=True)

    # Images where no face was found get the mean landmark layout of all detected faces,
    # so every pair is still scored (excluding them would inflate accuracy).
    template = np.mean(np.stack(list(rows.values())), axis=0)
    emb, t_emb = {}, 0.0
    for key, img in images.items():
        t0 = time.perf_counter()
        emb[key] = engine.embed(img, rows.get(key, template))
        t_emb += time.perf_counter() - t0

    folds = np.array([p[0] for p in pairs])
    labels = np.array([p[3] for p in pairs])
    sims = np.array([float(emb[a] @ emb[b]) for _, a, b, _ in pairs])

    # 10-fold cross-validated accuracy (threshold picked on 9 folds, tested on the 10th)
    grid = np.unique(np.quantile(sims, np.linspace(0, 1, 4001)))
    fold_acc, fold_thr = [], []
    for k in range(folds.max() + 1):
        tr, te = folds != k, folds == k
        accs = [((sims[tr] >= t) == labels[tr]).mean() for t in grid]
        t = float(grid[int(np.argmax(accs))])
        fold_thr.append(t)
        fold_acc.append(float(((sims[te] >= t) == labels[te]).mean()))

    genuine, impostor = sims[labels == 1], sims[labels == 0]
    fpr, tpr, thr, auc = roc(genuine, impostor)
    eer_i = int(np.argmin(np.abs(fpr - (1 - tpr))))

    def tar_at(far):
        ok = np.where(fpr <= far)[0]
        return float(tpr[ok[-1]]) if len(ok) else 0.0

    report = {
        "protocol": "LFW unrestricted, 10-fold cross-validation on the official 6,000 pairs",
        "pairs": len(pairs), "unique_images": len(keys),
        "detection_fallback_template": len(misses),
        "accuracy_mean": round(float(np.mean(fold_acc)), 4),
        "accuracy_std": round(float(np.std(fold_acc)), 4),
        "fold_accuracies": [round(a, 4) for a in fold_acc],
        "cv_threshold_mean": round(float(np.mean(fold_thr)), 4),
        "roc_auc": round(auc, 5),
        "eer": round(float((fpr[eer_i] + 1 - tpr[eer_i]) / 2), 4),
        "tar_at_far_1e-2": round(tar_at(1e-2), 4),
        "tar_at_far_1e-3": round(tar_at(1e-3), 4),
        "at_app_threshold": rates_at(settings.match_threshold, genuine, impostor),
        "avg_ms_per_image": {"detect": round(1000 * t_det / len(keys), 1),
                             "align_embed": round(1000 * t_emb / len(keys), 1)},
    }
    print(json.dumps(report, indent=2))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lfw_results.json").write_text(json.dumps(report, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    a1.set(xscale="log", xlim=(1e-3, 1), ylim=(0.8, 1.001), xlabel="False accept rate",
           ylabel="True accept rate", title="LFW ROC (6,000 pairs)")
    a1.grid(alpha=.3)
    a1.legend(loc="lower right")
    bins = np.linspace(-0.3, 1, 66)
    a2.hist(impostor, bins=bins, alpha=.6, label="different people")
    a2.hist(genuine, bins=bins, alpha=.6, label="same person")
    a2.axvline(settings.match_threshold, color="k", ls="--", label=f"app threshold {settings.match_threshold}")
    a2.set(xlabel="Cosine similarity", ylabel="Pairs", title="Similarity distributions")
    a2.legend()
    fig.suptitle(f"FaceTrack on LFW: {100 * np.mean(fold_acc):.2f}% ± {100 * np.std(fold_acc):.2f}% (10-fold)")
    fig.tight_layout()
    fig.savefig(args.out / "lfw_eval.png", dpi=120)
    print(f"Saved {args.out / 'lfw_eval.png'} and {args.out / 'lfw_results.json'}")


if __name__ == "__main__":
    main()
