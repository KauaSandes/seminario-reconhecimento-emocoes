"""Figuras de Grad-CAM (val) por checkpoint: 7 classes x (2 acertos + 1 erro).

Uso (da raiz)::

    python scripts/gradcam_figures.py --checkpoints checkpoints/resnet18_final.pt

Grava em ``--out-dir``: ``gradcam_<name>.png`` e ``gradcam_<name>_regioes.csv`` (média do
mapa em olhos/sobrancelhas, nariz e boca, para acertos e erros). Usa só o split "val".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.cnn import explain  # noqa: E402
from src.cnn.datasets import make_loaders  # noqa: E402
from src.cnn.engine import predict  # noqa: E402
from src.cnn.models import load_checkpoint  # noqa: E402
from src.common.data import EMOTIONS  # noqa: E402
from src.common.utils import set_seed  # noqa: E402

COLS = ("acerto 1", "acerto 2", "erro")
REGIONS = {"olhos_sobrancelhas": (8, 22), "nariz": (22, 32), "boca": (32, 46)}  # linhas [a, b)


def select_examples(y_true, y_pred, seed: int = 42, n_classes: int = 7) -> dict[int, list]:
    """Por classe verdadeira: [acerto, acerto, erro]; None onde não há exemplo suficiente."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    out = {}
    for c in range(n_classes):
        ok = np.flatnonzero((y_true == c) & (y_pred == c))
        bad = np.flatnonzero((y_true == c) & (y_pred != c))
        hits = [int(i) for i in rng.choice(ok, size=min(2, len(ok)), replace=False)]
        miss = [int(i) for i in rng.choice(bad, size=min(1, len(bad)), replace=False)]
        out[c] = (hits + [None, None])[:2] + (miss + [None])[:1]
    return out


def region_means(cam48: np.ndarray) -> dict[str, float]:
    """Média do mapa 48x48 em olhos/sobrancelhas (linhas 8-22), nariz (22-32) e boca (32-46)."""
    return {k: float(cam48[a:b].mean()) for k, (a, b) in REGIONS.items()}


def cam_for(model, dataset, idx: int, pred: int, device) -> np.ndarray:
    x = dataset.transform(dataset.images[idx]).unsqueeze(0).to(device)
    cam = explain.gradcam(model, x, target_class=pred)
    return cv2.resize(cam.astype(np.float32), (48, 48), interpolation=cv2.INTER_LINEAR)


def run_checkpoint(path, out_dir: Path, device: str, seed: int, batch_size: int, workers: int) -> None:
    model, ckpt = load_checkpoint(path, device)
    loader = make_loaders(ckpt["mode"], batch_size, workers, seed, size=ckpt["size"], augment=False,
                          splits=("val",)).val
    ds = loader.dataset
    y_true, y_pred, _, _ = predict(model, loader, device)
    chosen = select_examples(y_true, y_pred, seed)

    fig, axes = plt.subplots(7, 3, figsize=(7.5, 17))
    rows = []
    for c in range(7):
        for j, idx in enumerate(chosen[c]):
            ax = axes[c, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_title(COLS[j] + "\n", fontsize=9)
            if j == 0:
                ax.set_ylabel(EMOTIONS[c], fontsize=10)
            if idx is None:
                ax.text(0.5, 0.5, "sem exemplo", ha="center", va="center", transform=ax.transAxes)
                continue
            pred = int(y_pred[idx])
            cam = cam_for(model, ds, idx, pred, device)
            ax.imshow(ds.images[idx], cmap="gray", vmin=0, vmax=255)
            ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ax.set_title(f"V: {EMOTIONS[c]} / P: {EMOTIONS[pred]}", fontsize=7,
                         color="red" if j == 2 else "black")
            rows.append({"classe": EMOTIONS[c], "tipo": "erro" if j == 2 else "acerto", **region_means(cam)})
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.suptitle(f"Grad-CAM (val): {ckpt['name']}", fontsize=11, y=0.995)
    for j in range(3):  # cabeçalho das colunas acima da grade, sem sobrescrever os títulos das células
        box = axes[0, j].get_position()
        fig.text((box.x0 + box.x1) / 2, 0.945, COLS[j], ha="center", fontsize=9, weight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"gradcam_{ckpt['name']}.png", dpi=150)
    plt.close(fig)

    df = pd.DataFrame(rows, columns=["classe", "tipo", *REGIONS])
    df = df.groupby(["classe", "tipo"], sort=False).mean().reset_index().round(4)
    df.to_csv(out_dir / f"gradcam_{ckpt['name']}_regioes.csv", index=False)
    print(f"== {ckpt['name']}: média do Grad-CAM por região ==")
    print(df.to_string(index=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+",
                   default=["checkpoints/resnet18_final.pt", "checkpoints/cnn_scratch_final.pt"])
    p.add_argument("--out-dir", default="reports/figures")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args(argv)
    set_seed(a.seed)
    for ck in a.checkpoints:
        run_checkpoint(ck, Path(a.out_dir), a.device, a.seed, a.batch_size, a.workers)


if __name__ == "__main__":
    main()
