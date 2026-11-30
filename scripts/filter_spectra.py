"""Filtros da 1ª camada e seus espectros |FFT2|, com comparação aos filtros de Gabor.

Uso (da raiz)::

    python scripts/filter_spectra.py --resnet checkpoints/resnet18_final.pt --scratch checkpoints/cnn_scratch_final.pt

Grava ``filtros_espectro.png`` (e ``gabor_comparacao.png``, se houver GABOR_BANK) em ``--out-dir``.

Suposição sobre ``src.classic.features.GABOR_BANK`` (Frente B): iterável de kernels 2D numpy
(reais ou complexos; usa-se a parte real).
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.cnn.models import SmallCNN, load_checkpoint  # noqa: E402

TITLES = {"resnet18": "ResNet-18: filtros de conv1 (soma dos 3 canais)",
          "cnn_scratch": "CNN do zero: filtros da 1ª conv"}


def first_layer_filters(model) -> np.ndarray:
    """Filtros da 1ª conv como float32 [K, h, w]."""
    if isinstance(model, SmallCNN):
        w = model.features[0][0].weight[:, 0]
    elif hasattr(model, "conv1"):
        w = model.conv1.weight.sum(dim=1)
    else:
        raise ValueError(f"modelo desconhecido: {type(model).__name__}")
    return w.detach().cpu().numpy().astype(np.float32)


def filter_spectra(filters: np.ndarray, pad: int = 32) -> np.ndarray:
    """log1p(|FFT2|) centrado de cada filtro, com zero-padding para pad x pad."""
    spec = np.fft.fft2(np.asarray(filters), s=(pad, pad), axes=(-2, -1))
    return np.log1p(np.fft.fftshift(np.abs(spec), axes=(-2, -1))).astype(np.float32)


def _grid(ax, imgs: np.ndarray, title: str, cols: int = 8) -> None:
    """Mosaico de imagens, cada uma normalizada individualmente."""
    k, h, w = imgs.shape
    rows = -(-k // cols)
    canvas = np.ones((rows * (h + 1), cols * (w + 1)), np.float32)
    for i, im in enumerate(imgs):
        lo, hi = im.min(), im.max()
        r, c = divmod(i, cols)
        canvas[r * (h + 1):r * (h + 1) + h, c * (w + 1):c * (w + 1) + w] = (im - lo) / (hi - lo + 1e-12)
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_filters_and_spectra(named: dict[str, np.ndarray], out_path) -> None:
    fig, axes = plt.subplots(len(named), 2, figsize=(9, 4.6 * len(named)), squeeze=False)
    for (name, f), (a1, a2) in zip(named.items(), axes):
        _grid(a1, f, TITLES.get(name, name))
        _grid(a2, filter_spectra(f), "espectro |FFT2| (log, centrado)")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def gabor_comparison(gabor_kernels, named: dict[str, np.ndarray], out_path) -> None:
    """Espectros de Gabor ao lado dos aprendidos, mais o espectro médio de cada conjunto."""
    gk = [np.real(np.asarray(k)).astype(np.float32) for k in gabor_kernels]
    pad = max(32, *(max(k.shape) for k in gk))
    # kernels de tamanhos diferentes: espectro um a um (mesmo pad), depois empilha
    sets = {"Gabor (Frente B)": np.stack([filter_spectra(k[None], pad)[0] for k in gk])}
    for n, f in named.items():
        sets[TITLES.get(n, n).split(":")[0]] = filter_spectra(f, pad)
    fig, axes = plt.subplots(2, len(sets), figsize=(4.5 * len(sets), 9), squeeze=False)
    for j, (n, s) in enumerate(sets.items()):
        _grid(axes[0, j], s, f"{n}: espectros")
        axes[1, j].imshow(s.mean(axis=0), cmap="viridis")
        axes[1, j].set_title(f"{n}: espectro médio", fontsize=9)
        axes[1, j].axis("off")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resnet", default="checkpoints/resnet18_final.pt")
    p.add_argument("--scratch", default="checkpoints/cnn_scratch_final.pt")
    p.add_argument("--out-dir", default="reports/figures")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    named = {}
    for key, path in (("resnet18", a.resnet), ("cnn_scratch", a.scratch)):
        model, _ = load_checkpoint(path, "cpu")
        named[key] = first_layer_filters(model)
    plot_filters_and_spectra(named, out / "filtros_espectro.png")
    try:
        from src.classic.features import GABOR_BANK
    except ImportError:
        print("PENDENTE: GABOR_BANK da Frente B ainda não está na main; comparação não gerada")
        return
    gabor_comparison(list(GABOR_BANK), named, out / "gabor_comparacao.png")


if __name__ == "__main__":
    main()
