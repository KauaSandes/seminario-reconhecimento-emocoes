"""Compara o recorte da câmera com a FER-2013, para escolher a margem do recorte da demo.

A FER-2013 tem rostos justos (da testa ao queixo). Este módulo mede, com o mesmo Viola-Jones da
demo, que fração da imagem 48x48 a caixa do rosto ocupa na validação, e converte isso em margem
(``implied_margin``). Opcionalmente mostra recortes de uma câmera/vídeo com várias margens ao lado.

Uso (a partir da raiz do repositório):

    python -m src.cnn.demo_crops                              # só a parte da validação
    python -m src.cnn.demo_crops --camera 0 --show            # compara com a câmera, sem gravar
    python -m src.cnn.demo_crops --video clipe.mp4 --margins 0 0.1 0.2 --show

Privacidade: por padrão só a figura da validação é gravada (``--out``). Recortes da câmera só vão
para o disco com ``--save-with-camera``, e apenas com a concordância de quem aparece.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src.cnn.demo_logic import crop_face, largest_box
from src.common import data
from src.common.utils import detect_faces, ensure_utf8_stdio, set_seed

DEFAULT_OUT = "reports/figures/demo_crops_fer2013_val.png"
COLS = 10


def fer_box_fraction(images: np.ndarray, upscale: int = 96) -> np.ndarray:
    """Para cada imagem 48x48, roda ``detect_faces`` na imagem ampliada para ``upscale`` x ``upscale``
    e devolve ``w_caixa / lado_imagem`` do maior rosto (NaN quando não detecta)."""
    out = np.full(len(images), np.nan)
    for i, img in enumerate(images):
        big = cv2.resize(np.asarray(img, dtype=np.uint8), (upscale, upscale), interpolation=cv2.INTER_CUBIC)
        box = largest_box(detect_faces(big))
        if box is not None:
            out[i] = box[2] / upscale
    return out


def implied_margin(fraction: float) -> float:
    """Margem que reproduz essa fração: ``m = (1 / fraction - 1) / 2``."""
    return (1.0 / fraction - 1.0) / 2.0


def _block(fig, images: np.ndarray, title: str, row0: int, n_rows_total: int, n: int) -> int:
    """Desenha um bloco de até ``n`` imagens a partir da linha ``row0``; devolve as linhas usadas."""
    images = images[:n]
    rows = max(1, -(-n // COLS))
    for k in range(rows * COLS):
        ax = fig.add_subplot(n_rows_total, COLS, row0 * COLS + k + 1)
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k], cmap="gray", vmin=0, vmax=255)
        if k == COLS // 2 - 1 and k < COLS:
            ax.set_title(title, fontsize=10, loc="left")
    return rows


def comparison_figure(val_images: np.ndarray, crops: dict[float, np.ndarray] | None, n: int = 20,
                      val_title: str = "FER-2013 (validação)"):
    """Grade com ``n`` imagens da validação e, se ``crops`` vier, um bloco por margem com ``n``
    recortes 48x48. Títulos em português. Não salva nada."""
    from matplotlib.figure import Figure

    blocks = [(val_title, np.asarray(val_images))]
    for margin, arr in (crops or {}).items():
        blocks.append((f"Câmera, margem {margin:g}", np.asarray(arr)))
    rows_per = max(1, -(-n // COLS))
    total = rows_per * len(blocks)
    fig = Figure(figsize=(COLS * 1.1, total * 1.25 + 0.4), layout="constrained")
    row = 0
    for title, imgs in blocks:
        row += _block(fig, imgs, title, row, total, n)
    return fig


def _grab_crops(source, every: int, n: int, margins: list[float]) -> dict[float, np.ndarray]:
    """Lê um rosto a cada ``every`` quadros (até ``n``) e recorta com cada margem."""
    cap = cv2.VideoCapture(source)
    out: dict[float, list[np.ndarray]] = {m: [] for m in margins}
    try:
        if not cap.isOpened():
            raise SystemExit(f"Não foi possível abrir a fonte: {source}")
        idx, got, misses = 0, 0, 0
        while got < n:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if misses > 3 or isinstance(source, str):
                    break
                continue
            idx += 1
            if (idx - 1) % every:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            box = largest_box(detect_faces(gray))
            if box is None:
                continue
            for m in margins:
                out[m].append(crop_face(gray, box, m))
            got += 1
    finally:
        cap.release()
    return {m: np.stack(v) for m, v in out.items() if v}


def main(argv=None) -> int:
    ensure_utf8_stdio()
    p = argparse.ArgumentParser(description="Compara recortes da câmera com a FER-2013 (validação).")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video", help="arquivo de vídeo como fonte dos recortes")
    src.add_argument("--camera", type=int, help="índice da câmera como fonte dos recortes")
    p.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--every", type=int, default=10, help="pega 1 rosto a cada N quadros, até n")
    p.add_argument("--out", default=DEFAULT_OUT, help="figura só com a validação")
    p.add_argument("--show", action="store_true", help="abre a figura completa numa janela, sem gravar")
    p.add_argument("--save-with-camera", metavar="PATH", help="grava a figura com os recortes da câmera")
    args = p.parse_args(argv)

    set_seed(args.seed)
    X, _, _ = data.load_fer2013("val")  # nunca "test"
    frac = fer_box_fraction(X)
    ok = frac[~np.isnan(frac)]
    if len(ok):
        q1, med, q3 = np.percentile(ok, [25, 50, 75])
        print(f"fração da caixa na FER-2013 (val): mediana {med:.3f}, quartis {q1:.3f} a {q3:.3f} "
              f"({len(ok)} de {len(X)} imagens com rosto detectado)")
        print(f"margem implícita (mediana): {implied_margin(med):.3f}")
        title = f"FER-2013 (validação): fração mediana {med:.2f}, margem implícita {implied_margin(med):.2f}"
    else:
        print(f"nenhum rosto detectado nas {len(X)} imagens da validação; sem margem implícita")
        title = "FER-2013 (validação)"

    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(X), size=min(args.n, len(X)), replace=False)
    sample = X[np.sort(pick)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    comparison_figure(sample, None, n=args.n, val_title=title).savefig(out, dpi=120)
    print(f"figura da validação gravada em {out}")

    crops = None
    source = args.video if args.video is not None else args.camera
    if source is not None:
        crops = _grab_crops(source, max(1, args.every), args.n, args.margins)
        print(f"recortes da fonte: {', '.join(f'{m:g}: {len(v)}' for m, v in crops.items()) or 'nenhum rosto'}")

    if crops and (args.show or args.save_with_camera):
        full = comparison_figure(sample, crops, n=args.n, val_title=title)
        if args.save_with_camera:
            print("AVISO: a figura com recortes da câmera mostra rostos reais. Só use com a concordância de "
                  "quem aparece e não envie o arquivo para o git se tiver rosto da equipe.", file=sys.stderr)
            dest = Path(args.save_with_camera)
            dest.parent.mkdir(parents=True, exist_ok=True)
            full.savefig(dest, dpi=120)
            print(f"figura com a câmera gravada em {dest}")
        if args.show:
            _show(full)
    elif args.show:
        print("--show sem fonte de câmera/vídeo: nada além da validação para mostrar.")
    return 0


def _show(fig) -> None:
    """Abre a figura numa janela (pyplot), sem gravar."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    plt.figure(figsize=fig.get_size_inches())
    plt.imshow(rgba)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    raise SystemExit(main())
