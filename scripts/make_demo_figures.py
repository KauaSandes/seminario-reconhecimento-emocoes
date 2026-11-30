"""Material da demo para os slides: telas, GIF das barras e figura do pipeline.

Uso (da raiz do repositório, com o checkpoint treinado e a FER-2013 preparada)::

    python scripts/make_demo_figures.py [--out-dir reports/figures/demo] [--only all|screens|gif|pipeline]

Grava SÓ em ``--out-dir``:

- ``demo_alegria.png``: tela da demo numa imagem de alegria que o modelo acerta com confiança;
- ``demo_incerto.png``: tela com o rótulo "incerto" (maior probabilidade abaixo de ``--min-conf``);
- ``demo_gradcam.png``: quadro congelado (espaço) com o Grad-CAM REAL de ``src.cnn.explain``
  (se o módulo não existir, a figura é pulada com aviso; nunca se usa um mapa falso);
- ``demo_barras.gif``: uma imagem por emoção, ~1 s cada, com as barras mudando pela suavização;
- ``demo_pipeline.png`` e ``.pdf``: câmera -> Viola-Jones -> recorte 48x48 -> modelo -> suavização -> barras.

Os quadros são SINTÉTICOS: imagens da VALIDAÇÃO da FER-2013 (nunca do teste), ampliadas e coladas
num quadro 640x480 cinza-escuro. Como não há rosto real para o Viola-Jones, o ``DemoApp`` recebe um
detector injetado que devolve a caixa conhecida da imagem colada (o resto da demo, ou seja recorte,
modelo, suavização, rastreio e desenho, é o código real de ``src/cnn/webcam_demo.py``).
Nenhuma câmera é aberta. A demo em si continua sem gravar nada: quem grava é este script.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from src.cnn.webcam_demo import (  # noqa: E402
    DEFAULT_CHECKPOINT, FALLBACK_CHECKPOINT, DemoApp, LoadedModel, preprocess_face, resolve_checkpoint,
)
from src.common import data  # noqa: E402
from src.common.data import EMOTIONS  # noqa: E402
from src.common.utils import set_seed  # noqa: E402

FRAME_W, FRAME_H = 640, 480
FACE_PX = 240
FACE_BOX = ((FRAME_W - FACE_PX) // 2, (FRAME_H - FACE_PX) // 2, FACE_PX, FACE_PX)  # x, y, w, h
FPS_GIF = 8
MAX_GIF_FRAMES = 80
GIF_SMOOTH = 5     # span curto: as barras se movem de forma visível em ~1 s a 8 fps
GIF_HEIGHT = 480
SHOT_FRAMES = 24   # quadros da mesma imagem para a média estabilizar
JOY = EMOTIONS.index("alegria")
ONLY = ("all", "screens", "gif", "pipeline")


def _warn(msg: str) -> None:
    print(msg, file=sys.stderr)


def make_frame(img48: np.ndarray) -> np.ndarray:
    """Quadro BGR 640x480 cinza-escuro com a imagem 48x48 ampliada (INTER_CUBIC) no centro."""
    frame = np.full((FRAME_H, FRAME_W, 3), 40, np.uint8)
    big = cv2.resize(img48, (FACE_PX, FACE_PX), interpolation=cv2.INTER_CUBIC)
    x, y, w, h = FACE_BOX
    frame[y:y + h, x:x + w] = big[..., None]
    return frame


def known_box_detector(gray: np.ndarray) -> np.ndarray:
    """Detector injetado: devolve a caixa conhecida da imagem colada (use com ``detect_scale=1``)."""
    return np.array([FACE_BOX], dtype=np.int64)


def new_app(lm: LoadedModel, device: str, *, smooth: int = 12, min_conf: float = 0.40, height: int = 720) -> DemoApp:
    return DemoApp([lm], device=device, smooth=smooth, min_conf=min_conf, margin=0.0, detect_scale=1.0,
                   detector=known_box_detector, display_height=height)


def run_frames(app: DemoApp, frame: np.ndarray, n: int, t0: float = 0.0, fps: float = FPS_GIF):
    """Processa ``n`` vezes o mesmo quadro; devolve (tela final, registro final, próximo t)."""
    screen = rec = None
    for k in range(n):
        screen, rec = app.process(frame, t0 + k / fps)
    return screen, rec, t0 + n / fps


def probs_of(lm: LoadedModel, device: str, images: np.ndarray, batch: int = 32) -> np.ndarray:
    """Softmax [N, 7] das imagens, passando pelo MESMO pré-processamento da demo (quadro colado + recorte)."""
    out = []
    for i in range(0, len(images), batch):
        xs = []
        for im in images[i:i + batch]:
            gray = cv2.cvtColor(make_frame(im), cv2.COLOR_BGR2GRAY)
            xs.append(preprocess_face(gray, FACE_BOX, lm.mode, lm.size, 0.0))
        with torch.inference_mode():
            out.append(torch.softmax(lm.model(torch.cat(xs).to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def pick_for_class(pool_y, pool_p, cls: int):
    """Índice (no pool) da imagem de ``cls`` com maior probabilidade de ``cls``.

    Devolve (índice, acertou_com_confiança) ou (None, False) se não há imagem da classe;
    prefere as que o modelo prevê como ``cls``, senão a de maior probabilidade de ``cls``."""
    idx = np.flatnonzero(pool_y == cls)
    if len(idx) == 0:
        return None, False
    best = idx[np.argmax(pool_p[idx, cls])]
    return int(best), bool(pool_p[best].argmax() == cls)


def pick_uncertain(pool_p, min_conf: float):
    """Imagem de maior probabilidade máxima ainda abaixo de ``min_conf``; senão a de menor máxima (avisa)."""
    mx = pool_p.max(axis=1)
    below = np.flatnonzero(mx < min_conf)
    if len(below):
        return int(below[np.argmax(mx[below])]), True
    return int(np.argmin(mx)), False


def load_model(args) -> LoadedModel:
    from src.cnn.models import load_checkpoint

    path = resolve_checkpoint(args.checkpoint, FALLBACK_CHECKPOINT, args.checkpoint != DEFAULT_CHECKPOINT)
    if path is None:
        raise SystemExit(f"Checkpoint não encontrado: {args.checkpoint}. Pesos aleatórios não servem para "
                         "figuras de slide; treine o modelo (src/cnn/train_resnet.py) ou passe --checkpoint.")
    model, ckpt = load_checkpoint(path, device=args.device)
    return LoadedModel(ckpt["name"], model, ckpt["mode"], ckpt.get("size"))


def explain_available() -> bool:
    try:
        from src.cnn import explain  # noqa: F401
        return True
    except Exception as exc:
        _warn(f"Aviso: Grad-CAM indisponível ({type(exc).__name__}: {exc}); demo_gradcam.png foi pulada.")
        return False


# ---------------------------------------------------------------------------- figuras
def save_png(path: Path, bgr: np.ndarray) -> None:
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"não foi possível gravar {path}")


def make_screens(ctx, out: Path, written: list) -> None:
    lm, dev, X = ctx["lm"], ctx["device"], ctx["X"]
    i = ctx["joy"]
    screen, _, _ = run_frames(new_app(lm, dev, min_conf=ctx["min_conf"]), make_frame(X[i]), SHOT_FRAMES)
    save_png(out / "demo_alegria.png", screen)
    written.append(out / "demo_alegria.png")

    j = ctx["unc"]
    screen, rec, _ = run_frames(new_app(lm, dev, min_conf=ctx["min_conf"]), make_frame(X[j]), SHOT_FRAMES)
    if rec["label"] != "incerto":
        _warn(f"Aviso: a imagem escolhida não ficou 'incerto' (rótulo: {rec['label']}).")
    save_png(out / "demo_incerto.png", screen)
    written.append(out / "demo_incerto.png")

    if not ctx["explain_ok"]:
        return
    app = new_app(lm, dev, min_conf=ctx["min_conf"])
    frame = make_frame(X[i])
    _, _, t = run_frames(app, frame, SHOT_FRAMES)
    app.handle_key(ord(" "), t)
    screen, rec = app.process(frame, t)
    if not rec["gradcam"]:
        _warn("Aviso: o Grad-CAM falhou; demo_gradcam.png foi pulada.")
        return
    save_png(out / "demo_gradcam.png", screen)
    written.append(out / "demo_gradcam.png")


def make_gif(ctx, out: Path, written: list) -> None:
    lm, dev, X = ctx["lm"], ctx["device"], ctx["X"]
    order = [ctx["per_class"][c] for c in range(7) if ctx["per_class"].get(c) is not None]
    per_img = max(1, min(FPS_GIF, MAX_GIF_FRAMES // max(len(order), 1)))
    app = new_app(lm, dev, smooth=GIF_SMOOTH, min_conf=ctx["min_conf"], height=GIF_HEIGHT)
    frames, t = [], 0.0
    for i in order:
        fr = make_frame(X[i])
        for _ in range(per_img):
            screen, _ = app.process(fr, t)
            t += 1 / FPS_GIF
            frames.append(Image.fromarray(cv2.cvtColor(screen, cv2.COLOR_BGR2RGB)).quantize(colors=128, dither=0))
    path = out / "demo_barras.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / FPS_GIF), loop=0, optimize=True)
    if path.stat().st_size > 8 * 1024 * 1024:
        _warn(f"Aviso: {path.name} tem {path.stat().st_size / 1e6:.1f} MB (meta < 8 MB).")
    written.append(path)


def make_pipeline(ctx, out: Path, written: list) -> None:
    X, i = ctx["X"], ctx["joy"]
    p = ctx["pool_p"][ctx["joy_pool"]]
    frame = make_frame(X[i])
    x, y, w, h = FACE_BOX
    crop = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
    crop48 = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)

    fs = 18
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    widths = [0.11] * 5 + [0.12]
    gap = 0.04
    titles = ["Câmera", "Viola-Jones\n(detecção)", "Recorte\n48×48", "Modelo\n(rede neural)",
              "Suavização\n(média móvel)", "Barras\n(7 emoções)"]
    axes, x0 = [], 0.01
    for n, (wd, title) in enumerate(zip(widths, titles)):
        if n == 5:
            x0 += 0.10  # espaço para os nomes das emoções
        ax = fig.add_axes([x0, 0.22, wd, 0.5])
        ax.set_title(title, fontsize=fs, fontweight="bold", pad=14)
        axes.append(ax)
        x0 += wd + gap
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    for ax in axes[:5]:
        ax.set_xticks([]), ax.set_yticks([])
    axes[0].imshow(rgb)
    axes[1].imshow(rgb)
    axes[1].add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#2ecc71", linewidth=4))
    axes[2].imshow(crop48, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for ax, txt in ((axes[3], f"{ctx['lm'].name}\n\nprobabilidades\n(softmax)\npor quadro"),
                    (axes[4], "mistura os\núltimos\nquadros:\na barra\nnão treme")):
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.text(0.5, 0.5, txt, ha="center", va="center", fontsize=fs - 2)
        for s in ax.spines.values():
            s.set_linewidth(2.5)
    ax = axes[5]
    colors = ["#2ecc71" if k == int(p.argmax()) else "#5f96eb" for k in range(7)]
    ax.barh(range(7), p, color=colors)
    ax.set_yticks(range(7), EMOTIONS, fontsize=fs - 4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.tick_params(axis="x", labelsize=fs - 6)
    for k, v in enumerate(p):
        ax.text(min(v + 0.02, 0.78), k, f"{v * 100:.0f}%", va="center", fontsize=fs - 6)
    for a, b in zip(axes[:-1], axes[1:]):
        pa, pb = a.get_position(), b.get_position()
        fig.add_artist(FancyArrowPatch((pa.x1 + 0.003, 0.47), (pb.x0 - 0.003 - (0.08 if b is axes[5] else 0), 0.47),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=34,
                                       linewidth=3.5, color="#333333"))
    fig.text(0.5, 0.88, "Da câmera às barras de emoção", ha="center", fontsize=fs + 10, fontweight="bold")
    fig.text(0.5, 0.08, "Exemplo: imagem da validação da FER-2013 colada num quadro sintético",
             ha="center", fontsize=fs - 4, color="#555555")
    for ext in ("png", "pdf"):
        path = out / f"demo_pipeline.{ext}"
        fig.savefig(path, dpi=150)
        written.append(path)
    plt.close(fig)


# ---------------------------------------------------------------------------- principal
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gera as figuras da demo para os slides (grava só em --out-dir).")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--out-dir", default="reports/figures/demo")
    p.add_argument("--only", choices=ONLY, default="all")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-conf", type=float, default=0.40)
    p.add_argument("--scan", type=int, default=600, help="quantas imagens da validação examinar (amostra fixa pela seed)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    lm = load_model(args)
    X, y, ids = data.load_fer2013("val")  # só a validação, nunca o teste
    rng = np.random.default_rng(args.seed)
    pool = np.sort(rng.choice(len(X), size=min(args.scan, len(X)), replace=False))
    pool_p = probs_of(lm, args.device, X[pool])
    pool_y = y[pool]

    ctx = dict(lm=lm, device=args.device, X=X, min_conf=args.min_conf, pool_p=pool_p, per_class={})
    k, confident = pick_for_class(pool_y, pool_p, JOY)
    if k is None:
        raise SystemExit("A amostra da validação não tem imagens de alegria; aumente --scan.")
    if not confident:
        _warn("Aviso: nenhuma imagem de alegria foi prevista como alegria; usando a de maior probabilidade.")
    ctx["joy_pool"], ctx["joy"] = k, int(pool[k])
    u, below = pick_uncertain(pool_p, args.min_conf)
    if not below:
        _warn(f"Aviso: nenhuma imagem ficou abaixo de min_conf={args.min_conf}; usando a de menor confiança.")
    ctx["unc"] = int(pool[u])
    for c in range(7):
        kc, _ = pick_for_class(pool_y, pool_p, c)
        ctx["per_class"][c] = None if kc is None else int(pool[kc])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if args.only in ("all", "screens"):
        ctx["explain_ok"] = explain_available()
        make_screens(ctx, out, written)
    if args.only in ("all", "gif"):
        make_gif(ctx, out, written)
    if args.only in ("all", "pipeline"):
        make_pipeline(ctx, out, written)

    print("\nArquivos gravados:")
    for f in written:
        print(f"  {f}  ({f.stat().st_size / 1024:.0f} KB)")
    print("\nImagens da validação usadas (posição na validação / id no CSV):")
    for name, i in (("alegria", ctx["joy"]), ("incerto", ctx["unc"])):
        print(f"  {name}: {i} / {int(ids[i])}")
    if args.only in ("all", "gif"):
        print("  gif: " + ", ".join(f"{EMOTIONS[c]}={i} / {int(ids[i])}" for c, i in ctx["per_class"].items() if i is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
