"""Desenho da tela da demo ao vivo (vídeo + painel lateral).

Este módulo só desenha: recebe tudo pronto no ``Overlay`` e não decide nada. Não grava nada
em disco e não usa rede. Pensado para projetor: contraste alto, fontes grandes, barras grossas.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.common.data import EMOTIONS

_FONT_CANDIDATES = ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf")
_BOLD_CANDIDATES = ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf")

# cores RGB
PANEL_BG = (16, 18, 26)
TEXT = (245, 245, 245)
MUTED = (170, 175, 190)
TRACK = (44, 48, 62)
BAR = (95, 150, 235)
WINNER = (70, 225, 120)
CLASSIC = (245, 175, 50)
MAIN_BOX = (70, 225, 120)
OTHER_BOX = (150, 150, 150)
WARN = (255, 200, 60)
BAD = (255, 90, 90)


@lru_cache(maxsize=None)
def _load(candidates: tuple[str, ...], size: int):
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Fonte TrueType com acentos, em cache. Tenta arial, segoeui e DejaVuSans; senão a padrão do PIL."""
    size = max(int(size), 6)
    font = _load(_BOLD_CANDIDATES if bold else _FONT_CANDIDATES, size)
    if font is None:
        font = _load(_FONT_CANDIDATES, size)
    return font if font is not None else ImageFont.load_default(size)


@dataclass
class Overlay:
    faces: list[tuple[tuple[int, int, int, int], str, bool]]
    probs: np.ndarray | None = None
    winner: int | None = None
    crop48: np.ndarray | None = None
    model_name: str = ""
    fps: float = 0.0
    status: str = ""
    gradcam: np.ndarray | None = None
    classic_probs: np.ndarray | None = None
    classic_name: str = ""
    game: dict | None = None


def gradcam_overlay(crop48: np.ndarray, cam: np.ndarray, size: int) -> np.ndarray:
    """BGR size x size: recorte ampliado (cinza) com o mapa (JET) misturado a 50%."""
    gray = crop48 if crop48.ndim == 2 else cv2.cvtColor(crop48, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(cv2.resize(gray, (size, size), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    c = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(base, 0.5, heat, 0.5, 0)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return r - l, b - t


def _fit(draw, text: str, size: int, max_w: int, bold: bool = False):
    """Reduz a fonte até o texto caber em max_w (mínimo 10 px)."""
    size = int(size)
    while size > 10:
        font = get_font(size, bold)
        if _text_size(draw, text, font)[0] <= max_w:
            return font
        size -= 1
    return get_font(10, bold)


def label_y(y0: int, y1: int, bh: int, min_y: int, H: int) -> int:
    """Posição vertical do rótulo: acima da caixa se couber abaixo de ``min_y`` (faixa do jogo);
    senão logo abaixo da caixa; senão dentro dela, no topo. Nunca invade ``[0, min_y)``."""
    if y0 - bh >= min_y:
        return y0 - bh
    if y1 + bh <= H:
        return y1
    return max(y0, min_y)


def _draw_faces(draw: ImageDraw.ImageDraw, ov: Overlay, sx: float, sy: float, vw: int, H: int) -> None:
    min_y = int(H * 0.10) if ov.game else 0
    font = get_font(H / 26, bold=True)
    for (x, y, w, h), text, main in ov.faces:
        x0, y0, x1, y1 = int(x * sx), int(y * sy), int((x + w) * sx), int((y + h) * sy)
        color = MAIN_BOX if main else OTHER_BOX
        draw.rectangle([x0, y0, x1, y1], outline=color, width=max(3, round(H / 90)) if main else 1)
        if not text:
            continue
        tw, th = _text_size(draw, text, font)
        pad = max(3, H // 150)
        bh = th + 2 * pad + 4
        ty = label_y(y0, y1, bh, min_y, H)
        tx = min(max(x0, 0), max(vw - tw - 2 * pad, 0))
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + bh], fill=(10, 10, 14))
        draw.text((tx + pad, ty + pad), text, font=font, fill=color if main else TEXT)


def _draw_game(draw, ov: Overlay, vw: int, H: int) -> None:
    g = ov.game
    if not g:
        return
    band = int(H * 0.10)
    draw.rectangle([0, 0, vw, band], fill=(10, 10, 14))
    target = str(g.get("target", "")).upper()
    score = f"placar {g.get('hits', 0)}/{g.get('total', 0)}"
    if g.get("phase") == "result":
        hit = g.get("last_hit")
        text = f"{'ACERTOU' if hit else 'ERROU'}  ·  era {target}  ·  {score}"
        color = WINNER if hit else BAD
    else:
        text = f"Faça: {target}  {max(g.get('remaining', 0.0), 0.0):.0f} s  ·  {score}"
        color = WARN
    font = _fit(draw, text, H / 18, vw - 20, bold=True)
    tw, th = _text_size(draw, text, font)
    draw.text(((vw - tw) // 2, (band - th) // 2 - 2), text, font=font, fill=color)


def _draw_bars(draw, ov: Overlay, x0: int, y0: int, pw: int, row_h: int, H: int) -> None:
    classic = ov.classic_probs is not None
    has_face = ov.probs is not None
    name_font = get_font(H / 24)
    win_font = get_font(H / 21, bold=True)
    bar_h = max(5, round(row_h * (0.13 if classic else 0.28)))
    gap = max(2, bar_h // 5)
    for i, name in enumerate(EMOTIONS):
        y = y0 + i * row_h
        win = has_face and ov.winner == i
        p = float(ov.probs[i]) if has_face else 0.0
        font = win_font if win else name_font
        draw.text((x0, y), name, font=font, fill=WINNER if win else TEXT)
        pct = f"{round(p * 100)}%" if has_face else "–"
        tw, _ = _text_size(draw, pct, font)
        draw.text((x0 + pw - tw, y), pct, font=font, fill=WINNER if win else TEXT)
        by = y + int(H / 24 * (1.2 if classic else 1.3))
        bars = [(p, WINNER if win else BAR)]
        if classic:
            bars.append((float(ov.classic_probs[i]), CLASSIC))
        for k, (val, col) in enumerate(bars):
            top = by + k * (bar_h + gap)
            draw.rectangle([x0, top, x0 + pw, top + bar_h], fill=TRACK)
            if val > 0:
                draw.rectangle([x0, top, x0 + max(int(pw * min(val, 1.0)), 2), top + bar_h], fill=col)


def compose(frame_bgr: np.ndarray, ov: Overlay, height: int | None = None) -> np.ndarray:
    """Monta a tela: vídeo à esquerda e painel lateral à direita. Não altera ``frame_bgr``."""
    fh, fw = frame_bgr.shape[:2]
    H = max(int(height) if height else fh, 480)
    vw = max(int(round(fw * H / fh)), 2)
    pw_total = int(round(vw * 0.4))
    video = cv2.resize(frame_bgr, (vw, H), interpolation=cv2.INTER_LINEAR if H >= fh else cv2.INTER_AREA)

    canvas = Image.new("RGB", (vw + pw_total, H), PANEL_BG)
    canvas.paste(Image.fromarray(cv2.cvtColor(video, cv2.COLOR_BGR2RGB)), (0, 0))
    draw = ImageDraw.Draw(canvas)

    _draw_game(draw, ov, vw, H)
    _draw_faces(draw, ov, vw / fw, H / fh, vw, H)

    m = max(int(H * 0.025), 8)
    x0 = vw + m
    pw = pw_total - 2 * m
    draw.text((x0, int(H * 0.015)), "Emoção", font=get_font(H / 15, bold=True), fill=TEXT)
    if ov.classic_probs is not None:
        ly = int(H * 0.095)
        lf = get_font(H / 34)
        draw.rectangle([x0, ly + 3, x0 + 12, ly + 15], fill=BAR)
        draw.text((x0 + 18, ly - 2), ov.model_name or "rede", font=lf, fill=TEXT)
        cx = x0 + pw // 2
        draw.rectangle([cx, ly + 3, cx + 12, ly + 15], fill=CLASSIC)
        draw.text((cx + 18, ly - 2), ov.classic_name or "clássico", font=lf, fill=TEXT)

    bars_y = int(H * 0.135)
    row_h = int(H * (0.072 if ov.classic_probs is not None else 0.068))
    _draw_bars(draw, ov, x0, bars_y, pw, row_h, H)
    if ov.probs is None:
        f = get_font(H / 22, bold=True)
        tw, th = _text_size(draw, "nenhum rosto", f)
        cy = bars_y + 7 * row_h // 2
        draw.rectangle([x0 + (pw - tw) // 2 - 10, cy - th, x0 + (pw + tw) // 2 + 10, cy + th], fill=PANEL_BG)
        draw.text((x0 + (pw - tw) // 2, cy - th // 2), "nenhum rosto", font=f, fill=WARN)

    # "o que a rede vê" e Grad-CAM
    foot_h = int(H * 0.085)
    top = bars_y + 7 * row_h + int(H * 0.012)
    cap_h = int(H / 30) + 6
    side = min(H - foot_h - top - cap_h - 4, (pw - m) // 2 if ov.gradcam is not None else pw, int(H * 0.30))
    if ov.crop48 is not None and side >= 24:
        crop = ov.crop48 if ov.crop48.ndim == 2 else cv2.cvtColor(ov.crop48, cv2.COLOR_BGR2GRAY)
        big = cv2.resize(crop, (side, side), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(big).convert("RGB"), (x0, top))
        cap = "o que a rede vê"
        draw.text((x0, top + side + 2), cap, font=_fit(draw, cap, H / 32, side), fill=MUTED)
        if ov.gradcam is not None:
            gx = x0 + side + m
            go = gradcam_overlay(crop, ov.gradcam, side)
            canvas.paste(Image.fromarray(cv2.cvtColor(go, cv2.COLOR_BGR2RGB)), (gx, top))
            draw.text((gx, top + side + 2), "Grad-CAM", font=_fit(draw, "Grad-CAM", H / 32, side), fill=MUTED)

    # rodapé
    fy = H - foot_h
    draw.line([vw, fy, vw + pw_total, fy], fill=TRACK, width=2)
    info = f"FPS {ov.fps:.0f}" + (f" · {ov.model_name}" if ov.model_name else "")
    draw.text((x0, fy + 4), info, font=_fit(draw, info, H / 26, pw), fill=TEXT)
    if ov.status:
        sf = _fit(draw, ov.status, H / 28, pw, bold=True)
        draw.text((x0, fy + 4 + int(H / 26 * 1.25)), ov.status, font=sf, fill=WARN)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
