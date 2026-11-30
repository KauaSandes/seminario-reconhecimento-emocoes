"""Lógica pura da demo ao vivo: recorte, suavização, rastreio do rosto e modo jogo.

Sem janelas, sem disco e sem relógio: o tempo (segundos) é sempre recebido como argumento,
o que deixa tudo testável. Nada aqui grava arquivos nem usa rede.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.common.data import EMOTIONS, IMG_SIZE

UNCERTAIN = "incerto"
DEFAULT_MARGIN = 0.1


def crop_face(gray: np.ndarray, box, margin: float = DEFAULT_MARGIN) -> np.ndarray:
    """Recorta a caixa (x, y, w, h) com ``margin`` (fração de w e h acrescentada de cada lado;
    aceita negativo de até -0.3 para apertar), corta nas bordas e devolve uint8 48x48 (INTER_AREA).

    Caixa totalmente fora da imagem ou degenerada levanta ``ValueError``.
    """
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError(f"caixa degenerada: {tuple(box)}")
    if margin < -0.3:
        raise ValueError(f"margem fora do intervalo aceito (>= -0.3): {margin}")
    x0, x1 = int(round(x - margin * w)), int(round(x + w + margin * w))
    y0, y1 = int(round(y - margin * h)), int(round(y + h + margin * h))
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"caixa fora da imagem: {tuple(box)}")
    patch = np.ascontiguousarray(gray[y0:y1, x0:x1], dtype=np.uint8)
    return cv2.resize(patch, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def largest_box(boxes) -> tuple[int, int, int, int] | None:
    """Caixa de maior área (w*h); ``None`` se não houver nenhuma."""
    if boxes is None or len(boxes) == 0:
        return None
    best = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
    return tuple(int(v) for v in best)


def box_iou(a, b) -> float:
    """Interseção sobre união de duas caixas (x, y, w, h)."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


class ProbSmoother:
    """Média móvel exponencial das probabilidades. ``alpha = 2 / (span + 1)``; ``span <= 1`` desliga."""

    def __init__(self, span: int = 12):
        self.span = span
        self.alpha = 1.0 if span <= 1 else 2.0 / (span + 1)
        self._value: np.ndarray | None = None

    def update(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if self._value is None or self.alpha >= 1.0:
            self._value = p.copy()
        else:
            self._value = self.alpha * p + (1.0 - self.alpha) * self._value
        total = self._value.sum()
        if total > 0:
            self._value = self._value / total
        return self._value.copy()

    def reset(self) -> None:
        self._value = None

    @property
    def value(self) -> np.ndarray | None:
        return None if self._value is None else self._value.copy()


def decide_label(probs: np.ndarray, min_conf: float) -> tuple[int | None, float]:
    """(classe, confiança); a classe é ``None`` se a confiança ficar abaixo de ``min_conf``."""
    probs = np.asarray(probs)
    cls = int(probs.argmax())
    conf = float(probs[cls])
    return (cls if conf >= min_conf else None), conf


def label_text(cls: int | None, conf: float) -> str:
    """Texto "alegria 87%" ou "incerto"."""
    if cls is None:
        return UNCERTAIN
    return f"{EMOTIONS[cls]} {conf * 100:.0f}%"


@dataclass
class TrackState:
    box: tuple[int, int, int, int] | None  # caixa a desenhar/classificar (None = nenhum rosto)
    detected: bool  # True se veio de detecção neste quadro
    reset: bool  # True no quadro em que a suavização deve ser zerada


class FaceTracker:
    """Segue só o maior rosto.

    Com detecção: escolhe a maior caixa; se já havia caixa e IoU(anterior, nova) < ``new_person_iou``,
    é outra pessoa/posição e ``reset=True``. Sem detecção: até ``hold_s`` desde a última detecção mantém
    a caixa (``detected=False``); depois disso ``box=None``; ao passar de ``reset_s``, ``reset=True``
    uma única vez e a caixa é esquecida.
    """

    def __init__(self, hold_s: float = 0.5, reset_s: float = 1.0, new_person_iou: float = 0.2):
        self.hold_s, self.reset_s, self.new_person_iou = hold_s, reset_s, new_person_iou
        self._box: tuple[int, int, int, int] | None = None
        self._t_det: float = 0.0

    def update(self, boxes, t: float) -> TrackState:
        new = largest_box(boxes)
        if new is not None:
            reset = self._box is not None and box_iou(self._box, new) < self.new_person_iou
            self._box, self._t_det = new, t
            return TrackState(new, True, reset)
        if self._box is None:
            return TrackState(None, False, False)
        dt = t - self._t_det
        if dt <= self.hold_s:
            return TrackState(self._box, False, False)
        if dt > self.reset_s:
            self._box = None
            return TrackState(None, False, True)
        return TrackState(None, False, False)


class GameMode:
    """Modo jogo opcional (tecla p). Fases: "off", "countdown", "result".

    ``toggle(t)``: off -> zera o placar e começa a rodada (alvo sorteado com ``rng``, prazo t+round_s);
    ligado -> off. ``update(t, predicted_cls)``: em "countdown", ao chegar ao prazo, acerto =
    (predicted_cls == alvo), soma no placar e vai para "result" por ``pause_s``; depois sorteia nova
    rodada. ``predicted_cls`` None conta como erro.
    """

    def __init__(self, round_s: float = 5.0, pause_s: float = 2.0, rng: np.random.Generator | None = None):
        self.round_s, self.pause_s = round_s, pause_s
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.phase: str = "off"
        self.target: int | None = None
        self.hits: int = 0
        self.total: int = 0
        self.last_hit: bool | None = None
        self._deadline: float = 0.0
        self._result_until: float = 0.0

    def _new_round(self, t: float) -> None:
        self.target = int(self.rng.integers(len(EMOTIONS)))
        self.phase = "countdown"
        self._deadline = t + self.round_s
        self.last_hit = None

    def toggle(self, t: float) -> None:
        if self.phase != "off":
            self.phase, self.target, self.last_hit = "off", None, None
            return
        self.hits = self.total = 0
        self._new_round(t)

    def update(self, t: float, predicted_cls: int | None) -> None:
        if self.phase == "countdown" and t >= self._deadline:
            self.last_hit = predicted_cls is not None and predicted_cls == self.target
            self.total += 1
            self.hits += int(self.last_hit)
            self.phase = "result"
            self._result_until = t + self.pause_s
        elif self.phase == "result" and t >= self._result_until:
            self._new_round(t)

    def remaining(self, t: float) -> float:
        """Segundos até o fim da rodada (0 fora de "countdown")."""
        if self.phase != "countdown":
            return 0.0
        return max(0.0, self._deadline - t)
