"""Demo ao vivo: detecta o rosto (Viola-Jones) e classifica a emoção com a rede treinada.

Uso (a partir da raiz do repositório):

    python -m src.cnn.webcam_demo                              # câmera 0, resnet18_final.pt
    python -m src.cnn.webcam_demo --video clipe.mp4 --loop     # plano B: vídeo gravado antes
    python -m src.cnn.webcam_demo --fullscreen --smooth 12 --min-conf 0.4 --all-faces

Opções principais: ``--camera N`` ou ``--video ARQUIVO`` (``--loop`` repete o vídeo);
``--checkpoint`` e ``--alt-checkpoint`` (segundo modelo, tecla m); ``--device``; ``--headless`` (sem
janela); ``--fullscreen``; ``--no-mirror``; ``--smooth`` (janela da média móvel exponencial);
``--min-conf`` (abaixo disso mostra "incerto"); ``--margin`` (margem do recorte, ver
``python -m src.cnn.demo_crops``); ``--all-faces``; ``--detect-scale`` e ``--detect-every``
(desempenho do detector); ``--display-height`` (altura da tela composta, padrão 720); ``--max-frames``; ``--compare-classic`` (pendente).

Teclas: q ou ESC sai; ESPAÇO congela o quadro e calcula o Grad-CAM do rosto principal (de novo, volta
ao vivo); m alterna entre os dois modelos; p liga/desliga o modo jogo.

Privacidade: a demo NÃO grava nada em disco (nem quadros, nem recortes, nem vídeo) e NÃO usa a rede.
Tudo é processado em memória e descartado a cada quadro. O vídeo do plano B, se usado, é só lido.

O pré-processamento reutiliza ``src.cnn.datasets.build_transform`` (a transformação da validação).
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.cnn.datasets import build_transform
from src.cnn.demo_logic import (
    DEFAULT_MARGIN, FaceTracker, GameMode, ProbSmoother, crop_face, decide_label, label_text,
)
from src.cnn.demo_render import Overlay, compose
from src.common.data import EMOTIONS
from src.common.utils import detect_faces

MARGIN = DEFAULT_MARGIN  # compatibilidade
DEFAULT_CHECKPOINT = "checkpoints/resnet18_final.pt"
FALLBACK_CHECKPOINT = "checkpoints/resnet18.pt"
DEFAULT_ALT = "checkpoints/cnn_scratch_final.pt"
FALLBACK_ALT = "checkpoints/cnn_scratch.pt"
WINDOW = "Emoções (q sai · espaço Grad-CAM · m modelo · p jogo)"
FPS_ALPHA = 0.1
RECONNECT_S = 10.0  # por quanto tempo tenta reabrir a câmera antes de desistir
RECONNECT_BACKOFF_S = 0.5
FROZEN_HINT = "aperte espaço para voltar ao vivo"


def _warn(msg: str) -> None:
    print(msg, file=sys.stderr)


def resolve_checkpoint(path: str, fallback: str, user_given: bool) -> Path | None:
    """``path`` se existir; senão ``fallback`` (com aviso) quando o usuário não escolheu ``path``."""
    if Path(path).is_file():
        return Path(path)
    if not user_given and Path(fallback).is_file():
        _warn(f"Aviso: {path} não existe; usando {fallback}.")
        return Path(fallback)
    return None


def preprocess_face(gray: np.ndarray, box, mode: str, size: int | None, margin: float = MARGIN) -> torch.Tensor:
    """Recorta o rosto (``crop_face``) e devolve o tensor de entrada [1, C, H, W]."""
    face = crop_face(gray, box, margin)
    return build_transform(mode, augment=False, size=size)(face).unsqueeze(0)


def predict_frame(frame_bgr, model, mode, size, device, detector=detect_faces, margin: float = MARGIN):
    """Devolve [(caixa, classe prevista, probabilidades softmax [7])] para cada rosto do quadro."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    boxes = detector(gray)
    if len(boxes) == 0:
        return []
    batch = torch.cat([preprocess_face(gray, b, mode, size, margin) for b in boxes]).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(batch), dim=1).cpu().numpy()
    return [(tuple(int(v) for v in b), int(p.argmax()), p) for b, p in zip(boxes, probs)]


@dataclass
class LoadedModel:
    name: str
    model: torch.nn.Module
    mode: str
    size: int | None


class DemoApp:
    """Estado da demo: detecção, rastreio, suavização, Grad-CAM, jogo. Sem janelas nem disco."""

    def __init__(self, models: list[LoadedModel], *, device="cpu", smooth=12, min_conf=0.40, margin=MARGIN,
                 all_faces=False, detect_scale=0.5, detect_every=1, detector=detect_faces, rng=None,
                 display_height=720):
        if not models:
            raise ValueError("é preciso pelo menos um modelo")
        self.models, self.device, self.display_height = models, device, display_height
        self.min_conf, self.margin, self.all_faces = min_conf, margin, all_faces
        self.detect_scale, self.detect_every, self.detector = detect_scale, max(1, int(detect_every)), detector
        self.smoother = ProbSmoother(smooth)
        self.tracker = FaceTracker()
        self.game = GameMode(rng=rng)
        self.model_idx = 0
        self.frozen = False
        self.frame_idx = 0
        self.fps = 0.0
        self._t_prev: float | None = None
        self._boxes = np.zeros((0, 4), dtype=np.int64)
        self._freeze_pending = False
        self._snap: tuple[Overlay, dict, np.ndarray] | None = None
        self._cam: np.ndarray | None = None
        self._cam_msg = ""
        self._notice, self._notice_until = "", 0.0
        self._freeze_t: float | None = None
        self._paused = 0.0  # tempo total congelado: não conta na rodada do jogo
        self._x: torch.Tensor | None = None  # entrada da última classificação do rosto principal
        self._cls: int | None = None
        self._crop48: np.ndarray | None = None
        self._label: str | None = None

    @property
    def current(self) -> LoadedModel:
        return self.models[self.model_idx]

    # ------------------------------------------------------------------ teclas
    def game_time(self, t: float) -> float:
        """Relógio do jogo: o tempo congelado não conta."""
        return t - self._paused

    def handle_key(self, key: int, t: float) -> bool:
        """Trata uma tecla (sem diferenciar maiúsculas); ``False`` = sair."""
        if 65 <= key <= 90:
            key += 32
        if key in (ord("q"), 27):
            return False
        if key == ord(" "):
            if self.frozen:
                self.frozen, self._freeze_pending, self._snap = False, False, None
                self._cam, self._cam_msg = None, ""
                self._paused += t - (self._freeze_t if self._freeze_t is not None else t)
                self._freeze_t = None
            else:
                self.frozen, self._freeze_pending, self._freeze_t = True, True, t
        elif key in (ord("m"), ord("p")) and self.frozen:
            self._notice, self._notice_until = FROZEN_HINT, t + 2.0
        elif key == ord("m"):
            if len(self.models) > 1:
                self.model_idx = (self.model_idx + 1) % len(self.models)
                self.smoother.reset()
                self._x = self._cls = self._crop48 = self._label = None
                self._notice, self._notice_until = f"modelo: {self.current.name}", t + 2.0
            else:
                self._notice, self._notice_until = "só há um modelo carregado", t + 2.0
        elif key == ord("p"):
            self.game.toggle(self.game_time(t))
        return True

    # --------------------------------------------------------------- detecção
    def _detect(self, gray: np.ndarray) -> np.ndarray:
        s = self.detect_scale
        small = gray if s >= 1.0 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if self.detector is detect_faces:
            m = max(int(round(30 * min(s, 1.0))), 10)
            boxes = detect_faces(small, min_size=(m, m))
        else:
            boxes = np.asarray(self.detector(small)).reshape(-1, 4)
        if s < 1.0 and len(boxes):
            boxes = np.rint(np.asarray(boxes, dtype=np.float64) / s).astype(np.int64)
        return np.asarray(boxes, dtype=np.int64).reshape(-1, 4)

    def _classify(self, gray: np.ndarray, box) -> tuple[torch.Tensor, np.ndarray]:
        lm = self.current
        x = preprocess_face(gray, box, lm.mode, lm.size, self.margin).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(lm.model(x), dim=1)[0].cpu().numpy()
        return x, probs

    def _update_fps(self, t: float) -> None:
        if self._t_prev is not None and t > self._t_prev:
            inst = 1.0 / (t - self._t_prev)
            self.fps = inst if self.fps == 0.0 else (1 - FPS_ALPHA) * self.fps + FPS_ALPHA * inst
        self._t_prev = t

    # ---------------------------------------------------------------- quadro
    def process(self, frame_bgr: np.ndarray, t: float) -> tuple[np.ndarray, dict]:
        """Processa um quadro; devolve (tela composta, registro do quadro)."""
        idx = self.frame_idx
        self.frame_idx += 1
        if self.frozen and not self._freeze_pending and self._snap is not None:
            ov, rec, frame = self._snap
            rec = dict(rec, frame=idx, frozen=True, gradcam=self._cam is not None, fps=round(self.fps, 2),
                       status=self._status(t))
            return compose(frame, replace(ov, fps=self.fps, status=rec["status"]), self.display_height), rec
        self._update_fps(t)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if idx % self.detect_every == 0 or self._boxes is None:
            self._boxes = self._detect(gray)
        boxes = self._boxes
        st = self.tracker.update(boxes, t)
        if st.reset:
            self.smoother.reset()
            self._x = self._cls = self._crop48 = self._label = None

        probs = smoothed = None
        faces: list = []
        cls: int | None = None
        winner: int | None = None
        error = None
        main = st.box
        if main is not None:
            try:
                if st.detected or self.smoother.value is None:
                    self._x, probs = self._classify(gray, main)
                    smoothed = self.smoother.update(probs)
                    self._crop48 = crop_face(gray, main, self.margin)
                else:
                    smoothed = self.smoother.value
                cls, conf = decide_label(smoothed, self.min_conf)
                self._label = label_text(cls, conf)
                self._cls = int(smoothed.argmax())
                winner = cls
                faces.append((tuple(main), self._label, True))
            except Exception as exc:  # caixa degenerada etc.: não derruba a demo
                error = f"{type(exc).__name__}: {exc}"
                _warn(f"Aviso: falha ao classificar o quadro {idx}: {error}")
                faces.append((tuple(main), "", True))
                smoothed = None
        else:
            self._x = self._cls = self._crop48 = self._label = None
        if self.all_faces and st.detected:
            for b in boxes:
                b = tuple(int(v) for v in b)
                if b == main:
                    continue
                try:
                    _, p = self._classify(gray, b)
                    c, cf = decide_label(p, self.min_conf)
                    faces.append((b, label_text(c, cf), False))
                except Exception:
                    faces.append((b, "", False))

        if self.game.phase != "off":
            self.game.update(self.game_time(t), cls)

        if self.frozen and self._freeze_pending:
            self._compute_gradcam(main is not None and self._x is not None)
            self._freeze_pending = False

        status = self._status(t)
        game = None
        if self.game.phase != "off":
            game = {"target": EMOTIONS[self.game.target], "remaining": self.game.remaining(self.game_time(t)),
                    "hits": self.game.hits, "total": self.game.total, "last_hit": self.game.last_hit,
                    "phase": self.game.phase}
        ov = Overlay(faces=faces, probs=smoothed, winner=winner, crop48=self._crop48 if smoothed is not None else None,
                     model_name=self.current.name, fps=self.fps, status=status,
                     gradcam=self._cam, game=game)
        rec = {"frame": idx, "model": self.current.name, "n_faces": int(len(boxes)),
               "box": tuple(int(v) for v in main) if main is not None else None,
               "probs": probs.copy() if probs is not None else None,
               "smoothed": smoothed.copy() if smoothed is not None else None,
               "label": self._label if smoothed is not None else None,
               "frozen": self.frozen, "gradcam": self._cam is not None,
               "game": self.game.phase, "fps": round(self.fps, 2),
               "held": main is not None and not st.detected, "reset": bool(st.reset), "status": status}
        if error:
            rec["error"] = error
        screen = compose(frame_bgr, ov, self.display_height)
        if self.frozen:
            self._snap = (ov, rec, frame_bgr.copy())
        return screen, rec

    def _status(self, t: float) -> str:
        parts = []
        if self.frozen:
            parts.append("CONGELADO: espaço volta ao vivo")
            if self._cam_msg:
                parts.append(self._cam_msg)
        if self._notice and t < self._notice_until:
            parts.append(self._notice)
        return " · ".join(parts)

    def _compute_gradcam(self, has_face: bool) -> None:
        """Calcula UMA vez o Grad-CAM do rosto principal (fora de inference_mode)."""
        self._cam = None
        if not has_face:
            self._cam_msg = "sem rosto para o Grad-CAM"
            return
        try:
            from src.cnn import explain  # import tardio: vem do Kauã

            model = self.current.model
            self._cam = explain.gradcam(model, self._x, target_class=self._cls,
                                        target_layer=explain.get_target_layer(model))
            self._cam_msg = ""
        except Exception as exc:  # ImportError ou falha do Grad-CAM
            self._cam = None
            self._cam_msg = "Grad-CAM indisponível"
            _warn(f"Aviso: Grad-CAM indisponível ({type(exc).__name__}: {exc})")


# -------------------------------------------------------------------- execução
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=None, help="índice da câmera (padrão 0)")
    src.add_argument("--video", default=None, help="arquivo de vídeo (plano B)")
    p.add_argument("--loop", action="store_true", help="repete o vídeo")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                   help="modelo principal (padrão %(default)s; sem ele, usa checkpoints/resnet18.pt)")
    p.add_argument("--alt-checkpoint", default=DEFAULT_ALT,
                   help="segundo modelo, tecla m (padrão %(default)s; sem ele, checkpoints/cnn_scratch.pt)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cpu ou cuda (padrão: cuda se disponível)")
    p.add_argument("--headless", action="store_true", help="sem janela")
    p.add_argument("--fullscreen", action="store_true", help="tela cheia (projetor)")
    p.add_argument("--no-mirror", action="store_true", help="não espelha a imagem")
    p.add_argument("--smooth", type=int, default=12,
                   help="janela da média móvel exponencial, em quadros (1 desliga; padrão %(default)s)")
    p.add_argument("--min-conf", type=float, default=0.40,
                   help='abaixo desta confiança mostra "incerto" (padrão %(default)s)')
    p.add_argument("--margin", type=float, default=MARGIN,
                   help="margem do recorte, fração da caixa de cada lado (padrão %(default)s)")
    p.add_argument("--all-faces", action="store_true", help="classifica todos os rostos, não só o maior")
    p.add_argument("--detect-scale", type=float, default=0.5,
                   help="escala da imagem para o Viola-Jones (padrão %(default)s)")
    p.add_argument("--detect-every", type=int, default=1,
                   help="detecta a cada N quadros e reaproveita a caixa (padrão %(default)s)")
    p.add_argument("--display-height", type=int, default=720,
                   help="altura da tela composta (em --fullscreen a janela amplia sozinha)")
    p.add_argument("--max-frames", type=int, default=None, help="para depois de N quadros (testes)")
    p.add_argument("--compare-classic", default=None, metavar="CAMINHO",
                   help="modelo clássico da Frente B (pendente: a Frente B ainda não expõe a predição)")
    return p


def _load_models(args) -> list[LoadedModel]:
    from src.cnn.models import load_checkpoint  # import tardio

    main_path = resolve_checkpoint(args.checkpoint, FALLBACK_CHECKPOINT, args.checkpoint != DEFAULT_CHECKPOINT)
    if main_path is None:
        raise SystemExit(f"Checkpoint não encontrado: {args.checkpoint}")
    out = []
    paths = [main_path]
    alt = resolve_checkpoint(args.alt_checkpoint, FALLBACK_ALT, args.alt_checkpoint != DEFAULT_ALT)
    if alt is None:
        _warn("Aviso: segundo modelo não encontrado; a tecla m fica desativada.")
    else:
        paths.append(alt)
    for p in paths:
        model, ckpt = load_checkpoint(p, device=args.device)
        out.append(LoadedModel(ckpt["name"], model, ckpt["mode"], ckpt.get("size")))
    return out


def _new_capture(source):
    """Abre câmera (int) ou vídeo (str). Ponto único, para os testes trocarem por uma câmera falsa."""
    return cv2.VideoCapture(source)


def _disconnected_screen(last: np.ndarray | None, height: int) -> np.ndarray:
    """Tela "câmera desconectada": a última tela escurecida (ou fundo preto) com o texto por cima."""
    from PIL import Image, ImageDraw

    from src.cnn.demo_render import get_font

    if last is not None:
        base = (last * 0.3).astype(np.uint8)
    else:
        base = np.zeros((height, int(height * 16 / 9), 3), np.uint8)
    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    text = "câmera desconectada, tentando reconectar..."
    font = get_font(max(img.height // 22, 14), bold=True)
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((img.width - (right - left)) // 2, (img.height - (bottom - top)) // 2), text, font=font,
              fill=(255, 200, 60))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _open_source(args) -> tuple[cv2.VideoCapture, bool]:
    if args.video is not None:
        if not Path(args.video).is_file():
            raise SystemExit(f"Vídeo não encontrado: {args.video}")
        cap, is_cam = _new_capture(args.video), False
    else:
        cam = 0 if args.camera is None else args.camera
        cap, is_cam = _new_capture(cam), True
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Não foi possível abrir {'a câmera' if is_cam else 'o vídeo'}.")
    return cap, is_cam


def run(args, *, models: list[LoadedModel] | None = None, detector=None, keys=None,
        clock=time.perf_counter, sleep=time.sleep) -> list[dict]:
    """Abre a fonte, roda o laço principal e devolve os registros por quadro.

    ``models`` substitui o carregamento dos checkpoints (testes). ``keys``: {índice do quadro processado:
    tecla}, usado em ``--headless``. ``sleep`` é injetável (teste da reconexão).
    """
    if models is None:
        models = _load_models(args)
    if args.compare_classic:
        _warn("Aviso: comparação clássica pendente; seguindo sem ela.")
    app = DemoApp(models, device=args.device, smooth=args.smooth, min_conf=args.min_conf, margin=args.margin,
                  all_faces=args.all_faces, detect_scale=args.detect_scale, detect_every=args.detect_every,
                  display_height=args.display_height,
                  detector=detector if detector is not None else detect_faces)
    cap, is_cam = _open_source(args)
    keys = keys or {}
    records: list[dict] = []
    last_frame: np.ndarray | None = None
    last_screen: np.ndarray | None = None
    try:
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        while args.max_frames is None or len(records) < args.max_frames:
            if app.frozen and last_frame is not None:
                if is_cam:
                    cap.read()  # lê e descarta, para não acumular atraso
                frame = last_frame
            else:
                ok, frame = cap.read()
                if not ok and not is_cam and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                quit_ = False
                if not ok and is_cam:  # à prova de falhas: tenta reabrir por até RECONNECT_S
                    _warn("Aviso: câmera desconectada; tentando reconectar...")
                    t0 = clock()
                    while not ok and clock() - t0 < RECONNECT_S:
                        cap.release()
                        if args.headless:
                            sleep(RECONNECT_BACKOFF_S)
                        else:
                            cv2.imshow(WINDOW, _disconnected_screen(last_screen, args.display_height))
                            if cv2.waitKey(int(RECONNECT_BACKOFF_S * 1000)) & 0xFF in (ord("q"), ord("Q"), 27):
                                quit_ = True
                                break
                        cap = _new_capture(0 if args.camera is None else args.camera)
                        ok, frame = cap.read()
                if quit_:
                    break
                if not ok:
                    _warn(f"Câmera não voltou em {RECONNECT_S:.0f} s; encerrando." if is_cam
                          else "Fim do vídeo; encerrando.")
                    break
                if not args.no_mirror:
                    frame = cv2.flip(frame, 1)
                last_frame = frame
            t = clock()
            if args.headless:
                key = keys.get(len(records), -1)
                if key != -1 and not app.handle_key(key, t):
                    break
            try:
                screen, rec = app.process(frame, t)
            except Exception as exc:  # não derruba a demo
                _warn(f"Aviso: erro no quadro {len(records)}: {type(exc).__name__}: {exc}")
                screen, rec = frame, {"frame": len(records), "model": app.current.name, "error": str(exc)}
            records.append(rec)
            last_screen = screen
            if not args.headless:
                cv2.imshow(WINDOW, screen)
                key = cv2.waitKey(1) & 0xFF
                if key != 0xFF and not app.handle_key(key, clock()):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
    return records


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    records = run(args)
    fps = [r["fps"] for r in records if r.get("fps")]
    print(f"quadros processados: {len(records)}; FPS médio: {np.mean(fps) if fps else 0.0:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
