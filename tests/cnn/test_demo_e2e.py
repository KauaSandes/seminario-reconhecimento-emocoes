"""Testes ponta a ponta da demo (src/cnn/webcam_demo.py): vídeo curto, --headless, CPU."""
import socket
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from src.cnn import webcam_demo
from src.cnn.models import build_model, save_checkpoint
from src.cnn.webcam_demo import DemoApp, LoadedModel, build_parser, main, run


def patch_explain(monkeypatch, stub):
    """Substitui src.cnn.explain pelo stub (None = import falha).

    Troca também o atributo do pacote: depois que o explain.py real foi importado por
    outro teste, ``from src.cnn import explain`` lê esse atributo antes do sys.modules.
    """
    import src.cnn
    monkeypatch.setitem(sys.modules, "src.cnn.explain", stub)
    if stub is None:
        monkeypatch.delattr(src.cnn, "explain", raising=False)
    else:
        monkeypatch.setattr(src.cnn, "explain", stub, raising=False)

N_FRAMES = 40
REPO = Path(__file__).resolve().parents[2]


class FakeModel(nn.Module):
    """Modelo minúsculo com saída controlada: ``fn(n_chamadas) -> logits [7]``."""

    def __init__(self, fn):
        super().__init__()
        self.fn, self.calls = fn, 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        out = torch.as_tensor(self.fn(self.calls), dtype=torch.float32) + self.dummy * 0
        self.calls += 1
        return out.unsqueeze(0).expand(x.shape[0], -1)


def onehot(k, scale=6.0):
    v = np.zeros(7)
    v[k] = scale
    return v


class Clock:
    def __init__(self, dt=0.1):
        self.t, self.dt = -dt, dt

    def __call__(self):
        self.t += self.dt
        return self.t


@pytest.fixture
def video(fake_data, tmp_path):
    X, _, _ = fake_data.load_fer2013("val")
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert vw.isOpened()
    for i in range(N_FRAMES):
        frame = np.full((240, 320, 3), 40, np.uint8)
        face = cv2.resize(X[i % len(X)], (96, 96))
        frame[60:156, 100:196] = face[..., None]
        vw.write(frame)
    vw.release()
    return str(path)


def make_args(video, **kw):
    argv = ["--video", video, "--headless", "--device", "cpu", "--detect-scale", "1", "--smooth", "12"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return build_parser().parse_args(argv)


def scripted_detector(scenario):
    """``scenario(i) -> lista de caixas`` para a i-ésima chamada (uma por quadro vivo)."""
    state = {"i": 0}

    def det(gray):
        i = state["i"]
        state["i"] += 1
        return np.array(scenario(i), dtype=np.int64).reshape(-1, 4)

    return det


FACE = (100, 60, 96, 96)


def one(name, fn):
    return LoadedModel(name, FakeModel(fn), "small", None)


def test_smoothing_reduces_variation(video):
    models = [one("a", lambda k: onehot(k % 2))]
    recs = run(make_args(video, max_frames=30), models=models, detector=scripted_detector(lambda i: [FACE]),
               clock=Clock())
    raw = np.array([r["probs"][0] for r in recs])
    sm = np.array([r["smoothed"][0] for r in recs])
    assert len(recs) == 30 and np.std(sm) < 0.5 * np.std(raw)


def test_uncertain_label(video):
    models = [one("a", lambda k: np.zeros(7))]
    recs = run(make_args(video, max_frames=5), models=models, detector=scripted_detector(lambda i: [FACE]),
               clock=Clock())
    assert all(r["label"] == "incerto" for r in recs)


def test_confident_label(video):
    models = [one("a", lambda k: onehot(3))]
    recs = run(make_args(video, max_frames=3), models=models, detector=scripted_detector(lambda i: [FACE]),
               clock=Clock())
    assert recs[-1]["label"].startswith("alegria ")


def test_switch_model_resets_smoothing(video):
    models = [one("a", lambda k: onehot(0)), one("b", lambda k: onehot(1))]
    recs = run(make_args(video, max_frames=12), models=models, detector=scripted_detector(lambda i: [FACE]),
               keys={5: ord("m")}, clock=Clock())
    assert [r["model"] for r in recs] == ["a"] * 5 + ["b"] * 7
    np.testing.assert_allclose(recs[5]["smoothed"], recs[5]["probs"], rtol=1e-5)  # zerou: sem herança do modelo a
    assert recs[5]["smoothed"].argmax() == 1 and recs[4]["smoothed"].argmax() == 0


def test_single_model_m_is_harmless(video):
    recs = run(make_args(video, max_frames=4), models=[one("a", lambda k: onehot(0))],
               detector=scripted_detector(lambda i: [FACE]), keys={2: ord("m")}, clock=Clock())
    assert {r["model"] for r in recs} == {"a"}


def test_freeze_gradcam_and_unfreeze(video, monkeypatch):
    calls = []

    def fake_gradcam(model, x, target_class=None, target_layer=None):
        calls.append((tuple(x.shape), target_class, target_layer))
        return np.full((48, 48), 0.5, np.float32)

    stub = types.SimpleNamespace(gradcam=fake_gradcam, get_target_layer=lambda m: "layer")
    patch_explain(monkeypatch, stub)
    recs = run(make_args(video, max_frames=25), models=[one("a", lambda k: onehot(2))],
               detector=scripted_detector(lambda i: [FACE]), keys={10: ord(" "), 20: ord(" ")}, clock=Clock())
    assert [r["frozen"] for r in recs] == [False] * 10 + [True] * 10 + [False] * 5
    assert all(r["gradcam"] for r in recs[10:20]) and not any(r["gradcam"] for r in recs[:10] + recs[20:])
    assert calls == [((1, 1, 48, 48), 2, "layer")]  # uma única vez


def test_freeze_without_explain_does_not_break(video, monkeypatch, capsys):
    patch_explain(monkeypatch, None)  # import falha
    recs = run(make_args(video, max_frames=8), models=[one("a", lambda k: onehot(2))],
               detector=scripted_detector(lambda i: [FACE]), keys={3: ord(" ")}, clock=Clock())
    assert len(recs) == 8 and recs[5]["frozen"] and not recs[5]["gradcam"]
    assert "Grad-CAM indisponível" in capsys.readouterr().err


def test_freeze_without_face(video, monkeypatch):
    stub = types.SimpleNamespace(gradcam=lambda *a, **k: pytest.fail("não deveria chamar"),
                                 get_target_layer=lambda m: None)
    patch_explain(monkeypatch, stub)
    recs = run(make_args(video, max_frames=6), models=[one("a", lambda k: onehot(2))],
               detector=scripted_detector(lambda i: []), keys={2: ord(" ")}, clock=Clock())
    assert recs[3]["frozen"] and not recs[3]["gradcam"] and recs[3]["box"] is None


def test_two_faces_main_is_largest(video):
    small = (10, 10, 40, 40)
    recs = run(make_args(video, max_frames=6), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(lambda i: [small, FACE] if i % 2 else [FACE, small]), clock=Clock())
    assert all(r["box"] == FACE and r["n_faces"] == 2 for r in recs)


def test_all_faces_flag(video):
    args = build_parser().parse_args(["--video", video, "--headless", "--device", "cpu", "--detect-scale", "1",
                                      "--all-faces", "--max-frames", "3"])
    recs = run(args, models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(lambda i: [(10, 10, 40, 40), FACE]), clock=Clock())
    assert all(r["box"] == FACE for r in recs)


def test_face_disappears_short_is_held(video):
    gone = lambda i: [] if 5 <= i < 8 else [FACE]  # noqa: E731
    recs = run(make_args(video, max_frames=12), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(gone), clock=Clock(0.1))
    assert all(r["box"] == FACE for r in recs)
    assert [r["held"] for r in recs[5:8]] == [True] * 3 and not any(r["reset"] for r in recs)
    np.testing.assert_allclose(recs[6]["smoothed"], recs[4]["smoothed"])  # mantém a última média


def test_face_gone_long_resets_smoothing(video):
    gone = lambda i: [] if 5 <= i < 20 else [FACE]  # noqa: E731
    recs = run(make_args(video, max_frames=25), models=[one("a", lambda k: onehot(k % 3))],
               detector=scripted_detector(gone), clock=Clock(0.1))
    assert recs[8]["box"] is not None and recs[11]["box"] is None and recs[11]["smoothed"] is None
    assert sum(r["reset"] for r in recs) == 1
    np.testing.assert_allclose(recs[20]["smoothed"], recs[20]["probs"], rtol=1e-5)  # recomeçou do zero


def test_face_in_other_position_resets(video):
    other = (230, 120, 60, 60)
    recs = run(make_args(video, max_frames=10), models=[one("a", lambda k: onehot(k % 3))],
               detector=scripted_detector(lambda i: [FACE] if i < 5 else [other]), clock=Clock())
    assert recs[5]["reset"] and not recs[4]["reset"] and not recs[6]["reset"]
    np.testing.assert_allclose(recs[5]["smoothed"], recs[5]["probs"], rtol=1e-5)


def test_max_frames_and_fps(video):
    recs = run(make_args(video, max_frames=10), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(lambda i: [FACE]), clock=Clock(0.1))
    assert len(recs) == 10 and recs[-1]["fps"] == pytest.approx(10.0, rel=0.01)
    recs = run(make_args(video), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(lambda i: [FACE]), clock=Clock())
    assert len(recs) == N_FRAMES  # fim do vídeo sem --loop encerra


def test_loop_and_game(video):
    args = build_parser().parse_args(["--video", video, "--headless", "--device", "cpu", "--loop",
                                      "--max-frames", str(N_FRAMES + 5)])
    recs = run(args, models=[one("a", lambda k: onehot(1))], detector=scripted_detector(lambda i: [FACE]),
               keys={2: ord("p")}, clock=Clock())
    assert len(recs) == N_FRAMES + 5
    assert recs[1]["game"] == "off" and recs[3]["game"] == "countdown"


def test_exception_in_frame_does_not_stop(video):
    def bad(i):
        return [(500, 500, 50, 50)] if i == 2 else [FACE]  # fora da imagem

    recs = run(make_args(video, max_frames=6), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(bad), clock=Clock())
    assert len(recs) == 6 and recs[2].get("error") and recs[3]["box"] == FACE


# ------------------------------------------------------------------ checkpoints
def _ckpt(path, name="cnn_scratch"):
    save_checkpoint(path, build_model(name, pretrained=False), name=name, size=None, epoch=0,
                    val_loss=0.0, history=[], args={})


def test_checkpoint_fallback_and_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args([])
    with pytest.raises(SystemExit):
        webcam_demo._load_models(args)
    _ckpt(tmp_path / "checkpoints" / "resnet18.pt")
    models = webcam_demo._load_models(args)
    err = capsys.readouterr().err
    assert len(models) == 1 and "Aviso" in err and "tecla m" in err
    with pytest.raises(SystemExit):  # o usuário escolheu um caminho que não existe: sem queda
        webcam_demo._load_models(build_parser().parse_args(["--checkpoint", "nada.pt"]))


# ------------------------------------------------------------------ privacidade
def _snapshot(root: Path):
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"}
    out = set()
    for dirpath, dirs, files in __import__("os").walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        out.update(str(Path(dirpath) / f) for f in files)
    return out


def test_privacy_nothing_written_and_no_network(video, tmp_path, monkeypatch, capsys):
    ck1, ck2 = tmp_path / "ck" / "a.pt", tmp_path / "ck" / "b.pt"
    _ckpt(ck1)
    _ckpt(ck2)
    cwd = tmp_path / "vazia"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    before_repo, before_tmp = _snapshot(REPO), _snapshot(tmp_path)

    def boom(*a, **k):
        raise AssertionError("a demo não pode gravar nem usar rede")

    monkeypatch.setattr(cv2, "imwrite", boom)
    monkeypatch.setattr(cv2, "VideoWriter", boom)
    monkeypatch.setattr(torch, "save", boom)
    monkeypatch.setattr(np, "save", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    rc = main(["--video", video, "--headless", "--checkpoint", str(ck1), "--alt-checkpoint", str(ck2),
               "--max-frames", "15", "--device", "cpu"])
    assert rc == 0
    assert "quadros processados: 15" in capsys.readouterr().out
    assert _snapshot(REPO) == before_repo
    assert _snapshot(tmp_path) == before_tmp
    assert list(cwd.iterdir()) == []


# ------------------------------------------------------- rosto real (Viola-Jones de verdade)
@pytest.fixture
def face_video(tmp_path):
    """Vídeo curto com ``skimage.data.astronaut()`` (domínio público): rosto detectável pelo detector real."""
    from skimage import data as skdata

    img = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
    path = tmp_path / "astronaut.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (512, 512))
    assert vw.isOpened()
    for _ in range(24):
        vw.write(img)
    vw.release()
    return str(path)


def test_privacy_with_real_face_classification_gradcam_and_game(face_video, tmp_path, monkeypatch):
    import PIL.Image

    ck1, ck2 = tmp_path / "ck" / "a.pt", tmp_path / "ck" / "b.pt"
    _ckpt(ck1)
    _ckpt(ck2)
    gradcam_calls = []

    def fake_gradcam(m, x, target_class=None, target_layer=None):
        gradcam_calls.append(1)
        return np.full((48, 48), 0.3, np.float32)

    stub = types.SimpleNamespace(gradcam=fake_gradcam, get_target_layer=lambda m: None)
    patch_explain(monkeypatch, stub)
    cwd = tmp_path / "vazia"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    before_repo, before_tmp = _snapshot(REPO), _snapshot(tmp_path)

    def boom(*a, **k):
        raise AssertionError("a demo não pode gravar nem usar rede")

    for obj, name in [(cv2, "imwrite"), (cv2, "VideoWriter"), (torch, "save"), (np, "save"),
                      (socket.socket, "connect"), (PIL.Image.Image, "save")]:
        monkeypatch.setattr(obj, name, boom)
    args = build_parser().parse_args(["--video", face_video, "--headless", "--device", "cpu",
                                      "--checkpoint", str(ck1), "--alt-checkpoint", str(ck2)])
    recs = run(args, keys={3: ord("p"), 8: ord(" "), 14: ord(" "), 16: ord("m")})
    assert len(recs) == 24 + 6  # 24 quadros do vídeo + 6 recompostos congelados (8 a 13)
    assert any(r["probs"] is not None and r["label"] for r in recs)  # a classificação rodou
    assert any(r["gradcam"] for r in recs) and len(gradcam_calls) == 1
    assert any(r["game"] == "countdown" for r in recs)
    assert any("modelo:" in r["status"] for r in recs)  # m trocou de modelo (mesmo nome nos dois checkpoints)
    assert _snapshot(REPO) == before_repo and _snapshot(tmp_path) == before_tmp
    assert list(cwd.iterdir()) == []


# ------------------------------------------------------------------ congelado, teclas
def test_m_and_p_ignored_while_frozen(video, monkeypatch):
    patch_explain(monkeypatch, None)
    models = [one("a", lambda k: onehot(0)), one("b", lambda k: onehot(1))]
    recs = run(make_args(video, max_frames=14), models=models, detector=scripted_detector(lambda i: [FACE]),
               keys={2: ord("p"), 5: ord(" "), 7: ord("m"), 9: ord("p"), 11: ord(" "), 12: ord("m")},
               clock=Clock())
    assert {r["model"] for r in recs[:12]} == {"a"} and recs[12]["model"] == "b"
    assert "aperte espaço para voltar ao vivo" in recs[7]["status"]
    assert "aperte espaço para voltar ao vivo" in recs[9]["status"]
    assert recs[4]["status"] == "" and recs[3]["game"] == "countdown"
    assert all(r["game"] == "countdown" for r in recs[3:])  # o p congelado não desligou o jogo
    assert recs[5]["frozen"] and recs[10]["frozen"] and not recs[11]["frozen"]


def test_game_clock_paused_while_frozen():
    app = DemoApp([one("a", lambda k: onehot(0))], detect_scale=1.0, detector=lambda g: np.zeros((0, 4), int))
    frame = np.zeros((240, 320, 3), np.uint8)
    app.handle_key(ord("p"), 0.0)  # rodada de 5 s
    app.process(frame, 0.0)
    app.handle_key(ord(" "), 2.0)  # congela com 3 s restantes
    app.process(frame, 2.0)
    app.process(frame, 30.0)
    assert app.game.phase == "countdown" and app.game.total == 0
    app.handle_key(ord(" "), 30.0)
    assert app.game.remaining(app.game_time(30.0)) == pytest.approx(3.0)
    app.process(frame, 30.5)
    assert app.game.phase == "countdown"


def test_uppercase_keys(video):
    models = [one("a", lambda k: onehot(0)), one("b", lambda k: onehot(1))]
    recs = run(make_args(video, max_frames=20), models=models, detector=scripted_detector(lambda i: [FACE]),
               keys={2: ord("M"), 4: ord("P"), 8: ord("Q")}, clock=Clock())
    assert len(recs) == 8  # Q sai antes de processar o quadro 8
    assert recs[1]["model"] == "a" and recs[2]["model"] == "b"
    assert recs[3]["game"] == "off" and recs[4]["game"] == "countdown"


# ------------------------------------------------------------- detecção, tela
def test_detect_every_2_calls_detector_half(video):
    calls = []

    def det(gray):
        calls.append(1)
        return np.array([FACE])

    recs = run(make_args(video, max_frames=12, detect_every=2), models=[one("a", lambda k: onehot(1))],
               detector=det, clock=Clock())
    assert len(calls) == 6 and all(r["box"] == FACE for r in recs)


def test_display_height():
    frame = np.zeros((240, 320, 3), np.uint8)
    for h, expected in [(None, 720), (480, 480), (900, 900)]:
        kw = {} if h is None else {"display_height": h}
        app = DemoApp([one("a", lambda k: onehot(0))], detector=lambda g: np.zeros((0, 4), int), **kw)
        assert app.process(frame, 0.0)[0].shape[0] == expected
    assert build_parser().parse_args([]).display_height == 720


# ------------------------------------------------------------ câmera falsa
class FakeCamState:
    def __init__(self, fail_from, fail_until):
        self.reads, self.fail_from, self.fail_until, self.opens = 0, fail_from, fail_until, 0


class FakeCam:
    def __init__(self, state):
        self.state = state
        state.opens += 1

    def isOpened(self):
        return True

    def read(self):
        k = self.state.reads
        self.state.reads += 1
        if self.state.fail_from <= k < self.state.fail_until:
            return False, None
        return True, np.full((240, 320, 3), 90, np.uint8)

    def release(self):
        pass

    def set(self, *a):
        pass


class SleepClock(Clock):
    def advance(self, s):
        self.t += s


def cam_args(**kw):
    argv = ["--camera", "0", "--headless", "--device", "cpu", "--detect-scale", "1"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return build_parser().parse_args(argv)


def test_camera_reconnects_after_failures(monkeypatch, capsys):
    state = FakeCamState(fail_from=3, fail_until=8)
    monkeypatch.setattr(webcam_demo, "_new_capture", lambda src: FakeCam(state))
    clock = SleepClock(0.01)
    recs = run(cam_args(max_frames=10), models=[one("a", lambda k: onehot(1))],
               detector=scripted_detector(lambda i: [FACE]), clock=clock, sleep=clock.advance)
    assert len(recs) == 10 and state.opens >= 2
    assert "reconectar" in capsys.readouterr().err


def test_camera_never_returns_gives_up_after_10s(monkeypatch, capsys):
    state = FakeCamState(fail_from=2, fail_until=10**9)
    monkeypatch.setattr(webcam_demo, "_new_capture", lambda src: FakeCam(state))
    clock = SleepClock(0.01)
    slept = []

    def sleep(s):
        slept.append(s)
        clock.advance(s)

    recs = run(cam_args(), models=[one("a", lambda k: onehot(1))], detector=scripted_detector(lambda i: [FACE]),
               clock=clock, sleep=sleep)
    assert len(recs) == 2
    assert 9.0 <= sum(slept) <= 11.5 and state.opens >= 15
    assert "não voltou em 10 s" in capsys.readouterr().err


def test_disconnected_screen():
    last = np.full((480, 800, 3), 200, np.uint8)
    out = webcam_demo._disconnected_screen(last, 720)
    assert out.shape == last.shape and out.mean() < last.mean()
    assert webcam_demo._disconnected_screen(None, 360).shape == (360, 640, 3)
