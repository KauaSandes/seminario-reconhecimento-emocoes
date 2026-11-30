import numpy as np
import pytest
import torch
from torch import nn

from src.cnn.webcam_demo import (
    DemoApp, LoadedModel, build_parser, predict_frame, preprocess_face, resolve_checkpoint,
)


@pytest.fixture
def frame():
    return np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize("box", [(10, 10, 60, 60), (130, 90, 60, 60)])  # a segunda passa da borda
def test_preprocess_face_shapes(frame, box):
    gray = frame[..., 0]
    assert preprocess_face(gray, box, "small", None).shape == (1, 1, 48, 48)
    assert preprocess_face(gray, box, "resnet", 112).shape == (1, 3, 112, 112)


def test_predict_frame(frame):
    model = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 7)).eval()
    preds = predict_frame(frame, model, "small", None, "cpu", detector=lambda g: np.array([[10, 10, 40, 40]]))
    assert len(preds) == 1
    box, cls, probs = preds[0]
    assert 0 <= cls <= 6 and probs.shape == (7,) and np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert predict_frame(frame, model, "small", None, "cpu", detector=lambda g: np.empty((0, 4), int)) == []


def test_preprocess_face_margin(frame):
    gray = frame[..., 0]
    a = preprocess_face(gray, (30, 30, 40, 40), "small", None, margin=0.0)
    b = preprocess_face(gray, (30, 30, 40, 40), "small", None, margin=0.3)
    assert a.shape == b.shape and not torch.equal(a, b)


def test_resolve_checkpoint(tmp_path, capsys):
    new, old = tmp_path / "new.pt", tmp_path / "old.pt"
    old.write_bytes(b"x")
    assert resolve_checkpoint(str(new), str(old), user_given=False) == old
    assert "Aviso" in capsys.readouterr().err
    assert resolve_checkpoint(str(new), str(old), user_given=True) is None
    assert resolve_checkpoint(str(old), str(new), user_given=True) == old
    assert resolve_checkpoint(str(new), str(tmp_path / "nada.pt"), user_given=False) is None


def test_demo_app_process_smoke(frame):
    model = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 7)).eval()
    app = DemoApp([LoadedModel("m", model, "small", None)], detect_scale=1.0,
                  detector=lambda g: np.array([[10, 10, 60, 60]]))
    screen, rec = app.process(frame, 0.0)
    assert screen.ndim == 3 and rec["box"] == (10, 10, 60, 60) and rec["smoothed"].shape == (7,)
    assert rec["model"] == "m" and rec["frozen"] is False
    assert build_parser().parse_args([]).margin == 0.1
