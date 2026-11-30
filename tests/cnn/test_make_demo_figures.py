"""Testes de scripts/make_demo_figures.py: dados falsos, checkpoint minúsculo, CPU, tudo no tmp_path."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import make_demo_figures as mdf
from src.cnn.models import build_model, save_checkpoint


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

REPO = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}


def tree(root: Path) -> set:
    out = set()
    for p in root.rglob("*"):
        if SKIP_DIRS & set(p.relative_to(root).parts) or not p.is_file():
            continue
        out.add(str(p.relative_to(root)))
    return out


@pytest.fixture
def ckpt(tmp_path):
    p = tmp_path / "ck" / "cnn_scratch.pt"
    save_checkpoint(p, build_model("cnn_scratch", pretrained=False), name="cnn_scratch", size=None, epoch=0,
                    val_loss=1.0, history=[], args={})
    return str(p)


@pytest.fixture
def splits_seen(fake_data, monkeypatch):
    seen, orig = [], fake_data.load_fer2013

    def rec(split, *a, **k):
        seen.append(split)
        return orig(split, *a, **k)

    monkeypatch.setattr(fake_data, "load_fer2013", rec)
    return seen


def stub_explain(monkeypatch):
    calls = []
    stub = types.ModuleType("src.cnn.explain")
    stub.get_target_layer = lambda model: list(model.modules())[-1]

    def gradcam(model, x, target_class=None, target_layer=None):
        calls.append(tuple(x.shape))
        return np.linspace(0, 1, 48 * 48, dtype=np.float32).reshape(48, 48)

    stub.gradcam = gradcam
    patch_explain(monkeypatch, stub)
    return calls


def run(out, ckpt, *extra):
    return mdf.main(["--checkpoint", ckpt, "--out-dir", str(out), "--device", "cpu", "--scan", "35", *extra])


def test_all_with_explain_stub(tmp_path, ckpt, splits_seen, monkeypatch, capsys):
    calls = stub_explain(monkeypatch)
    out = tmp_path / "saida"
    before = tree(REPO)
    assert run(out, ckpt) == 0
    names = {p.name for p in out.iterdir()}
    assert names == {"demo_alegria.png", "demo_incerto.png", "demo_gradcam.png", "demo_barras.gif",
                     "demo_pipeline.png", "demo_pipeline.pdf"}
    assert len(calls) == 1 and len(calls[0]) == 4 and calls[0][0] == 1
    gif = Image.open(out / "demo_barras.gif")
    total = 0
    for k in range(gif.n_frames):
        gif.seek(k)
        total += gif.info.get("duration", 0)
    assert 0 < total <= 10_000 and gif.n_frames <= 80
    assert tree(REPO) == before                      # nada fora do --out-dir
    assert set(splits_seen) == {"val"}               # nunca o split de teste
    text = capsys.readouterr().out
    assert "demo_alegria.png" in text and "Imagens da validação" in text


def test_gradcam_skipped_without_explain(tmp_path, ckpt, splits_seen, monkeypatch, capsys):
    patch_explain(monkeypatch, None)  # força ImportError
    out = tmp_path / "saida"
    assert run(out, ckpt, "--only", "screens") == 0
    assert not (out / "demo_gradcam.png").exists()
    assert (out / "demo_alegria.png").exists() and (out / "demo_incerto.png").exists()
    assert "Grad-CAM indisponível" in capsys.readouterr().err


def test_only_pipeline_and_gif(tmp_path, ckpt, splits_seen):
    out = tmp_path / "p"
    run(out, ckpt, "--only", "pipeline")
    assert {p.name for p in out.iterdir()} == {"demo_pipeline.png", "demo_pipeline.pdf"}
    out2 = tmp_path / "g"
    run(out2, ckpt, "--only", "gif")
    assert {p.name for p in out2.iterdir()} == {"demo_barras.gif"}


def test_no_checkpoint_is_clear_error(tmp_path, fake_data):
    with pytest.raises(SystemExit) as e:
        mdf.main(["--checkpoint", str(tmp_path / "nao_existe.pt"), "--out-dir", str(tmp_path / "o"),
                  "--device", "cpu"])
    assert "Checkpoint não encontrado" in str(e.value)
    assert not (tmp_path / "o").exists()


def test_picking_helpers():
    y = np.array([3, 3, 0, 3])
    p = np.array([[.1, 0, 0, .5, 0, 0, .4], [.1, 0, 0, .8, 0, 0, .1], [.9, 0, 0, .1, 0, 0, 0], [.2, 0, 0, .3, 0, 0, .5]])
    assert mdf.pick_for_class(y, p, 3) == (1, True)
    assert mdf.pick_for_class(np.array([0, 0]), p[:2], 3) == (None, False)
    assert mdf.pick_uncertain(p, 0.6)[0] in (0, 3) and mdf.pick_uncertain(p, 0.6)[1]
    assert mdf.pick_uncertain(p, 0.2) == (3, False) or mdf.pick_uncertain(p, 0.2)[1] is False
