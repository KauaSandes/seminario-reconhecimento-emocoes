import numpy as np

from scripts import gradcam_figures as gf
from src.cnn.models import build_model, save_checkpoint


def test_select_examples_enough_and_deterministic():
    yt = np.repeat(np.arange(7), 10)
    yp = yt.copy()
    yp[::5] = (yp[::5] + 1) % 7  # erros em todas as classes
    a, b = gf.select_examples(yt, yp, 42), gf.select_examples(yt, yp, 42)
    assert a == b
    for c, (h1, h2, m) in a.items():
        assert yt[h1] == c == yp[h1] and yt[h2] == c == yp[h2] and h1 != h2
        assert yt[m] == c and yp[m] != c


def test_select_examples_missing():
    yt = np.array([0, 0, 1])
    s = gf.select_examples(yt, yt.copy(), 42)
    assert s[0][2] is None and s[1][1] is None and s[2] == [None, None, None]


def test_region_means():
    cam = np.zeros((48, 48), np.float32)
    cam[32:46] = 1.0
    r = gf.region_means(cam)
    assert r["boca"] == 1.0 and r["nariz"] == 0.0 and r["olhos_sobrancelhas"] == 0.0


def test_main_generates_files(fake_data, tmp_path):
    paths = []
    for name, size in (("cnn_scratch", None), ("resnet18", 112)):
        p = tmp_path / f"{name}.pt"
        save_checkpoint(p, build_model(name, pretrained=False), name=name, size=size, epoch=1,
                        val_loss=1.0, history=[], args={})
        paths.append(str(p))
    out = tmp_path / "fig"
    gf.main(["--checkpoints", *paths, "--out-dir", str(out), "--device", "cpu", "--batch-size", "16"])
    for name in ("cnn_scratch", "resnet18"):
        assert (out / f"gradcam_{name}.png").exists()
        assert (out / f"gradcam_{name}_regioes.csv").exists()
