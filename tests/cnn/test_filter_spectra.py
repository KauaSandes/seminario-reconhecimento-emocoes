import numpy as np
import pytest
from skimage.filters import gabor_kernel

from scripts import filter_spectra as fs
from src.cnn.models import build_model, save_checkpoint


def test_first_layer_shapes():
    assert fs.first_layer_filters(build_model("resnet18", pretrained=False)).shape == (64, 7, 7)
    f = fs.first_layer_filters(build_model("cnn_scratch"))
    assert f.shape == (64, 3, 3) and f.dtype == np.float32


def test_unknown_model():
    with pytest.raises(ValueError):
        fs.first_layer_filters(object())


def test_spectra_delta_and_constant():
    d = np.zeros((1, 3, 3), np.float32)
    d[0, 0, 0] = 1
    assert np.allclose(fs.filter_spectra(d), np.log1p(1.0))
    s = fs.filter_spectra(np.ones((1, 3, 3), np.float32))[0]
    assert np.unravel_index(s.argmax(), s.shape) == (16, 16)


def test_gabor_comparison(tmp_path):
    ks = [gabor_kernel(0.2, theta=t) for t in (0, np.pi / 4, np.pi / 2)]
    named = {"cnn_scratch": fs.first_layer_filters(build_model("cnn_scratch"))}
    out = tmp_path / "g.png"
    fs.gabor_comparison(ks, named, out)
    assert out.exists()


def test_main(tmp_path):
    paths = []
    for name in ("resnet18", "cnn_scratch"):
        p = tmp_path / f"{name}.pt"
        save_checkpoint(p, build_model(name, pretrained=False), name=name, size=None, epoch=1,
                        val_loss=1.0, history=[], args={})
        paths.append(str(p))
    fs.main(["--resnet", paths[0], "--scratch", paths[1], "--out-dir", str(tmp_path / "o")])
    assert (tmp_path / "o" / "filtros_espectro.png").exists()
