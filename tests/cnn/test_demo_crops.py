"""Testes de src/cnn/demo_crops.py (comparação do recorte com a FER-2013)."""
import cv2
import numpy as np
import pytest
from skimage import data as skdata

from src.cnn import demo_crops
from src.cnn.demo_crops import comparison_figure, fer_box_fraction, implied_margin, main


@pytest.fixture(scope="module")
def astro_face48():
    """Rosto da astronauta (domínio público) em cinza, 48x48, recortado em volta do rosto."""
    gray = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray[0:200, 170:370], (48, 48), interpolation=cv2.INTER_AREA)


def test_implied_margin():
    assert implied_margin(1 / 1.2) == pytest.approx(0.1)
    assert implied_margin(1.0) == 0.0


def test_fer_box_fraction_detects_real_face_and_nan_on_noise(astro_face48):
    noise = np.random.default_rng(0).integers(0, 256, (48, 48), dtype=np.uint8)
    flat = np.full((48, 48), 128, np.uint8)
    frac = fer_box_fraction(np.stack([astro_face48, noise, flat]))
    assert frac.shape == (3,)
    assert 0.2 < frac[0] <= 1.0
    assert np.isnan(frac[2])


def test_comparison_figure_blocks():
    imgs = np.random.default_rng(0).integers(0, 256, (20, 48, 48), dtype=np.uint8)
    only_val = comparison_figure(imgs, None, n=20)
    with_cam = comparison_figure(imgs, {0.0: imgs, 0.2: imgs[:5]}, n=20)
    assert len(only_val.axes) == 20
    assert len(with_cam.axes) == 60


def test_main_writes_only_requested_file(fake_data, tmp_path, monkeypatch, capsys):
    calls = []
    fake_load = fake_data.load_fer2013

    def spy(split, *a, **k):
        calls.append(split)
        return fake_load(split)

    monkeypatch.setattr(demo_crops.data, "load_fer2013", spy)
    out = tmp_path / "sub" / "val.png"
    monkeypatch.chdir(tmp_path)
    assert main(["--out", str(out), "--n", "12"]) == 0
    assert out.is_file()
    assert calls == ["val"]  # nunca "test"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sub"]
    txt = capsys.readouterr().out
    assert "figura da validação gravada" in txt


def test_main_with_video_source_and_save_with_camera(fake_data, tmp_path, astro_face48, capsys):
    path = tmp_path / "clip.avi"
    face = cv2.resize(cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)[0:200, 170:370], (200, 200))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (200, 200))
    for _ in range(6):
        vw.write(face)
    vw.release()
    full = tmp_path / "full.png"
    rc = main(["--video", str(path), "--out", str(tmp_path / "v.png"), "--every", "2", "--n", "3",
               "--margins", "0", "0.2", "--save-with-camera", str(full)])
    assert rc == 0 and full.is_file()
    assert "AVISO" in capsys.readouterr().err
