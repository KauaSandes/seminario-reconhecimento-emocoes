"""Testes do desenho da demo (src/cnn/demo_render.py). Só CPU, sem câmera e sem disco."""
import numpy as np
import pytest

from src.cnn.demo_render import Overlay, compose, get_font, gradcam_overlay

PROBS = np.array([0.02, 0.01, 0.03, 0.72, 0.05, 0.10, 0.07])
BOX = (60, 40, 80, 90)


def _frame(h=240, w=320, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _full(**kw):
    crop = np.random.default_rng(1).integers(0, 256, (48, 48), dtype=np.uint8)
    base = dict(faces=[(BOX, "alegria 72%", True), ((200, 120, 40, 40), "incerto", False)],
                probs=PROBS, winner=3, crop48=crop, model_name="resnet18", fps=23.4)
    base.update(kw)
    return Overlay(**base)


def test_get_font_cache_and_size():
    assert get_font(20) is get_font(20)
    assert get_font(20) is not get_font(30)
    assert get_font(20, bold=True) is not None


@pytest.mark.parametrize("shape,height", [((240, 320), None), ((720, 1280), None), ((240, 320), 600), ((480, 640), 720)])
def test_compose_size(shape, height):
    fr = _frame(*shape)
    out = compose(fr, _full(), height)
    fh, fw = shape
    H = max(height or fh, 480)
    vw = round(fw * H / fh)
    assert out.dtype == np.uint8 and out.shape[0] == H
    assert out.shape[1] == vw + round(vw * 0.4) and out.shape[2] == 3


def test_compose_does_not_modify_input():
    fr = _frame()
    ref = fr.copy()
    compose(fr, _full(gradcam=np.ones((48, 48), np.float32), game={"target": "alegria", "remaining": 3.2,
            "hits": 2, "total": 3, "last_hit": None, "phase": "countdown"}))
    assert np.array_equal(fr, ref)


def test_compose_no_face():
    out = compose(_frame(), Overlay(faces=[]))
    assert out.shape[0] == 480
    # barras vazias: sem verde de vencedora no painel
    vw = round(320 * 480 / 240)
    panel = out[:, vw:].reshape(-1, 3)
    assert not np.any(np.all(panel == (120, 225, 70), axis=1))  # WINNER em BGR


def test_panel_differs_with_probs_and_winner():
    fr = _frame()
    a = compose(fr, _full(winner=3))
    b = compose(fr, _full(winner=None))
    c = compose(fr, _full(probs=None, winner=None, crop48=None))
    assert not np.array_equal(a, b) and not np.array_equal(a, c)


def test_compose_gradcam_classic_game_and_status():
    cam = np.linspace(0, 1, 48 * 48, dtype=np.float32).reshape(48, 48)
    base = compose(_frame(), _full())
    for game in ({"target": "alegria", "remaining": 3.2, "hits": 2, "total": 3, "last_hit": None, "phase": "countdown"},
                 {"target": "raiva", "remaining": 0.0, "hits": 3, "total": 4, "last_hit": True, "phase": "result"},
                 {"target": "raiva", "remaining": 0.0, "hits": 3, "total": 4, "last_hit": False, "phase": "result"}):
        out = compose(_frame(), _full(gradcam=cam, classic_probs=PROBS[::-1].copy(), classic_name="HOG+SVM",
                                      status="CONGELADO: espaço volta ao vivo", game=game))
        assert out.shape == base.shape and not np.array_equal(out, base)


def test_gradcam_without_crop_and_accents():
    out = compose(_frame(), Overlay(faces=[(BOX, "surpresa 55%", True)], probs=PROBS, winner=5,
                                    status="Grad-CAM indisponível · sem rosto para o Grad-CAM",
                                    model_name="rede-ção"))
    assert out.shape[0] == 480


def test_box_outside_frame_does_not_crash():
    compose(_frame(), Overlay(faces=[((-20, -10, 500, 400), "alegria 87%", True)], probs=PROBS, winner=3))


def test_gradcam_overlay_constant_map():
    crop = np.full((48, 48), 100, np.uint8)
    for val in (0.0, 1.0):
        out = gradcam_overlay(crop, np.full((48, 48), val, np.float32), 96)
        assert out.shape == (96, 96, 3) and out.dtype == np.uint8
        # mapa constante -> todos os pixels iguais
        assert np.all(out == out[0, 0])
    assert not np.array_equal(gradcam_overlay(crop, np.zeros((48, 48), np.float32), 96),
                              gradcam_overlay(crop, np.ones((48, 48), np.float32), 96))


def test_label_never_covers_game_band():
    from src.cnn.demo_render import label_y
    band = int(480 * 0.10)
    # cabe acima
    assert label_y(200, 300, 30, band, 480) == 170
    # não cabe acima da faixa: vai abaixo da caixa
    assert label_y(60, 160, 30, band, 480) == 160
    # não cabe abaixo: dentro da caixa, nunca na faixa
    assert label_y(60, 470, 30, band, 480) == 60
    assert label_y(10, 470, 30, band, 480) >= band


def test_game_band_text_intact_with_face_near_top():
    game = {"target": "alegria", "remaining": 3.2, "hits": 2, "total": 3, "last_hit": None, "phase": "countdown"}
    fr = _frame()
    ov = dict(faces=[((100, 10, 80, 90), "alegria 72%", True)], probs=PROBS, winner=3, game=game)
    with_face = compose(fr, Overlay(**ov))
    no_face = compose(fr, Overlay(**{**ov, "faces": []}))
    band = int(480 * 0.10)
    # a moldura (x 200..360 na tela) pode tocar a faixa; o rótulo não pode: o resto da faixa fica igual
    assert np.array_equal(with_face[:band, 375:640], no_face[:band, 375:640])
    assert np.array_equal(with_face[28:band, 215:345], no_face[28:band, 215:345])
    assert np.array_equal(with_face[:band, 0:195], no_face[:band, 0:195])
    assert no_face[:band, 375:640].std() > 5  # há texto do alvo na faixa
