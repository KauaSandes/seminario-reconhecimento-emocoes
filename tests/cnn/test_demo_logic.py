"""Testes da lógica pura da demo (src/cnn/demo_logic.py)."""
import numpy as np
import pytest

from src.cnn.demo_logic import (
    UNCERTAIN, FaceTracker, GameMode, ProbSmoother, box_iou, crop_face, decide_label, label_text, largest_box,
)


def test_crop_face_shape_dtype_and_margin():
    gray = np.zeros((100, 100), np.uint8)
    gray[40:60, 40:60] = 200
    tight = crop_face(gray, (40, 40, 20, 20), margin=0.0)
    wide = crop_face(gray, (40, 40, 20, 20), margin=0.5)
    assert tight.shape == (48, 48) and tight.dtype == np.uint8
    assert tight.mean() > wide.mean()  # margem maior inclui mais fundo escuro
    assert crop_face(gray, (40, 40, 20, 20), margin=-0.3).mean() >= tight.mean()


def test_crop_face_clips_at_borders():
    gray = np.full((50, 50), 7, np.uint8)
    out = crop_face(gray, (30, 30, 40, 40), margin=0.2)  # passa da borda
    assert out.shape == (48, 48) and (out == 7).all()


@pytest.mark.parametrize("box", [(0, 0, 0, 10), (0, 0, 10, -1), (200, 200, 10, 10), (-50, -50, 10, 10)])
def test_crop_face_invalid_box(box):
    with pytest.raises(ValueError):
        crop_face(np.zeros((100, 100), np.uint8), box)


def test_crop_face_margin_too_negative():
    with pytest.raises(ValueError):
        crop_face(np.zeros((100, 100), np.uint8), (10, 10, 30, 30), margin=-0.4)


def test_largest_box_and_iou():
    assert largest_box([]) is None
    assert largest_box(np.zeros((0, 4), int)) is None
    assert largest_box([(0, 0, 10, 10), (5, 5, 30, 20)]) == (5, 5, 30, 20)
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_smoother_ema_and_reset():
    s = ProbSmoother(span=3)  # alpha = 0.5
    a, b = np.eye(7)[0], np.eye(7)[1]
    assert s.value is None
    np.testing.assert_allclose(s.update(a), a)
    out = s.update(b)
    np.testing.assert_allclose(out[:2], [0.5, 0.5])
    assert out.sum() == pytest.approx(1.0)
    s.reset()
    assert s.value is None


def test_smoother_disabled_returns_last():
    s = ProbSmoother(span=1)
    s.update(np.eye(7)[0])
    np.testing.assert_allclose(s.update(np.eye(7)[2]), np.eye(7)[2])


def test_decide_label_and_text():
    p = np.array([0.05, 0.05, 0.05, 0.7, 0.05, 0.05, 0.05])
    assert decide_label(p, 0.4) == (3, pytest.approx(0.7))
    assert decide_label(p, 0.8)[0] is None
    assert label_text(3, 0.87) == "alegria 87%"
    assert label_text(None, 0.2) == UNCERTAIN == "incerto"
    assert label_text(5, 0.5) == "surpresa 50%"


A = (100, 100, 60, 60)


def test_tracker_hold_then_drop_then_reset_once():
    tr = FaceTracker(hold_s=0.5, reset_s=1.0)
    st = tr.update([A], 0.0)
    assert st.box == A and st.detected and not st.reset
    st = tr.update([], 0.3)
    assert st.box == A and not st.detected and not st.reset
    st = tr.update([], 0.7)
    assert st.box is None and not st.reset
    st = tr.update([], 1.2)
    assert st.box is None and st.reset
    st = tr.update([], 1.5)
    assert st.box is None and not st.reset  # só uma vez


def test_tracker_redetect_same_place_no_reset():
    tr = FaceTracker()
    tr.update([A], 0.0)
    tr.update([], 0.7)
    st = tr.update([(102, 101, 60, 60)], 0.8)
    assert st.detected and not st.reset


def test_tracker_new_position_resets_and_picks_largest():
    tr = FaceTracker()
    tr.update([A], 0.0)
    st = tr.update([(300, 300, 50, 50), (500, 10, 90, 90)], 0.1)
    assert st.box == (500, 10, 90, 90) and st.reset


def test_tracker_empty_from_start():
    st = FaceTracker().update(np.zeros((0, 4), int), 0.0)
    assert st.box is None and not st.detected and not st.reset


def test_game_flow():
    g = GameMode(round_s=5, pause_s=2, rng=np.random.default_rng(0))
    assert g.phase == "off" and g.remaining(0) == 0
    g.toggle(10.0)
    assert g.phase == "countdown" and 0 <= g.target < 7
    assert g.remaining(12.0) == pytest.approx(3.0)
    target = g.target
    g.update(14.9, target)
    assert g.phase == "countdown" and g.total == 0
    g.update(15.0, target)
    assert g.phase == "result" and g.last_hit is True and (g.hits, g.total) == (1, 1)
    assert g.remaining(15.5) == 0
    g.update(16.0, None)
    assert g.phase == "result"
    g.update(17.0, None)
    assert g.phase == "countdown" and g.last_hit is None
    g.update(22.0, None)  # None conta como erro
    assert g.last_hit is False and (g.hits, g.total) == (1, 2)
    g.toggle(30.0)
    assert g.phase == "off"
    g.toggle(31.0)  # religar zera o placar
    assert (g.hits, g.total) == (0, 0)


def test_game_wrong_class_is_miss():
    g = GameMode(rng=np.random.default_rng(1))
    g.toggle(0.0)
    g.update(5.0, (g.target + 1) % 7)
    assert g.last_hit is False and g.hits == 0 and g.total == 1
