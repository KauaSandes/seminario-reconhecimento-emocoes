"""Gabor, LBP, DCT e os classificadores da Frente B (só imagens sintéticas)."""
from __future__ import annotations

import numpy as np
import pytest

from src.classic import features, models


def _images(n: int = 4) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (n, 48, 48), dtype=np.uint8)


def test_zigzag_follows_jpeg_order():
    rows, cols = features.zigzag_indices(3)
    assert list(zip(rows.tolist(), cols.tolist())) == [
        (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (1, 2), (2, 1), (2, 2)]


def test_dct_keeps_k_low_frequencies_and_flat_image_is_only_dc():
    F = features.dct_features(np.full((2, 48, 48), 255, np.uint8), n_coefs=10)
    assert F.shape == (2, 10) and F.dtype == np.float32
    assert F[0, 0] == pytest.approx(48.0)  # DC ortonormal de uma imagem 48x48 toda igual a 1
    assert np.abs(F[:, 1:]).max() < 1e-4


def test_lbp_gives_one_normalized_histogram_per_block():
    F = features.lbp_features(_images(), grid=6)
    assert F.shape == (4, 6 * 6 * 10) and F.dtype == np.float32
    assert F.reshape(4, 36, 10).sum(axis=2) == pytest.approx(np.ones((4, 36)))


def test_gabor_bank_is_a_list_of_zero_mean_2d_kernels():
    assert len(features.GABOR_BANK) == len(features.GABOR_FREQUENCIES) * features.GABOR_ORIENTATIONS
    for k in features.GABOR_BANK:
        assert k.ndim == 2 and np.iscomplexobj(k)
        assert abs(k.real.sum()) < 1e-6  # sem resposta a brilho constante


def test_gabor_shape_and_flat_image_gives_zero():
    F = features.gabor_features(np.full((2, 48, 48), 128, np.uint8), grid=4)
    assert F.shape == (2, 2 * len(features.GABOR_BANK) * 16) and F.dtype == np.float32
    assert np.abs(F).max() < 1e-3


def test_gabor_responds_most_at_the_stripe_orientation_and_frequency():
    freq = features.GABOR_FREQUENCIES[1]
    x = np.arange(48)
    stripes = np.tile((127.5 + 127.5 * np.cos(2 * np.pi * freq * x)).astype(np.uint8), (48, 1))
    means = features.gabor_features(stripes[None], grid=1)[0, : len(features.GABOR_BANK)]
    assert int(means.argmax()) == features.GABOR_ORIENTATIONS * 1  # 2ª frequência, theta = 0


@pytest.mark.parametrize("name", sorted(models.MODELS))
def test_every_model_fits_and_predicts_with_fewer_samples_than_pca_dims(name):
    rng = np.random.default_rng(0)
    F, y = rng.normal(size=(30, 200)).astype(np.float32), np.arange(30) % 7
    model = models.build_model(name, models.DEFAULT_GRIDS[name][0], n_samples=30, n_features=200, seed=42)
    assert model.fit(F, y).predict(F).shape == (30,)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        models.build_model("rf", {}, n_samples=10, n_features=5, seed=42)
