"""Descritores da Frente B: pixels brutos (linha de base), HOG, Gabor, LBP e DCT.

Todos têm a mesma interface: ``f(X uint8 [N, H, W], **params) -> float32 [N, D]``.
Os valores padrão de cada parâmetro são os escolhidos na validação (``scripts/classic_sweep.py``).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

#: Parâmetros do HOG (Dalal e Triggs, 2005). Em 48x48: 6x6 células, 5x5 blocos x 2x2 células x 9 = 900 dimensões.
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")

#: Banco de Gabor (Lyons et al., 1998): frequências em ciclos/pixel e número de orientações em [0, pi).
GABOR_FREQUENCIES: tuple[float, ...] = (0.1, 0.18, 0.3)
GABOR_ORIENTATIONS = 8
#: Blocos por lado para as estatísticas do Gabor (1 = média e variância da imagem inteira).
GABOR_GRID = 6

#: LBP uniforme (Shan et al., 2009): 8 vizinhos no raio 1, que dão 10 códigos.
LBP_POINTS, LBP_RADIUS = 8, 1
LBP_GRID = 12

#: Coeficientes de baixa frequência da DCT mantidos (Ahmed et al., 1974).
DCT_COEFS = 400


def _gabor_bank() -> list[np.ndarray]:
    """Kernels complexos, ordenados por frequência e depois por orientação."""
    from skimage.filters import gabor_kernel

    bank = []
    for freq in GABOR_FREQUENCIES:
        for t in range(GABOR_ORIENTATIONS):
            k = gabor_kernel(freq, theta=np.pi * t / GABOR_ORIENTATIONS)
            k = k - k.real.mean()  # parte real sem componente DC: brilho constante não responde
            bank.append(k.astype(np.complex128))
    return bank


#: Usado também por ``scripts/filter_spectra.py`` (comparação com os filtros aprendidos).
GABOR_BANK: list[np.ndarray] = _gabor_bank()


def hog_features(X: np.ndarray) -> np.ndarray:
    """Histogramas de gradientes orientados de cada imagem."""
    from skimage.feature import hog

    return np.stack([hog(img, **HOG_PARAMS, feature_vector=True) for img in X]).astype(np.float32)


def pixel_features(X: np.ndarray) -> np.ndarray:
    """Os pixels em [0, 1], achatados (linha de base "pixels brutos + SVM")."""
    return (np.asarray(X).reshape(len(X), -1) / 255.0).astype(np.float32)


def _blocks(img: np.ndarray, grid: int) -> np.ndarray:
    """Divide uma imagem em ``grid`` x ``grid`` blocos: [grid*grid, pixels_por_bloco]."""
    h, w = img.shape
    bh, bw = h // grid, w // grid
    return img[: bh * grid, : bw * grid].reshape(grid, bh, grid, bw).swapaxes(1, 2).reshape(grid * grid, -1)


def gabor_features(X: np.ndarray, grid: int = GABOR_GRID) -> np.ndarray:
    """Média e variância do módulo da resposta de cada filtro do banco, em cada bloco.

    Saída: [N, 2 * len(GABOR_BANK) * grid²], primeiro todas as médias e depois todas as variâncias.
    """
    import cv2

    # filter2D faz correlação: o núcleo é espelhado para o resultado ser a convolução 2D.
    kernels = [(np.float32(k.real[::-1, ::-1]), np.float32(k.imag[::-1, ::-1])) for k in GABOR_BANK]
    n_blocks = grid * grid
    out = np.empty((len(X), 2, len(kernels), n_blocks), dtype=np.float32)
    for i, img in enumerate(X):
        f = img.astype(np.float32) / 255.0
        for j, (re, im) in enumerate(kernels):
            mag = cv2.magnitude(cv2.filter2D(f, cv2.CV_32F, re, borderType=cv2.BORDER_REFLECT_101),
                                cv2.filter2D(f, cv2.CV_32F, im, borderType=cv2.BORDER_REFLECT_101))
            b = _blocks(mag, grid)
            out[i, 0, j] = b.mean(axis=1)
            out[i, 1, j] = b.var(axis=1)
    return out.reshape(len(X), -1)


def lbp_features(X: np.ndarray, grid: int = LBP_GRID) -> np.ndarray:
    """Histograma normalizado dos códigos LBP uniformes em cada um dos ``grid`` x ``grid`` blocos."""
    from skimage.feature import local_binary_pattern

    n_codes = LBP_POINTS + 2
    out = np.empty((len(X), grid * grid, n_codes), dtype=np.float32)
    for i, img in enumerate(X):
        codes = local_binary_pattern(img, LBP_POINTS, LBP_RADIUS, method="uniform").astype(np.int64)
        for b, block in enumerate(_blocks(codes, grid)):
            out[i, b] = np.bincount(block, minlength=n_codes) / block.size
    return out.reshape(len(X), -1)


def zigzag_indices(side: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices (linhas, colunas) de uma matriz ``side`` x ``side`` em zigue-zague (ordem do JPEG)."""
    order = sorted(((r, c) for r in range(side) for c in range(side)),
                   key=lambda rc: (rc[0] + rc[1], rc[0] if (rc[0] + rc[1]) % 2 else rc[1]))
    rows, cols = zip(*order)
    return np.array(rows), np.array(cols)


def dct_features(X: np.ndarray, n_coefs: int = DCT_COEFS) -> np.ndarray:
    """Os ``n_coefs`` primeiros coeficientes da DCT 2D ortonormal, em zigue-zague."""
    from scipy.fft import dctn

    X = np.asarray(X)
    rows, cols = zigzag_indices(X.shape[1])
    coefs = dctn(X.astype(np.float32) / 255.0, axes=(1, 2), norm="ortho")
    return coefs[:, rows[:n_coefs], cols[:n_coefs]].astype(np.float32)


FEATURES: dict[str, Callable[..., np.ndarray]] = {
    "pixels": pixel_features, "hog": hog_features, "gabor": gabor_features,
    "lbp": lbp_features, "dct": dct_features,
}
