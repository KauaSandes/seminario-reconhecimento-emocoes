import numpy as np
import pytest
import torch

from src.cnn import explain
from src.cnn.datasets import build_transform
from src.cnn.models import build_model

IMG = np.random.default_rng(0).integers(0, 256, (48, 48), dtype=np.uint8)
CASES = {"resnet18": ("resnet", 112), "cnn_scratch": ("small", 48)}


def _setup(name, device="cpu"):
    mode, size = CASES[name]
    x = build_transform(mode, augment=False, size=size)(IMG).unsqueeze(0).to(device)
    return build_model(name, pretrained=False).to(device), x


def test_target_layers():
    r, _ = _setup("resnet18")
    s, _ = _setup("cnn_scratch")
    assert explain.get_target_layer(r) is r.layer4[-1]
    assert explain.get_target_layer(s) is s.features[2][3]
    assert isinstance(s.features[2][3], torch.nn.Conv2d)
    with pytest.raises(ValueError):
        explain.get_target_layer(torch.nn.Linear(2, 2))


def _check(m, x):
    assert m.dtype == np.float32 and m.shape == tuple(x.shape[-2:])
    assert not np.isnan(m).any() and m.min() >= 0 and m.max() <= 1


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("cls", [None, 3])
def test_gradcam_output(name, cls):
    model, x = _setup(name)
    _check(explain.gradcam(model, x, target_class=cls), x)


@pytest.mark.parametrize("name", list(CASES))
def test_mode_restored_and_hooks_removed(name):
    model, x = _setup(name)
    layer = explain.get_target_layer(model)
    model.train()
    explain.gradcam(model, x)
    explain.gradcam(model, x)
    assert model.training
    assert not layer._forward_hooks and not layer._backward_hooks
    model.eval()
    explain.gradcam(model, x)
    assert not model.training


def test_bad_shape():
    model, x = _setup("cnn_scratch")
    with pytest.raises(ValueError):
        explain.gradcam(model, x[0])
    with pytest.raises(ValueError):
        explain.gradcam(model, x.repeat(2, 1, 1, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sem CUDA")
def test_gradcam_cuda():
    model, x = _setup("cnn_scratch", "cuda")
    _check(explain.gradcam(model, x), x)
