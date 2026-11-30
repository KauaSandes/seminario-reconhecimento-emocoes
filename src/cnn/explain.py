"""Grad-CAM para os modelos da Frente A (ResNet-18 e CNN do zero)."""
from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.cnn.models import SmallCNN


def get_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """Última camada convolucional: ``layer4[-1]`` (ResNet-18) ou 2ª conv do 3º bloco (SmallCNN)."""
    if isinstance(model, SmallCNN):
        return model.features[2][3]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    raise ValueError(f"modelo desconhecido: {type(model).__name__}")


def gradcam(model, x, target_class=None, target_layer=None) -> np.ndarray:
    """Mapa Grad-CAM float32 [H, W] em [0, 1] para ``x`` [1, C, H, W]; classe prevista se ``target_class`` é None."""
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"x deve ter shape [1, C, H, W], não {tuple(x.shape)}")
    layer = target_layer if target_layer is not None else get_target_layer(model)
    was_training = model.training
    model.eval()
    try:
        # requires_grad na entrada garante gradiente nas ativações mesmo com parâmetros congelados
        x = x.detach().clone().requires_grad_(True)
        targets = None if target_class is None else [ClassifierOutputTarget(int(target_class))]
        with GradCAM(model=model, target_layers=[layer]) as cam:
            out = cam(input_tensor=x, targets=targets)[0]
    finally:
        model.train(was_training)
    out = np.nan_to_num(out.astype(np.float32))
    return np.clip(out, 0.0, 1.0)
