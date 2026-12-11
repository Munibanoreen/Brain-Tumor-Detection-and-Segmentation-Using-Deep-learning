"""Minimal Grad-CAM for the teacher / student (hooks ``model.cam_layer``)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module | None = None):
        self.model = model.eval()
        self.layer = layer or model.cam_layer
        self._act = None
        self._grad = None
        self._h = self.layer.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self._act = out
        out.register_hook(lambda g: setattr(self, "_grad", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W). Returns (cam HxW in [0,1], predicted class, probs)."""
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)["logits"]
            probs = F.softmax(logits, 1)[0].detach().cpu().numpy()
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            self.model.zero_grad(set_to_none=True)
            logits[0, idx].backward()
        w = self._grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx, probs


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib.cm as cm

    heat = cm.jet(cam)[..., :3]
    img = img_rgb.astype(np.float32) / 255.0 if img_rgb.max() > 1 else img_rgb
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)
