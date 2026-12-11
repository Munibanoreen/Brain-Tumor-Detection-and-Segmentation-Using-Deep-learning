"""Quick shape / gradient tests:  pytest -q tests"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aekdlight.losses import DistillationLoss  # noqa: E402
from aekdlight.models import CBAM, ECA, RoPEAttention2D, SEBlock, build_model  # noqa: E402
from aekdlight.models.attention import apply_rope, rope_2d_cos_sin  # noqa: E402


@pytest.mark.parametrize("mod", [SEBlock(64), ECA(64), CBAM(64), RoPEAttention2D(64, 4)])
def test_attention_shapes(mod):
    x = torch.randn(2, 64, 14, 14)
    assert mod(x).shape == x.shape


def test_rope_is_relative():
    """Rotated dot products depend only on relative position."""
    cos, sin = rope_2d_cos_sin(4, 4, 16)
    q = torch.randn(16).expand(16, 16)
    k = torch.randn(16).expand(16, 16)
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    # tokens (0,0)->(1,1) and (2,2)->(3,3) share the same offset
    a = qr[0] @ kr[5]
    b = qr[10] @ kr[15]
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("cbam,rope", [(True, True), (False, False), (True, False)])
def test_student(cbam, rope):
    m = build_model("student", "aekdlight", 4, use_cbam=cbam, use_rope=rope)
    out = m(torch.randn(2, 3, 224, 224))
    assert out["logits"].shape == (2, 4)
    assert out["embed"].shape == (2, 64)
    assert out["spatial"].shape == (2, 64, 14, 14)


def test_student_param_budget():
    m = build_model("student", "aekdlight", 4)
    n = sum(p.numel() for p in m.parameters())
    assert n < 1_000_000, n


@pytest.mark.parametrize("arch", ["regnety_aekd", "mobilenet_v2"])
def test_teacher_and_kd_loss(arch):
    t = build_model("teacher", arch, 4, pretrained=False, backbone="regnet_y_400mf").eval()
    s = build_model("student", "aekdlight", 4)
    x, y = torch.randn(2, 3, 224, 224), torch.tensor([0, 3])
    with torch.no_grad():
        to = t(x)
    assert to["logits"].shape == (2, 4)
    assert to["spatial"].shape[-2:] == (14, 14)
    crit = DistillationLoss(s.embed_dim, t.embed_dim, s.spatial_dim, t.spatial_dim, feat_mode="both")
    loss, parts = crit(s(x), y, to)
    loss.backward()
    assert set(parts) == {"ce", "kd", "feat"}
    assert torch.isfinite(loss)
