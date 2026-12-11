"""Teacher networks.

RegNetYTeacher  - the proposed KDLight teacher (paper Fig. 2 / Table 3):
                  RegNetY-8GF backbone, SE attention after every stage,
                  parallel SE + RoPE self-attention on stage 4, ECA refinement,
                  GAP -> FC(256)+GELU -> BN -> Dropout(0.30) -> FC(num_classes).

MobileNetV2Teacher - baseline teacher used in the paper's baseline / ablation
                  experiments (Tables 7 and 10).

Every model returns a dict:
    logits   (B, num_classes)
    embed    (B, D)          penultimate embedding (distillation target)
    spatial  (B, C, 14, 14)  intermediate map for feature alignment (or None)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .attention import ECA, RoPEAttention2D, SEBlock


class RegNetYTeacher(nn.Module):
    def __init__(self, num_classes: int = 4, backbone: str = "regnet_y_8gf",
                 pretrained: bool = True, use_se: bool = True, use_rope: bool = True,
                 use_eca: bool = True, rope_heads: int = 8, rope_dim: int = 512,
                 hidden_dim: int = 256, dropout: float = 0.30, se_reduction: int = 16):
        super().__init__()
        ctor = getattr(torchvision.models, backbone)
        net = ctor(weights="DEFAULT" if pretrained else None)

        self.stem = net.stem                                   # 112x112x32
        self.stages = nn.ModuleList(list(net.trunk_output.children()))  # block1..4

        # infer stage widths with a tiny dummy pass
        with torch.no_grad():
            x = self.stem(torch.zeros(1, 3, 64, 64))
            widths = []
            for s in self.stages:
                x = s(x)
                widths.append(x.shape[1])
        self.widths = widths
        c4 = widths[-1]

        mk_se = (lambda c: SEBlock(c, se_reduction)) if use_se else (lambda c: nn.Identity())
        self.se = nn.ModuleList([mk_se(c) for c in widths])
        self.rope = (RoPEAttention2D(c4, num_heads=rope_heads, attn_dim=rope_dim, residual=False)
                     if use_rope else None)
        self.eca = ECA(c4) if use_eca else nn.Identity()       # Grad-CAM target layer

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c4, hidden_dim)
        self.act = nn.GELU()
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.embed_dim = hidden_dim
        self.spatial_dim = widths[2]

    @property
    def cam_layer(self) -> nn.Module:
        return self.eca

    def backbone_parameters(self):
        yield from self.stem.parameters()
        yield from self.stages.parameters()

    def head_parameters(self):
        ids = {id(p) for p in self.backbone_parameters()}
        return (p for p in self.parameters() if id(p) not in ids)

    def forward(self, x: torch.Tensor) -> dict:
        x = self.stem(x)
        feats = []
        for i in range(3):
            x = self.se[i](self.stages[i](x))
            feats.append(x)
        x4 = self.stages[3](x)
        fused = self.se[3](x4)
        if self.rope is not None:
            fused = fused + self.rope(x4)                     # parallel SE / RoPE branches
        fused = self.eca(fused)
        feats.append(fused)

        pooled = self.pool(fused).flatten(1)                  # f_t = GAP(F_att)  (Eq. 6)
        embed = self.bn(self.act(self.fc(pooled)))
        logits = self.classifier(self.drop(embed))            # (Eq. 7, softmax applied in loss)
        return {"logits": logits, "embed": embed, "spatial": feats[2], "stages": feats}


class MobileNetV2Teacher(nn.Module):
    """Plain MobileNetV2 baseline teacher (no extra attention)."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.2, **_):
        super().__init__()
        net = torchvision.models.mobilenet_v2(weights="DEFAULT" if pretrained else None)
        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(net.last_channel, num_classes)
        self.embed_dim = net.last_channel
        self.spatial_dim = 96            # output of features[13] at 14x14

    @property
    def cam_layer(self) -> nn.Module:
        return self.features[-1]

    def backbone_parameters(self):
        return self.features.parameters()

    def head_parameters(self):
        return self.classifier.parameters()

    def forward(self, x: torch.Tensor) -> dict:
        spatial = None
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 13:
                spatial = x
        embed = self.pool(x).flatten(1)
        logits = self.classifier(self.drop(embed))
        return {"logits": logits, "embed": embed, "spatial": spatial}
