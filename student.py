"""AE-KDLight-CBAM-RoPE student network (paper Fig. 3 / Table 4).

Input 224x224x3
 Block1  Conv(32)+BN+ReLU                -> MaxPool          112x112x32
 Block2  Conv(32)+BN+ReLU, Drop .10      -> MaxPool           56x56x32
 Block3  Conv(64)x2 +BN+ReLU, Drop .10   -> MaxPool           28x28x64
 Block4  Conv(128)x2+BN+ReLU, Drop .15                        28x28x128
 CBAM(128)                               -> MaxPool           14x14x128
 1x1 Conv 128->64 + BN + ReLU   (channel reduction, Eq. 12)   14x14x64
 RoPE self-attention            (Eq. 13)                      14x14x64
 Conv(64)+BN+ReLU, CBAM(64)                                   14x14x64
 GAP -> FC128+ReLU -> Drop .25 -> FC64+ReLU -> Drop .50 -> FC(num_classes)

``use_cbam`` / ``use_rope`` switch the attention modules off for the ablation
study (Table 10). With both off, the network is the "Simple CNN" baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CBAM, RoPEAttention2D


def conv_bn_relu(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class AEKDLightStudent(nn.Module):
    def __init__(self, num_classes: int = 4, use_cbam: bool = True, use_rope: bool = True,
                 rope_heads: int = 4, width: int = 32):
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4            # 32, 64, 128
        self.block1 = nn.Sequential(conv_bn_relu(3, w1), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(conv_bn_relu(w1, w1), nn.Dropout(0.10), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(conv_bn_relu(w1, w2), conv_bn_relu(w2, w2),
                                    nn.Dropout(0.10), nn.MaxPool2d(2))
        self.block4 = nn.Sequential(conv_bn_relu(w2, w3), conv_bn_relu(w3, w3), nn.Dropout(0.15))
        self.cbam1 = CBAM(w3) if use_cbam else nn.Identity()
        self.pool4 = nn.MaxPool2d(2)
        self.reduce = conv_bn_relu(w3, w2, k=1)              # 128 -> 64
        self.rope = RoPEAttention2D(w2, num_heads=rope_heads) if use_rope else nn.Identity()
        self.post_conv = conv_bn_relu(w2, w2)
        self.cbam2 = CBAM(w2, reduction=8) if use_cbam else nn.Identity()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(w2, 128), nn.ReLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.50),
        )
        self.classifier = nn.Linear(64, num_classes)
        self.embed_dim = w2
        self.spatial_dim = w2
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Linear layers keep PyTorch's default (Kaiming-uniform) init.

    @property
    def cam_layer(self) -> nn.Module:
        return self.cbam2 if not isinstance(self.cbam2, nn.Identity) else self.post_conv

    def forward(self, x: torch.Tensor) -> dict:
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.pool4(self.cbam1(x))
        x = self.rope(self.reduce(x))
        spatial = self.cbam2(self.post_conv(x))              # 14x14x64
        embed = self.pool(spatial).flatten(1)                # f_s = GAP(.)  (Eq. 14)
        logits = self.classifier(self.head(embed))           # (Eq. 15)
        return {"logits": logits, "embed": embed, "spatial": spatial}
