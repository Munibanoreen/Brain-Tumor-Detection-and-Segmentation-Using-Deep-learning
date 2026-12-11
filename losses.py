"""Multi-level knowledge-distillation objective (paper Eqs. 16-19).

L_total = a_ce * L_CE + a_kd * L_KD + a_feat * L_feat

L_CE   cross-entropy with label smoothing (optionally class-weighted)
L_KD   KL( softmax(z_t/T) || softmax(z_s/T) ) * T^2
L_feat ||F_t - F_s||^2 between L2-normalised features. Student features are
       mapped to the teacher's width with small learnable projectors:
         * 'embed'   : student GAP vector -> teacher penultimate embedding
         * 'spatial' : student 14x14 map  -> teacher 14x14 map (stage 3)
       The projectors are only used for training and are not part of the
       deployed student.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def kd_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    log_p_s = F.log_softmax(student_logits / T, dim=1)
    p_t = F.softmax(teacher_logits / T, dim=1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)


class DistillationLoss(nn.Module):
    def __init__(self, student_embed_dim: int, teacher_embed_dim: int,
                 student_spatial_dim: int | None = None, teacher_spatial_dim: int | None = None,
                 temperature: float = 4.0, alpha_ce: float = 0.5, alpha_kd: float = 0.5,
                 alpha_feat: float = 0.1, feat_mode: str = "both", label_smoothing: float = 0.1,
                 class_weights: torch.Tensor | None = None, use_kd: bool = True):
        super().__init__()
        assert feat_mode in {"none", "embed", "spatial", "both"}
        self.T = temperature
        self.a_ce, self.a_kd, self.a_feat = alpha_ce, alpha_kd, alpha_feat
        self.use_kd = use_kd
        self.feat_mode = feat_mode if (use_kd and alpha_feat > 0) else "none"
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

        self.embed_proj = None
        self.spatial_proj = None
        if self.feat_mode in {"embed", "both"}:
            self.embed_proj = nn.Linear(student_embed_dim, teacher_embed_dim)
        if self.feat_mode in {"spatial", "both"} and student_spatial_dim and teacher_spatial_dim:
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(student_spatial_dim, teacher_spatial_dim, 1, bias=False),
                nn.BatchNorm2d(teacher_spatial_dim),
            )

    @staticmethod
    def _norm_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Squared L2 distance between channel-normalised features, averaged
        over batch (and spatial positions). Bounded in [0, 4]."""
        a = F.normalize(a.flatten(2) if a.dim() == 4 else a, dim=1)
        b = F.normalize(b.flatten(2) if b.dim() == 4 else b, dim=1)
        return (a - b).pow(2).sum(1).mean()

    def forward(self, s_out: dict, target: torch.Tensor, t_out: dict | None = None):
        parts = {}
        loss_ce = self.ce(s_out["logits"], target)
        parts["ce"] = loss_ce.detach()
        if not self.use_kd or t_out is None:
            return loss_ce, parts

        loss = self.a_ce * loss_ce
        loss_kd = kd_kl_loss(s_out["logits"], t_out["logits"].detach(), self.T)
        loss = loss + self.a_kd * loss_kd
        parts["kd"] = loss_kd.detach()

        loss_feat = s_out["logits"].new_zeros(())
        if self.embed_proj is not None:
            loss_feat = loss_feat + self._norm_mse(self.embed_proj(s_out["embed"]),
                                                   t_out["embed"].detach())
        if self.spatial_proj is not None and t_out.get("spatial") is not None:
            s_map = self.spatial_proj(s_out["spatial"])
            t_map = t_out["spatial"].detach()
            if t_map.shape[-2:] != s_map.shape[-2:]:
                t_map = F.adaptive_avg_pool2d(t_map, s_map.shape[-2:])
            loss_feat = loss_feat + self._norm_mse(s_map, t_map)
        if self.feat_mode != "none":
            loss = loss + self.a_feat * loss_feat
            parts["feat"] = loss_feat.detach()
        return loss, parts
