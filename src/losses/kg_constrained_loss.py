"""Hierarchical loss with the smooth STIX KG distance penalty (the core novelty).

L_total = alpha * Focal(tactic) + beta * CE(technique) + gamma * CE(sub)
        + delta * E[ p(tactic) (x) p(technique) (.) sigmoid(D - 1) ]

where D is the pre-computed shortest-path distance matrix in the ATT&CK
STIX KG (capped at 5). Predictions 1 hop off ATT&CK incur a small penalty;
5 hops off incur a large one -- smooth, differentiable, and generalisable
to unseen attack types (unlike a binary compatibility mask).
"""
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Down-weights easy majority-class samples (gamma=2.0); focuses gradient
    on hard samples beyond what class weights alone achieve."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        weight = self.weight.to(logits.device) if self.weight is not None else None
        ce = F.cross_entropy(logits, targets, weight=weight,
                             reduction='none', ignore_index=-1)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class HierarchicalLossSTIX(nn.Module):
    """Hierarchical CE + smooth STIX-distance consistency penalty."""

    def __init__(self, distance_tt, distance_ts,
                 alpha=1.0, beta=1.0, gamma=1.0, delta=0.3,
                 class_weights=None, label_smoothing=0.0):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.delta = alpha, beta, gamma, delta
        self.register_buffer('dist_tt', distance_tt.float())
        self.register_buffer('dist_ts', distance_ts.float())
        cw = class_weights or {}
        self.ce_tac = FocalLoss(gamma=2.0, weight=cw.get('tactic'))
        self.ce_tec = nn.CrossEntropyLoss(weight=cw.get('technique'),
                                          ignore_index=-1, label_smoothing=label_smoothing)
        self.ce_sub = nn.CrossEntropyLoss(weight=cw.get('subtechnique'),
                                          ignore_index=-1, label_smoothing=label_smoothing)

    def stix_distance_penalty(self, tac_logits, tech_logits):
        tac_p = F.softmax(tac_logits, dim=-1)
        tech_p = F.softmax(tech_logits, dim=-1)
        penalty_weight = torch.sigmoid(self.dist_tt - 1.0)
        joint = torch.bmm(tac_p.unsqueeze(2), tech_p.unsqueeze(1))  # outer product
        return (joint * penalty_weight.unsqueeze(0)).sum(dim=(1, 2)).mean()

    def forward(self, tac_log, tech_log, sub_log, tac_y, tech_y, sub_y):
        L_tac = self.ce_tac(tac_log, tac_y)
        L_tech = self.ce_tec(tech_log, tech_y)
        L_sub = self.ce_sub(sub_log, sub_y)
        L_cons = self.stix_distance_penalty(tac_log, tech_log)
        total = (self.alpha * L_tac + self.beta * L_tech
                 + self.gamma * L_sub + self.delta * L_cons)
        return total, {
            'total': total.item(), 'tactic': L_tac.item(),
            'technique': L_tech.item(), 'subtechnique': L_sub.item(),
            'consistency': L_cons.item(),
        }


def compute_class_weights(labels_tensor, num_classes, cap=8.0) -> torch.Tensor:
    """Inverse-frequency weights, capped to avoid extreme gradients."""
    counts = Counter(labels_tensor.tolist())
    total = labels_tensor.shape[0]
    weights = torch.zeros(num_classes)
    for idx in range(num_classes):
        cnt = counts.get(idx, 0)
        weights[idx] = total / (num_classes * cnt) if cnt > 0 else 0.0
    return torch.clamp(weights, max=cap)
