"""Cascaded hierarchical classifier: tactic -> technique -> sub-technique.

Lower-level heads receive the softmax probabilities of higher levels
(soft top-down conditioning) -- fully differentiable, passes uncertainty
downward, avoids cascading hard argmax errors.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalClassifier(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256,
                 num_tactics=6, num_techniques=9, num_subtechniques=6,
                 dropout=0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
        )
        h = hidden_dim // 2
        self.tactic_head = nn.Sequential(
            nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h // 2, num_tactics))
        self.technique_head = nn.Sequential(
            nn.Linear(h + num_tactics, h // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h // 2, num_techniques))
        self.subtechnique_head = nn.Sequential(
            nn.Linear(h + num_tactics + num_techniques, h // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(h // 2, num_subtechniques))

    def forward(self, x):
        shared = self.shared(x)
        tac_log = self.tactic_head(shared)
        tac_prob = F.softmax(tac_log, dim=-1)
        tech_log = self.technique_head(torch.cat([shared, tac_prob], -1))
        tech_prob = F.softmax(tech_log, dim=-1)
        sub_log = self.subtechnique_head(torch.cat([shared, tac_prob, tech_prob], -1))
        return tac_log, tech_log, sub_log
