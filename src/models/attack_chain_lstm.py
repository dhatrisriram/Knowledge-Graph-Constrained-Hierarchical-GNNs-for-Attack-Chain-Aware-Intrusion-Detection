"""Sequence-level attack chain modelling.

Classifies sequences of 5 window embeddings into 3 progression states:
  0 Pure Benign   -- all windows benign
  1 Transitioning -- mixed (attack onset/offset) -> early-warning detection
  2 Active Attack -- all windows attack

Note: CIC-IDS attacks occur on separate days, so a naive sliding window gives
~97% pure-benign sequences. We therefore build a stratified, class-balanced
sequence dataset and compare against a no-context baseline.
"""
import torch
import torch.nn as nn

SEQ_TYPE_NAMES = ['Pure Benign', 'Transitioning', 'Active Attack']
N_SEQ_TYPES = 3


def label_sequence_type(window_label_slice, benign_tactic) -> int:
    n_attack = sum(1 for t in window_label_slice if int(t) != benign_tactic)
    if n_attack == 0:
        return 0
    if n_attack == len(window_label_slice):
        return 2
    return 1


def build_stratified_chain_dataset(window_embs, window_labels, benign_tactic,
                                   seq_len=5, n_per_class=5000, step=1, seed=42):
    """Explicitly sample n_per_class sequences per type to avoid the
    96%-benign degenerate dataset of a naive sliding window."""
    torch.manual_seed(seed)
    n = len(window_labels)
    class_starts = {c: [] for c in range(N_SEQ_TYPES)}
    for start in range(0, n - seq_len, step):
        seq_tacs = window_labels[start: start + seq_len].tolist()
        class_starts[label_sequence_type(seq_tacs, benign_tactic)].append(start)

    xs, ys = [], []
    for c, starts in class_starts.items():
        if not starts:
            continue
        starts_t = torch.tensor(starts)
        chosen = starts_t[torch.randperm(len(starts_t))[:min(len(starts), n_per_class)]]
        for s in chosen.tolist():
            xs.append(window_embs[s: s + seq_len])
            ys.append(c)

    xs_t, ys_t = torch.stack(xs), torch.tensor(ys, dtype=torch.long)
    perm = torch.randperm(len(ys_t))
    return xs_t[perm], ys_t[perm]


class AttackChainLSTM(nn.Module):
    """Input: (batch, seq_len, window_dim) -> (batch, n_seq_types)."""

    def __init__(self, input_dim, hidden_dim=128, n_classes=N_SEQ_TYPES,
                 n_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers,
                            batch_first=True, dropout=dropout, bidirectional=False)
        self.clf = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes))

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.clf(h_n[-1])
