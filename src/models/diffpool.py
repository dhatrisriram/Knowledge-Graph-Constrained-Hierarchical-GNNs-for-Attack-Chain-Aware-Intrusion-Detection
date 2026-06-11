"""Window-level DiffPool classifier (Ying et al., NeurIPS 2018).

Flows are grouped chronologically into windows of 50 with a banded (chain)
adjacency. DiffPool learns a soft assignment of the 50 flows into 10 clusters,
coarsens the graph, and classifies the window's dominant tactic.
"""
from collections import Counter

import torch
import torch.nn as nn
from torch_geometric.nn.dense import dense_diff_pool

WINDOW_SIZE = 50
NUM_CLUSTERS = 10


def make_banded_adjacency(window_size: int = WINDOW_SIZE) -> torch.Tensor:
    """Chain adjacency: flow i <-> flow i+1 (encodes temporal order, O(n) edges)."""
    adj = torch.zeros(window_size, window_size)
    for i in range(window_size - 1):
        adj[i, i + 1] = 1.0
        adj[i + 1, i] = 1.0
    return adj


class DiffPoolClassifier(nn.Module):
    """Input: (batch, window_size, in_dim) -> tactic prediction per window."""

    def __init__(self, in_dim, hidden_dim, num_clusters, num_classes):
        super().__init__()
        self.num_clusters = num_clusters
        self.gnn_embed = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.gnn_pool = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_clusters))
        self.gnn2_embed = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.clf = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes))

    def forward(self, x, adj, mask=None):
        z = self.gnn_embed(x)
        s = self.gnn_pool(x)
        x_coarse, adj_coarse, link_loss, ent_loss = dense_diff_pool(z, adj, s, mask)
        graph_emb = self.gnn2_embed(x_coarse).mean(dim=1)
        return self.clf(graph_emb), link_loss, ent_loss


class DiffPoolEmbedder(nn.Module):
    """Extracts window embeddings from a trained DiffPoolClassifier (for the LSTM stage)."""

    def __init__(self, dp_model: DiffPoolClassifier):
        super().__init__()
        self.gnn_embed = dp_model.gnn_embed
        self.gnn_pool = dp_model.gnn_pool
        self.gnn2_embed = dp_model.gnn2_embed

    def forward(self, x, adj):
        z, s = self.gnn_embed(x), self.gnn_pool(x)
        x_c, _, _, _ = dense_diff_pool(z, adj, s)
        return self.gnn2_embed(x_c).mean(dim=1)


def build_windows_chunked(sorted_idx, labels, embs, benign_class,
                          window_size=WINDOW_SIZE, max_benign_frac=0.5,
                          flows_per_chunk=200_000):
    """OOM-safe window construction: never materialises more than
    flows_per_chunk flows at once. Window label = majority tactic.
    Benign windows down-sampled to <= max_benign_frac of the dataset.
    """
    adj_template = make_banded_adjacency(window_size)
    n = len(sorted_idx)
    n_windows_total = n // window_size
    wins_per_chunk = flows_per_chunk // window_size

    atk_xs, atk_adjs, atk_ys = [], [], []
    ben_xs, ben_adjs, ben_ys = [], [], []

    for w0 in range(0, n_windows_total, wins_per_chunk):
        w1 = min(w0 + wins_per_chunk, n_windows_total)
        f0, f1 = w0 * window_size, w1 * window_size

        chunk_idx = sorted_idx[f0:f1]
        chunk_emb = embs[chunk_idx]
        chunk_lbl = labels[chunk_idx]

        nw = (f1 - f0) // window_size
        xs = chunk_emb.reshape(nw, window_size, -1)
        lraw = chunk_lbl.reshape(nw, window_size)

        ys = torch.tensor(
            [max(Counter(lraw[i].tolist()), key=Counter(lraw[i].tolist()).get)
             for i in range(nw)], dtype=torch.long)
        adj = adj_template.unsqueeze(0).expand(nw, -1, -1).clone()

        am, bm = (ys != benign_class), (ys == benign_class)
        if am.sum():
            atk_xs.append(xs[am].clone()); atk_adjs.append(adj[am].clone()); atk_ys.append(ys[am].clone())
        if bm.sum():
            ben_xs.append(xs[bm].clone()); ben_adjs.append(adj[bm].clone()); ben_ys.append(ys[bm].clone())
        del chunk_emb, xs, lraw, adj

    atk_xs = torch.cat(atk_xs); atk_adjs = torch.cat(atk_adjs); atk_ys = torch.cat(atk_ys)
    ben_xs = torch.cat(ben_xs); ben_adjs = torch.cat(ben_adjs); ben_ys = torch.cat(ben_ys)

    n_atk = len(atk_ys)
    n_ben = min(len(ben_ys), int(n_atk * max_benign_frac / (1 - max_benign_frac)))
    perm = torch.randperm(len(ben_ys))[:n_ben]

    xs_out = torch.cat([atk_xs, ben_xs[perm]])
    adj_out = torch.cat([atk_adjs, ben_adjs[perm]])
    ys_out = torch.cat([atk_ys, ben_ys[perm]])
    p = torch.randperm(len(ys_out))
    return xs_out[p], adj_out[p], ys_out[p]
