"""Heterogeneous Graph Transformer encoder (Hu et al., WWW 2020) + the full
temporal encoder combining HGT, node memory, time encoding, and raw features.

Why HGT over GAT: GAT shares attention matrices across all node/edge types.
HGT learns separate K/Q/V projections per (src_type, edge_type, dst_type),
so flow->dst_port attention is modelled independently of flow->protocol.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv

from .temporal import TimeEncoder, NodeMemoryModule


class HGTEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int,
                 metadata: tuple, node_dims: dict, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.input_proj = nn.ModuleDict({
            ntype: nn.Linear(in_dim, hidden_dim)
            for ntype, in_dim in node_dims.items()
        })
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hidden_dim, out_channels=hidden_dim,
                    metadata=metadata, heads=num_heads)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.ModuleDict({ntype: nn.LayerNorm(hidden_dim) for ntype in metadata[0]})
            for _ in range(num_layers)
        ])

    def forward(self, x_dict: dict, edge_index_dict: dict) -> dict:
        h_dict = {ntype: F.elu(self.input_proj[ntype](x)) for ntype, x in x_dict.items()}
        for layer_idx, conv in enumerate(self.convs):
            h_new_dict = conv(h_dict, edge_index_dict)
            h_dict = {
                ntype: F.dropout(
                    self.norms[layer_idx][ntype](h_new + h_dict[ntype]),  # residual
                    p=self.dropout, training=self.training)
                for ntype, h_new in h_new_dict.items() if h_new is not None
            }
        return h_dict


class TemporalHGTEncoder(nn.Module):
    """HGT + node memory + time encoding + raw-feature fusion -> 128-dim flow embeddings."""

    def __init__(self, hetero_graph, hidden_dim: int = 128, num_heads: int = 4,
                 num_layers: int = 2, time_dim: int = 32, memory_dim: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.hidden_dim, self.time_dim, self.memory_dim = hidden_dim, time_dim, memory_dim

        metadata = hetero_graph.metadata()
        node_dims = {nt: hetero_graph[nt].x.shape[1] for nt in hetero_graph.node_types}
        n_dst_port = hetero_graph['dst_port'].x.shape[0]
        n_flow_feats = hetero_graph['flow'].x.shape[1]

        self.hgt = HGTEncoder(hidden_dim, num_heads, num_layers, metadata, node_dims, dropout)
        self.memory = NodeMemoryModule(n_dst_port, memory_dim, time_dim, msg_dim=hidden_dim)
        self.time_encoder = TimeEncoder(time_dim)

        flow_input_dim = hidden_dim + hidden_dim + memory_dim + time_dim + n_flow_feats
        self.flow_proj = nn.Sequential(
            nn.Linear(flow_input_dim, hidden_dim * 2), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ELU(),
        )

    def forward(self, hetero_graph, update_memory: bool = True):
        x_dict = {nt: hetero_graph[nt].x for nt in hetero_graph.node_types}
        edge_index_dict = {et: hetero_graph[et].edge_index for et in hetero_graph.edge_types}

        h_dict = self.hgt(x_dict, edge_index_dict)

        ei = hetero_graph['flow', 'to_port', 'dst_port'].edge_index
        src_emb = h_dict['flow'][ei[0]]
        dst_emb = h_dict['dst_port'][ei[1]]

        n_flows = ei.shape[1]
        t = torch.arange(n_flows, device=ei.device).float() / max(n_flows - 1, 1)

        dst_memory = self.memory.get_memory(ei[1])
        time_emb = self.time_encoder(t)
        raw_flow_feats = hetero_graph['flow'].x[ei[0]]

        fused = torch.cat([src_emb, dst_emb, dst_memory, time_emb, raw_flow_feats], dim=-1)
        flow_emb = self.flow_proj(fused)

        if update_memory and self.training:
            self.memory.update_memory(ei[1], dst_emb.detach(), t.detach())
        return flow_emb

    def reset_memory(self):
        self.memory.reset_memory()

    def get_node_embeddings(self, hetero_graph):
        x_dict = {nt: hetero_graph[nt].x for nt in hetero_graph.node_types}
        edge_index_dict = {et: hetero_graph[et].edge_index for et in hetero_graph.edge_types}
        return self.hgt(x_dict, edge_index_dict)
