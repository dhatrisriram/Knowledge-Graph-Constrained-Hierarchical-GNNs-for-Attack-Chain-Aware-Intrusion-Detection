"""Temporal components: Time2Vec-style time encoder + TGN-inspired node memory.

References:
  Rossi et al. (2020) "Temporal Graph Networks for Deep Learning on Dynamic Graphs"
"""
import torch
import torch.nn as nn


class TimeEncoder(nn.Module):
    """Encodes a scalar time t in [0, 1] into a dense vector via learnable
    Fourier features: phi(t) = [cos(w0*t + b0), ..., cos(wn*t + bn)].

    Early-stage flows (reconnaissance) look different from late-stage flows
    (exfiltration); without temporal encoding, flows with identical statistics
    would get identical representations regardless of when they occurred.
    """

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.out_dim = out_dim
        self.linear = nn.Linear(1, out_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        return torch.cos(self.linear(t))


class NodeMemoryModule(nn.Module):
    """Lightweight TGN-inspired node memory.

    Each node keeps a persistent memory vector, updated by a GRU whenever it
    participates in an edge interaction:
        m(v, t) = GRU(concat(msg, time_enc(dt)), m_prev(v))

    A port that has already seen 1,000 PortScan flows carries different
    context than a fresh port -- memory captures this accumulated history.
    Simplified vs. the original TGNMemory (no asynchronous updates) so it
    integrates cleanly with mini-batch training.
    """

    def __init__(self, num_nodes: int, memory_dim: int, time_dim: int, msg_dim: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.register_buffer('memory', torch.zeros(num_nodes, memory_dim))
        self.register_buffer('last_update', torch.zeros(num_nodes))
        self.time_encoder = TimeEncoder(time_dim)
        self.gru = nn.GRUCell(input_size=msg_dim + time_dim, hidden_size=memory_dim)
        self.msg_proj = nn.Linear(msg_dim, msg_dim)

    def reset_memory(self):
        """Call at the start of each training epoch."""
        self.memory.zero_()
        self.last_update.zero_()

    def get_memory(self, node_ids: torch.Tensor) -> torch.Tensor:
        return self.memory[node_ids]

    def update_memory(self, node_ids, messages, timestamps):
        node_ids = node_ids.to(self.memory.device)
        messages = messages.to(self.memory.device)
        timestamps = timestamps.to(self.memory.device)

        delta_t = timestamps - self.last_update[node_ids]
        time_enc = self.time_encoder(delta_t)
        gru_input = torch.cat([self.msg_proj(messages), time_enc], dim=-1)
        new_mem = self.gru(gru_input, self.memory[node_ids])
        self.memory[node_ids] = new_mem.detach()
        self.last_update[node_ids] = timestamps.detach()
