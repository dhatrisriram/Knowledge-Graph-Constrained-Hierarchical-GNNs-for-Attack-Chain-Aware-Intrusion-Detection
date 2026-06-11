"""Flow-centric heterogeneous temporal graph builder.

Node types : flow (9-dim features), dst_port (normalised scalar), protocol (one-hot)
Edge types : flow->dst_port, flow->protocol, flow->flow (temporal "next")
"""
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from sklearn.preprocessing import StandardScaler

FLOW_FEATURE_COLS = [
    'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts',
    'TotLen Fwd Pkts', 'TotLen Bwd Pkts',
    'Flow Byts/s', 'Flow Pkts/s',
    'Fwd Pkt Len Mean', 'Bwd Pkt Len Mean',
]


class FlowGraphBuilder:
    def __init__(self):
        self.port_map = {}
        self.proto_map = {}
        self.flow_scaler = StandardScaler()
        self.flow_feature_cols = []

    def build_mappings(self, df):
        ports  = sorted(pd.to_numeric(df['dst_port'], errors='coerce').dropna().unique().astype(int))
        protos = sorted(pd.to_numeric(df['protocol'], errors='coerce').dropna().unique().astype(int))
        self.port_map  = {p: i for i, p in enumerate(ports)}
        self.proto_map = {p: i for i, p in enumerate(protos)}

    def build_node_features(self, df):
        available_cols = [c for c in FLOW_FEATURE_COLS if c in df.columns]
        if available_cols:
            self.flow_feature_cols = available_cols
            raw = df[available_cols].apply(pd.to_numeric, errors='coerce').values.astype(np.float32)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            raw = self.flow_scaler.fit_transform(raw)
            x_flow = torch.tensor(raw, dtype=torch.float)
        else:
            self.flow_feature_cols = []
            x_flow = torch.ones((len(df), 1))

        ports = np.array(sorted(self.port_map.keys()), dtype=np.float32)
        x_port = torch.tensor((ports / 65535.0).reshape(-1, 1), dtype=torch.float)
        x_proto = torch.eye(len(self.proto_map))
        return x_flow, x_port, x_proto

    def build_edges(self, df):
        flow_ids = np.arange(len(df))
        port_ids = (pd.to_numeric(df['dst_port'], errors='coerce').fillna(0).astype(int)
                    .map(self.port_map).fillna(0).astype(int).values)
        proto_ids = (pd.to_numeric(df['protocol'], errors='coerce').fillna(0).astype(int)
                     .map(self.proto_map).fillna(0).astype(int).values)
        edge_flow_port  = torch.tensor([flow_ids, port_ids], dtype=torch.long)
        edge_flow_proto = torch.tensor([flow_ids, proto_ids], dtype=torch.long)
        return edge_flow_port, edge_flow_proto

    def build_temporal_edges(self, df):
        df = df.sort_values('timestamp')
        idx = np.arange(len(df))
        return torch.tensor([idx[:-1], idx[1:]], dtype=torch.long)

    def extract_labels(self, df):
        labels = df['label'].astype('category').cat.codes.values
        return torch.tensor(labels, dtype=torch.long)

    def build(self, df) -> HeteroData:
        self.build_mappings(df)
        x_flow, x_port, x_proto = self.build_node_features(df)
        e_fp, e_fpr = self.build_edges(df)
        e_time = self.build_temporal_edges(df)
        y = self.extract_labels(df)

        data = HeteroData()
        data['flow'].x = x_flow
        data['dst_port'].x = x_port
        data['protocol'].x = x_proto
        data['flow', 'to_port',  'dst_port'].edge_index = e_fp
        data['flow', 'to_proto', 'protocol'].edge_index = e_fpr
        data['flow', 'next',     'flow'].edge_index = e_time
        data['flow'].y = y
        return data
