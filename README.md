# Knowledge Graph-Constrained Hierarchical GNNs for Attack Chain-Aware Intrusion Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.x-3c2179.svg)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A three-stage graph neural network framework for network intrusion detection that embeds the **MITRE ATT&CK knowledge graph directly into the training objective**. Instead of treating attack detection as flat classification, the model jointly predicts **tactics, techniques, and sub-techniques** while a smooth, differentiable knowledge-graph distance penalty enforces semantic consistency with ATT&CK — enabling structurally valid predictions and strong generalisation to unseen (zero-day) attack types.

> **Authors:** Dhatri P Sriram · Namratha A

---

## Highlights

| Result | Value |
|---|---|
| Window-level tactic macro-F1 (DiffPool, 50-flow windows) | **0.92** |
| Zero-day detection rate (entire TA0040 tactic held out) | **98.6%** at **<1%** benign FPR |
| Flow-level tactic macro-F1 (with confidence threshold t=0.75) | **0.52** (vs E-GraphSAGE baseline 0.25 ± 0.07) |
| ATT&CK hierarchy violation rate | **1.37%** |
| Attack-chain LSTM macro-F1 (3 progression states) | **0.94** (+0.026 over no-context baseline) |
| Graph scale | **~16M flows**, CIC-IDS-2018, trained on a single T4 GPU |

The unconstrained baseline (knowledge graph removed from the loss, all else identical) suffers complete mode collapse in the zero-day setting — 100% false-positive rate, benign F1 = 0.00 — demonstrating that the KG constraint actively shapes the embedding space rather than merely filtering outputs.

---

## How It Works

```
Raw flows (16M, CIC-IDS-2018)
        │
        ▼
[1] Heterogeneous graph ── flow / dst_port / protocol nodes
        │
        ▼
[2] HGT Encoder (2 layers · 4 heads · 128-dim) ── neighbour sampling 15/10
        │                                          → 128-dim flow embeddings
        ▼
[3] KG-Constrained Hierarchical Classifier ── joint (tactic, technique, sub-technique)
        │            ▲
        │            └── ATT&CK STIX 2.0 KG (~2,000 nodes, ~20,000 edges)
        │                shortest-path distance penalty inside the loss (δ = 0.3)
        ▼
[4] DiffPool over 50-flow windows ── window-level tactic prediction (F1 0.92)
        │
        ▼
[5] LSTM over 5-window sequences ── attack chain state
        (Pure Benign / Transitioning / Active Attack)
```

**The core idea (Stage 3):** we parse the full MITRE ATT&CK dataset in STIX 2.0 format — 835 attack patterns, 187 threat groups, 696 malware families, 91 tools, ~20,000 relationships — into a knowledge graph, pre-compute shortest-path distances between every (tactic, technique) and (technique, sub-technique) pair in the output space, and convert them into a smooth penalty:

```
L_total = α·L_tactic + β·L_technique + γ·L_sub + δ·E[ p(tactic) ⊗ p(technique) ⊙ σ(D − 1) ]
```

Predictions one hop off ATT&CK incur a small penalty; predictions five hops off incur a large one. The constraint is applied **during training, not at inference**, so it shapes the representation space itself — which is what makes the zero-day generalisation possible.

---

## Repository Structure

```
kg-gnn-intrusion-detection/
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/                                       # Original end-to-end Kaggle notebooks
│   ├── 01_graph_construction_and_hgt_encoder.ipynb  # Data → hetero graph → HGT + temporal encoding
│   └── 02_kg_classifier_diffpool_zeroday.ipynb      # ATT&CK KG → classifier → DiffPool → LSTM → experiments
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── load_cicids.py          # Memory-efficient CSV loading (required columns only)
│   │   └── attack_mapping.py       # CIC-IDS-2018 label → ATT&CK (tactic/technique/sub-technique)
│   ├── graph/
│   │   ├── flow_graph_builder.py   # HeteroData construction (flow / dst_port / protocol)
│   │   └── stix_kg.py              # STIX 2.0 parsing + shortest-path distance matrices
│   ├── models/
│   │   ├── hgt_encoder.py          # Heterogeneous Graph Transformer encoder
│   │   ├── temporal.py             # TimeEncoder (Time2Vec-style) + TGN-inspired node memory
│   │   ├── hierarchical_classifier.py  # Cascaded tactic → technique → sub-technique heads
│   │   ├── diffpool.py             # Window-level DiffPool classifier
│   │   └── attack_chain_lstm.py    # Sequence-level attack progression model
│   ├── losses/
│   │   └── kg_constrained_loss.py  # Focal loss + hierarchical CE + STIX distance penalty
│   ├── training/
│   │   ├── train_classifier.py     # Balanced sampling, early stopping, threshold tuning
│   │   ├── train_diffpool.py       # Chunked window construction + DiffPool training
│   │   └── train_chain_lstm.py     # Stratified sequence dataset + LSTM training
│   └── evaluation/
│       ├── evaluate.py             # Macro-F1, per-class reports, violation rate
│       ├── zero_day.py             # Held-out-tactic experiment (constrained vs unconstrained)
│       ├── ablation.py             # δ = 0.3 vs δ = 0.0 controlled comparison
│       └── baseline_egraphsage.py  # Faithful E-GraphSAGE reimplementation
│
├── scripts/
│   ├── download_attack_kg.py       # Fetch enterprise-attack.json (STIX 2.0) from mitre/cti
│   └── generate_embeddings.py      # One-off OOM-safe embedding generation for all 16M flows
│
├── configs/
│   └── default.yaml                # All hyperparameters in one place
│
└── results/                        # Saved metrics (JSON), checkpoints excluded via .gitignore
```

---

## Setup

```bash
git clone https://github.com/dhatrisriram/Knowledge-Graph-Constrained-Hierarchical-GNNs-for-Attack-Chain-Aware-Intrusion-Detection.git
cd kg-gnn-intrusion-detection

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# PyG sparse extensions must match your torch + CUDA build, e.g. for torch 2.1 + cu118:
pip install pyg_lib torch_scatter torch_sparse \
    -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

**Hardware:** all experiments run on a single NVIDIA T4 (16 GB). Memory pressure is handled via neighbour sampling (15 hop-1 / 10 hop-2), one-off cached embedding generation, and chunked window construction (200K flows per chunk).

---

## Data

1. **CIC-IDS-2018** — download from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2018.html) (~16M flows; not redistributed here). Place the CSVs under `data/cicids2018/`.
2. **MITRE ATT&CK (STIX 2.0)** — fetched automatically:

```bash
python scripts/download_attack_kg.py   # downloads enterprise-attack.json from github.com/mitre/cti
```

---

## Usage

```bash
# 1. Build the heterogeneous flow graph and train/load the HGT encoder,
#    then cache 128-dim embeddings for all flows (one-off, OOM-safe)
python scripts/generate_embeddings.py --config configs/default.yaml

# 2. Train the KG-constrained hierarchical classifier (δ = 0.3)
python -m src.training.train_classifier --config configs/default.yaml

# 3. Train the DiffPool window-level classifier
python -m src.training.train_diffpool --config configs/default.yaml

# 4. Train the attack-chain LSTM
python -m src.training.train_chain_lstm --config configs/default.yaml

# 5. Reproduce the experiments
python -m src.evaluation.ablation        # KG constraint on vs off (same seed)
python -m src.evaluation.zero_day        # TA0040 held out of training entirely
python -m src.evaluation.baseline_egraphsage
```

Alternatively, the two notebooks under `notebooks/` reproduce the full pipeline end-to-end as run on Kaggle.

---

## Key Hyperparameters

| Component | Setting |
|---|---|
| HGT encoder | hidden 128 · 4 heads · 2 layers · dropout 0.3 |
| Neighbour sampling | 15 (hop 1) / 10 (hop 2) · batch 2,048 |
| Classifier | hidden 256 · cascaded soft heads · dropout 0.3 |
| Loss | α=β=γ=1.0 · **δ=0.3** · focal γ=2.0 · class-weight cap 8× |
| Optimiser | Adam · lr 3e-4 · wd 1e-4 · ReduceLROnPlateau · grad clip 1.0 |
| Training | batch 512 · ≤60 epochs · early stopping (patience 10) |
| Inference | confidence threshold t = 0.75 (tuned on validation) |
| DiffPool | window 50 · 10 clusters · link-loss λ=0.1 |
| STIX KG | distance cap d_max = 5 |

---

## Results

**Flow-level** (test n = 2,421,069): tactic / technique / sub-technique macro-F1 = 0.52 / 0.55 / 0.62 with thresholding; ATT&CK violation rate 1.37%.

**Window-level** (n = 12,834 windows): macro-F1 **0.92** — per-class F1: TA0006 0.99, TA0011 0.97, TA0040 0.97, Benign 0.95, TA0001 0.73.

**Zero-day** (194,942 held-out TA0040 flows): KG-constrained model detects **98.6%** as attacks at <1% benign FPR while maintaining known-class F1; the unconstrained model collapses (predicts everything as attack, benign F1 = 0.00).

**Ablation** (identical seed, δ only): the KG constraint improves macro-F1 at every hierarchy level (+0.015 / +0.036 / +0.024) and prevents benign-class mode collapse.

**Honest caveat:** in the zero-day experiment the HGT *encoder* saw TA0040 flows during embedding training; only the classifier head never did. The experiment therefore measures classifier-head generalisation given pre-trained graph embeddings — see Section 5.3 of the paper.

---

## Limitations & Future Work

- Label mapping covers 5 of ATT&CK's 14 tactics (a property of CIC-IDS-2018, not the method).
- Window graphs use a fixed banded adjacency; learning connectivity dynamically is future work.
- TA0001 (Initial Access) remains hard at both levels — brute-force/web attacks genuinely overlap with legitimate HTTP traffic.
- Planned: deeper KG integration (joint network-graph + ATT&CK-KG representation learning), streaming deployment, multi-tactic zero-day evaluation, explicit tactic-transition modelling.

---
``

## Acknowledgements

- [MITRE ATT&CK](https://attack.mitre.org/) and the [mitre/cti](https://github.com/mitre/cti) STIX 2.0 dataset
- [CIC-IDS-2018](https://www.unb.ca/cic/datasets/ids-2018.html) by the Canadian Institute for Cybersecurity
- HGT (Hu et al., 2020), DiffPool (Ying et al., 2018), E-GraphSAGE (Lo et al., 2022)

## License

Released under the [MIT License](LICENSE). The CIC-IDS-2018 dataset and MITRE ATT&CK content are subject to their own licenses/terms.
