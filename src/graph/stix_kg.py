"""Full STIX 2.0 ATT&CK Knowledge Graph + shortest-path distance matrices.

Parses enterprise-attack.json (STIX 2.0) into a NetworkX DiGraph:
~835 attack patterns, 187 threat groups, 696 malware, 91 tools,
~20,048 relationship edges. Replaces a binary compatibility matrix with a
smooth KG-DISTANCE penalty: predictions 1 hop off ATT&CK get a small
penalty; 5 hops off get a large one. This keeps the constraint smooth and
generalisable to unseen attack types.
"""
import json
from collections import defaultdict

import networkx as nx
import torch

STIX_TYPE_MAP = {
    'attack-pattern':         'technique',     # techniques & sub-techniques
    'x-mitre-tactic':         'tactic',
    'intrusion-set':          'threat_group',  # APT29, Lazarus, ...
    'malware':                'malware',
    'tool':                   'tool',
    'course-of-action':       'mitigation',
    'x-mitre-data-source':    'data_source',
    'x-mitre-data-component': 'data_component',
}

MAX_DIST = 5  # cap distance for numerical stability


def build_stix_kg(enterprise_attack_path: str) -> tuple:
    """Parse the full STIX bundle into a DiGraph; return (graph, attack_id->stix_id)."""
    with open(enterprise_attack_path) as f:
        enterprise_data = json.load(f)

    stix_kg = nx.DiGraph()
    stix_objects = {obj['id']: obj for obj in enterprise_data['objects'] if 'id' in obj}

    for obj_id, obj in stix_objects.items():
        stix_type = obj.get('type', '')
        if stix_type in STIX_TYPE_MAP:
            attack_id = None
            for ref in obj.get('external_references', []):
                if ref.get('source_name') == 'mitre-attack':
                    attack_id = ref.get('external_id')
                    break
            stix_kg.add_node(obj_id, stix_type=stix_type,
                             node_type=STIX_TYPE_MAP[stix_type],
                             name=obj.get('name', obj_id), attack_id=attack_id)

    rel_types = defaultdict(int)
    for obj in enterprise_data['objects']:
        if obj.get('type') == 'relationship':
            src, tgt = obj.get('source_ref', ''), obj.get('target_ref', '')
            rel = obj.get('relationship_type', 'related-to')
            if src in stix_kg and tgt in stix_kg:
                stix_kg.add_edge(src, tgt, relation=rel)
                rel_types[rel] += 1

    attack_id_to_stix = {d['attack_id']: n for n, d in stix_kg.nodes(data=True)
                         if d.get('attack_id')}
    print(f'STIX KG: {stix_kg.number_of_nodes():,} nodes, '
          f'{stix_kg.number_of_edges():,} edges, '
          f'{len(attack_id_to_stix):,} ATT&CK IDs indexed')
    return stix_kg, attack_id_to_stix


def get_stix_distance(stix_kg, attack_id_to_stix, src_attack_id, tgt_attack_id) -> int:
    """Shortest path length in the STIX KG between two ATT&CK IDs (capped)."""
    src = attack_id_to_stix.get(src_attack_id)
    tgt = attack_id_to_stix.get(tgt_attack_id)
    if src is None or tgt is None:
        return MAX_DIST
    try:
        return min(nx.shortest_path_length(stix_kg, src, tgt), MAX_DIST)
    except nx.NetworkXNoPath:
        return MAX_DIST


def build_distance_matrices(stix_kg, attack_id_to_stix, mappings) -> tuple:
    """Pre-compute (tactic->technique) and (technique->sub-technique) distances."""
    num_tactics    = mappings['num_tactics']
    num_techniques = mappings['num_techniques']
    num_subtechs   = mappings['num_subtechniques']

    idx_to_tactic_id    = {v: k for k, v in mappings['tactic_to_idx'].items() if k != 'None'}
    idx_to_technique_id = {v: k for k, v in mappings['technique_to_idx'].items() if k != 'None'}
    idx_to_sub_id       = {v: k for k, v in mappings['subtechnique_to_idx'].items() if k != 'None'}

    distance_tt = torch.zeros(num_tactics, num_techniques)
    distance_ts = torch.zeros(num_techniques, num_subtechs)

    for ti, tac_id in idx_to_tactic_id.items():
        for tej, tec_id in idx_to_technique_id.items():
            distance_tt[ti, tej] = get_stix_distance(stix_kg, attack_id_to_stix, tac_id, tec_id)
    for tei, tec_id in idx_to_technique_id.items():
        for si, sub_id in idx_to_sub_id.items():
            distance_ts[tei, si] = get_stix_distance(stix_kg, attack_id_to_stix, tec_id, sub_id)

    # Benign -> None is always valid (no penalty)
    distance_tt[-1, -1] = 0.0
    distance_ts[-1, -1] = 0.0
    return distance_tt, distance_ts


def build_compatibility_matrices(mappings) -> tuple:
    """Binary ATT&CK compatibility matrices (used for the violation-rate metric)."""
    num_tactics    = mappings['num_tactics']
    num_techniques = mappings['num_techniques']
    num_subtechs   = mappings['num_subtechniques']

    compat_tt = torch.zeros(num_tactics, num_techniques)
    compat_ts = torch.zeros(num_techniques, num_subtechs)
    for m in mappings['cic_to_attack'].values():
        if m['tactic'] and m['technique']:
            t_i  = mappings['tactic_to_idx'].get(m['tactic'])
            te_j = mappings['technique_to_idx'].get(m['technique'])
            if t_i is not None and te_j is not None:
                compat_tt[t_i, te_j] = 1.0
        if m['technique'] and m['subtechnique']:
            te_i = mappings['technique_to_idx'].get(m['technique'])
            s_j  = mappings['subtechnique_to_idx'].get(m['subtechnique'])
            if te_i is not None and s_j is not None:
                compat_ts[te_i, s_j] = 1.0
    compat_tt[-1, -1] = 1.0
    compat_ts[-1, -1] = 1.0
    return compat_tt, compat_ts
