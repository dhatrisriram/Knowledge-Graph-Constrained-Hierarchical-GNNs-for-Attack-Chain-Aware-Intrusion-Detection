"""Train the KG-constrained hierarchical classifier on cached flow embeddings.

The HGT encoder is frozen; embeddings for all flows are generated once
(scripts/generate_embeddings.py) and cached -- classifier epochs then take
seconds instead of hours. A balanced sampler draws 50% benign / 50% attack
per batch (attack classes sampled equally). Early stopping monitors
validation tactic macro-F1.

Usage:
    python -m src.training.train_classifier --config configs/default.yaml
"""
import argparse
from collections import Counter

import torch
import yaml
from sklearn.metrics import f1_score

from src.models.hierarchical_classifier import HierarchicalClassifier
from src.losses.kg_constrained_loss import HierarchicalLossSTIX, compute_class_weights


def make_balanced_sampler(train_idx, tactic_y, benign_idx, batch_size=512,
                          benign_frac=0.5):
    present = sorted(i for i, c in Counter(tactic_y[train_idx].tolist()).items() if c > 0)
    attack_classes = [c for c in present if c != benign_idx]
    class_idx = {
        cls: train_idx[(tactic_y[train_idx] == cls).nonzero(as_tuple=True)[0]]
        for cls in present
    }
    n_benign = int(batch_size * benign_frac)
    n_each = max(1, (batch_size - n_benign) // len(attack_classes))

    def sample():
        parts = [class_idx[c][torch.randint(len(class_idx[c]), (n_each,))]
                 for c in attack_classes]
        pool = class_idx[benign_idx]
        parts.append(pool[torch.randint(len(pool), (batch_size - n_each * len(attack_classes),))])
        b = torch.cat(parts)
        return b[torch.randperm(len(b))]

    return sample, present


def train(cfg, embs, tactic_y, technique_y, subtechnique_y,
          train_idx, val_idx, distance_tt, distance_ts, mappings, device):
    classifier = HierarchicalClassifier(
        input_dim=embs.shape[1], hidden_dim=cfg['classifier']['hidden_dim'],
        num_tactics=mappings['num_tactics'],
        num_techniques=mappings['num_techniques'],
        num_subtechniques=mappings['num_subtechniques'],
        dropout=cfg['classifier']['dropout']).to(device)

    class_weights = {
        'tactic': compute_class_weights(tactic_y, mappings['num_tactics']),
        'technique': compute_class_weights(technique_y, mappings['num_techniques']),
        'subtechnique': compute_class_weights(subtechnique_y, mappings['num_subtechniques']),
    }
    loss_fn = HierarchicalLossSTIX(
        distance_tt, distance_ts, delta=cfg['loss']['delta'],
        class_weights=class_weights).to(device)

    optimizer = torch.optim.Adam(classifier.parameters(),
                                 lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=4, min_lr=5e-6)

    benign_idx = mappings['tactic_to_idx']['None']
    sample_batch, present = make_balanced_sampler(
        train_idx, tactic_y, benign_idx, batch_size=cfg['train']['batch_size'])

    best_f1, patience_ctr = 0.0, 0
    for epoch in range(1, cfg['train']['max_epochs'] + 1):
        classifier.train()
        for _ in range(cfg['train']['steps_per_epoch']):
            ib = sample_batch()
            optimizer.zero_grad()
            tl, tel, sl = classifier(embs[ib].to(device))
            loss, _ = loss_fn(tl, tel, sl,
                              tactic_y[ib].to(device), technique_y[ib].to(device),
                              subtechnique_y[ib].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            optimizer.step()

        # Validation on a sample
        classifier.eval()
        vs = val_idx[torch.randperm(len(val_idx))[:200_000]]
        preds, trues = [], []
        with torch.no_grad():
            for s in range(0, len(vs), cfg['train']['batch_size'] * 4):
                ib = vs[s: s + cfg['train']['batch_size'] * 4]
                tl, _, _ = classifier(embs[ib].to(device))
                preds.extend(tl.argmax(1).cpu().tolist())
                trues.extend(tactic_y[ib].tolist())
        val_f1 = f1_score(trues, preds, average='macro', zero_division=0, labels=present)
        scheduler.step(val_f1)
        print(f'Epoch {epoch:3d} | val tactic macro-F1 = {val_f1:.4f}')

        if val_f1 > best_f1:
            best_f1, patience_ctr = val_f1, 0
            torch.save(classifier.state_dict(), 'results/best_classifier_with_kg.pt')
        else:
            patience_ctr += 1
            if patience_ctr >= cfg['train']['early_stop_patience']:
                print(f'Early stop at epoch {epoch}')
                break
    return classifier


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print('Load embeddings/labels/mappings, then call train(...) -- '
          'see notebooks/ for the full end-to-end pipeline.')
