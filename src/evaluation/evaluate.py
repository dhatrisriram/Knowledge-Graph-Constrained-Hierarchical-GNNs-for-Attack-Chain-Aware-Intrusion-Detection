"""Evaluation utilities: thresholded prediction, macro-F1 and the ATT&CK
hierarchy violation-rate metric."""
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score


@torch.no_grad()
def predict_with_threshold(classifier, embs_tensor, benign_indices, device,
                           threshold=0.75, batch_size=2048):
    """If the predicted tactic is non-benign but max softmax prob < threshold,
    flip tactic + technique + sub-technique to benign ('benign recovery').
    Counteracts the attack bias introduced by balanced sampling. Threshold is
    tuned on the validation set only.
    """
    benign_tac, benign_tech, benign_sub = benign_indices
    all_tac, all_tech, all_sub = [], [], []
    classifier.eval()
    for start in range(0, len(embs_tensor), batch_size):
        batch = embs_tensor[start: start + batch_size].to(device)
        tac_log, tech_log, sub_log = classifier(batch)

        probs = F.softmax(tac_log, dim=-1)
        pred_tac = probs.argmax(1)
        low_conf = (pred_tac != benign_tac) & (probs.max(1).values < threshold)
        pred_tac[low_conf] = benign_tac

        pred_tech = tech_log.argmax(1); pred_tech[low_conf] = benign_tech
        pred_sub = sub_log.argmax(1);   pred_sub[low_conf] = benign_sub

        all_tac.extend(pred_tac.cpu().tolist())
        all_tech.extend(pred_tech.cpu().tolist())
        all_sub.extend(pred_sub.cpu().tolist())
    return all_tac, all_tech, all_sub


def violation_rate(pred_tac, pred_tech, compat_tt) -> float:
    """% of predictions whose (tactic, technique) pair is invalid under ATT&CK."""
    compat = compat_tt.cpu()
    violations = sum(1 for pt, pte in zip(pred_tac, pred_tech)
                     if compat[pt, pte] == 0.0)
    return violations / max(len(pred_tac), 1) * 100


def report(true_tac, pred_tac, true_tech, pred_tech, true_sub, pred_sub,
           compat_tt, present_classes, class_names):
    tac_f1 = f1_score(true_tac, pred_tac, average='macro',
                      zero_division=0, labels=present_classes)
    tech_f1 = f1_score(true_tech, pred_tech, average='macro', zero_division=0)
    sub_f1 = f1_score(true_sub, pred_sub, average='macro', zero_division=0)
    viol = violation_rate(pred_tac, pred_tech, compat_tt)
    print(f'Tactic macro-F1       : {tac_f1:.4f}')
    print(f'Technique macro-F1    : {tech_f1:.4f}')
    print(f'Sub-technique macro-F1: {sub_f1:.4f}')
    print(f'ATT&CK violation rate : {viol:.2f}%')
    print(classification_report(true_tac, pred_tac, labels=present_classes,
                                target_names=class_names, zero_division=0))
    return {'tac_f1': tac_f1, 'tech_f1': tech_f1, 'sub_f1': sub_f1, 'violation_rate': viol}
