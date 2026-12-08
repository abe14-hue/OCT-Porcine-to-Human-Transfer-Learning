"""Core routines for the revised patient-grouped OCT research protocol.

Inputs are authorized, already curated image manifests; this module neither
collects nor deduplicates clinical data. No historical results are embedded.
Labels: 0 = extraperitoneal, 1 = peritoneum.
"""
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score
from model import ResNet18TLV3C, configure_trainable, parameter_groups
from preprocessing import TrainDataset, EvalDataset, seed_everything

BASE_SEED = 42
FRACTIONS = (.10, .25, .50, .75, 1.0)
METHODS = ('imagenet_full', 'pig_partial')
TRAIN_BATCH = 32
EVAL_BATCH = 64
WEIGHT_DECAY = 1e-4
PHASES = {'imagenet_full': [('full', 20, 5)],
          'pig_partial': [('fc', 5, 3), ('layer4', 8, 4), ('layer3_4', 12, 5)]}


def validate_manifest(df, patients=None):
    required = {'path', 'label'} | ({'patient_id'} if patients is not None else set())
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if df.empty or df.path.isna().any() or df.path.astype(str).str.strip().eq('').any() or df.path.duplicated().any():
        raise ValueError('Missing or duplicate image paths')
    if set(df.label.unique()) != {0, 1}:
        raise ValueError('Manifest must contain both binary classes')
    if patients is not None:
        ids = df.patient_id
        if ids.isna().any() or ids.astype(str).str.strip().str.lower().isin(['', 'nan', 'none', 'unknown', '?', 'tbd']).any():
            raise ValueError('Patient IDs must be verified and complete')
        if ids.nunique() != patients:
            raise ValueError(f'Expected {patients} distinct patients')
        if (df.groupby('patient_id').label.nunique() != 2).any():
            raise ValueError('Individual balanced accuracy is undefined for a single-class patient')


def grouped_splits(development):
    """Five folds; each holds out exactly one entire development patient."""
    validate_manifest(development, patients=5)
    splits = list(LeaveOneGroupOut().split(development, development.label,
                                           groups=development.patient_id))
    for t, v in splits:
        assert set(development.iloc[t].patient_id).isdisjoint(development.iloc[v].patient_id)
    return splits


def nested_stratified_subset(df, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError('Human fraction must be in (0,1]')
    parts = []
    for label, group in df.groupby('label', sort=True):
        group = group.sort_values('path').reset_index(drop=True)
        order = np.random.default_rng(seed + int(label)*1000).permutation(len(group))
        n = min(len(group), max(2, round(len(group)*fraction)))
        parts.append(group.iloc[order[:n]])
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def loader(df, training):
    ds = (TrainDataset if training else EvalDataset)(df.to_dict('records'), image_size=224)
    return DataLoader(ds, batch_size=TRAIN_BATCH if training else EVAL_BATCH,
                      shuffle=training, num_workers=0)


def human_loss(df, device):
    n = np.bincount(df.label.to_numpy(dtype=int), minlength=2)
    if (n == 0).any():
        raise ValueError('Both training classes required')
    weights = torch.tensor(n.sum()/(2*n), dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=.05)


def training_mode(model):
    model.train()
    # Freeze running mean/variance in blocks whose parameters are frozen.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters(recurse=False)):
            module.eval()


def train_epoch(model, batches, criterion, optimizer, device):
    training_mode(model)
    for x, y, _ in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x.to(device)), y.to(device))
        loss.backward()
        optimizer.step()


@torch.no_grad()
def validation_loss(model, batches, criterion, device):
    model.eval()
    total, denominator = 0., 0.
    for x, y, _ in batches:
        y = y.to(device)
        logits = model(x.to(device))
        weight = criterion.weight
        total += nn.functional.cross_entropy(
            logits, y, weight=weight, label_smoothing=criterion.label_smoothing,
            reduction='sum').item()
        denominator += len(y) if weight is None else weight[y].sum().item()
    if denominator <= 0:
        raise ValueError('Empty validation data')
    return total/denominator


@torch.no_grad()
def predict(model, df, device):
    """Original image only; no test-time augmentation."""
    model.eval()
    probs, paths = [], []
    for x, _, p in loader(df, False):
        probs.extend(model(x.to(device)).softmax(dim=1)[:, 1].cpu().numpy())
        paths.extend(p)
    if list(map(str, df.path)) != paths:
        # Dataset normalizes path spelling with pathlib; compare normalized paths.
        from pathlib import Path
        if [str(Path(p)) for p in df.path] != paths:
            raise RuntimeError('Prediction order mismatch')
    return df.assign(peritoneum_prob=probs)


def train_porcine(porcine, device, seed=BASE_SEED):
    """ImageNet -> porcine; retain checkpoint with minimum validation loss."""
    validate_manifest(porcine)
    if len(porcine) != 1600 or (porcine.label == 1).sum() != 800:
        raise ValueError('Expected 1600 porcine images, 800 per class')
    seed_everything(seed)
    tr, va = train_test_split(porcine, test_size=.2, random_state=seed, stratify=porcine.label)
    model = ResNet18TLV3C(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=WEIGHT_DECAY)
    tl, vl = loader(tr, True), loader(va, False)
    best, bad, state, selected = float('inf'), 0, None, None
    for epoch in range(1, 21):
        train_epoch(model, tl, criterion, opt, device)
        loss = validation_loss(model, vl, criterion, device)
        if loss < best:
            best, bad, state, selected = loss, 0, deepcopy(model.state_dict()), epoch
        else:
            bad += 1
        if bad >= 6:
            break
    if state is None:
        raise RuntimeError('No valid porcine checkpoint')
    return state, selected


def start_model(method, porcine_state, device):
    model = ResNet18TLV3C(pretrained=method == 'imagenet_full').to(device)
    if method == 'pig_partial':
        if porcine_state is None:
            raise ValueError('Porcine checkpoint required')
        model.load_state_dict(porcine_state)
    elif method != 'imagenet_full':
        raise ValueError(method)
    return model


def fit_fold(method, train_df, val_df, porcine_state, device, seed):
    seed_everything(seed)
    model = start_model(method, porcine_state, device)
    criterion = human_loss(train_df, device)
    tl, vl = loader(train_df, True), loader(val_df, False)
    best, state, best_epoch, global_epoch = float('inf'), None, None, 0
    for mode, max_epochs, patience in PHASES[method]:
        configure_trainable(model, mode)
        opt = torch.optim.AdamW(parameter_groups(model, mode), weight_decay=WEIGHT_DECAY)
        phase_best, bad = float('inf'), 0
        for _ in range(max_epochs):
            global_epoch += 1
            train_epoch(model, tl, criterion, opt, device)
            loss = validation_loss(model, vl, criterion, device)
            if loss < best:
                best, state, best_epoch = loss, deepcopy(model.state_dict()), global_epoch
            if loss < phase_best:
                phase_best, bad = loss, 0
            else:
                bad += 1
            if bad >= patience:
                break
    if state is None:
        raise RuntimeError('No valid fold checkpoint')
    model.load_state_dict(state)
    return predict(model, val_df, device), best_epoch


def threshold_search(oof):
    """Use pooled development OOF probabilities only, not held-out data."""
    y, p = oof.label.to_numpy(), oof.peritoneum_prob.to_numpy()
    if set(y) != {0, 1} or not np.isfinite(p).all() or ((p < 0)|(p > 1)).any():
        raise ValueError('Invalid binary OOF predictions')
    rows = []
    for step in range(10, 191):
        t = step / 200
        pred = (p >= t).astype(int)
        rows.append((balanced_accuracy_score(y, pred), f1_score(y, pred, zero_division=0),
                     accuracy_score(y, pred), -abs(step-100), float(t)))
    return max(rows, key=lambda r:r[:4])[-1]


def patient_summary(predictions, threshold, expected_patients):
    """Pooled BA and sample SD of patient BAs, expressed as fractions."""
    validate_manifest(predictions, patients=expected_patients)
    p = predictions.peritoneum_prob.to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0)|(p > 1)).any() or not 0 <= threshold <= 1:
        raise ValueError('Invalid probabilities or threshold')
    d = predictions.assign(prediction=(p >= threshold).astype(int))
    rows = []
    for pid, g in d.groupby('patient_id', sort=True):
        sensitivity = g.loc[g.label == 1, 'prediction'].mean()
        specificity = 1-g.loc[g.label == 0, 'prediction'].mean()
        rows.append({'patient_id': pid, 'n':len(g), 'sensitivity':sensitivity,
                     'specificity':specificity, 'balanced_accuracy':(sensitivity+specificity)/2})
    table = pd.DataFrame(rows)
    return {'pooled_ba':balanced_accuracy_score(d.label,d.prediction),
            'patient_sd':table.balanced_accuracy.std(ddof=1), 'per_patient':table}


def final_refit(method, subset, epoch_budget, porcine_state, device, seed):
    seed_everything(seed)
    model = start_model(method, porcine_state, device)
    criterion, tl = human_loss(subset, device), loader(subset, True)
    remaining = int(epoch_budget)
    if not 1 <= remaining <= sum(p[1] for p in PHASES[method]):
        raise ValueError('Invalid final epoch budget')
    for mode, maximum, _ in PHASES[method]:
        if remaining <= 0:
            break
        configure_trainable(model, mode)
        opt = torch.optim.AdamW(parameter_groups(model, mode), weight_decay=WEIGHT_DECAY)
        n = min(remaining, maximum)
        for _ in range(n):
            train_epoch(model, tl, criterion, opt, device)
        remaining -= n
    return model.eval()


def fit_development(development, method, fraction, porcine_state, device, seed=BASE_SEED):
    """Fit one method/fraction. External patients are never passed to this function."""
    if method not in METHODS or fraction not in FRACTIONS:
        raise ValueError('Unknown human training condition')
    d = development.reset_index(drop=True)
    if len(d) != 334 or (d.label == 1).sum() != 139:
        raise ValueError('Expected 334 development images (139 P, 195 Out)')
    parts, epochs = [], []
    for fold, (t, v) in enumerate(grouped_splits(d), 1):
        tr = nested_stratified_subset(d.iloc[t], fraction, BASE_SEED+fold*100)
        va = d.iloc[v]
        pred, epoch = fit_fold(method, tr, va, porcine_state, device,
                               seed + int(fraction*1000) + fold*10 + METHODS.index(method))
        parts.append(pred.assign(fold=fold)); epochs.append(epoch)
    oof = pd.concat(parts, ignore_index=True)
    if len(oof) != len(d) or oof.path.duplicated().any() or set(oof.path) != set(d.path):
        raise RuntimeError('OOF coverage mismatch')
    threshold = threshold_search(oof)
    summary = patient_summary(oof, threshold, 5)
    budget = int(np.median(epochs))
    subset = nested_stratified_subset(d, fraction, BASE_SEED+9999)
    model = final_refit(method, subset, budget, porcine_state, device,
                        seed+int(fraction*1000)+999+METHODS.index(method))
    return model, threshold, summary, budget


def evaluate_external(model, threshold, development, external, device):
    """Evaluate only after model and threshold are fixed."""
    validate_manifest(development, patients=5)
    validate_manifest(external, patients=4)
    if len(external) != 120 or (external.label == 1).sum() != 63:
        raise ValueError('Expected 120 held-out images (63 P, 57 Out)')
    if set(development.patient_id)&set(external.patient_id) or set(development.path)&set(external.path):
        raise ValueError('Patient or image path overlap')
    return patient_summary(predict(model, external, device), threshold, 4)


def porcine_only(porcine_state, development, external, device):
    """0% human condition: no human CV, no human threshold fitting."""
    model = start_model('pig_partial', porcine_state, device).eval()
    dev = patient_summary(predict(model, development, device), .5, 5)
    dev['patient_sd'] = np.nan  # No CV error bar for the 0% development point.
    return dev, evaluate_external(model, .5, development, external, device)
