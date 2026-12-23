"""Compare autoencoder sizes and validation-calibrated anomaly thresholds."""

import csv
import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_autoencoder import Autoencoder

SEED = 42
HIDDEN_CONFIGS = ((8, 2), (16, 4), (32, 8))
THRESHOLD_QUANTILES = (95.0, 97.5, 99.0, 99.5)
SELECTED_QUANTILE = 99.0
LR = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 500
PATIENCE = 30
MIN_DELTA = 1e-6

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_NPZ = os.path.join(PROJ, 'data', 'fault_detection_split.npz')
RESULTS_DIR = os.path.join(PROJ, 'results')
MODELS_DIR = os.path.join(PROJ, 'models')
CSV_PATH = os.path.join(
    RESULTS_DIR, 'autoencoder_model_threshold_comparison.csv')
MODEL_PATH = os.path.join(MODELS_DIR, 'autoencoder_selected.pt')
META_PATH = os.path.join(MODELS_DIR, 'autoencoder_selected_meta.json')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reconstruction_errors(model, values):
    x = torch.as_tensor(values, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        reconstructed = model(x)
    return ((x - reconstructed) ** 2).mean(dim=1).cpu().numpy()


def fit_model(hidden, X_train, X_val):
    set_seed(SEED)
    train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(train_tensor), batch_size=BATCH_SIZE,
        shuffle=True, generator=generator)
    model = Autoencoder(in_dim=X_train.shape[1], hidden=hidden)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = float('inf')
    best_epoch = -1
    best_state = None
    patience_count = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.size(0)

        val_loss = float(reconstruction_errors(model, X_val).mean())
        if val_loss < best_val - MIN_DELTA:
            best_val = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError('Training did not produce a validation checkpoint.')
    model.load_state_dict(best_state)
    return model, best_val, best_epoch


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    data = np.load(SPLIT_NPZ)
    X_train = data['X_train'].astype(np.float32)
    y_train = data['y_train']
    X_val = data['X_val'].astype(np.float32)
    y_val = data['y_val']
    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test']

    if np.any(y_train != 0) or np.any(y_val != 0):
        raise ValueError('Training and validation splits must be normal only.')
    if set(np.unique(y_test).tolist()) != {0, 1}:
        raise ValueError('Test split must contain normal and fault samples.')

    candidates = []
    for hidden in HIDDEN_CONFIGS:
        model, best_val, best_epoch = fit_model(hidden, X_train, X_val)
        val_errors = reconstruction_errors(model, X_val)
        candidates.append({
            'hidden': hidden,
            'model': model,
            'best_val_mse': best_val,
            'best_epoch': best_epoch,
            'val_errors': val_errors,
        })
        print('hidden=%s best_val_mse=%.8f best_epoch=%d'
              % (hidden, best_val, best_epoch), flush=True)

    selected_model = min(candidates, key=lambda item: item['best_val_mse'])
    rows = []
    for candidate in candidates:
        test_errors = reconstruction_errors(candidate['model'], X_test)
        for quantile in THRESHOLD_QUANTILES:
            threshold = float(np.percentile(
                candidate['val_errors'], quantile))
            y_pred = test_errors > threshold
            matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
            is_selected_model = candidate is selected_model
            is_selected_threshold = quantile == SELECTED_QUANTILE
            rows.append({
                'hidden_layers': '%d,%d' % candidate['hidden'],
                'best_epoch': candidate['best_epoch'],
                'validation_mse': candidate['best_val_mse'],
                'threshold_quantile': quantile,
                'threshold_value': threshold,
                'validation_false_positive_rate': float(
                    np.mean(candidate['val_errors'] > threshold)),
                'model_selected_by_validation': is_selected_model,
                'threshold_policy_selected': is_selected_threshold,
                'selected_for_deployment': (
                    is_selected_model and is_selected_threshold),
                'test_precision': float(precision_score(
                    y_test, y_pred, zero_division=0)),
                'test_recall': float(recall_score(
                    y_test, y_pred, zero_division=0)),
                'test_f1': float(f1_score(
                    y_test, y_pred, zero_division=0)),
                'test_roc_auc': float(roc_auc_score(
                    y_test, test_errors)),
                'test_tn': int(matrix[0, 0]),
                'test_fp': int(matrix[0, 1]),
                'test_fn': int(matrix[1, 0]),
                'test_tp': int(matrix[1, 1]),
            })

    fieldnames = list(rows[0].keys())
    with open(CSV_PATH, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    selected_threshold = float(np.percentile(
        selected_model['val_errors'], SELECTED_QUANTILE))
    metadata = {
        'seed': SEED,
        'architecture': {
            'in_dim': int(X_train.shape[1]),
            'hidden': list(selected_model['hidden']),
            'params': sum(
                parameter.numel()
                for parameter in selected_model['model'].parameters()),
        },
        'selection': {
            'model_criterion': 'lowest validation reconstruction MSE',
            'threshold_policy': (
                '99th percentile of normal validation reconstruction errors'),
            'best_epoch': int(selected_model['best_epoch']),
            'best_validation_mse': float(
                selected_model['best_val_mse']),
            'threshold_quantile': SELECTED_QUANTILE,
            'threshold': selected_threshold,
        },
        'hyperparameters': {
            'learning_rate': LR,
            'batch_size': BATCH_SIZE,
            'max_epochs': MAX_EPOCHS,
            'patience': PATIENCE,
            'min_delta': MIN_DELTA,
        },
    }
    torch.save({
        'state_dict': selected_model['model'].state_dict(),
        'meta': metadata,
    }, MODEL_PATH)
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    selected_row = next(
        row for row in rows if row['selected_for_deployment'])
    print('CSV saved: %s' % CSV_PATH)
    print('Selected on validation: hidden=%s, val MSE=%.8f, '
          'threshold p%.1f=%.8f'
          % (selected_model['hidden'], selected_model['best_val_mse'],
             SELECTED_QUANTILE, selected_threshold))
    print('Selected model test metrics (reported only): '
          'precision=%.6f recall=%.6f F1=%.6f ROC-AUC=%.6f'
          % (selected_row['test_precision'], selected_row['test_recall'],
             selected_row['test_f1'], selected_row['test_roc_auc']))
    print('Selected model saved: %s' % MODEL_PATH)


if __name__ == '__main__':
    main()
